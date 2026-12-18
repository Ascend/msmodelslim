# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import dataclass

import torch

from msmodelslim.core.dtype_ops import mxfp4_quantize_dynamic_sym
from msmodelslim.core.dtype_ops.common import unpack_e8m0
from msmodelslim.core.quantization_schema.prquant import dequantize_prquant_weight


_COLUMN_SCORE_CHUNK_ELEMENTS = 256 * 1024


@dataclass
class QuantizedWeight:
    value: torch.Tensor
    scale: torch.Tensor

    def dequantize(self) -> torch.Tensor:
        return dequantize_prquant_weight(self.value, self.scale)


def quantize_weight(tensor: torch.Tensor) -> QuantizedWeight:
    """Return MXFP4 values and the unbiased block exponents used by dequantize."""
    codes, shared_exp = mxfp4_quantize_dynamic_sym(tensor, axis=1)
    return QuantizedWeight(codes, unpack_e8m0(shared_exp).squeeze(-1))


@torch.no_grad()
def _column_abs_mean(weight: torch.Tensor) -> torch.Tensor:
    """Score columns in FP32 with a bounded temporary absolute-value buffer."""
    columns_per_chunk = max(1, _COLUMN_SCORE_CHUNK_ELEMENTS // max(1, weight.shape[0]))
    return torch.cat(
        [
            chunk.to(dtype=torch.float32, copy=True).abs_().mean(dim=0)
            for chunk in weight.split(columns_per_chunk, dim=1)
        ]
    )


def quantize_residual_branches(
    weight: torch.Tensor, top_n: int
) -> tuple[torch.Tensor, QuantizedWeight, QuantizedWeight]:
    """Move compensation channels to the tail and quantize the main and residual branches."""
    input_width = weight.shape[1]
    k = min(top_n, input_width)
    if k:
        selected = torch.topk(_column_abs_mean(weight), k=k, largest=True, sorted=True).indices
        permutation = build_tail_permutation(selected, input_width)
        permuted = weight.index_select(1, permutation).float()
        q1 = quantize_weight(permuted)
        residual = permuted[:, -k:] - q1.dequantize()[:, -k:]
        return permutation, q1, quantize_weight(residual)

    permutation = torch.arange(input_width, device=weight.device)
    q1 = quantize_weight(weight.float())
    q2 = QuantizedWeight(
        weight.new_empty((weight.shape[0], 0), dtype=torch.int8),
        weight.new_empty(0, dtype=torch.float32),
    )
    return permutation, q1, q2


def duplicate_output_tail(weight: QuantizedWeight, k: int) -> QuantizedWeight:
    """Append producer output rows and their block scales."""
    return QuantizedWeight(
        torch.cat((weight.value, weight.value[-k:]), dim=0),
        torch.cat((weight.scale, weight.scale[-k:]), dim=0),
    )


def concat_quantized_columns(q1: QuantizedWeight, q2: QuantizedWeight) -> QuantizedWeight:
    """Append residual weight and scale blocks at an aligned input boundary."""
    return QuantizedWeight(
        torch.cat((q1.value, q2.value), dim=1),
        torch.cat((q1.scale, q2.scale), dim=1),
    )


def build_tail_permutation(selected: torch.Tensor, in_features: int) -> torch.Tensor:
    selected_cpu = selected.detach().cpu().tolist()
    selected_set = set(selected_cpu)
    leading = [index for index in range(in_features) if index not in selected_set]
    return torch.tensor(leading + selected_cpu, dtype=torch.long, device=selected.device)
