# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Checkpoint weight loading for the self-developed step5_preview adapter.

Reads the original checkpoint (``path/to/Step-5-Preview``) via
``model.safetensors.index.json``:

* bf16 / fp32 tensors are loaded as-is;
* fp8 (``torch.float8_e4m3fn``) tensors are dequantised to bf16 with their
  companion ``<key>_scale_inv`` (128x128 per-block inverse scales):
  ``weight_bf16 = weight_fp8.to(bf16) * scale_inv``;
* stacked routed-expert tensors ``moe.<proj>.weight`` of shape
  ``[n_experts, out, in]`` are unpacked per expert into
  ``moe.experts.<i>.<proj>.weight`` (shape ``[out, in]``).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

_FP8 = torch.float8_e4m3fn


class Step5WeightLoader:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        idx = json.loads((self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map = idx["weight_map"]
        self._shards: dict = {}

    def _open_shard(self, fname: str):
        f = self._shards.get(fname)
        if f is None:
            f = safe_open(str(self.model_path / fname), framework="pt", device="cpu")
            self._shards[fname] = f
        return f

    def get_tensor(self, key: str) -> torch.Tensor:
        fname = self.weight_map.get(key)
        if fname is None:
            raise KeyError(f"weight key not in index: {key}")
        return self._open_shard(fname).get_tensor(key)

    def _dequant_block_fp8(self, w: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
        """w: (out, in) fp8; scale: (ceil(out/block), ceil(in/block)) inverse scales."""
        out = w.shape[0]
        if out % block != 0 or w.shape[1] % block != 0:
            raise ValueError(
                "FP8 block-scale expansion requires %d-aligned dims, got out=%d in=%d" % (block, out, w.shape[1])
            )
        s = scale[:, None, :, None].expand(-1, block, -1, block).reshape(out, -1)
        return w.to(torch.bfloat16) * s

    def load_fp8_or_bf16(self, key: str) -> torch.Tensor:
        w = self.get_tensor(key)
        if w.dtype == _FP8:
            scale_key = key + "_scale_inv"
            scale = self.get_tensor(scale_key)
            return self._dequant_block_fp8(w.float(), scale)
        return w.to(torch.bfloat16) if w.dtype == torch.float32 else w

    def stacked_expert_chunks(
        self, prefix: str, proj: str, n_experts: int, out: int, inp: int, device, chunk: int = 64
    ):
        """Yield ``(start, end, bf16_tensor)`` chunks of the stacked ``moe.<proj>``
        weights (fp8 dequantised on ``device`` in chunks to bound peak memory).
        """
        key = f"{prefix}.moe.{proj}.weight"
        w = self.get_tensor(key)  # [n_experts, out, in]
        if w.dtype == _FP8:
            scale = self.get_tensor(key + "_scale_inv")
            block = 128
            ob = (out + block - 1) // block
            ib = (inp + block - 1) // block
            for start in range(0, n_experts, chunk):
                end = min(start + chunk, n_experts)
                wc = w[start:end].to(device).float()
                sc = scale[start:end].to(device)
                if out % block != 0 or inp % block != 0:
                    raise ValueError(
                        "FP8 block-scale expansion requires %d-aligned dims, got out=%d in=%d" % (block, out, inp)
                    )
                s = sc[:, :, None, :, None].expand(-1, ob, block, ib, block).reshape(end - start, out, inp)
                yield (start, end, (wc * s).to(torch.bfloat16))
        else:
            for start in range(0, n_experts, chunk):
                end = min(start + chunk, n_experts)
                yield (start, end, w[start:end].to(device).to(torch.bfloat16))
