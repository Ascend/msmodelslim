# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from dataclasses import replace
from typing import Annotated, List, Literal, Optional, Union, cast

import torch
from pydantic import AfterValidator, ConfigDict, Field
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.core.graph.subgraph_builder import build_subgraph_from_adapter
from msmodelslim.core.quantization_schema import W4A4MXDynamicPerBlockFakeQuantLinear
from msmodelslim.core.quantization_schema.non_fusion_smooth_quant_ir import NonFusionSmoothQuantHookIR
from msmodelslim.core.quantization_schema.prquant import (
    PRQUANT_ACT_SCHEME,
    PRQUANT_WEIGHT_SCHEME,
    PRQuantInputTransformHookIR,
    W4A4MXPRQuantLinear,
)
from msmodelslim.core.quantization_schema.qal import QParam, QStorage
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.core.quantization_algorithm.anti_outlier.common.subgraph_type import NonFusionSubgraph, UpDownSubgraph
from msmodelslim.core.quantization_algorithm.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.validation.pydantic import validate_str_length

from .expansion import _build_expansion_plan
from .interface import PRQuantInterface
from .quant import (
    QuantizedWeight,
    concat_quantized_columns,
    duplicate_output_tail,
    quantize_residual_branches,
    quantize_weight,
)


class PRQuantProcessorConfig(AutoProcessorConfig):
    """对目标投影执行通道置换和残差量化。PRQuant 流程的通道平滑可复用任意支持目标 `up-down` 子图的前置平滑处理器。"""

    type: Literal["prquant"] = Field(default="prquant", description="处理器类型，固定为 prquant。")
    include: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=lambda: ["*"], description="包含的 down_proj 名称模式，默认匹配所有目标，空列表表示不匹配。"
    )
    exclude: List[Annotated[str, AfterValidator(validate_str_length())]] = Field(
        default_factory=list, description="排除的 down_proj 名称模式，优先级高于 include。"
    )
    top_n: int = Field(
        default=32,
        ge=0,
        description="补偿通道数上限。dual_branch 中 0 表示跳过补偿，expanded 要求为 MXFP4 块大小的正整数倍。",
    )
    export_mode: Literal["dual_branch", "expanded"] = Field(
        default="dual_branch",
        description="dual_branch 分开导出主权重 Q1 和非空残差权重 Q2。"
        "expanded 仅适用于融合子图，将两支权重拼接成标准 MXFP4 权重，并扩展相邻 gate/up 投影。",
    )

    model_config = ConfigDict(extra="forbid")


PRQuantSubgraph = Union[UpDownSubgraph, NonFusionSubgraph]


def _down_projection(subgraph: PRQuantSubgraph) -> tuple[nn.Linear, str]:
    if isinstance(subgraph, UpDownSubgraph):
        return subgraph.down_proj, subgraph.down_proj_name
    return subgraph.linears[0], subgraph.linear_names[0]


@QABCRegistry.register(dispatch_key=PRQuantProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.core.quantization_algorithm.prquant")
class PRQuantProcessor(AutoSessionProcessor):
    def __init__(
        self,
        model: nn.Module,
        config: PRQuantProcessorConfig,
        adapter: PRQuantInterface,
        **kwargs,
    ) -> None:
        super().__init__(model)
        if not isinstance(adapter, PRQuantInterface):
            raise UnsupportedError(
                f"{adapter.__class__.__name__} does not implement PRQuantInterface.",
                action="Inherit from PRQuantInterface and implement get_prquant_subgraph_configs().",
            )
        self.config = config
        self.include = ConfigSet(config.include)
        self.exclude = ConfigSet(config.exclude)
        self._adapter = adapter
        self._adapter_configs: Optional[List[AdapterConfig]] = None
        self._subgraphs: List[PRQuantSubgraph] = []
        self._pending_expansion: Optional[dict[str, int]] = None
        self._expanded_dims: dict[str, tuple[int, int]] = {}
        self._processed = 0

    def is_data_free(self) -> bool:
        return True

    def pre_run(self) -> None:
        self._processed = 0
        self._adapter_configs = None
        self._subgraphs = []
        self._pending_expansion = None
        self._expanded_dims = {}
        if self.config.export_mode == "expanded":
            selected = self._select_subgraph_configs("")
            groups = self._adapter.get_prquant_expansion_groups()
            if groups is None:
                raise SchemaValidateError(
                    "The PRQuant model adapter does not provide expansion groups.",
                    action="Use a model with expanded export support, or use export_mode='dual_branch'.",
                )
            self._pending_expansion, self._expanded_dims = _build_expansion_plan(
                selected,
                groups,
                self.config.top_n,
                self._matches_target,
            )
        self.model.eval()

    def preprocess(self, request: BatchProcessRequest) -> None:
        selected = self._select_subgraph_configs(request.name)
        if selected:
            self._adapter.prepare_prquant_subgraphs(request, selected)
        self._subgraphs = [self._build_subgraph(config) for config in selected]
        # Keep layer output propagation when another stage requires a forward pass.
        if any(args or kwargs for args, kwargs in (request.datas or ())):
            self._run_forward_if_need(request)

    def process(self, request: BatchProcessRequest) -> None:
        del request
        for subgraph in self._subgraphs:
            self._transform_group(subgraph)

    def postprocess(self, request: BatchProcessRequest) -> None:
        del request
        self._subgraphs = []

    def post_run(self) -> None:
        if self._pending_expansion:
            missing = min(self._pending_expansion)
            raise SchemaValidateError(
                f"PRQuant did not expand {len(self._pending_expansion)} planned targets, including {missing!r}.",
                action="Check the model adapter's layer traversal before saving expanded weights.",
            )
        if self._processed == 0:
            raise SchemaValidateError(
                "PRQuant did not transform any projection groups.",
                action="Check include/exclude patterns and the adapter's up-down subgraph configuration.",
            )
        get_logger().info("PRQuant transformed %d projection groups", self._processed)
        self.model.tie_weights()
        if self._expanded_dims:
            existing_dims = getattr(self.model, "_prquant_expanded_dims", {})
            self.model._prquant_expanded_dims = {**existing_dims, **self._expanded_dims}

    def _select_subgraph_configs(self, scope: str) -> List[AdapterConfig]:
        if self._adapter_configs is None:
            selected = []
            for config in self._adapter.get_prquant_subgraph_configs():
                if config.subgraph_type != "up-down" or not config.mapping.targets:
                    continue
                fused = config.mapping.source is not None
                targets = config.mapping.targets[:1] if fused else config.mapping.targets
                for name in targets:
                    if self._matches_target(name):
                        selected.append(
                            config if fused else replace(config, mapping=replace(config.mapping, targets=[name]))
                        )
            self._adapter_configs = selected
        prefix = f"{scope}." if scope else ""
        return [config for config in self._adapter_configs if config.mapping.targets[0].startswith(prefix)]

    def _matches_target(self, name: str) -> bool:
        return name in self.include and name not in self.exclude

    def _build_subgraph(self, config: AdapterConfig) -> PRQuantSubgraph:
        down_name = config.mapping.targets[0]
        built = build_subgraph_from_adapter(self.model, config)
        if built is None:
            raise SchemaValidateError(
                f"Could not build the selected PRQuant subgraph for {down_name!r}.",
                action="Check the selected projection paths in the model adapter.",
            )
        subgraph = cast(PRQuantSubgraph, built.subgraph)
        if isinstance(subgraph, NonFusionSubgraph):
            if not isinstance(subgraph.linears[0], nn.Linear):
                raise SchemaValidateError(
                    f"PRQuant requires a Linear projection for non-fused target {down_name!r}.",
                    action="Check the selected non-fusion subgraph in the model adapter.",
                )
            return subgraph
        gate_name = (config.extra_config or {}).get("gate_proj_name")
        gate_proj = None
        if isinstance(gate_name, str) and gate_name:
            try:
                gate_proj = self.model.get_submodule(gate_name)
            except AttributeError:
                pass
        if not all(
            isinstance(projection, nn.Linear) for projection in (gate_proj, subgraph.up_proj, subgraph.down_proj)
        ):
            raise SchemaValidateError(
                f"PRQuant requires three Linear projections for {down_name}: "
                f"gate={gate_name!r}, up={config.mapping.source!r}, down={down_name!r}.",
                action="Check the selected up-down subgraph in the model adapter.",
            )
        in_features = subgraph.down_proj.in_features
        if gate_proj.out_features != in_features or subgraph.up_proj.out_features != in_features:
            raise SchemaValidateError(
                f"Incompatible PRQuant projection dimensions: {down_name}.",
                action="Check gate/up output dimensions against down input dimensions.",
            )
        if self._pending_expansion is not None:
            expected_width = self._pending_expansion.get(down_name)
            if in_features != expected_width:
                raise SchemaValidateError(
                    f"Unexpected expanded PRQuant target {down_name!r} with input width {in_features}. "
                    f"Expected width: {expected_width}.",
                    action="Check the model adapter's expansion groups and layer traversal.",
                )
        return replace(subgraph, gate_proj=gate_proj, gate_proj_name=gate_name)

    @torch.no_grad()
    def _transform_group(self, group: PRQuantSubgraph) -> None:
        down, down_name = _down_projection(group)
        device = down.weight.device
        permutation, q1, q2 = quantize_residual_branches(down.weight.detach(), self.config.top_n)
        k = q2.value.shape[1]

        expanded = self.config.export_mode == "expanded"
        bias = down.bias.detach() if down.bias is not None else None
        if expanded:
            down_ir = self._make_standard_linear(down, concat_quantized_columns(q1, q2), bias)
        else:
            tail_indices = torch.arange(
                down.in_features - k,
                down.in_features,
                device=device,
            )
            down_ir = W4A4MXPRQuantLinear(
                q1_weight=q1.value,
                q1_scale=q1.scale,
                q2_weight=q2.value,
                q2_scale=q2.scale,
                residual_indices=tail_indices,
                bias=bias,
            )

        if isinstance(group, UpDownSubgraph):
            up_ir, gate_ir = self._build_up_gate(group, permutation, k if expanded else 0)
            self.model.set_submodule(group.up_proj_name, up_ir)
            self.model.set_submodule(group.gate_proj_name, gate_ir)
        else:
            scales = self._non_fusion_input_scales(down)
            identity = torch.arange(down.in_features, device=permutation.device)
            if torch.equal(permutation, identity):
                hook = NonFusionSmoothQuantHookIR(scales)
            else:
                hook = PRQuantInputTransformHookIR(scales, permutation.cpu())
            hook.set_hook_handle(down_ir.register_forward_pre_hook(hook))
        self.model.set_submodule(down_name, down_ir)

        if self._pending_expansion is not None:
            del self._pending_expansion[down_name]
        self._processed += 1

    @staticmethod
    def _non_fusion_input_scales(linear: nn.Linear) -> torch.Tensor:
        """Carry input scaling from earlier stages into the PRQuant export hook."""
        scales = None
        for hook in linear._forward_pre_hooks.values():
            if isinstance(hook, NonFusionSmoothQuantHookIR):
                hook_scales = hook.scales.detach().cpu()
                scales = hook_scales if scales is None else scales * hook_scales
        if scales is None:
            return torch.ones(linear.in_features, dtype=torch.float32)
        return scales

    @torch.no_grad()
    def _build_up_gate(
        self,
        group: UpDownSubgraph,
        permutation: torch.Tensor,
        expanded_tail: int,
    ) -> tuple[W4A4MXDynamicPerBlockFakeQuantLinear, W4A4MXDynamicPerBlockFakeQuantLinear]:
        up_weight = group.up_proj.weight.detach().float().index_select(0, permutation)
        gate_weight = group.gate_proj.weight.detach().float().index_select(0, permutation)
        up_bias = group.up_proj.bias
        gate_bias = group.gate_proj.bias
        if up_bias is not None:
            up_bias = up_bias.detach().index_select(0, permutation)
        if gate_bias is not None:
            gate_bias = gate_bias.detach().index_select(0, permutation)
        up = quantize_weight(up_weight)
        gate = quantize_weight(gate_weight)
        if expanded_tail:
            up = duplicate_output_tail(up, expanded_tail)
            gate = duplicate_output_tail(gate, expanded_tail)
            if up_bias is not None:
                up_bias = torch.cat((up_bias, up_bias[-expanded_tail:]))
            if gate_bias is not None:
                gate_bias = torch.cat((gate_bias, gate_bias[-expanded_tail:]))
        return self._make_standard_linear(group.up_proj, up, up_bias), self._make_standard_linear(
            group.gate_proj,
            gate,
            gate_bias,
        )

    @staticmethod
    def _make_standard_linear(
        linear: nn.Linear,
        weight: QuantizedWeight,
        bias: Optional[torch.Tensor],
    ) -> W4A4MXDynamicPerBlockFakeQuantLinear:
        return W4A4MXDynamicPerBlockFakeQuantLinear(
            x_q_param=QParam(scheme=PRQUANT_ACT_SCHEME, ext={"axes": -1}),
            w_q_param=QParam(
                scheme=PRQUANT_WEIGHT_SCHEME,
                ext={"scale": weight.scale.unsqueeze(-1), "offset": weight.scale.new_empty(0), "axes": -1},
            ),
            w_q=QStorage(PRQUANT_WEIGHT_SCHEME.dtype, weight.value.to(linear.weight.dtype)),
            bias=bias,
        )
