#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------

Mistral-Large-4 (1T total / 52B active, MoE + VLM) 模型适配器。

模型事实（已与 config.json、HF 权重清单、结构分析报告核对）：

* 顶层 ``MistralLarge4ForConditionalGeneration``：``model.vision_tower``（Pixtral）+
  ``model.multi_modal_projector`` + ``model.language_model``；
* 文本塔 72 层，第 0 层 dense、1--71 层 MoE（128 routed experts / top-4 / 1 shared expert）；
* 注意力为 MLA（``kv_lora_rank=512``、``qk_nope=64``、``qk_rope=64``、``v_head=128``）
  + DSA indexer（``index_topk=2048``），所有层 ``layer_types`` 都是 ``indexed_attention``；
* ``indexer_types`` 里 ``shared`` 的层不持有 indexer 实例，复用上一个 full 层的 top-k；
* ``kv_source_layers`` 中 39/43/.../71 指向第 35 层（YOCO 跨层 KV 复用），这些层不自建主 KV；
* 文本侧字段全部嵌在 ``config.text_config``，顶层 config 只有 ``vision_config`` 等；
* 官方权重是 FP8 + UE8M0 block scale，固定使用 128x128 block，
  量化前必须反量化。

适配要点：

1. **骨架不加载权重**：优先用 ``<Arch>.from_config`` 建 1 层骨架，避免 HF 把 fp8 权重
   按 ``dtype=bfloat16`` 直接 cast（那样会丢掉 block scale，量化结果全错）；
2. **占位 + 按索引装配**：骨架里的第 0 层被替换为 ``nn.Identity``，整个 ModuleList 补齐到
   72 个占位符，之后任意层都可以按索引就地装配，天然支持多卡 ``dp_layer_wise`` 的乱序请求；
3. **检查点前缀探测**：属性路径（``model.language_model.layers``）与检查点 key 前缀可能不同，
   启动时用权重索引实测一次，避免静默加载不到权重；
4. **FP8 后置反量化**：映射器保留 checkpoint 原始 FP8 张量，加载时使用
   ``assign=True`` 保留原 dtype，随后由公共
   ``auto_convert_module_fp8_to_bf16`` 按 Mistral 原生的 128x128 block
   ``.qscale_weight`` 统一转换。
"""

# pylint: disable=too-many-lines

import glob
import gc
import os
import re
import types
from collections import UserDict, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import torch
from safetensors import safe_open
from torch import distributed as dist, nn
from torch.nn import functional as F
from tqdm import tqdm

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, FusionConfig, MappingConfig
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import (
    MAX_READ_FILE_SIZE_32G,
    get_valid_read_path,
    json_safe_dump,
    json_safe_load,
)
from msmodelslim.utils.security.model import SafeGenerator
from ..common.transformers import TransformersModel
from ..common.utils import resolve_expert_ep_range
from ..interface_hub import (
    AscendV1SaveInterface,
    FlexSmoothQuantInterface,
    IterSmoothInterface,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
)
from .checkpoint_extras import (
    LEROPE_ALPHA_NAME,
    LEROPE_ALPHA_SOURCE_NAME,
    build_dspark_parameter_tree,
    get_checkpoint_extras,
    promote_buffer_to_parameter,
)
from .moe_utils import UnstackedMistralLarge4TextMoE
from .weight_mapping import model_name_to_description_name
from .convert_fp8_to_bf16 import auto_convert_module_fp8_to_bf16

# decoder 层 ModuleList 的候选 **属性** 路径，按命中概率排序。
# Mistral-Large-4 实际命中第一条（与 Mistral3 / qwen2_5_vl 的 VLM 布局一致）。
LAYER_PATH_CANDIDATES = (
    "model.language_model.layers",
    "model.model.layers",
    "model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "transformer.h",
)

_ROUTED_EXPERT_DESCRIPTION_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(?:w1|w3|w2)$")


class _CheckpointSoftmaxScaling(nn.Module):
    """Expose Mistral's scale/bias parameters as checkpoint names s/b."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.s = module.scale
        self.b = module.bias


@contextmanager
def default_dtype(dtype: torch.dtype):
    """在指定默认 dtype 下构造模块，避免用 float32 初始化巨大的专家层。"""
    original = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original)


@contextmanager
def no_linear_reset():
    """屏蔽 nn.Linear 的随机初始化。

    单层 routed experts 约 14.5B 参数，随机初始化既慢又浪费内存，而权重随后一定会被
    检查点覆盖，因此这里直接跳过。
    """
    original = nn.Linear.reset_parameters
    nn.Linear.reset_parameters = lambda _self: None
    try:
        yield
    finally:
        nn.Linear.reset_parameters = original


def _empty_device_cache() -> None:
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        npu.empty_cache()


@logger_setter("msmodelslim.model.mistral_large_4")
class MistralLarge4ModelAdapter(
    TransformersModel,
    ModelInfoInterface,  # get_model_type / get_model_pedigree
    ModelSlimPipelineInterfaceV1,  # init_model / generate_model_visit / forward / kv cache
    IterSmoothInterface,  # iter_smooth：按子图迭代平滑
    FlexSmoothQuantInterface,  # flex_smooth_quant：按子图平滑
    FA3QuantAdapterInterface,  # fa3_quant：indexer Q/K 与 KV latent 占位
    AscendV1SaveInterface,  # ascendv1_saver 钩子
):  # pylint: disable=too-many-ancestors
    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._weight_map_cache: Optional[Dict[str, str]] = None
        self._key_to_file_cache: Optional[Dict[str, str]] = None
        self._layers_cache: Optional[nn.ModuleList] = None
        self._layers_path_cache: Optional[str] = None
        self._ckpt_prefix_resolved: Optional[str] = None
        self._arch_name_cache: Any = "unset"
        self._decoder_template_cls: Optional[type[nn.Module]] = None
        self._decoder_template_name: Optional[str] = None
        self._skeleton: Optional[nn.Module] = None
        self._mapper_cache: Any = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return "mistral_large_4"

    def ascendv1_description_name(self, model_name: str) -> str:
        """Resolve Transformers module/state names to AscendV1 description keys."""
        return model_name_to_description_name(model_name)

    def allows_missing_fa3_target(self, layer_idx: Optional[int], branch: str) -> bool:
        """YOCO-reuse layers intentionally have no independent KV-latent P branch."""
        return branch == "P" and layer_idx is not None and self.is_kv_reuse_layer(layer_idx)

    # ------------------------------------------------------------------ #
    # tokenizer
    # ------------------------------------------------------------------ #
    def _load_tokenizer(self, trust_remote_code: bool = False):
        """Load the Mistral Tekken tokenizer without AutoTokenizer backend kwargs."""
        from transformers import PreTrainedTokenizerFast

        model_path = get_valid_read_path(str(self.model_path), is_dir=True)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            model_path,
            local_files_only=True,
            use_fast=True,
            legacy=False,
            trust_remote_code=trust_remote_code,
        )  # nosec B615
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        return tokenizer

    # ------------------------------------------------------------------ #
    # config：文本侧字段全部嵌在 text_config
    # ------------------------------------------------------------------ #
    def _text_config(self):
        text_config = getattr(self.config, "text_config", None)
        return text_config if text_config is not None else self.config

    def _num_layers(self) -> int:
        for config in (self._text_config(), self.config):
            for attr in ("num_hidden_layers", "num_layers", "n_layer"):
                value = getattr(config, attr, None)
                if isinstance(value, int) and value > 0:
                    return value
        raise InvalidModelError(
            f"Can't find layer count in config: {type(self.config).__name__}",
            action="Please check config.json and ensure text_config.num_hidden_layers exists",
        )

    def _indexer_types(self) -> Optional[List[str]]:
        value = getattr(self._text_config(), "indexer_types", None)
        return list(value) if value else None

    def _kv_source_layers(self) -> Optional[List[int]]:
        value = getattr(self._text_config(), "kv_source_layers", None)
        return list(value) if value else None

    def layer_has_indexer(self, idx: int) -> bool:
        """该层是否持有独立的 DSA indexer。

        ``indexer_types`` 里标为 ``shared`` 的层没有 indexer 实例，复用上一个 full 层的
        top-k；``indexer.wk`` / ``indexer.weights_proj`` 在这些层上不存在。
        """
        indexer_types = self._indexer_types()
        if not indexer_types or idx >= len(indexer_types):
            return True
        return indexer_types[idx] != "shared"

    def is_kv_reuse_layer(self, idx: int) -> bool:
        """该层是否复用其它层的主 KV（YOCO）。

        ``kv_source_layers`` 里指向别人的层不自建主 KV，前向时不能当成独立层跑。
        """
        sources = self._kv_source_layers()
        if not sources or idx >= len(sources):
            return False
        return sources[idx] != idx

    def kv_source_of(self, idx: int) -> int:
        sources = self._kv_source_layers()
        if not sources or idx >= len(sources):
            return idx
        return sources[idx]

    def is_shared_kv_source(self, idx: int) -> bool:
        """Whether this layer's KV latent is reused by other YOCO layers."""
        sources = self._kv_source_layers()
        return any(source_idx != idx and sources[source_idx] == idx for source_idx in range(len(sources)))

    def num_routed_experts(self) -> int:
        config = self._text_config()
        value = (
            getattr(config, "n_routed_experts", None)
            or getattr(config, "num_local_experts", None)
            or getattr(config, "num_experts", None)
        )
        return int(value or 0)

    def allows_missing_quantized_linear(self, description_name: str) -> bool:
        """Allow only routed experts owned by another EP rank to be absent."""
        match = _ROUTED_EXPERT_DESCRIPTION_RE.match(description_name)
        if match is None:
            return False
        layer_idx, expert_idx = (int(value) for value in match.groups())
        if layer_idx >= self._num_layers() or not self.is_moe_layer(layer_idx):
            return False
        num_experts = self.num_routed_experts()
        if not 0 <= expert_idx < num_experts:
            return False
        _, _, start, end = resolve_expert_ep_range(num_experts)
        return not start <= expert_idx < end

    def _mlp_layer_types(self) -> Optional[List[str]]:
        value = getattr(self._text_config(), "mlp_layer_types", None)
        return list(value) if value else None

    def is_moe_layer(self, idx: int) -> bool:
        """第 idx 层是 MoE 还是 dense FFN。

        ``mlp_layer_types`` 为 ``["dense"] + ["sparse"] * 71``；缺字段时退回
        ``first_k_dense_replace``（本模型为 1）。
        """
        mlp_types = self._mlp_layer_types()
        if not mlp_types or idx >= len(mlp_types):
            dense_prefix = int(getattr(self._text_config(), "first_k_dense_replace", 1) or 0)
            return idx >= dense_prefix
        return mlp_types[idx] == "sparse"

    def _layer_attr_prefix(self) -> str:
        """子图配置里使用的层路径前缀（未建模型时退回已知的默认路径）。"""
        return getattr(self, "_layers_path_cache", None) or LAYER_PATH_CANDIDATES[0]

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        """iter_smooth / flex_smooth_quant 需要的子图映射。

        参照 ``minimax_m3`` 与 ``glm_5_2`` 的实现，子图类型只有三种：
        ``norm-linear``（norm 到其后所有线性层）、``ov``（value 到 output 投影）、
        ``up-down``（up 到 down 投影）。

        本模型的四个特殊之处：

        1. MLA 没有 ``v_proj``：value 由 ``kv_b_proj`` 展开，因此 ``ov`` 子图的源是
           ``kv_b_proj``；
        2. full indexer 层存在 ``input_layernorm -> q_input_norm -> wq_b``
           嵌套 norm。逐通道缩放 ``input_layernorm`` 输出会改变 ``q_input_norm``
           的归一化方向，无法通过缩放 ``wq_b`` 精确还原，因此这些层必须跳过
           ``input_layernorm`` smooth；``q_input_norm -> wq_b`` 可单独平滑；
        3. MLA latent 路径是 ``kv_a_layernorm -> kv_b_proj``，必须单独成图；
        4. MoE 层的 post-attention norm 同时服务 router、shared expert 和全部 routed
           experts。SmoothQuant 的源缩放必须由所有消费方共同补偿，只平滑其中一部分会
           改变前向；全部平滑又会把 128 个专家权重拼成一个大矩阵。因此该 norm-linear
           子图不生成。routed expert 的 up-down 子图逐个构建，并且只覆盖当前 EP rank
           持有的本地专家，不会拼出完整专家矩阵。
        """
        configs: List[AdapterConfig] = []
        prefix = self._layer_attr_prefix()

        for idx in range(self._num_layers()):
            base = f"{prefix}.{idx}"

            # Full-indexer layers have input_layernorm -> q_input_norm -> wq_b.
            # A per-channel scale before q_input_norm is not invertible by scaling
            # wq_b because q_input_norm renormalizes the scaled input.
            if not self.layer_has_indexer(idx):
                attn_targets = [f"{base}.self_attn.q_proj"]
                if not self.is_kv_reuse_layer(idx):
                    attn_targets.append(f"{base}.self_attn.kv_a_proj_with_mqa")
                configs.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(source=f"{base}.input_layernorm", targets=attn_targets),
                    )
                )

            # ---- indexer query：q_input_norm -> wq_b ----
            if self.layer_has_indexer(idx):
                configs.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{base}.self_attn.indexer.q_input_norm",
                            targets=[f"{base}.self_attn.indexer.wq_b"],
                        ),
                    )
                )

            # ---- MLA latent：kv_a_layernorm -> kv_b_proj ----
            # Layer 35's latent is reused by later YOCO layers. FlexSmooth scales
            # are layer-local and cannot be synchronized with those consumers, so
            # smoothing this source would change the shared KV representation.
            if not self.is_kv_reuse_layer(idx) and not self.is_shared_kv_source(idx):
                configs.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{base}.self_attn.kv_a_layernorm",
                            targets=[f"{base}.self_attn.kv_b_proj"],
                        ),
                    )
                )

            # ---- ov：kv_b_proj -> o_proj（MLA 没有 v_proj）----
            effective_qk_nope_head_dim = self._text_config().qk_nope_head_dim
            if not self._uses_rope(idx):
                effective_qk_nope_head_dim += self._text_config().qk_rope_head_dim
            configs.append(
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=MappingConfig(
                        source=f"{base}.self_attn.kv_b_proj",
                        targets=[f"{base}.self_attn.o_proj"],
                    ),
                    fusion=FusionConfig(
                        fusion_type="kv",
                        num_attention_heads=self._text_config().num_attention_heads,
                        num_key_value_heads=self._text_config().num_key_value_heads,
                        custom_config={
                            "qk_nope_head_dim": effective_qk_nope_head_dim,
                            "v_head_dim": self._text_config().v_head_dim,
                        },
                    ),
                    extra_config={"group_method": "max"},
                )
            )

            # ---- FFN ----
            if self.is_moe_layer(idx):
                # The post-attention norm feeds the router, the shared expert and every
                # routed expert. Smoothing that shared source would require every consumer
                # to participate. Under EP, the shared expert only executes on rank 0, so
                # its up-down graph must be omitted to keep distributed synchronization
                # collective calls aligned across ranks.
                if not (dist.is_initialized() and dist.get_world_size() > 1):
                    configs.append(
                        AdapterConfig(
                            subgraph_type="up-down",
                            mapping=MappingConfig(
                                source=f"{base}.mlp.shared_experts.up_proj",
                                targets=[f"{base}.mlp.shared_experts.down_proj"],
                            ),
                        )
                    )
                num_experts = self.num_routed_experts()
                _, _, expert_start, expert_end = resolve_expert_ep_range(num_experts)
                for expert_idx in range(expert_start, expert_end):
                    configs.append(
                        AdapterConfig(
                            subgraph_type="up-down",
                            mapping=MappingConfig(
                                source=f"{base}.mlp.experts.{expert_idx}.up_proj",
                                targets=[f"{base}.mlp.experts.{expert_idx}.down_proj"],
                            ),
                        )
                    )
            else:
                configs.append(
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{base}.post_attention_layernorm",
                            targets=[f"{base}.mlp.gate_proj", f"{base}.mlp.up_proj"],
                        ),
                    )
                )
                configs.append(
                    AdapterConfig(
                        subgraph_type="up-down",
                        mapping=MappingConfig(
                            source=f"{base}.mlp.up_proj",
                            targets=[f"{base}.mlp.down_proj"],
                        ),
                    )
                )

        get_logger().info("Subgraph configs for flex smooth: %d entries", len(configs))
        return configs

    # ------------------------------------------------------------------ #
    # RoPE 配置
    # ------------------------------------------------------------------ #
    def _uses_rope(self, idx: int) -> bool:
        """Return whether a layer uses RoPE.

        ``no_rope_layers`` stores 1 for RoPE and 0 for NoPE in this model.
        """
        values = getattr(self._text_config(), "no_rope_layers", None)
        if values and idx < len(values):
            return bool(values[idx])
        return True

    # ------------------------------------------------------------------ #
    # FA3：indexer Q/K 与 KV latent
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fa3_full_name(root_name: str, name: str) -> str:
        return f"{root_name}.{name}" if root_name else name

    @staticmethod
    def _align_norm_parameters(
        norm_mod: nn.Module,
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
    ) -> None:
        """Align only this norm's affine parameters with its activation."""
        for name in ("weight", "bias"):
            param = getattr(norm_mod, name, None)
            if param is None:
                continue
            target_device = param.device if device is None else device
            if param.dtype != dtype or param.device != target_device:
                param.data = param.data.to(device=target_device, dtype=dtype)

    @classmethod
    def _align_indexer_norm_parameters(cls, root_module: nn.Module, dtype: torch.dtype) -> None:
        """Align indexer norms before processors that forward the unmodified module."""
        for module in root_module.modules():
            if module.__class__.__name__ != "MistralLarge4TextIndexer":
                continue
            for norm_name in ("q_input_norm", "k_norm"):
                norm_mod = getattr(module, norm_name, None)
                if norm_mod is not None:
                    cls._align_norm_parameters(norm_mod, dtype)

    @classmethod
    def _install_norm_activation_dtype_hook(cls, norm_mod: Optional[nn.Module]) -> None:
        """Keep a norm's affine parameters aligned with each actual input."""
        hook_attr = "_msmodelslim_activation_dtype_hook"
        if norm_mod is None or getattr(norm_mod, hook_attr, False):
            return

        def align_with_activation(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states")
            if hidden_states is None and args:
                hidden_states = args[0]
            if not torch.is_tensor(hidden_states):
                return
            cls._align_norm_parameters(module, hidden_states.dtype, hidden_states.device)

        norm_mod.register_forward_pre_hook(align_with_activation, with_kwargs=True)
        setattr(norm_mod, hook_attr, True)

    @classmethod
    def _install_indexer_norm_dtype_hook(cls, indexer_mod: nn.Module) -> None:
        """Refresh norm hooks before every indexer forward.

        IterSmooth runs before FA3 injection and may replace the indexer norms
        with new modules. An indexer-level hook therefore has to re-check the
        current submodules instead of relying on hooks attached at load time.
        """
        hook_attr = "_msmodelslim_indexer_norm_dtype_hook"
        if getattr(indexer_mod, hook_attr, False):
            return

        def refresh_norm_hooks(module, args, kwargs):
            del args, kwargs
            for norm_name in ("q_input_norm", "k_norm"):
                cls._install_norm_activation_dtype_hook(getattr(module, norm_name, None))

        indexer_mod.register_forward_pre_hook(refresh_norm_hooks, with_kwargs=True)
        setattr(indexer_mod, hook_attr, True)
        refresh_norm_hooks(indexer_mod, (), {})

    @staticmethod
    def _wrap_indexer_forward(indexer_mod: nn.Module) -> None:
        from importlib import import_module

        modeling_module = import_module(indexer_mod.forward.__module__)
        apply_rotary_pos_emb_interleave = getattr(modeling_module, "apply_rotary_pos_emb_interleave")

        def new_indexer_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor,
            cache: Optional[Any] = None,
        ) -> torch.Tensor:
            batch_size, seq_len, _ = hidden_states.shape
            cos, sin = position_embeddings

            MistralLarge4ModelAdapter._align_norm_parameters(
                self.q_input_norm,
                hidden_states.dtype,
                hidden_states.device,
            )
            q = self.q_input_norm(hidden_states)
            q = self.wq_b(q)
            q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)
            q = self.softmax_scaling(q, position_ids, head_dim_first=False)

            k_input = self.wk(hidden_states)
            MistralLarge4ModelAdapter._align_norm_parameters(self.k_norm, k_input.dtype, k_input.device)
            k = self.k_norm(k_input).unsqueeze(2)
            if self.use_rope:
                q_rot, q_pass = torch.split(
                    q,
                    [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim],
                    dim=-1,
                )
                k_rot, k_pass = torch.split(
                    k,
                    [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim],
                    dim=-1,
                )
                q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
                q = torch.cat([q_rot, q_pass], dim=-1)
                k = torch.cat([k_rot, k_pass], dim=-1)
            k = k.squeeze(2)

            if hasattr(self, "fa3_q"):
                q = self.fa3_q(q)
            if hasattr(self, "fa3_k"):
                k = self.fa3_k(k)

            if cache is not None:
                k = cache.update_indexer(k, self.layer_idx)

            scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale
            scores = F.relu(scores)
            weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
            index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)

            if attention_mask.dtype == torch.bool:
                index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
            else:
                index_scores = index_scores + attention_mask

            topk = min(self.index_topk, index_scores.shape[-1])
            return index_scores.topk(topk, dim=-1).indices.to(torch.int32)

        indexer_mod.forward = types.MethodType(new_indexer_forward, indexer_mod)

    @staticmethod
    def _wrap_kv_latent_norm(attn_mod: nn.Module) -> None:
        norm_mod = getattr(attn_mod, "kv_a_layernorm", None)
        if norm_mod is None or hasattr(attn_mod, "knope_p"):
            return

        attn_mod.set_submodule("knope_p", FA3QuantPlaceHolder(ratio=0.9999))
        original_forward = norm_mod.forward

        def new_norm_forward(*args, **kwargs):
            return attn_mod.knope_p(original_forward(*args, **kwargs))

        norm_mod.forward = new_norm_forward

    def inject_fa3_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject,
    ) -> None:
        """Install FA3 placeholders for DSA indexer Q/K and MLA KV latent."""
        indexer_count = 0
        kv_count = 0
        for name, module in root_module.named_modules():
            class_name = module.__class__.__name__
            full_name = self._fa3_full_name(root_name, name)

            if class_name == "MistralLarge4TextIndexer":
                if not should_inject(full_name) or hasattr(module, "fa3_q"):
                    continue
                module.set_submodule("fa3_q", FA3QuantPlaceHolder(ratio=0.9999))
                module.set_submodule("fa3_k", FA3QuantPlaceHolder(ratio=0.9999))
                self._wrap_indexer_forward(module)
                indexer_count += 1
                continue

            if class_name != "MistralLarge4TextAttention":
                continue
            if not should_inject(full_name):
                continue
            if getattr(module, "is_kv_shared_layer", False):
                continue
            if hasattr(module, "knope_p"):
                continue
            self._wrap_kv_latent_norm(module)
            kv_count += 1

        if indexer_count or kv_count:
            get_logger().info(
                "Injected FA3 placeholders for %d indexers and %d KV-latent producers",
                indexer_count,
                kv_count,
            )

    def ascendv1_save_module_preprocess(
        self,
        prefix: str,
        module: nn.Module,
        model: nn.Module,
    ) -> Tuple[str, nn.Module]:
        """Rename HF module paths back to the official Mistral checkpoint layout."""
        if prefix.endswith(".softmax_scaling") and hasattr(module, "scale"):
            prefix = prefix[: -len("softmax_scaling")] + "ssmax_scaling"
            module = _CheckpointSoftmaxScaling(module)

        exact_names = {
            "lm_head": "output",
            "model.language_model.embed_tokens": "tok_embeddings",
            "model.language_model.norm": "norm",
            "model.language_model.rotary_emb": "lerope",
            "model.multi_modal_projector.norm": "pre_mm_projector_norm",
            "model.multi_modal_projector.linear_1": "vision_language_adapter.w_in",
            "model.multi_modal_projector.linear_2": "vision_language_adapter.w_out",
        }
        if prefix in exact_names:
            return exact_names[prefix], module

        if prefix.startswith("model.vision_tower."):
            return "vision_encoder." + prefix[len("model.vision_tower.") :], module

        if prefix.startswith("model.multi_modal_projector.patch_merger."):
            return prefix[len("model.multi_modal_projector.") :], module

        layer_match = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", prefix)
        if layer_match is None:
            return prefix, module

        layer_idx, rest = layer_match.groups()
        replacements = {
            "self_attn.q_proj": "attention.wq",
            "self_attn.o_proj": "attention.wo",
            "self_attn.kv_a_proj_with_mqa": "attention.wkv_a_with_mqa",
            "self_attn.kv_a_layernorm": "attention.kv_a_norm",
            "self_attn.kv_b_proj": "attention.wkv_b",
            "input_layernorm": "attention_norm",
            "post_attention_layernorm": "ffn_norm",
            "mlp.gate_proj": "feed_forward.w1",
            "mlp.up_proj": "feed_forward.w3",
            "mlp.down_proj": "feed_forward.w2",
            "mlp.shared_experts.gate_proj": "shared_experts.w1",
            "mlp.shared_experts.up_proj": "shared_experts.w3",
            "mlp.shared_experts.down_proj": "shared_experts.w2",
            "mlp.gate": "gate",
        }
        for hf_name, checkpoint_name in replacements.items():
            rest = re.sub(rf"\b{re.escape(hf_name)}\b", checkpoint_name, rest)

        rest = re.sub(
            r"\bmlp\.experts\.(\d+)\.gate_proj\b",
            r"experts.\1.w1",
            rest,
        )
        rest = re.sub(
            r"\bmlp\.experts\.(\d+)\.up_proj\b",
            r"experts.\1.w3",
            rest,
        )
        rest = re.sub(
            r"\bmlp\.experts\.(\d+)\.down_proj\b",
            r"experts.\1.w2",
            rest,
        )
        rest = re.sub(r"\bmlp\.experts\.(\d+)\b", r"experts.\1", rest)
        rest = rest.replace("self_attn", "attention")
        return f"layers.{layer_idx}.{rest}", module

    def _remove_source_quantization_metadata(self, save_directory: str) -> None:
        """Remove the stale global FP8 declaration from ``params.json``."""
        params_path = os.path.join(save_directory, "params.json")
        if not os.path.isfile(params_path):
            return

        params = json_safe_load(params_path, check_user_stat=False)
        if not isinstance(params, dict):
            raise InvalidModelError(
                f"Invalid Mistral params.json at '{params_path}': expected a JSON object",
                action="Check the source checkpoint metadata before exporting quantized weights",
            )
        if "quantization" not in params:
            return

        del params["quantization"]
        json_safe_dump(params, params_path, indent=2, check_user_stat=False)
        get_logger().info("Removed stale source quantization metadata from %s", params_path)

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        """Finalize Mistral-specific metadata after the common AscendV1 save."""
        self._remove_source_quantization_metadata(save_directory)

    # ------------------------------------------------------------------ #
    # 权重索引：兼顾 consolidated / model 两种索引文件名
    # ------------------------------------------------------------------ #
    def get_weight_map(self) -> Optional[Dict[str, str]]:
        cached = getattr(self, "_weight_map_cache", None)
        if cached is not None:
            return cached or None

        index_candidates = [
            os.path.join(str(self.model_path), "model.safetensors.index.json"),
            os.path.join(str(self.model_path), "consolidated.safetensors.index.json"),
            os.path.join(str(self.model_path), "quant_model_weights.safetensors.index.json"),
        ]
        for index_path in index_candidates:
            if os.path.isfile(index_path):
                weight_map = json_safe_load(index_path)["weight_map"]
                self._weight_map_cache = weight_map
                get_logger().info("Weight index: %s (%d entries)", os.path.basename(index_path), len(weight_map))
                return weight_map

        # 索引缺失时退化为扫描各分片 header
        mapping = self._key_to_file()
        self._weight_map_cache = mapping or {}
        if not mapping:
            raise InvalidModelError(
                f"No safetensors weight map found under '{self.model_path}'",
                action="Please check that the model weights are fully downloaded",
            )
        return mapping

    def _key_to_file(self) -> Dict[str, str]:
        cached = getattr(self, "_key_to_file_cache", None)
        if cached is not None:
            return cached

        mapping: Dict[str, str] = {}
        for shard in sorted(glob.glob(os.path.join(str(self.model_path), "*.safetensors"))):
            try:
                with safe_open(shard, framework="pt", device="cpu") as handle:
                    for key in handle.keys():
                        mapping[key] = os.path.basename(shard)
            except Exception as error:  # noqa: BLE001 - 分片损坏要给出可读原因
                get_logger().warning("Failed to read header of '%s': %s", shard, error)
        self._key_to_file_cache = mapping
        return mapping

    def _resolve_file(self, full_name: str) -> Optional[str]:
        weight_map = self.get_weight_map()
        return weight_map.get(full_name)

    # ------------------------------------------------------------------ #
    # 层定位
    # ------------------------------------------------------------------ #
    def _locate_layers(self, model: nn.Module) -> nn.ModuleList:
        cached = getattr(self, "_layers_cache", None)
        if cached is not None:
            return cached

        for path in LAYER_PATH_CANDIDATES:
            try:
                module = model.get_submodule(path)
            except AttributeError:
                continue
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                self._layers_cache = module
                self._layers_path_cache = path
                get_logger().info("Decoder layers located at '%s', total %d", path, self._num_layers())
                return module

        # 兜底：按类名扫描 ModuleList
        for name, module in model.named_modules():
            if not isinstance(module, nn.ModuleList) or len(module) == 0:
                continue
            class_name = module[0].__class__.__name__.lower()
            if "decoderlayer" in class_name or "decoder_layer" in class_name:
                self._layers_cache = module
                self._layers_path_cache = name
                get_logger().info("Decoder layers located at '%s' by class-name scan", name)
                return module

        raise InvalidModelError(
            "Can't locate decoder layer list in the model",
            action="Please extend LAYER_PATH_CANDIDATES with the reported model layer path",
        )

    def _attr_layer_name(self, idx: int) -> str:
        return f"{self._layers_path_cache}.{idx}"

    def _ckpt_layer_prefix(self, idx: int) -> str:
        """检查点里该层的 key 前缀。

        属性路径与 checkpoint 命名可能不同（例如 ``model.language_model`` vs
        ``language_model.model``）。首次使用时用权重索引实测，选真正存在的那一种。
        """
        resolved = getattr(self, "_ckpt_prefix_resolved", None)
        if resolved is not None:
            return f"{resolved}.{idx}"

        attr_path = self._layers_path_cache
        candidates = [attr_path]
        swapped = attr_path.replace("model.language_model", "language_model.model", 1)
        if swapped != attr_path:
            candidates.append(swapped)
        swapped = attr_path.replace("model.language_model", "model.model", 1)
        if swapped != attr_path:
            candidates.append(swapped)
        shortened = attr_path.replace("model.", "", 1)
        if shortened != attr_path:
            candidates.append(shortened)
        # 官方 checkpoint 直接用 "layers.{idx}." 作为前缀（无 model./language_model.）
        candidates.append(attr_path.rsplit(".", 1)[-1])

        weight_map = self.get_weight_map()
        for candidate in candidates:
            marker = f"{candidate}.0."
            if any(key.startswith(marker) for key in weight_map):
                self._ckpt_prefix_resolved = candidate
                get_logger().info("Checkpoint layer prefix resolved to '%s'", candidate)
                return f"{candidate}.{idx}"

        self._ckpt_prefix_resolved = attr_path
        get_logger().warning("Can't confirm checkpoint prefix for '%s', fallback to the attribute path", attr_path)
        return f"{attr_path}.{idx}"

    # ------------------------------------------------------------------ #
    # 骨架：不加载权重，只建 1 层并替换为占位符
    # ------------------------------------------------------------------ #
    def _arch_class_name(self) -> Optional[str]:
        cached = getattr(self, "_arch_name_cache", "unset")
        if cached != "unset":
            return cached

        name = None
        try:
            raw = json_safe_load(os.path.join(str(self.model_path), "config.json"))
            architectures = raw.get("architectures") or []
            if architectures:
                name = architectures[0]
        except Exception as error:  # noqa: BLE001 - 缺失 config.json 时交给上层报错
            get_logger().debug("Failed to read architectures from config.json: %s", error)
        self._arch_name_cache = name
        return name

    def _build_skeleton(self) -> nn.Module:
        text_config = self._text_config()
        origin_layers = self._num_layers()
        get_logger().info("Model has %d decoder layers, building a 1-layer skeleton", origin_layers)

        if getattr(self.config, "_attn_implementation", None) is None:
            self.config._attn_implementation = "eager"
        if getattr(text_config, "_attn_implementation", None) is None:
            text_config._attn_implementation = "eager"

        text_config.num_hidden_layers = 1
        try:
            with default_dtype(self.get_global_model_torch_dtype()), no_linear_reset():
                model = self._instantiate_skeleton()
        finally:
            text_config.num_hidden_layers = origin_layers

        model.eval()
        self._install_placeholders(model)
        self._install_checkpoint_extras(model)
        return model

    def _install_checkpoint_extras(self, model: nn.Module) -> None:
        """Attach checkpoint tensors that Transformers does not materialize."""
        expected_extras = get_checkpoint_extras(self.get_weight_map())
        text_body = self._text_body(model)
        if LEROPE_ALPHA_NAME in expected_extras:
            rotary_emb = getattr(text_body, "rotary_emb", None)
            if rotary_emb is None:
                raise InvalidModelError(
                    f"Checkpoint has '{LEROPE_ALPHA_SOURCE_NAME}', but the model skeleton has no text rotary_emb",
                    action="Check the installed Transformers Mistral-Large-4 implementation",
                )
            if not hasattr(rotary_emb, "alpha"):
                raise InvalidModelError(
                    f"Checkpoint has '{LEROPE_ALPHA_SOURCE_NAME}', but text rotary_emb has no alpha tensor",
                    action="Check the installed Transformers Mistral-Large-4 implementation",
                )
            if promote_buffer_to_parameter(rotary_emb, "alpha"):
                get_logger().info("Promoted LeRoPE alpha buffer to an exportable parameter")
        else:
            get_logger().info("Checkpoint has no lerope.alpha weight")

        dspark_tree = build_dspark_parameter_tree(str(self.model_path), self.get_weight_map())
        if dspark_tree is None:
            get_logger().info("Checkpoint has no mtp_dspark weights")
            return
        if getattr(model, "mtp_dspark", None) is not None:
            raise InvalidModelError(
                "The Transformers model already defines 'mtp_dspark'; refusing to overwrite it",
                action="Inspect the installed Mistral-Large-4 implementation and extend its adapter",
            )

        model.add_module("mtp_dspark", dspark_tree)
        dspark_count = sum(1 for _ in dspark_tree.parameters())
        get_logger().info("Attached DSpark export tree with %d checkpoint tensors", dspark_count)

    def _instantiate_skeleton(self) -> nn.Module:
        """优先 ``from_config``（零权重 I/O），失败再退回 ``from_pretrained``。"""
        class_name = self._arch_class_name()
        if class_name:
            try:
                import transformers

                arch_cls = getattr(transformers, class_name, None)
                if arch_cls is not None:
                    get_logger().info("Building skeleton via %s.from_config", class_name)
                    return arch_cls._from_config(self.config)
            except Exception as error:  # noqa: BLE001 - 退回通用加载路径
                get_logger().warning("from_config failed (%s), falling back to from_pretrained", error)

        get_logger().info("Building skeleton via SafeGenerator.get_model_from_pretrained")
        return SafeGenerator.get_model_from_pretrained(
            model_path=str(self.model_path),
            config=self.config,
            trust_remote_code=self.trust_remote_code,
            device_map="cpu",
            torch_dtype="auto",
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        )

    def _install_placeholders(self, model: nn.Module) -> None:
        """把骨架层换成 Identity，并把 ModuleList 补齐到真实层数。

        这样任意层都能按索引就地装配：``layers[idx] = decoder``，既支持顺序加载，
        也支持多卡 ``dp_layer_wise`` 的非顺序请求，``get_submodule`` 始终能命中。
        """
        layers = self._locate_layers(model)
        template = layers[0]
        self._decoder_template_cls = template.__class__
        self._decoder_template_name = template.__class__.__name__

        total = self._num_layers()
        for position in range(len(layers)):
            layers[position] = nn.Identity()
        while len(layers) < total:
            layers.append(nn.Identity())
        get_logger().info(
            "Layer list padded to %d placeholders (template: %s)", len(layers), self._decoder_template_name
        )

    def _ensure_skeleton(self) -> nn.Module:
        if getattr(self, "_skeleton", None) is None:
            self._skeleton = self._build_skeleton()
        return self._skeleton

    # ------------------------------------------------------------------ #
    # FP8 反量化
    # ------------------------------------------------------------------ #
    def _mapper(self):
        """权重映射器：只负责检查点命名 -> HF 参数名，保留原始张量 dtype。"""
        mapper = getattr(self, "_mapper_cache", None)
        if mapper is None:
            from .weight_mapping import MistralLarge4WeightMapper

            mapper = MistralLarge4WeightMapper(str(self.model_path), self.get_weight_map())
            self._mapper_cache = mapper
        return mapper

    # ------------------------------------------------------------------ #
    # 权重读取
    # ------------------------------------------------------------------ #
    def get_state_dict(
        self, module: nn.Module, prefix: str = "", ckpt_prefix: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """只读 ``module`` 自己的权重，不触碰其它层。

        ``prefix`` 是属性路径（用于日志），``ckpt_prefix`` 是检查点 key 前缀，两者可能不同。
        """
        ckpt_prefix = ckpt_prefix if ckpt_prefix is not None else prefix
        groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for short_name, _ in module.named_parameters():
            full_name = f"{ckpt_prefix}.{short_name}" if ckpt_prefix else short_name
            file_name = self._resolve_file(full_name)
            if file_name is None:
                get_logger().debug("Weight '%s' not found in checkpoint, skipped", full_name)
                continue
            groups[file_name].append((short_name, full_name))

        state_dict: Dict[str, torch.Tensor] = {}
        for file_name in tqdm(groups, desc=f"Loading {prefix or '<skeleton>'}"):
            file_path = os.path.join(str(self.model_path), file_name)
            file_path = get_valid_read_path(file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
            with safe_open(file_path, framework="pt", device="cpu") as handle:
                for short_name, full_name in groups[file_name]:
                    state_dict[short_name] = handle.get_tensor(full_name)
        return state_dict

    # ------------------------------------------------------------------ #
    # 单层构造与加载
    # ------------------------------------------------------------------ #
    def _construct_decoder(self, idx: int) -> nn.Module:
        """构造单层，兼容不同的构造签名。

        transformers 各版本对 decoder 层的签名不统一（``(config, layer_idx)`` /
        ``(config=..., layer_idx=...)`` / ``(layer_idx, config)``），这里逐个尝试，
        避免因为签名差异整条流水线跑不起来。
        """
        text_config = self._text_config()
        cls = getattr(self, "_decoder_template_cls", None)
        if cls is None:
            raise InvalidModelError(
                "Decoder template class is not initialized",
                action="Please call init_model() before generating decoder layers",
            )

        if self.is_moe_layer(idx):
            return self._construct_decoder_with_unstacked_moe(cls, text_config, idx)

        return self._invoke_decoder_constructors(cls, text_config, idx)

    def _invoke_decoder_constructors(self, cls, text_config: Any, idx: int) -> nn.Module:
        last_error: Optional[Exception] = None
        attempts = (
            lambda: cls(text_config, layer_idx=idx),
            lambda: cls(config=text_config, layer_idx=idx),
            lambda: cls(text_config, idx),
        )
        for attempt in attempts:
            try:
                return attempt()
            except TypeError as error:
                last_error = error
        raise InvalidModelError(
            f"Can't construct decoder layer {idx} ({cls.__name__}): {last_error}",
            action="Please report the constructor signature of the decoder layer class",
        )

    def _construct_decoder_with_unstacked_moe(self, cls, text_config: Any, idx: int) -> nn.Module:
        """Construct a MoE layer with all routed experts exposed as flat modules."""
        from importlib import import_module

        try:
            modeling_module = import_module(cls.__module__)
        except ImportError as error:
            raise InvalidModelError(
                f"Can't import Mistral-Large-4 modeling module '{cls.__module__}': {error}",
                action="Please install transformers >= 5.21 with Mistral-Large-4 support",
            ) from error

        original_moe_cls = getattr(modeling_module, "MistralLarge4TextMoE", None)
        if original_moe_cls is None:
            raise InvalidModelError(
                f"'{cls.__module__}' does not expose MistralLarge4TextMoE",
                action="Please install transformers >= 5.21 with Mistral-Large-4 support",
            )

        setattr(modeling_module, "MistralLarge4TextMoE", UnstackedMistralLarge4TextMoE)
        try:
            return self._invoke_decoder_constructors(cls, text_config, idx)
        finally:
            setattr(modeling_module, "MistralLarge4TextMoE", original_moe_cls)

    def load_decoder_if_not_exist(self, model: nn.Module, idx: int) -> nn.Module:
        layers = self._locate_layers(model)
        attr_name = self._attr_layer_name(idx)

        existing = layers[idx]
        if not isinstance(existing, nn.Identity):
            self._align_indexer_norm_parameters(existing, self.get_global_model_torch_dtype())
            for module in existing.modules():
                if module.__class__.__name__ == "MistralLarge4TextIndexer":
                    self._install_indexer_norm_dtype_hook(module)
            return existing

        with torch.no_grad(), default_dtype(self.get_global_model_torch_dtype()), no_linear_reset():
            get_logger().info("Creating decoder layer %d (%s)", idx, attr_name)
            decoder = self._construct_decoder(idx)

            ckpt_prefix = self._ckpt_layer_prefix(idx)
            mapper = self._mapper()
            state_dict = mapper.layer_state_dict(
                idx,
                ckpt_prefix,
                [name for name, _ in decoder.named_parameters()],
            )
            if not state_dict:
                raise InvalidModelError(
                    f"No weight loaded for decoder layer {idx}",
                    action=f"Please check the key prefix '{ckpt_prefix}' in the checkpoint index",
                )

            missing, unexpected = decoder.load_state_dict(state_dict, strict=False, assign=True)
            auto_convert_module_fp8_to_bf16(attr_name, decoder, str(self.model_path))
            self._align_indexer_norm_parameters(decoder, self.get_global_model_torch_dtype())
            for module in decoder.modules():
                if module.__class__.__name__ == "MistralLarge4TextIndexer":
                    self._install_indexer_norm_dtype_hook(module)
            if missing:
                critical_missing = [
                    name
                    for name in missing
                    if ".experts." in name
                    or ".shared_experts." in name
                    or ".self_attn." in name
                    or name.startswith("mlp.")
                    or name in ("input_layernorm.weight", "post_attention_layernorm.weight")
                ]
                if critical_missing:
                    raise InvalidModelError(
                        f"Layer {idx} has {len(critical_missing)} missing critical weights, e.g. "
                        f"{critical_missing[:3]}",
                        action="Please check the checkpoint key mapping for Mistral-Large-4",
                    )
                get_logger().warning(
                    "Layer %d: %d parameters not found in checkpoint, e.g. %s",
                    idx,
                    len(missing),
                    list(missing)[:3],
                )
            if unexpected:
                get_logger().debug("Layer %d: %d unexpected keys", idx, len(unexpected))

            decoder.eval()
            layers[idx] = decoder
        get_logger().info("Decoder layer %d is ready", idx)
        return decoder

    def generate_decoder_layer(self, model: nn.Module) -> Generator[Tuple[str, nn.Module], Any, None]:
        for idx in range(self._num_layers()):
            self.load_decoder_if_not_exist(model, idx)
            yield self._attr_layer_name(idx), self._locate_layers(model)[idx]

    # ------------------------------------------------------------------ #
    # init_model
    # ------------------------------------------------------------------ #
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        model = self._ensure_skeleton()

        # 此时 ModuleList 全是占位符，named_parameters() 只剩 embedding / norm / lm_head /
        # vision_tower / projector / DSpark 这些非层权重，一次读完即可。
        expected_extras = set(get_checkpoint_extras(self.get_weight_map()))
        parameter_names = [name for name, _ in model.named_parameters()]
        missing_from_model = sorted(expected_extras.difference(parameter_names))
        if missing_from_model:
            raise InvalidModelError(
                f"{len(missing_from_model)} checkpoint extras are missing from the model skeleton, "
                f"e.g. {missing_from_model[:5]}",
                action="Check the mtp_dspark and lerope.alpha adapter installation",
            )

        state_dict = self._mapper().toplevel_state_dict(parameter_names)
        missing_extras = sorted(expected_extras.difference(state_dict))
        if missing_extras:
            raise InvalidModelError(
                f"{len(missing_extras)} checkpoint extras were not loaded, e.g. {missing_extras[:5]}",
                action="Check the mtp_dspark and lerope.alpha keys in the source checkpoint",
            )
        if state_dict:
            missing, _ = model.load_state_dict(state_dict, strict=False, assign=True)
            auto_convert_module_fp8_to_bf16("", model, str(self.model_path))
            if missing:
                get_logger().info("Skeleton: %d parameters not in checkpoint, e.g. %s", len(missing), list(missing)[:3])
        get_logger().info("Skeleton initialized on %s", device)
        return model

    # ------------------------------------------------------------------ #
    # 数据集 / visit / forward / KV cache
    # ------------------------------------------------------------------ #
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """Data-free visit path with one complete decoder layer resident at a time."""
        if dist.is_initialized():
            dist.barrier()

        layers = self._locate_layers(model)
        for idx in range(self._num_layers()):
            decoder = self.load_decoder_if_not_exist(model, idx)
            layer_name = self._attr_layer_name(idx)
            yield ProcessRequest(layer_name, decoder, tuple(), {})

            layers[idx] = nn.Identity()
            del decoder
            gc.collect()
            _empty_device_cache()

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Run the real decoder forward for calibration processors.

        Only one complete decoder layer is resident at a time. The yielded request
        lets ``flex_smooth_quant`` collect activation statistics, lets
        ``linear_quant`` calibrate activations and lets the saver write the current
        layer. After every processor has consumed the request, the decoder slot is
        restored to a lightweight placeholder before the next layer is loaded.
        """
        from transformers.masking_utils import create_causal_mask

        if dist.is_initialized():
            dist.barrier()

        if isinstance(inputs, dict):
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask")
        else:
            inputs_tuple = tuple(inputs)
            if len(inputs_tuple) < 1:
                raise InvalidModelError(
                    "Calibration inputs must contain input_ids",
                    action="Check the model adapter dataset loader",
                )
            input_ids = inputs_tuple[0]
            attention_mask = inputs_tuple[1] if len(inputs_tuple) > 1 else None

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        text_body = self._text_body(model)
        inputs_embeds = text_body.embed_tokens(input_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.long).unsqueeze(0)
        causal_mask = create_causal_mask(
            config=text_body.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )
        position_embeddings = text_body.rotary_emb(inputs_embeds, position_ids=position_ids)

        hidden_states = inputs_embeds
        prev_topk_indices = None
        # Keep a non-built-in mapping so the device-alignment forward hook does not
        # rebuild it on every decoder call. The YOCO source layer writes this object,
        # and later reuse layers must read the same instance across generator yields.
        shared_kv_states = UserDict()
        layers = self._locate_layers(model)

        for idx in range(self._num_layers()):
            decoder = self.load_decoder_if_not_exist(model, idx)
            layer_name = self._attr_layer_name(idx)

            output = yield ProcessRequest(
                layer_name,
                decoder,
                (hidden_states,),
                {
                    "shared_kv_states": shared_kv_states,
                    "attention_mask": causal_mask,
                    "position_ids": position_ids,
                    "past_key_values": None,
                    "use_cache": False,
                    "position_embeddings": position_embeddings,
                    "prev_topk_indices": prev_topk_indices,
                },
            )

            if not isinstance(output, (tuple, list)) or len(output) < 2:
                raise InvalidModelError(
                    f"Decoder layer {idx} returned {type(output).__name__}, expected (hidden_states, topk_indices)",
                    action="Check MistralLarge4TextDecoderLayer forward compatibility",
                )
            hidden_states = output[0]
            prev_topk_indices = output[-1]

            layers[idx] = nn.Identity()
            del decoder
            gc.collect()
            _empty_device_cache()

    def _text_body(self, model: nn.Module) -> nn.Module:
        """文本塔主体（提供 rotary_emb / embed_tokens 的那一层）。"""
        for path in ("model.language_model", "language_model", "model"):
            try:
                return model.get_submodule(path)
            except AttributeError:
                continue
        return model

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """开关 KV cache。

        本模型的 cache 由文本塔统一调度（主 latent KV + indexer K + YOCO 复用），
        因此只改文本 config 与文本 body 的 ``use_cache``。
        """
        for config in (self._text_config(), self.config):
            if hasattr(config, "use_cache"):
                config.use_cache = need_kv_cache
        try:
            body = self._text_body(model)
        except Exception:  # noqa: BLE001 - 骨架未就绪时忽略
            return
        if hasattr(body, "use_cache"):
            body.use_cache = need_kv_cache
        get_logger().info("KV cache set to %s", need_kv_cache)
