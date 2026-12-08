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
"""

# MiniMax-H3 VideoVAE model adapter.

import os
from collections.abc import Callable, Generator
from importlib import import_module
from pathlib import Path
from types import MethodType
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.interface_hub import (
    AscendV1SaveInterface,
    FA3QuantAdapterInterface,
    FA3QuantPlaceHolder,
    FlexSmoothQuantInterface,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface,
)
from msmodelslim.utils.exception import InvalidDatasetError, InvalidModelError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import get_valid_read_path

from .dit_adapter import _parse_calibration_samples


@logger_setter()
def _video_vae_real_latents(real_latent_path: str | None = None):
    """Return real DiT latents for VAE decode calibration, or None.

    Receive an explicit ``real_latent_path`` pointing at a ``.pt`` file
    holding either a tensor / list of latents (shape [B,C,T,H,W]) or a dict
    with a ``latents``/``latent`` key. When set, the VAE calibration forward
    feeds each real latent to ``model.decode`` (skipping the encoder), so
    mse_round / flex_smooth are tuned on the actual decoder input distribution
    (real DiT latent, absmax ~12.8) instead of synthetic video frames.
    Default (path unset): returns None, preserving the original synthetic-frame
    calibration behaviour exactly.
    """
    path = real_latent_path
    if not path:
        return None
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        lat = data.get("latents", data.get("latent"))
        if lat is None:
            lat = data
    else:
        lat = data
    if isinstance(lat, (list, tuple)):
        return list(lat)
    return [lat]


def _video_yield_max_linear_containers(model: nn.Module):
    """Yield the maximal modules that directly or indirectly contain Linear layers."""

    def walk(name: str, module: nn.Module, ancestor_is_target: bool):
        is_target = not isinstance(module, nn.Linear) and any(
            isinstance(child, nn.Linear) for child in module.children()
        )
        if is_target and not ancestor_is_target:
            yield name, module
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            yield from walk(full_name, child, ancestor_is_target or is_target)

    yield from walk("", model, False)


class MiniMaxH3VideoVAEModelAdapter(  # pylint: disable=too-many-ancestors
    BaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface,
    FlexSmoothQuantInterface,
    FA3QuantAdapterInterface,
    AscendV1SaveInterface,
):
    """
    MiniMax-H3 FL2VA Video VAE 量化适配器。

    模型为 diffusers 自定义 ``MiniMaxH3VideoVAE``（模型目录自带 ``minimax_h3_video_vae.py``，
    ``--model_path`` 指向 ``MiniMax-H3/FL2VA/video_vae``）。经 ``AutoModel.from_pretrained``
    以 trust_remote_code 加载，对其中全部 Linear 层做 MXFP8 data-free 量化。
    """

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._model = None
        self.is_bundle_component = False
        self.vae_input_mode = "reference"
        self.real_latent_path: str | None = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        return "minimax_h3"

    def get_model_type(self) -> str:
        return self.model_type

    def apply_adapter_config(self, config) -> None:
        """Select reference or real-latent VAE calibration from the practice config."""

        self.vae_input_mode = config.calibration.vae_input_mode
        self.real_latent_path = config.calibration.real_latent_path
        if self.vae_input_mode == "real_latent" and not self.is_bundle_component and not self.real_latent_path:
            raise InvalidDatasetError(
                "MiniMax-H3 VideoVAE real-latent calibration requires real_latent_path outside the bundle.",
                action="Run through MiniMax-H3 bundle, or provide calibration.real_latent_path.",
            )

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        from .native_mapper import _ascendv1_native_postprocess

        _ascendv1_native_postprocess(self, save_directory)

    def _get_decoder_geometry(self) -> tuple:
        """从 config.json 读取 decoder 几何，用于构造 QuaRot 旋转矩阵。"""
        import json as _json

        with open(os.path.join(self.model_path, "config.json"), encoding="utf-8") as _f:
            _cfg = _json.load(_f)
        heads = int(_cfg.get("decoder_num_attention_heads") or 0)
        head_dim = int(_cfg.get("decoder_attention_head_dim") or 0)
        num_layers = int(_cfg.get("decoder_num_layers") or 0)
        dim = heads * head_dim
        if not (heads > 0 and head_dim > 0 and num_layers > 0):
            raise InvalidModelError(
                "MiniMax-H3 Video VAE config.json misses decoder geometry "
                "(decoder_num_attention_heads/decoder_attention_head_dim/decoder_num_layers).",
                action="Please check the model config.json.",
            )
        return dim, head_dim, heads, num_layers

    def get_ln_fuse_map(self) -> tuple:
        """QuaRot 离线旋转的 Norm 融合映射（仅 RMSNorm）。

        每个 transformer block 将 norm1/norm2 的逐通道 scale 折叠进其消费的 Linear
        权重（norm1 -> to_q/to_k/to_v，norm2 -> ff 融合 upgate 投影），使 Norm 变恒等，
        从而让旋转能无损穿过 Norm。本模型无 LayerNorm 均值烘焙需求。
        """
        _dim, _head_dim, _heads, num_layers = self._get_decoder_geometry()
        fused_map = {}
        for i in range(num_layers):
            p = f"decoder.transformer_blocks.{i}"
            fused_map[f"{p}.norm1"] = [f"{p}.attn.to_q", f"{p}.attn.to_k", f"{p}.attn.to_v"]
            fused_map[f"{p}.norm2"] = [f"{p}.ff.net.0.proj"]
        return {}, fused_map

    def get_bake_names(self) -> tuple:
        """无 LayerNorm 均值烘焙（模型注意力/MLP 前的 Norm 均为 RMSNorm）。"""
        return [], []

    def get_adapter_config_for_subgraph(self) -> list[AdapterConfig]:
        """返回 SmoothQuant(flex_smooth_quant) 可应用的子图配置（在 QuaRot 之后执行）。

        Video VAE decoder 每个 transformer block 仅有 **Norm-Linear** 子图满足
        SmoothQuant 离线平滑等价性：
          - ``norm1``(RMSNorm) -> ``attn.to_q/to_k/to_v``（attention 输入归一化）
          - ``norm2``(RMSNorm) -> ``ff.net.0.proj``（SwiGLU 融合 upgate 投影输入）

        其余子图不使用 SmoothQuant：
          - ``OV``(to_v -> to_out)：O 侧在 QuaRot 中已做右旋，平滑需 ``num_attention_heads``
            且与旋转叠加复杂度高、收益低，不使用；
          - ``up-down``(ff.net.0.proj -> ff.net.2)：SwiGLU 中间 ``SiLU`` 非线性破坏
            平滑/旋转等价性，不使用。

        注意执行顺序：flex_smooth_quant 必须在 QuaRot **之后**——QuaRot 已把 norm 权重
        折叠进 Linear（norm 变恒等），平滑在此把 norm 权重重新置为 scale ``s`` 并从
        Linear 权重中按输入通道还原 ``1/s``，等价地平滑激活离群值（norm1 的 scale 位于
        to_q/k/v 输入侧，与 QuaRot 输出侧左旋在矩阵乘法下可交换，数值保持一致）。
        """
        _dim, _head_dim, _heads, num_layers = self._get_decoder_geometry()
        adapter_config: list[AdapterConfig] = []
        for i in range(num_layers):
            p = f"decoder.transformer_blocks.{i}"
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"{p}.norm1",
                        targets=[f"{p}.attn.to_q", f"{p}.attn.to_k", f"{p}.attn.to_v"],
                    ),
                )
            )
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(
                        source=f"{p}.norm2",
                        targets=[f"{p}.ff.net.0.proj"],
                    ),
                )
            )
        return adapter_config

    def inject_fa3_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject: Callable[[str], bool],
    ) -> None:
        """为 Video VAE attention 安装 FA3 Q/K/V 占位模块并接管注意力前向。"""

        def _wrap_attention_forward(module: nn.Module):
            attention_module = import_module(module.__class__.__module__)
            dispatch_attention_fn = cast(
                Callable[..., torch.Tensor],
                attention_module.dispatch_attention_fn,
            )

            def new_forward(
                attn: nn.Module,
                hidden_states: torch.Tensor,
                rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            ) -> torch.Tensor:
                query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1))
                key = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1))
                value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))

                query = attn.norm_q(query.float()).to(query.dtype)
                key = attn.norm_k(key.float()).to(key.dtype)
                query = attn.fa3_q(query)
                key = attn.fa3_k(key)
                value = attn.fa3_v(value)

                if rotary_emb is not None:
                    cos, sin = rotary_emb
                    cos = cos.to(query.dtype)
                    sin = sin.to(query.dtype)
                    rotary_dim = cos.shape[-1]
                    query_rotary, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
                    key_rotary, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
                    query_first, query_second = query_rotary.chunk(2, dim=-1)
                    key_first, key_second = key_rotary.chunk(2, dim=-1)
                    query_rotated = torch.cat([-query_second, query_first], dim=-1)
                    key_rotated = torch.cat([-key_second, key_first], dim=-1)
                    query = torch.cat([query_rotary * cos + query_rotated * sin, query_pass], dim=-1)
                    key = torch.cat([key_rotary * cos + key_rotated * sin, key_pass], dim=-1)

                hidden_states = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    backend=attn.processor._attention_backend,
                    parallel_config=attn.processor._parallel_config,
                )
                hidden_states = hidden_states.flatten(2, 3)
                return attn.to_out[0](hidden_states)

            module.forward = MethodType(new_forward, module)

        for name, module in root_module.named_modules():
            if module.__class__.__name__ != "MiniMaxH3VideoAttention":
                continue
            full_name = f"{root_name}.{name}" if root_name and name else root_name or name
            if not should_inject(full_name) or hasattr(module, "fa3_q"):
                continue
            prefix = f"{name}." if name else ""
            root_module.set_submodule(f"{prefix}fa3_q", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_k", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_v", FA3QuantPlaceHolder(ratio=1.0))
            _wrap_attention_forward(module)
            get_logger().info("Injected Video VAE FA3 placeholders for %s", full_name)

    def get_rotate_map(self, block_size: int) -> tuple:
        """构造离线旋转对（仅保留严格等价的 V/OV 子图）。

        残差流保持不旋转。to_v 输出侧与 to_out 输入侧使用同一个按 head 分块的正交
        矩阵，矩阵乘法中严格抵消，因此推理引擎无需在线旋转。to_q/to_k 不参与离线
        旋转：它们之后依次经过 RMSNorm 和 RoPE，通用 Hadamard 与 RoPE 不交换，
        先旋转会改变注意力结果。
        """
        dim, head_dim, _heads, num_layers = self._get_decoder_geometry()
        # attention 用按 head 分块的 Hadamard 旋转（block_size=head_dim=64），与
        # per-head norm_q/norm_k 及 RoPE 相容（R 在 head 内正交，q/k/v 同旋后
        # 点积/softmax 不变，norm/RoPE 因 Q Q^T=I 成立）。
        r_head = QuaRotInterface.get_rotate_command(QuaRotInterface.QuaRotMode.HADAMARD, size=dim, block_size=head_dim)
        # 注意 torch Linear 权重布局为 [out, in]：
        #   right_rot(W@R) 旋转输入侧（W@R -> 前向 x@R^T@W^T），不折 bias；
        #   left_rot(R^T@W) 旋转输出侧（R^T@W -> 前向 x@W^T@R），并折 bias。
        # attention V/OV 子图满足离线旋转等价性：
        #   to_v 输出右旋 R（= left_rot，bias 随旋转）；
        #   to_out 输入左旋 R^T 抵消（= right_rot，bias 保持原样）。
        # 注意 MLP(SwiGLU: ff.net.0.proj -> SiLU -> ff.net.2) 因 SiLU 非线性不满足
        # 离线旋转等价性，故不旋转（仅 norm2 融合仍保留，融合本身精确）。
        attn_left, attn_right = {}, {}
        for i in range(num_layers):
            p = f"decoder.transformer_blocks.{i}"
            attn_left[f"{p}.attn.to_v"] = r_head
            attn_right[f"{p}.attn.to_out.0"] = r_head
        attn_pair = QuaRotInterface.RotatePair(left_rot=attn_left, right_rot=attn_right)
        return [], [attn_pair]

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> list[Any]:
        """Load the official video reference into a [B, 3, T, H, W] tensor."""
        if self.vae_input_mode == "real_latent" and not self.real_latent_path:
            raise InvalidDatasetError(
                "MiniMax-H3 VideoVAE real-latent calibration requires real_latent_path.",
                action="Provide calibration.real_latent_path, or use vae_input_mode: reference.",
            )
        real = _video_vae_real_latents(self.real_latent_path)
        if real is not None:
            if torch.npu.is_available() and self._model is not None:
                self._model.to(torch.device("npu", torch.npu.current_device()))
            return real

        sample = _parse_calibration_samples(dataset)[0]
        video_path = sample.get("video")
        if not video_path:
            raise InvalidDatasetError(
                "MiniMax-H3 VideoVAE calibration requires sample.video.",
                action="Please use lab_calib/minimax_h3/index.jsonl.",
            )

        try:
            import av
            import numpy as np

            frame_arrays = []
            with av.open(str(video_path)) as container:
                for frame in container.decode(video=0):
                    frame_arrays.append(frame.to_rgb().to_ndarray())
                    if len(frame_arrays) == 34:
                        break
            frames = torch.from_numpy(np.stack(frame_arrays))
        except Exception as error:
            raise InvalidModelError(
                f"Failed to load VideoVAE calibration file {video_path}.",
                action="Please check the video file and torchvision backend.",
            ) from error

        if frames.numel() == 0:
            raise InvalidDatasetError(
                f"VideoVAE calibration file has no frames: {video_path}",
                action="Please provide a non-empty MP4 sample.",
            )
        frames = frames.permute(3, 0, 1, 2).float().div_(255.0)
        frames = F.interpolate(frames.unsqueeze(0), size=(34, 64, 64), mode="trilinear", align_corners=False)
        frames = frames.sub_(0.5).div_(0.5)
        return [frames]

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """通过 diffusers AutoencoderKLMiniMaxH3 直接加载本地 Video VAE 到 CPU。

        AutoModel.from_pretrained(trust_remote_code=True) 依赖模型目录自带自定义 .py
        （auto_map），而 ``vae`` 目录无自定义代码，会抛 VersionError；改用可直接导入的
        ``AutoencoderKLMiniMaxH3`` 类加载（与 DiT 的自定义 loader 同一思路，避免升级
        diffusers 破坏已调通的 QDQ 推理管线）。
        """
        try:
            from diffusers import AutoencoderKLMiniMaxH3
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import diffusers AutoencoderKLMiniMaxH3.",
                action="Please ensure the MiniMax-H3 modular pipeline is installed in diffusers.",
            ) from e

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)
        get_logger().info("Loading MiniMax-H3 Video VAE from %s", self.model_path)
        model = AutoencoderKLMiniMaxH3.from_pretrained(
            str(self.model_path),
        )
        model.eval()
        if _video_vae_real_latents(self.real_latent_path) is not None and torch.npu.is_available():
            # 真实 latent 校准模式下，校准前向（decode）在 NPU 上跑，避免 CPU 解码过慢。
            # 未提供真实 latent 路径时保持原始 CPU 行为不变。
            model = model.to(torch.device("npu", torch.npu.current_device()))
        self._model = model
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """data-free 访问路径：按序 yield 包含 Linear 层的最大容器模块。

        注意：必须 yield ``Linear`` 的**容器**（其直接/间接父模块）而非 Linear 本身。
        ``LinearQuantProcessor`` 通过 ``model.set_submodule`` 原位替换模型中的子模块，
        保存器随后读取的是被 yield 的模块对象；若 yield 单个 Linear，保存器读到的仍是
        未量化的原始 Linear，导致权重以 FP32 落盘而非 MXFP8。
        """
        for name, module in _video_yield_max_linear_containers(model):
            yield ProcessRequest(name=name, module=module, args=(), kwargs={})

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """参考输入校准前向（与 DiT/flux 语义一致）。

        跑一次完整模型前向，用 forward-pre-hook 捕获每个分析单元的实际激活输入，再
        按序 yield 各单元（decoder 的每个 transformer block + proj_in/proj_out），
        量化器据此得到每个单元的真实输入，用于敏感层分析/激活量化校准。

        注意：VAE 各单元并非严格顺序链（中间穿插 conv/norm 等 FLOAT 层），因此不做
        输出链式重放，只使用参考前向捕获的输入；``send`` 反馈仅用于驱动量化器前向，
        本生成器不依赖其做拼接。data-free 量化不会调用本方法。
        """
        containers = list(_video_yield_max_linear_containers(model))
        captured: dict[str, tuple] = {}

        def make_hook(name: str):
            def hook(_module, hook_args, hook_kwargs):
                captured[name] = (hook_args, hook_kwargs)

            return hook

        hooks = [module.register_forward_pre_hook(make_hook(name), with_kwargs=True) for name, module in containers]
        try:
            real = _video_vae_real_latents(self.real_latent_path)
            if real is not None:
                # 真实 latent 校准：逐条 latent 喂给 model.decode（跳过 encoder）。
                # latent 需与模型同设备（镜像框架 to_device 语义）。
                first_parameter = next(iter(model.parameters()), None)
                if first_parameter is None:
                    raise InvalidModelError(
                        "MiniMax-H3 VideoVAE calibration model has no parameters.",
                        action="Please check the VideoVAE model initialization.",
                    )
                dev = first_parameter.device
                samples = inputs if isinstance(inputs, (list, tuple)) else [inputs]
                for z in samples:
                    if isinstance(z, dict):
                        z = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in z.items()}
                        model.decode(**z)
                    else:
                        model.decode(z.to(dev))
            elif isinstance(inputs, dict):
                model(**inputs)
            elif isinstance(inputs, (list, tuple)):
                model(*inputs)
            else:
                model(inputs)
        finally:
            for hook in hooks:
                hook.remove()

        for name, module in containers:
            if name not in captured:
                raise InvalidModelError(
                    f"未捕获到 Linear 容器 {name} 的前向输入（模型可能未执行到该分支），请确认校准输入能触发完整前向。"
                )
            args, kwargs = captured[name]
            yield ProcessRequest(name=name, module=module, args=args, kwargs=kwargs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """VAE 无 KV cache，no-op。"""
        get_logger().info("MiniMax-H3 Video VAE has no KV cache; enable_kv_cache is a no-op.")
