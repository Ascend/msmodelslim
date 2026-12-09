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

# MiniMax-H3 AudioVAE model adapter.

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
)
from msmodelslim.model.plugin_factory.base_loader import BaseModelAdapterLoader
from msmodelslim.utils.exception import InvalidDatasetError, InvalidModelError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import get_valid_read_path

from .dit_adapter import _parse_calibration_samples


def _audio_yield_max_linear_containers(model):
    """yield 直接/间接包含 Linear 的最大容器模块（非嵌套、覆盖全部 Linear）。"""

    def walk(name, module, ancestor_is_target):
        is_target = not isinstance(module, nn.Linear) and any(
            isinstance(child, nn.Linear) for child in module.children()
        )
        if is_target and not ancestor_is_target:
            yield name, module
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            yield from walk(full_name, child, ancestor_is_target or is_target)

    yield from walk("", model, False)


@logger_setter()
class MiniMaxH3AudioVAEModelAdapter(  # pylint: disable=too-many-ancestors
    BaseModelAdapter,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FlexSmoothQuantInterface,
    FA3QuantAdapterInterface,
    AscendV1SaveInterface,
):
    """
    MiniMax-H3 FL2VA Audio VAE 量化适配器。

    模型为 diffusers 自定义 ``MiniMaxH3AudioVAE``（模型目录自带 ``minimax_h3_audio_vae.py``，
    ``--model_path`` 指向 ``MiniMax-H3/FL2VA/audio_vae``）。经 ``AutoModel.from_pretrained``
    以 trust_remote_code 加载，对其中 Linear 层做 MXFP8 data-free 量化
    （Audio VAE 主体为 Conv1d，Linear 层数量有限，量化对象以 Linear 为准）。
    """

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._model = None
        super().__init__(model_type, model_path, trust_remote_code)

    def get_model_pedigree(self) -> str:
        return "minimax_h3"

    def get_model_type(self) -> str:
        return self.model_type

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        from .native_mapper import _ascendv1_native_postprocess

        _ascendv1_native_postprocess(self, save_directory)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> list[Any]:
        """Load the official audio reference into a waveform calibration sample."""
        sample = _parse_calibration_samples(dataset)[0]
        audio_path = sample.get("audio")
        if not audio_path:
            raise InvalidDatasetError(
                "MiniMax-H3 AudioVAE calibration requires sample.audio.",
                action="Please use lab_calib/minimax_h3/index.jsonl.",
            )

        try:
            import soundfile as soundfile_lib
            from scipy.signal import resample_poly

            waveform, sample_rate = soundfile_lib.read(str(audio_path), always_2d=True, dtype="float32")
        except Exception as error:
            raise InvalidModelError(
                f"Failed to load AudioVAE calibration file {audio_path}.",
                action="Please check the audio file and torchaudio backend.",
            ) from error

        if sample_rate != 32000:
            from math import gcd

            divisor = gcd(sample_rate, 32000)
            waveform = resample_poly(waveform, up=32000 // divisor, down=sample_rate // divisor, axis=0)
        waveform = torch.from_numpy(waveform).mean(dim=1, keepdim=False).float().clamp(-1.0, 1.0)
        return [waveform.unsqueeze(0).unsqueeze(0)]

    def get_adapter_config_for_subgraph(self) -> list[AdapterConfig]:
        """Return AudioVAE LayerNorm-to-Linear subgraphs for FlexSmoothQuant."""
        adapter_config: list[AdapterConfig] = []
        for name, module in self._model.named_modules():
            if module.__class__.__name__ != "MiniMaxH3AudioAttnProjection":
                continue
            adapter_config.extend(
                [
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(source=f"{name}.norm1", targets=[f"{name}.attn.qkv"]),
                    ),
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(
                            source=f"{name}.norm2",
                            targets=[f"{name}.mlp.w0", f"{name}.mlp.w1"],
                        ),
                    ),
                    AdapterConfig(
                        subgraph_type="norm-linear",
                        mapping=MappingConfig(source=f"{name}.norm3", targets=[f"{name}.proj"]),
                    ),
                ]
            )
        return adapter_config

    def inject_fa3_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject: Callable[[str], bool],
    ) -> None:
        """为 Audio VAE attention 安装 FA3 Q/K/V 占位模块并接管注意力前向。"""

        def _wrap_attention_forward(module: nn.Module):
            attention_module = import_module(module.__class__.__module__)
            dispatch_attention_fn = cast(
                Callable[..., torch.Tensor],
                attention_module.dispatch_attention_fn,
            )

            def new_forward(attn: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
                batch_size, seq_len, _ = hidden_states.shape
                qkv = F.linear(
                    input=hidden_states,
                    weight=attn.qkv.weight,
                    bias=torch.cat((attn.q_bias, attn.zero_k_bias, attn.v_bias)),
                )
                query, key, value = (
                    qkv.reshape(batch_size, seq_len, 3, attn.num_heads, attn.head_dim).permute(2, 0, 1, 3, 4).unbind(0)
                )
                query = attn.fa3_q(query)
                key = attn.fa3_k(key)
                value = attn.fa3_v(value)
                hidden_states = dispatch_attention_fn(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    is_causal=True,
                    backend=attn.processor._attention_backend,
                    parallel_config=attn.processor._parallel_config,
                )
                hidden_states = torch.mean(hidden_states, dim=2)
                hidden_states = F.adaptive_avg_pool1d(hidden_states, attn.out_dim)
                return attn.proj(hidden_states)

            module.forward = MethodType(new_forward, module)

        for name, module in root_module.named_modules():
            if module.__class__.__name__ != "MiniMaxH3AudioCausalAttention":
                continue
            full_name = f"{root_name}.{name}" if root_name else name
            if not should_inject(full_name):
                continue
            prefix = f"{name}." if name else ""
            root_module.set_submodule(f"{prefix}fa3_q", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_k", FA3QuantPlaceHolder(ratio=0.9999))
            root_module.set_submodule(f"{prefix}fa3_v", FA3QuantPlaceHolder(ratio=1.0))
            _wrap_attention_forward(module)
            get_logger().info("Injected Audio VAE FA3 placeholders for %s", full_name)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """通过 diffusers AutoencoderKLMiniMaxH3Audio 直接加载本地 Audio VAE 到 CPU。

        AutoModel.from_pretrained(trust_remote_code=True) 依赖模型目录自带自定义 .py
        （auto_map），而 ``audio_vae`` 目录无自定义代码，会抛 VersionError；改用可直接导入的
        ``AutoencoderKLMiniMaxH3Audio`` 类加载（与 DiT 的自定义 loader 同一思路）。
        """
        try:
            from diffusers import AutoencoderKLMiniMaxH3Audio
        except ImportError as e:
            raise InvalidModelError(
                "Failed to import diffusers AutoencoderKLMiniMaxH3Audio.",
                action="Please ensure the MiniMax-H3 modular pipeline is installed in diffusers.",
            ) from e

        self.model_path = get_valid_read_path(str(self.model_path), is_dir=True, check_user_stat=True)
        get_logger().info("Loading MiniMax-H3 Audio VAE from %s", self.model_path)
        model = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            str(self.model_path),
        )
        model.eval()
        self._model = model
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """data-free 访问路径：按序 yield 包含 Linear 层的最大容器模块。

        注意：必须 yield ``Linear`` 的**容器**（其直接/间接父模块）而非 Linear 本身。
        ``LinearQuantProcessor`` 通过 ``model.set_submodule`` 原位替换模型中的子模块，
        保存器随后读取的是被 yield 的模块对象；若 yield 单个 Linear，保存器读到的仍是
        未量化的原始 Linear，导致权重以 FP32 落盘而非 MXFP8。
        """
        for name, module in _audio_yield_max_linear_containers(model):
            yield ProcessRequest(name=name, module=module, args=(), kwargs={})

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Run one AudioVAE forward and replay the captured Linear-container inputs."""
        target_inputs = {}

        def make_capture_hook(name: str):
            def hook(_module: nn.Module, hook_args: tuple[Any, ...], hook_kwargs: dict[str, Any]):
                target_inputs[name] = (hook_args, hook_kwargs)

            return hook

        hooks = []
        for name, module in _audio_yield_max_linear_containers(model):
            hooks.append(module.register_forward_pre_hook(make_capture_hook(name), with_kwargs=True))

        try:
            if isinstance(inputs, dict):
                model.encode(**inputs)
            elif isinstance(inputs, (list, tuple)):
                model.encode(*inputs)
            else:
                model.encode(inputs)
        finally:
            for hook in hooks:
                hook.remove()

        for name, module in _audio_yield_max_linear_containers(model):
            if name not in target_inputs:
                raise InvalidModelError(
                    f"Calibration forward did not reach AudioVAE Linear container {name}.",
                    action="Please check the calibration audio path.",
                )
            args, kwargs = target_inputs[name]
            yield ProcessRequest(name=name, module=module, args=args, kwargs=kwargs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """VAE 无 KV cache，no-op。"""
        get_logger().info("MiniMax-H3 Audio VAE has no KV cache; enable_kv_cache is a no-op.")


class MiniMaxH3AudioVAEAdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.minimax_h3.audio_vae:MiniMaxH3AudioVAEModelAdapter"
