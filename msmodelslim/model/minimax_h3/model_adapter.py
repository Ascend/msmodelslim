#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
        http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.

"""

# Unified MiniMax-H3 model adapter.

# This module combines the original DiT, TextEncoder, VideoVAE, and AudioVAE
# adapters. ``MiniMaxH3ModelAdapter`` dispatches to the appropriate
# component adapter from ``model_type`` or the component directory name.

from __future__ import annotations

import os

if (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 0) > 128:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "128")
    os.environ.setdefault("OMP_NUM_THREADS", "128")

import sys
from collections.abc import Callable, Generator
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field
from torch import nn

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.interface_hub import (
    AscendV1SaveInterface,
    FA3QuantAdapterInterface,
    FlexSmoothQuantInterface,
    ModelInfoInterface,
    MultimodalPipelineInterface,
    QuaRotInterface,
)
from msmodelslim.model.plugin_factory.base_loader import BaseModelAdapterLoader
from msmodelslim.utils.dependency_check import require_packages
from msmodelslim.utils.exception import InvalidModelError

from .audio_vae_adapter import MiniMaxH3AudioVAEModelAdapter
from .dit_adapter import MiniMaxH3DiTModelAdapter
from .native_mapper import MiniMaxH3NativeWeightMapper, build_native_replacement_tree
from .text_encoder_adapter import MiniMaxH3TextEncoderModelAdapter
from .video_vae_adapter import MiniMaxH3VideoVAEModelAdapter

# ---------------- Component routing and multi-expert adapter ----------------


_ADAPTER_CLASSES = {
    "fl2va": MiniMaxH3DiTModelAdapter,
    "dit": MiniMaxH3DiTModelAdapter,
    "text_encoder": MiniMaxH3TextEncoderModelAdapter,
    "video_vae": MiniMaxH3VideoVAEModelAdapter,
    "audio_vae": MiniMaxH3AudioVAEModelAdapter,
}

_MODEL_TYPE_TO_COMPONENT = {
    "minimax-h3-fl2va": "fl2va",
    "minimax-h3-ref2va": "fl2va",
    "minimax-h3-textencoder": "text_encoder",
    "minimax-h3-videovae": "video_vae",
    "minimax-h3-audiovae": "audio_vae",
}


def _normalize_model_type(model_type: str) -> str:
    return str(model_type).replace("_", "-").replace(" ", "").lower()


def _infer_component_from_path(model_path: Path) -> str:
    path_text = str(Path(model_path)).lower().replace("_", "-")
    if "audio-vae" in path_text:
        return "audio_vae"
    if "video-vae" in path_text:
        return "video_vae"
    if "text-encoder" in path_text:
        return "text_encoder"
    return "fl2va"


def resolve_component(model_type: str, model_path: Path) -> str:
    """Resolve the MiniMax-H3 component represented by a model type/path."""

    component = _MODEL_TYPE_TO_COMPONENT.get(_normalize_model_type(model_type))
    if component is not None:
        return component
    return _infer_component_from_path(model_path)


def _is_bundle_model_type(model_type: str) -> bool:
    normalized = _normalize_model_type(model_type)
    return normalized in {"minimax-h3", "minimaxh3", "minimax_h3"}


class MiniMaxH3CalibrationConfig(BaseModel):
    """Calibration geometry declared in ``spec.model_adapter.calibration``."""

    height: int = Field(default=256, gt=0)
    width: int = Field(default=256, gt=0)
    num_frames: int = Field(default=22, gt=0)
    num_inference_steps: int = Field(default=20, gt=0)
    max_prompt_chars: int = Field(default=256, gt=0)
    vae_input_mode: Literal["reference", "real_latent"] = Field(default="reference")
    real_latent_path: str | None = Field(default=None)


class MiniMaxH3ModelConfig(BaseModel):
    """Control parameters declared in the practice ``spec.model_adapter``."""

    calibration: MiniMaxH3CalibrationConfig = Field(
        default_factory=MiniMaxH3CalibrationConfig,
    )


class MiniMaxH3InferenceConfig(BaseModel):
    """Runtime options accepted by the MiniMax-H3 multi-expert practice."""

    model_config = {"extra": "allow"}


class MiniMaxH3ExpertAdapter(
    BaseModelAdapter,
    AscendV1SaveInterface,
    QuaRotInterface,
    FlexSmoothQuantInterface,
    FA3QuantAdapterInterface,
):
    """Delegate one MiniMax-H3 expert to its component adapter."""

    def __init__(self, component_adapter: Any, finalizer: Callable[[], None] | None = None):
        super().__init__(
            component_adapter.model_type,
            component_adapter.model_path,
            getattr(component_adapter, "trust_remote_code", False),
        )
        self.component_adapter = component_adapter
        self.finalizer = finalizer
        self.finalizer_called = False

    def __getattr__(self, name: str) -> Any:
        # 反序列化（mp.spawn）期间 component_adapter 可能尚未恢复，直接访问会无限递归。
        component = self.__dict__.get("component_adapter")
        if component is None:
            raise AttributeError(name)
        return getattr(component, name)

    def __getstate__(self) -> dict:
        return self.__dict__.copy()

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def quantization_context(self):
        """Reset the shared data-loader cache before each MiniMax-H3 expert.

        ``GeneratedRunner`` caches the processed calibration inputs under one global
        key. In a multi-expert run, the first expert (fl2va) would otherwise leave its
        DiT inputs in that cache, causing the following VAE experts to receive
        ``hidden_states`` instead of media tensors. Clearing only this key keeps each
        expert's ``handle_dataset`` authoritative without changing framework behavior.
        """
        from msmodelslim.utils.cache.memory import clear_cache

        clear_cache("data_loader")
        return nullcontext()

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        """Save one expert, then finalize the bundle native tree after the last expert."""
        self.component_adapter.ascendv1_save_postprocess(model, save_directory)
        if self.finalizer is not None and not self.finalizer_called:
            self.finalizer_called = True
            self.finalizer()

    def get_ln_fuse_map(self) -> tuple:
        """Delegate QuaRot LayerNorm fusion mapping to the component adapter."""
        return self.component_adapter.get_ln_fuse_map()

    def get_bake_names(self) -> tuple:
        """Delegate QuaRot bake names to the component adapter."""
        return self.component_adapter.get_bake_names()

    def get_rotate_map(self, block_size: int) -> tuple:
        """Delegate QuaRot rotation mapping to the component adapter."""
        return self.component_adapter.get_rotate_map(block_size)

    def get_adapter_config_for_subgraph(self) -> list[AdapterConfig]:
        """Delegate FlexSmoothQuant subgraph config to the component adapter."""
        return self.component_adapter.get_adapter_config_for_subgraph()

    def inject_fa3_placeholders(
        self,
        root_name: str,
        root_module: nn.Module,
        should_inject: Callable[[str], bool],
    ) -> None:
        """Delegate FA3 placeholder injection to the component adapter."""
        self.component_adapter.inject_fa3_placeholders(root_name, root_module, should_inject)


class MiniMaxH3BundleModelAdapter(  # pylint: disable=too-many-ancestors
    BaseModelAdapter,
    ModelInfoInterface,
    MultimodalPipelineInterface,
):
    """Quantize MiniMax-H3 components through the standard multi-expert pipeline.

    The four heterogeneous components are exposed as experts with the same names
    as ``spec.per_expert``.  Each expert delegates to its existing component
    adapter, while the top-level adapter only loads the expert models and maps
    the final quantized experts back to the native MiniMax-H3 directory layout.
    """

    _EXPERTS = (
        ("fl2va", "fl2va", "transformer", "MiniMax-H3-FL2VA"),
        ("ref2va", "fl2va", "transformer_ref", "MiniMax-H3-Ref2VA"),
        ("video_vae", "video_vae", "vae", "MiniMax-H3-VideoVAE"),
        ("audio_vae", "audio_vae", "audio_vae", "MiniMax-H3-AudioVAE"),
    )

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self._expert_adapters: dict[str, MiniMaxH3ExpertAdapter] = {}
        self._save_path: Path | None = None
        self._inference_config: Any = None
        self._calibration_config = MiniMaxH3CalibrationConfig()

    def apply_adapter_config(self, config: MiniMaxH3ModelConfig) -> None:
        """Apply adapter options parsed from ``spec.model_adapter``."""

        self._calibration_config = config.calibration

    def get_model_pedigree(self) -> str:
        return "minimax_h3"

    def get_model_type(self) -> str:
        return self.model_type

    def get_inference_config_class(self) -> type:
        return MiniMaxH3InferenceConfig

    def configure_runtime(self, inference_config: Any) -> None:
        """Store runtime options and select the first requested NPU as the process device."""
        self._inference_config = inference_config
        if torch.npu.is_available():
            device_indices = _device_indices_from_cli()
            torch.npu.set_device(device_indices[0])

    def init_model(self, device: DeviceType = DeviceType.NPU) -> dict[str, nn.Module]:
        """Load all MiniMax-H3 experts and bind their component adapters."""
        models: dict[str, nn.Module] = {}
        adapters: dict[str, MiniMaxH3ExpertAdapter] = {}
        for expert_name, component_name, relative_path, model_type in self._EXPERTS:
            component_path = Path(self.model_path) / relative_path
            options = {"calibration_config": self._calibration_config} if component_name == "fl2va" else {}
            component_adapter = _ADAPTER_CLASSES[component_name](
                model_type=model_type,
                model_path=component_path,
                trust_remote_code=self.trust_remote_code,
                **options,
            )
            if expert_name == "video_vae":
                component_adapter.is_bundle_component = True
            models[expert_name] = component_adapter.init_model(device)
            finalizer = self._finalize_native_replacement if expert_name == "audio_vae" else None
            adapters[expert_name] = MiniMaxH3ExpertAdapter(component_adapter, finalizer)
        self._expert_adapters = adapters
        return models

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> list[Any]:
        """Pass the official dataset through for component-specific calibration."""
        _ = device
        return dataset if isinstance(dataset, list) else [dataset]

    def inference_dump_calib_data(self, dataset: Any = None, inference_config: Any = None) -> dict[str, Any]:
        """Delegate calibration dumping to the bound component adapters."""
        _ = inference_config
        return {
            expert_name: adapter.component_adapter.inference_dump_calib_data(dataset, inference_config)
            for expert_name, adapter in self._expert_adapters.items()
        }

    def prepare_calib_data(
        self,
        models: dict[str, Any],
        dump_config: Any,
        save_path: Path,
        dataset: Any,
        inference_config: Any,
    ) -> dict[str, Any]:
        """Propagate cache paths without preprocessing expert datasets.

        The standard runner calls each expert adapter's ``handle_dataset`` again.
        Pre-processing here would turn JSON rows into component tensors before that
        second call and make ``_parse_calibration_samples`` reject the dataset.
        """
        self._save_path = Path(save_path)
        _ = dump_config, inference_config, models
        use_real_latent = self._calibration_config.vae_input_mode == "real_latent"
        cache_path = (
            Path(self._calibration_config.real_latent_path)
            if self._calibration_config.real_latent_path
            else self._save_path / "calib_cache" / "minimax_h3_fl2va_vae_real_latent.pt"
        )
        for expert_name, adapter in self._expert_adapters.items():
            component_adapter = adapter.component_adapter
            if use_real_latent and expert_name in {"fl2va", "video_vae"}:
                component_adapter.real_latent_path = str(cache_path)
        return {expert_name: dataset for expert_name in self._expert_adapters}

    def quantization_context(self):
        """MiniMax-H3 expert contexts are owned by their component adapters."""
        return nullcontext()

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """Delegate to the first expert adapter's standard pipeline interface."""
        return next(iter(self._expert_adapters.values())).generate_model_visit(model)

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """Delegate to the first expert adapter's standard pipeline interface."""
        return next(iter(self._expert_adapters.values())).generate_model_forward(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """Delegate KV-cache handling to the first expert adapter."""
        next(iter(self._expert_adapters.values())).enable_kv_cache(model, need_kv_cache)

    def get_expert_adapter(self, expert_name: str):
        """Return the standard runner adapter for one MiniMax-H3 expert."""
        adapter = self._expert_adapters.get(expert_name)
        if adapter is not None:
            return adapter
        raise InvalidModelError(
            f"MiniMax-H3 expert {expert_name!r} is not bound.",
            action=f"Use one of {sorted(self._expert_adapters)}.",
        )

    def _finalize_native_replacement(self) -> None:
        """Map all completed expert outputs into the native MiniMax-H3 tree."""
        if self._save_path is None:
            raise InvalidModelError(
                "MiniMax-H3 multi-expert save path was not initialized.",
                action="Please run quantization through the multi-expert quant service.",
            )
        build_native_replacement_tree(
            Path(self.model_path),
            self._save_path,
            components=set(self._expert_adapters),
        )


def _device_indices_from_cli() -> list[int]:
    """Read the quant command's explicit device list for the standard multi-expert service."""
    for index, argument in enumerate(sys.argv):
        if argument == "--device_id" and index + 1 < len(sys.argv):
            values = []
            for raw_value in sys.argv[index + 1 :]:
                if raw_value.startswith("--"):
                    break
                values.append(raw_value)
            if values:
                return [int(value) for value in values]
        if argument.startswith("--device_id="):
            values = argument.split("=", 1)[1].split(",")
            if values:
                return [int(value) for value in values]
    return [0]


@require_packages({"diffusers": "==0.42.1", "transformers": "==5.22.2"})
class MiniMaxH3ModelAdapter:
    """Unified factory entry that returns a component adapter instance."""

    def __new__(
        cls,
        model_type: str,
        model_path: Path,
        trust_remote_code: bool = False,
    ):
        if _is_bundle_model_type(model_type):
            return MiniMaxH3BundleModelAdapter(
                model_type=model_type,
                model_path=model_path,
                trust_remote_code=trust_remote_code,
            )
        component = resolve_component(model_type, model_path)
        adapter_class = _ADAPTER_CLASSES[component]
        if component in {"fl2va", "dit"}:
            return MiniMaxH3DiTModelAdapter(
                model_type=model_type,
                model_path=model_path,
                calibration_config=MiniMaxH3CalibrationConfig(),
                trust_remote_code=trust_remote_code,
            )
        return adapter_class(
            model_type=model_type,
            model_path=model_path,
            trust_remote_code=trust_remote_code,
        )


class MiniMaxH3AdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.minimax_h3.model_adapter:MiniMaxH3ModelAdapter"

    def get_adapter_config_class(self):
        return MiniMaxH3ModelConfig


__all__ = [
    "MiniMaxH3AdapterLoader",
    "MiniMaxH3AudioVAEModelAdapter",
    "MiniMaxH3BundleModelAdapter",
    "MiniMaxH3DiTModelAdapter",
    "MiniMaxH3ModelConfig",
    "MiniMaxH3NativeWeightMapper",
    "MiniMaxH3TextEncoderModelAdapter",
    "MiniMaxH3VideoVAEModelAdapter",
    "resolve_component",
]
