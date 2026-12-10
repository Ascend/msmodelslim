#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
         http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# pylint: disable=too-many-ancestors,attribute-defined-outside-init

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Generator, List, Tuple

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn, distributed as dist

try:  # pydantic v2 运行期 Literal 使用 typing_extensions
    from typing_extensions import Literal
except ImportError:  # pragma: no cover
    from typing import Literal  # type: ignore

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.model.common.layer_wise_forward import (
    TransformersForwardBreak,
    generated_decoder_layer_visit_func_with_keyword,
)
from msmodelslim.utils.cache import to_device
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError, ToDoError
from msmodelslim.utils.logging import get_logger, logger_setter

from ..interface_hub import ModelInfoInterface, MultimodalPipelineInterface
from .constants import (
    DEFAULT_HEIGHT,
    DEFAULT_NUM_IMAGES_PER_PROMPT,
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_OUTPUT_RESOLUTION,
    DEFAULT_SEED,
    DEFAULT_TORCH_DTYPE,
    DEFAULT_TRUE_CFG_SCALE,
    DEFAULT_USE_KV_CACHE,
    DEFAULT_WIDTH,
    MODEL_PEDIGREE,
    TASK_TYPE,
    TRANSFORMER_BLOCK_KEYWORD,
    TRANSFORMER_BLOCKS_ATTR,
    TRANSFORMER_CLASS_NAME,
    TRANSFORMER_CONFIG_FILE,
    TRANSFORMER_DIR,
)

_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float32": torch.float32}


# Qwen-Image-2.1 DiT 适配器。
# 主干为 diffusers 的 QwenImage21Transformer2DModel。block 以关键字调用，
# 返回单个 hidden_states，逐层前向时只改写 kwargs["hidden_states"]。
@logger_setter()
class QwenImage21ModelAdapter(
    BaseModelAdapter,
    ModelInfoInterface,
    MultimodalPipelineInterface,
):
    class QwenImage21InferenceConfig(BaseModel):
        """inference_config 白名单（extra=forbid，避免 YAML 拼写错误被静默忽略）。"""

        model_config = ConfigDict(extra="forbid")

        height: int | None = DEFAULT_HEIGHT
        width: int | None = DEFAULT_WIDTH
        num_inference_steps: int | None = DEFAULT_NUM_INFERENCE_STEPS
        true_cfg_scale: float | None = DEFAULT_TRUE_CFG_SCALE
        neg_prompt: str | None = None
        seed: int | None = DEFAULT_SEED
        num_images_per_prompt: int | None = DEFAULT_NUM_IMAGES_PER_PROMPT
        output_resolution: int | None = DEFAULT_OUTPUT_RESOLUTION
        use_kv_cache: bool | None = DEFAULT_USE_KV_CACHE
        torch_dtype: Literal["bfloat16", "float32"] | None = DEFAULT_TORCH_DTYPE

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        super().__init__(model_type, model_path, trust_remote_code)
        self.transformer = None
        self.model_args = SimpleNamespace(**self.QwenImage21InferenceConfig().model_dump())

    def validate_calib_samples(self, samples: List[VlmCalibSample]) -> List[VlmCalibSample]:
        """Qwen-Image-2.1 同时支持 T2I 与 I2I：text 必填，image 可选。"""
        for idx, sample in enumerate(samples):
            if not isinstance(sample.text, str) or not sample.text.strip():
                raise SchemaValidateError(
                    f"qwen_image_2_1 sample[{idx}] requires non-empty text",
                    action="Provide text in dataset entries (index.jsonl / VlmCalibSample.text).",
                )
        return samples

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """校验 VlmCalibSample。None 返回空列表，已是 tensor 列表则透传。"""
        _ = device
        if dataset is None:
            return []
        if isinstance(dataset, VlmCalibSample):
            return self.validate_calib_samples([dataset])
        if isinstance(dataset, list) and dataset and isinstance(dataset[0], VlmCalibSample):
            return self.validate_calib_samples(dataset)
        if not isinstance(dataset, list):
            raise SchemaValidateError("handle_dataset expects dataset to be a list, got %s" % type(dataset).__name__)
        return dataset

    def init_model(self, device: DeviceType = DeviceType.NPU) -> Dict[str, nn.Module]:
        _ = device
        self._load_transformer()
        return {"": self.transformer}

    def generate_model_forward(
        self,
        model: torch.nn.Module,
        inputs: Any,
    ) -> Generator[ProcessRequest, Any, None]:
        """逐 block 前向。hidden_states 只放在 kwargs 里传递。"""
        transformer_blocks = self._get_transformer_blocks(model)
        first_block_input = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            nonlocal first_block_input
            first_block_input = (hook_args, dict(hook_kwargs))
            raise TransformersForwardBreak()

        hooks = [transformer_blocks[0][1].register_forward_pre_hook(break_hook, with_kwargs=True)]

        try:
            if isinstance(inputs, (list, tuple)):
                model(*inputs)
            elif isinstance(inputs, dict):
                model(**inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        finally:
            for hook in hooks:
                hook.remove()

        if first_block_input is None:
            raise InvalidModelError(
                "Can't get first block input.",
                action="Please check that the model is QwenImage21Transformer2DModel and the input is valid.",
            )

        args, kwargs = to_device(first_block_input, "cpu")
        kwargs = self._normalize_block_kwargs(tuple(args), kwargs)

        if dist.is_initialized():
            dist.barrier()

        for name, block in transformer_blocks:
            outputs = yield ProcessRequest(name, block, (), dict(kwargs))
            kwargs["hidden_states"] = self._extract_hidden_states(outputs)

    def generate_model_visit(self, model: torch.nn.Module) -> Generator[ProcessRequest, Any, None]:
        return generated_decoder_layer_visit_func_with_keyword(model, keyword=TRANSFORMER_BLOCK_KEYWORD)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        _ = (model, need_kv_cache)

    def get_expert_adapter(self, expert_name: str):
        if expert_name == "":
            return self
        raise InvalidModelError(
            f"Expert sub-adapter not found for {expert_name!r}.",
            action="Qwen-Image-2.1 has a single DiT expert; init_model returns {'': transformer}.",
        )

    def get_inference_config_class(self):
        return self.QwenImage21InferenceConfig

    def configure_runtime(self, inference_config: QwenImage21InferenceConfig) -> None:
        values = inference_config.model_dump(exclude_none=True)
        merged = self.QwenImage21InferenceConfig().model_dump()
        merged.update(values)

        if merged["num_inference_steps"] is not None and merged["num_inference_steps"] <= 0:
            raise SchemaValidateError("num_inference_steps must be > 0")
        if merged["height"] is not None and merged["height"] <= 0:
            raise SchemaValidateError("height must be > 0")
        if merged["width"] is not None and merged["width"] <= 0:
            raise SchemaValidateError("width must be > 0")

        self.model_args = SimpleNamespace(**merged)
        self.model_args.task_config = TASK_TYPE

    def _calib_data_when_dump_disabled(self, models: Dict[str, nn.Module]) -> Dict[str, Any]:
        get_logger().info("enable_dump=False in config, skipping calibration data load/dump")
        return {expert_name: None for expert_name in models}

    def prepare_calib_data(
        self,
        models: Dict[str, nn.Module],
        dump_config: Any,
        save_path: Path,
        dataset: Any,
        inference_config: Any,
    ) -> Dict[str, Any]:
        if dump_config is None or not getattr(dump_config, "enable_dump", False):
            return self._calib_data_when_dump_disabled(models)

        _ = (save_path, dataset, inference_config)
        raise ToDoError(
            "enable_dump=True is not implemented for Qwen-Image-2.1.",
            action="Set multimodal_sd_config.dump_config.enable_dump=False. "
            "This DiT adapter only supports data-free quantization.",
        )

    def inference_dump_calib_data(self, dataset: Any = None, inference_config: Any = None) -> None:
        """enable_dump=True 的浮点推理落盘。Qwen-Image-2.1 不实现该路径。"""
        _ = (dataset, inference_config)
        raise ToDoError(
            "inference_dump_calib_data is not implemented for Qwen-Image-2.1.",
            action="Set multimodal_sd_config.dump_config.enable_dump=False. "
            "This DiT adapter only supports data-free quantization.",
        )

    def quantization_context(self):
        @contextmanager
        def _ctx():
            device = self._compute_device()
            self._place_modules_for_layer_wise(device)
            from torch.cuda.amp import autocast

            @contextmanager
            def noop_no_sync():
                yield

            no_sync = (
                getattr(self.transformer, "no_sync", noop_no_sync) if self.transformer is not None else (noop_no_sync)
            )
            with autocast(dtype=self._torch_dtype()), torch.no_grad(), no_sync():
                yield

        return _ctx()

    def _torch_dtype(self) -> torch.dtype:
        dtype_name = getattr(self.model_args, "torch_dtype", DEFAULT_TORCH_DTYPE) or DEFAULT_TORCH_DTYPE
        if dtype_name not in _DTYPE_MAP:
            raise SchemaValidateError(f"unsupported torch_dtype: {dtype_name!r}, expected 'bfloat16' or 'float32'")
        return _DTYPE_MAP[dtype_name]

    @staticmethod
    def _compute_device() -> str:
        return "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"

    def _place_modules_for_layer_wise(self, device: str) -> None:
        """非 block 子模块放到推理设备，transformer_blocks 留在 CPU。只搬一层，避免父子模块来回搬。"""
        model = self.transformer
        if model is None:
            return
        for name, module in model.named_children():
            is_block_container = (
                name == TRANSFORMER_BLOCKS_ATTR or TRANSFORMER_BLOCK_KEYWORD in module.__class__.__name__.lower()
            )
            target = "cpu" if is_block_container else device
            try:
                if self._is_meta_module(module):
                    continue
                module.to(target)
            except (RuntimeError, NotImplementedError) as exc:  # pragma: no cover - 设备不可用时的兜底
                get_logger().debug("skip moving module %s to %s: %s", name, target, exc)

    @staticmethod
    def _is_meta_module(module: nn.Module) -> bool:
        for param in module.parameters(recurse=False):
            if param.is_meta:
                return True
        for buffer in module.buffers(recurse=False):
            if buffer.is_meta:
                return True
        return False

    @staticmethod
    def _normalize_block_kwargs(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """hidden_states 统一放进 kwargs。"""
        normalized = dict(kwargs)
        if "hidden_states" not in normalized:
            if not args:
                raise InvalidModelError(
                    "First QwenImage21TransformerBlock received neither kwargs['hidden_states'] nor positional args.",
                    action="Check transformer_qwenimage21.py block invocation convention.",
                )
            normalized["hidden_states"] = args[0]
        return normalized

    @staticmethod
    def _extract_hidden_states(outputs: Any) -> torch.Tensor:
        """取出 block 输出里的 hidden_states。"""
        if isinstance(outputs, torch.Tensor):
            return outputs
        if isinstance(outputs, (list, tuple)):
            for item in outputs:
                if isinstance(item, torch.Tensor):
                    return item
        raise InvalidModelError(
            f"Unexpected block output type: {type(outputs).__name__}",
            action="QwenImage21TransformerBlock must return a single hidden_states tensor.",
        )

    def _get_transformer_blocks(self, model: nn.Module) -> List[Tuple[str, nn.Module]]:
        transformer_blocks = [
            (name, module)
            for name, module in model.named_modules()
            if TRANSFORMER_BLOCK_KEYWORD in module.__class__.__name__.lower()
        ]
        if not transformer_blocks:
            raise InvalidModelError(
                f"No module with '{TRANSFORMER_BLOCK_KEYWORD}' in class name found in transformer.",
                action="Check that the model is QwenImage21Transformer2DModel.",
            )
        return transformer_blocks

    def _check_import_dependency(self) -> None:
        try:
            import diffusers  # noqa: F401
            from diffusers import QwenImage21Transformer2DModel  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Failed to import QwenImage21Transformer2DModel from diffusers. "
                "Qwen-Image-2.1 requires diffusers >= 0.42.0. Please make sure the original float inference "
                "runs, and prepend the diffusers source tree to the Python search path. "
                "e.g. export PYTHONPATH=/path/to/diffusers:$PYTHONPATH"
            ) from exc

    def _validate_model_path(self) -> Path:
        model_path = Path(self.model_path)
        if not model_path.is_dir():
            raise InvalidModelError(
                f"model_path {model_path} is not a directory",
                action="Pass the Qwen-Image-2.1 root directory that contains transformer/, text_encoder/, vae/.",
            )
        transformer_dir = model_path.joinpath(TRANSFORMER_DIR)
        if not transformer_dir.joinpath(TRANSFORMER_CONFIG_FILE).is_file():
            raise InvalidModelError(
                f"{transformer_dir} does not contain {TRANSFORMER_CONFIG_FILE}",
                action="Ensure the weight directory holds the DiT subfolder 'transformer/'.",
            )
        return model_path

    def _load_transformer(self) -> nn.Module:
        if self.transformer is not None:
            return self.transformer

        self._check_import_dependency()
        model_path = self._validate_model_path()
        transformer_dir = model_path.joinpath(TRANSFORMER_DIR)

        from diffusers import QwenImage21Transformer2DModel

        get_logger().info("Loading %s from %s", TRANSFORMER_CLASS_NAME, transformer_dir)
        transformer = QwenImage21Transformer2DModel.from_pretrained(
            str(transformer_dir),
            torch_dtype=self._torch_dtype(),
            device_map=None,
            low_cpu_mem_usage=True,
        )
        transformer.eval()
        transformer.requires_grad_(False)
        self.transformer = transformer
        return transformer

    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return MODEL_PEDIGREE
