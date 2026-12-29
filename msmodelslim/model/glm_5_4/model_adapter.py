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
"""

import os
import re
from copy import copy
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Dict, Generator, Iterable, List, Optional, Set, Tuple
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch import nn
from tqdm import tqdm

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.core.const import DeviceType
from msmodelslim.core.convert.dtypes import is_e4m3
from msmodelslim.core.graph import AdapterConfig
from msmodelslim.core.quantization_algorithm.quarot.common.quarot_utils import fuse_ln_linear, rotate_linear
from msmodelslim.model.interface_hub import (
    AscendV1SaveInterface,
    FlexSmoothQuantInterface,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    QuaRotInterface,
)
from msmodelslim.utils.exception import InvalidDatasetError, InvalidModelError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import (
    get_valid_read_path,
    json_safe_load,
)
from msmodelslim.utils.security.model import SafeGenerator

from ..common.layer_wise_forward import TransformersForwardBreak
from ..common.transformers import TransformersModel
from ..glm_5.convert_fp8_to_bf16 import (
    WEIGHT_SCALE_INV,
    auto_convert_module_fp8_to_bf16,
    get_inv_weight_map,
    weight_dequant as fp8_weight_dequant,
)
from . import checkpoint
from .checkpoint import iter_checkpoint_keys
from .convert_mxfp8_to_bf16 import (
    VISUAL_PREFIX,
    WEIGHT_SUFFIX,
    ProjectionScale,
    auto_convert_module_mxfp8_to_bf16,
    iter_fp8_scales,
    prepare_visual_fp8_weights,
)
from .loop import damp_blend, loop_bounds, preview_shared_region, preview_shared_samples, replay_cycles
from .model import (
    DecoderLayer,
    PreviewPlaceholder,
    Transformer,
    VisionModel,
    _attach_mtp_layer,
)
from .quarot import get_ln_fuse_map, get_rotate_map, nextn_layer_count
from .smoothquant import build_subgraph_config

_WEIGHT_INDEX = "model.safetensors.index.json"
_MTP_SHARED_WEIGHTS = {"embed_tokens": "model.language_model.embed_tokens", "shared_head.head": "lm_head"}
_CALIB_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "mm_token_type_ids",
)

# No-op barrier request name for the cross-sample batched preview. The dummy name
# never matches a real QuaRot prefix, so the placeholder request consumes no
# rotation commands and no calibration data.
_PREVIEW_BARRIER_NAME = "__glm54_preview_barrier__"


class _PreviewBarrierModule(nn.Module):
    """Pass-through module used as the barrier request target.

    The runner asserts that every sample produces exactly one output per step, so
    the placeholder request forwards the sample hidden unchanged. The module holds
    no state and moves anywhere safely.
    """

    def forward(self, hidden):
        return hidden


def _calibration_input_ids(inputs):
    if isinstance(inputs, dict):
        return inputs.get("input_ids")
    if isinstance(inputs, (list, tuple)) and inputs and torch.is_tensor(inputs[0]):
        return inputs[0]
    if torch.is_tensor(inputs):
        return inputs
    return None


def _remove_zero_and_shift(token_ids: torch.Tensor) -> torch.Tensor:
    """Match GLM5.3: remove the first zero, or the first token when none exists."""
    shifted = []
    for row in token_ids:
        zeros = (row == 0).nonzero(as_tuple=False)
        drop = int(zeros[0, 0]) if len(zeros) else 0
        shifted.append(torch.cat((row[:drop], row[drop + 1 :], row.new_zeros(1))))
    return torch.stack(shifted)


@logger_setter("msmodelslim.model.glm_5_4")
class GLM54ModelAdapter(  # pylint: disable=too-many-ancestors
    TransformersModel,
    ModelInfoInterface,
    ModelSlimPipelineInterfaceV1,
    FlexSmoothQuantInterface,
    QuaRotInterface,
    AscendV1SaveInterface,
):
    """Layer-wise adapter for GLM-5.4 (``glm_loop``).

    The shared block is walked ``loop_cycles`` times with different activations,
    but each physical layer is yielded once. A float preview caches both cycles.
    Calibration replays them from the adapter; ``DecoderLayer.forward`` stays one pass.
    Neither cycle is written back. The coda consumes the preview blend and Top-K.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._processor = None
        self._hidden_rot = None
        self._cached_ln_fuse = None
        self._cached_rotate_pairs = None
        self._loop_coda_hidden = None
        # Cross-sample batched preview state. All calibration samples share one
        # adapter instance; the preview accumulates one entry per sample and the
        # first sample to resume after the lockstep barrier runs the layer-major
        # sweep once, caching one result per sample.
        self._preview_pending: List[Dict[str, Any]] = []
        self._preview_results: Optional[List[Tuple[Dict[int, list], torch.Tensor, Optional[torch.Tensor]]]] = None
        self._preview_consumed = 0

    def get_model_pedigree(self) -> str:
        return "glm_5_4"

    def get_model_type(self) -> str:
        return self.model_type

    def _load_config(self, trust_remote_code: bool = False):
        """Load config without requiring the unreleased ``glm_loop`` modeling patch.

        A transformers build that already registers ``glm_loop`` still goes through
        ``AutoConfig``. Otherwise the checkpoint JSON is read directly. Tokenizer
        loading is unchanged: it does not depend on ``glm_loop``.
        """
        try:
            return SafeGenerator.get_config_from_pretrained(
                model_path=str(self.model_path), trust_remote_code=trust_remote_code
            )
        except InvalidModelError:
            get_logger().info(
                "AutoConfig does not provide glm_loop. Reading %s/config.json directly.",
                self.model_path,
            )
            return checkpoint.config_from_checkpoint_json(self.model_path)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """Tokenize text directly and use the vision processor only for samples with images."""
        if not dataset:
            return []
        if isinstance(dataset[0], str):
            return self._get_tokenized_data(dataset, device)
        return self._encode_vlm_dataset(dataset, device)

    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        del device
        torch.set_default_dtype(torch.bfloat16)
        text_config = self._get_model_config()
        origin_layers = text_config.num_hidden_layers
        # Only physical layer 0 belongs in the skeleton. MTP layers load at their full-depth indices.
        with (
            patch.object(text_config, "num_hidden_layers", 1),
            patch.object(text_config, "include_nextn_quant", False, create=True),
        ):
            with torch.device("cpu"):
                model = Transformer(text_config)
        state_dict = self.get_state_dict(model)
        model.load_state_dict(state_dict)
        self._convert_loaded_fp8(model, state_dict)
        model.eval()
        self._attach_visual_module(model)
        get_logger().info("GLM-5.4 skeleton ready. %s physical layers load on demand.", origin_layers)
        return model

    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        if dist.is_initialized():
            dist.barrier()
        for name, block in self.generate_decoder_layer(model):
            yield ProcessRequest(name, block, tuple(), {})

    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        # 首层输入。TextModel.forward 只调用 layer 0，hook 在进入该层时打断。
        first_block_input = self._capture_first_block_input(model, inputs)
        args, kwargs = first_block_input
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        if hidden_states is None:
            raise InvalidModelError(
                "GLM-5.4 first block input is empty.",
                action="Check that the calibration sample contains input_ids.",
            )
        attention_mask = kwargs.get("attention_mask")
        window_mask = kwargs.get("loop_window_mask")
        position_embeddings = kwargs.get("position_embeddings")
        topk_indices = kwargs.get("prev_topk_indices")

        if dist.is_initialized():
            dist.barrier()

        text_config = self._get_text_config()
        prelude, shared, _, _, _ = loop_bounds(text_config)
        loop_end = prelude + shared

        for layer_idx in range(prelude):
            hidden_states, topk_indices = yield from self._yield_layer(
                model, layer_idx, hidden_states, attention_mask, window_mask, position_embeddings, topk_indices
            )

        records, coda_hidden, coda_topk = yield from self._preview_shared(
            model,
            hidden_states,
            attention_mask,
            window_mask,
            position_embeddings,
            topk_indices,
        )
        self._loop_coda_hidden = coda_hidden.detach().cpu()

        for layer_idx in range(prelude, loop_end):
            name = f"model.language_model.layers.{layer_idx}"
            block = self.load_decoder_if_not_exist(model, name, layer_idx)
            # 回放只挂在这次 yield 上。记录放进该样本自己的参数，不写回下一层。
            yield from self._yield_replay(name, block, records[layer_idx])

        hidden_states = coda_hidden
        topk_indices = coda_topk
        for layer_idx in range(loop_end, text_config.num_hidden_layers):
            hidden_states, topk_indices = yield from self._yield_layer(
                model, layer_idx, hidden_states, attention_mask, window_mask, position_embeddings, topk_indices
            )
        for layer_idx in self._mtp_layer_ids(text_config):
            hidden_states, topk_indices = yield from self._yield_mtp(
                model,
                layer_idx,
                hidden_states,
                inputs,
                attention_mask,
                window_mask,
                position_embeddings,
                topk_indices,
            )

    def generate_decoder_layer(self, model: nn.Module):
        """One visit per physical layer, then each MTP layer that the checkpoint stores."""
        text_config = self._get_text_config()
        for idx in range(text_config.num_hidden_layers):
            name = f"model.language_model.layers.{idx}"
            yield name, self.load_decoder_if_not_exist(model, name, idx)
        for idx in self._mtp_layer_ids(text_config):
            name = f"model.language_model.layers.{idx}"
            yield name, self.load_decoder_if_not_exist(model, name, idx)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        del model, need_kv_cache

    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        text_config = self._get_text_config()
        return build_subgraph_config(text_config)

    def get_ln_fuse_map(self):
        # 共享层留在逐层表里。pre_run 时这些层还没加载，放进去会一次装入整个 loop。
        fused = get_ln_fuse_map(self._get_text_config())
        # The main head is used during MTP calibration, before QuaRot.post_run.
        pre_run = {"model.language_model.norm": fused.pop("model.language_model.norm")}
        self._cached_ln_fuse = fused
        return pre_run, fused

    def get_bake_names(self):
        return [], []

    def get_rotate_map(self, block_size):
        pre_run, rot_pairs, hidden_rot = get_rotate_map(self._get_text_config(), block_size)
        pre_run_pairs = [pre_run]
        if self._has_visual_module():
            # Rotate vision features before injection. A separate pair keeps the export hook on embed_tokens.
            pre_run_pairs.append(
                QuaRotInterface.RotatePair(left_rot={"model.visual.merger.down_proj.weight": hidden_rot}, right_rot={})
            )
        self._cached_rotate_pairs = rot_pairs
        self._hidden_rot = hidden_rot
        return pre_run_pairs, list(rot_pairs.values())

    def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
        del model
        global_rotation = getattr(self, "_hidden_rot", None)
        if global_rotation is None:
            return

        checkpoint.save_rotated_norm(self.model_path, self.get_weight_map(), global_rotation, save_directory)

    def ascendv1_save_module_preprocess(self, prefix: str, module: nn.Module, model: nn.Module):
        """Export language-model damp gates at the checkpoint root."""
        del model
        prefix = re.sub(
            r"^(?:model\.language_model\.)?loop_damp_gates\.(\d+)(?=\.|$)",
            r"loop_region_gate_1_\1",
            prefix,
        )
        return prefix, module

    def load_decoder_if_not_exist(self, model: nn.Module, name: str, idx: int) -> nn.Module:
        layers = model.model.language_model.layers
        if idx < len(layers) and not isinstance(layers[idx], PreviewPlaceholder):
            return layers[idx]
        get_logger().info("Creating GLM-5.4 decoder layer %s", idx)
        text_config = self._get_text_config()
        is_mtp = idx >= text_config.num_hidden_layers
        with patch.object(nn.Linear, "reset_parameters", lambda _self: None):
            if is_mtp:
                decoder = _attach_mtp_layer(text_config, idx)
            else:
                decoder = DecoderLayer(text_config, layer_idx=idx)
        state_dict = self.get_state_dict(decoder, prefix=name)
        if is_mtp:
            self._load_mtp_weights_from_main_checkpoint(decoder, state_dict)
        decoder.load_state_dict(state_dict)
        consumed_scales = self._convert_loaded_fp8(decoder, state_dict, name, is_mtp=is_mtp)
        if is_mtp:
            self._warn_dropped_checkpoint_keys(decoder, name, consumed_scales)
        decoder.eval()
        if idx < len(layers):
            layers[idx] = decoder
        else:
            while len(layers) < idx:
                layers.append(PreviewPlaceholder())
            layers.append(decoder)
        return decoder

    @lru_cache(maxsize=1)
    def get_weight_map(self) -> Dict[str, str]:
        index_path = os.path.join(self.model_path, _WEIGHT_INDEX)
        return json_safe_load(index_path)["weight_map"]

    def get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict[str, torch.Tensor]:
        return checkpoint.read_state_dict(self.model_path, self.get_weight_map(), module, prefix)

    def _convert_loaded_fp8(
        self, module: nn.Module, state_dict: Dict[str, torch.Tensor], prefix: str = "", *, is_mtp: bool = False
    ) -> Set[str]:
        # load_state_dict casts E4M3 to the parameter dtype. Inspect the original tensors
        # to distinguish FP8 weights from BF16 weights in the same layer.
        fp8_names = [name for name, tensor in state_dict.items() if is_e4m3(str(tensor.dtype))]
        if not fp8_names:
            return set()
        weight_map = self.get_weight_map()
        module_names = {}
        for name in fp8_names:
            local_name, _, parameter = name.rpartition(".")
            if parameter != "weight":
                raise InvalidModelError(f"Expected an FP8 projection weight, got {name}.")
            module_name = ".".join(filter(None, (prefix, local_name)))
            if is_mtp:
                module_name = _MTP_SHARED_WEIGHTS.get(local_name, module_name)
            # Match the weight's actual checkpoint name before looking up its scale.
            for candidate in iter_checkpoint_keys(module_name):
                if candidate + WEIGHT_SUFFIX in weight_map:
                    module_names[local_name] = candidate
                    break
            else:
                raise InvalidModelError(f"No checkpoint entry for FP8 weight {module_name}{WEIGHT_SUFFIX}.")

        scales = iter_fp8_scales(str(self.model_path), module_names)
        self._convert_fp8_projections(module, scales, prefix)
        return {name + WEIGHT_SCALE_INV for name in module_names.values()}

    @torch.no_grad()
    def _convert_fp8_projections(
        self, module: nn.Module, scales: Iterable[ProjectionScale], prefix: Optional[str] = None
    ) -> None:
        fp8 = {}
        has_mxfp8 = False
        for local_name, module_name, scale in scales:
            projection = module.get_submodule(local_name)
            if auto_convert_module_mxfp8_to_bf16(module_name, projection, scale):
                has_mxfp8 = True
                continue
            weight = projection.weight
            if weight.ndim != 2 or scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise InvalidModelError(f"Invalid FP8 weight or scale dtype for {module_name}.")
            if tuple(scale.shape) != tuple((size + 127) // 128 for size in weight.shape):
                raise InvalidModelError(f"Invalid FP8 block scale shape for {module_name}: {tuple(scale.shape)}.")
            fp8[module_name] = (weight, scale)

        # GLM-5 scans every weight_scale_inv under the prefix. Use it only when
        # that scan selects exactly the ordinary FP8 projections loaded here.
        if fp8 and not has_mxfp8 and prefix is not None:
            inv_map = get_inv_weight_map(str(self.model_path))
            indexed = {path for path, _ in module.named_modules(prefix=prefix) if path in inv_map}
            if indexed == fp8.keys():
                auto_convert_module_fp8_to_bf16(prefix, module, str(self.model_path))
                return

        # Mixed layers, checkpoint aliases and in-memory vision weights already
        # have their individual scales. Avoid running the unfiltered GLM-5 scan.
        for weight, scale in fp8.values():
            weight.copy_(fp8_weight_dequant(weight, scale.to(weight.device)))

    def _warn_dropped_checkpoint_keys(self, module: nn.Module, prefix: str, consumed_scales=()) -> None:
        """Report checkpoint tensors the instantiated module never consumes.

        ``get_state_dict`` only reads parameters that exist on the module, so
        strict loading cannot detect checkpoint keys for a missing submodule.
        """
        dropped = checkpoint.dropped_checkpoint_keys(module, prefix, self.get_weight_map(), consumed_scales)
        if dropped:
            get_logger().warning(
                "GLM-5.4 layer %s drops %d checkpoint tensor(s) the module never consumes: %s",
                prefix,
                len(dropped),
                ", ".join(dropped[:8]),
            )

    def _encode_vlm_dataset(self, dataset: List[Any], device: DeviceType) -> List[Any]:
        from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample

        encoded = []
        for item in tqdm(dataset, desc="Processing GLM-5.4 calibration dataset"):
            if not isinstance(item, VlmCalibSample):
                raise InvalidDatasetError(
                    f"GLM-5.4 multimodal calibration expected VlmCalibSample, got {type(item)}.",
                    action="Use mix_calib_vlm_text or calibImages with apiversion multimodal_vlm_modelslim_v1.",
                )
            if item.audio or item.video:
                raise InvalidDatasetError(
                    "GLM-5.4 calibration does not support audio or video.",
                    action="Use text or image+text samples.",
                )
            if not isinstance(item.text, str) or not item.text.strip():
                raise InvalidDatasetError(
                    "GLM-5.4 calibration requires non-empty text.",
                    action="Provide text or set default_text for images that have no prompt.",
                )
            if item.image is None:
                encoded.extend(self._get_tokenized_data([item.text], device))
                continue

            processor = self._load_processor()
            image_token_id = getattr(self.config, "image_token_id", None)
            if image_token_id is None:
                raise InvalidModelError(
                    "GLM-5.4 config.json has no image_token_id.",
                    action="Set image_token_id to the processor image placeholder before image calibration.",
                )
            image_path = get_valid_read_path(item.image)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": item.text},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            sample = self._collect_calib_inputs(inputs, device)
            placeholder_count = int((sample["input_ids"] == image_token_id).sum())
            if placeholder_count == 0:
                raise InvalidDatasetError(
                    "Processor output contains no image placeholder tokens.",
                    action="Check that config.image_token_id matches the processor image token.",
                )
            encoded.append(sample)
        get_logger().info("Processed %s GLM-5.4 calibration samples.", len(encoded))
        return encoded

    def _load_processor(self):
        processor = getattr(self, "_processor", None)
        if processor is not None:
            return processor
        try:
            from transformers import AutoProcessor

            model_dir = get_valid_read_path(str(self.model_path), is_dir=True)
            # The validated local directory and offline loading rule out a Hub download.
            processor = AutoProcessor.from_pretrained(  # nosec B615
                model_dir,
                trust_remote_code=getattr(self, "trust_remote_code", False),
                local_files_only=True,
            )
        except Exception as exc:
            raise InvalidModelError(
                f"AutoProcessor cannot load the GLM-5.4 processor from {self.model_path}: {exc}",
                action=(
                    "Register the glm_loop processor or pass trust_remote_code=true. "
                    "Text-only calibration does not need a processor."
                ),
            ) from exc
        self._processor = processor
        return processor

    @staticmethod
    def _collect_calib_inputs(inputs: Any, device: DeviceType) -> Dict[str, Any]:
        device_name = "npu" if device is DeviceType.NPU else "cpu"
        collected = {}
        for key in _CALIB_INPUT_KEYS:
            value = inputs.get(key) if isinstance(inputs, dict) else getattr(inputs, key, None)
            if value is None:
                continue
            collected[key] = value.to(device_name) if hasattr(value, "to") else value
        if "input_ids" not in collected:
            raise InvalidDatasetError(
                "Processor output has no input_ids.",
                action="Check apply_chat_template for the GLM-5.4 processor.",
            )
        return collected

    def _get_text_config(self):
        text_config = getattr(self.config, "text_config", None)
        if text_config is not None:
            return text_config
        return self.config

    def _get_model_config(self):
        """Both model constructors use the text config, but vision token IDs live at the root."""
        config = copy(self._get_text_config())
        for key in ("image_token_id", "video_start_token_id", "video_end_token_id"):
            value = getattr(self.config, key, None)
            if value is not None:
                setattr(config, key, value)
        return config

    def _capture_first_block_input(self, model: nn.Module, inputs: Any):
        first_block_input: Optional[Tuple] = None

        def break_hook(module: nn.Module, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]):
            del module
            nonlocal first_block_input
            first_block_input = (hook_args, hook_kwargs)
            raise TransformersForwardBreak()

        layers = model.model.language_model.layers
        handle = layers[0].register_forward_pre_hook(break_hook, with_kwargs=True, prepend=True)
        try:
            if isinstance(inputs, (list, tuple)):
                model(inputs[0])
            elif isinstance(inputs, dict):
                model(**inputs)
            else:
                model(inputs)
        except TransformersForwardBreak:
            pass
        finally:
            handle.remove()
        if first_block_input is None:
            raise InvalidModelError(
                "Can't get first block input.",
                action="Please check the model and input.",
            )
        return first_block_input

    def _yield_replay(self, name, block, records):
        """Replay both preview cycles without changing ``DecoderLayer.forward``.

        The runner calls ``forward`` once per sample. Records travel in that sample's
        kwargs, so a later sample cannot overwrite an earlier one. The real forward
        is restored when this yield finishes, including when the generator is closed.
        """
        installed = "forward" not in block.__dict__

        def replay_forward(hidden_states, **kwargs):
            call_kwargs = dict(kwargs)
            sample_records = call_kwargs.pop("_loop_replay", None)
            if not sample_records:
                return type(block).forward(block, hidden_states, **call_kwargs)
            return replay_cycles(block, sample_records)

        if installed:
            block.forward = replay_forward
        try:
            yield ProcessRequest(name, block, (records[0]["hidden"],), {"_loop_replay": records})
        finally:
            if installed and "forward" in block.__dict__:
                del block.forward

    def _yield_mtp(
        self,
        model,
        layer_idx,
        hidden_states,
        inputs,
        attention_mask,
        window_mask,
        position_embeddings,
        topk_indices,
    ):
        """Build MTP inputs inside each forward, after processor preprocessing.

        Keep sample-specific token IDs in the request, not the forward closure:
        calibration generators share the same decoder in a lockstep batch.
        """
        name = f"model.language_model.layers.{layer_idx}"
        block = self.load_decoder_if_not_exist(model, name, layer_idx)
        input_ids = _calibration_input_ids(inputs)
        if input_ids is None:
            raise InvalidModelError(
                "MTP needs input_ids from the calibration sample.",
                action="Pass input_ids in the calibration batch.",
            )
        installed = "forward" not in block.__dict__

        def mtp_forward(hidden_states, _mtp_input_ids=None, **kwargs):
            if _mtp_input_ids is not None:
                hidden_states = self._mtp_hidden(model, block, hidden_states, {"input_ids": _mtp_input_ids})
            return type(block).forward(block, hidden_states, **kwargs)

        if installed:
            block.forward = mtp_forward
        try:
            outputs = yield ProcessRequest(
                name,
                block,
                (hidden_states,),
                {
                    "_mtp_input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "loop_window_mask": window_mask,
                    "position_embeddings": position_embeddings,
                    "prev_topk_indices": topk_indices,
                },
            )
            return _hidden_and_topk(outputs)
        finally:
            if installed and "forward" in block.__dict__:
                del block.forward

    def _yield_layer(
        self,
        model,
        layer_idx,
        hidden_states,
        attention_mask,
        window_mask,
        position_embeddings,
        topk_indices,
    ):
        name = f"model.language_model.layers.{layer_idx}"
        block = self.load_decoder_if_not_exist(model, name, layer_idx)
        outputs = yield ProcessRequest(
            name,
            block,
            (hidden_states,),
            {
                "attention_mask": attention_mask,
                "loop_window_mask": window_mask,
                "position_embeddings": position_embeddings,
                "prev_topk_indices": topk_indices,
            },
        )
        return _hidden_and_topk(outputs)

    def _preview_shared(
        self,
        model,
        hidden_states,
        attention_mask,
        window_mask,
        position_embeddings,
        initial_topk,
    ):
        """Preview the shared block for one calibration sample.

        A multi-sample calibration shares one adapter instance across samples, and
        the runner advances every sample in lockstep (same module name per step).
        Each sample therefore registers its inputs here and yields a no-op barrier
        request. By the time any sample resumes, every sample has registered, so
        the first resumer runs the layer-major sweep once
        (``preview_shared_samples``) and caches one result per sample; the others
        read their slice from that cache. Each shared layer is loaded ``cycles``
        times instead of ``samples * cycles``, with no runner or processor change.

        A single sample keeps the historical per-sample sweep, so one-shot runs and
        direct unit-test calls behave exactly as before.
        """
        text_config = self._get_text_config()
        gates = [self._clone_damp_gate(gate) for gate in model.model.language_model.loop_damp_gates]

        def blend_cycle(cycle, cycle_input, cycle_output):
            gate = gates[cycle].to(device=device)
            return damp_blend(gate, cycle_input.to(device), cycle_output.to(device))

        def run_layer(layer_idx, hidden, kwargs):
            layer = self._load_preview_layer(model, layer_idx, device)
            try:
                self._apply_preview_quarot(layer, layer_idx)
                return layer(hidden, **kwargs)
            finally:
                self._release_preview_layer(model, layer_idx)

        # A sample's slot is its position in the pending list. Samples register in
        # generator order within one lockstep round, so the slot is stable.
        # ``getattr`` keeps adapters built with ``__new__`` (unit tests) working.
        if getattr(self, "_preview_pending", None) is None:
            self._preview_pending = []
            self._preview_results = None
            self._preview_consumed = 0
        slot = len(self._preview_pending)
        self._preview_pending.append(
            {
                "hidden": hidden_states,
                "attention_mask": attention_mask,
                "window_mask": window_mask,
                "position_embeddings": position_embeddings,
                "initial_topk": initial_topk,
            }
        )
        # No-op barrier: the dummy name never matches a real QuaRot prefix, so this
        # request consumes no rotation commands. It forwards the hidden unchanged so
        # the runner's per-sample output-count assertion still holds; the returned
        # hidden is ignored.
        yield ProcessRequest(_PREVIEW_BARRIER_NAME, _PreviewBarrierModule(), (hidden_states,), {})

        pending = self._preview_pending
        device = self._preview_execution_device(hidden_states.device)
        get_logger().info(
            "GLM-5.4 preview barrier resume: slot=%s pending=%s results=%s",
            slot,
            len(pending),
            None if self._preview_results is None else len(self._preview_results),
        )
        if len(pending) < 2:
            get_logger().info("Preview GLM-5.4 shared layers on %s for one sample.", device)
            self._reset_preview_state()
            return preview_shared_region(
                text_config,
                hidden_states,
                attention_mask,
                window_mask,
                position_embeddings,
                initial_topk,
                run_layer,
                blend_cycle,
            )

        if self._preview_results is None:
            get_logger().info(
                "Preview GLM-5.4 shared layers %s:%s for %s cycles over %s samples on %s (layer-major).",
                text_config.loop_prelude_layers,
                text_config.loop_prelude_layers + text_config.loop_layers,
                text_config.loop_cycles,
                len(pending),
                device,
            )
            self._preview_results = preview_shared_samples(
                text_config,
                pending,
                load_layer=lambda layer_idx: self._load_preview_layer(model, layer_idx, device),
                release_layer=lambda layer_idx: self._release_preview_layer(model, layer_idx),
                rotate_layer=self._apply_preview_quarot,
                blend_cycle=blend_cycle,
            )

        result = self._preview_results[slot]
        self._preview_consumed += 1
        if self._preview_consumed >= len(pending):
            # Every sample of this barrier consumed its slice; clear for the next
            # calibration round (multi-stage quantization reuses the adapter).
            self._reset_preview_state()
        return result

    @staticmethod
    def _preview_execution_device(input_device: torch.device) -> torch.device:
        """CPU replay caches must not override the rank's active NPU device."""
        if input_device.type != "cpu":
            return input_device
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available() and npu.is_initialized():
            return torch.device(f"npu:{npu.current_device()}")
        return input_device

    def _reset_preview_state(self) -> None:
        self._preview_pending = []
        self._preview_results = None
        self._preview_consumed = 0

    def _clone_damp_gate(self, gate: nn.Linear) -> nn.Linear:
        """Copy the gate without rotating it again.

        QuaRot pre_run already right-rotates ``loop_damp_gates`` once. The clone only
        keeps that module on its original device while the preview runs.
        """
        clone = nn.Linear(gate.in_features, gate.out_features, bias=gate.bias is not None)
        clone = clone.to(dtype=gate.weight.dtype, device=gate.weight.device)
        clone.weight.data.copy_(gate.weight.detach())
        if gate.bias is not None:
            clone.bias.data.copy_(gate.bias.detach())
        return clone

    def _apply_preview_quarot(self, layer: nn.Module, layer_idx: int) -> None:
        """Rotate this temporary copy once. Per-layer QuaRot commands stay in place for the yielded copy."""
        fused = getattr(self, "_cached_ln_fuse", None)
        pairs = getattr(self, "_cached_rotate_pairs", None)
        if not fused or not pairs:
            return
        prefix = f"model.language_model.layers.{layer_idx}"
        for key, targets in list(fused.items()):
            if not isinstance(key, str) or not key.startswith(prefix + "."):
                continue
            layernorms = [layer.get_submodule(key[len(prefix) + 1 :])]
            linears = [layer.get_submodule(target[len(prefix) + 1 :]) for target in targets]
            fuse_ln_linear(layernorms, linears)
        for pair in pairs.values():
            for name, rot in pair.right_rot.items():
                if name.startswith(prefix + "."):
                    rotate_linear(layer.get_submodule(name[len(prefix) + 1 :]), rot, right_rotate=True)
            for name, rot in pair.left_rot.items():
                if name.startswith(prefix + "."):
                    rotate_linear(layer.get_submodule(name[len(prefix) + 1 :]), rot, right_rotate=False)

    @staticmethod
    def _release_preview_layer(model: nn.Module, layer_idx: int) -> None:
        layers = model.model.language_model.layers
        layer = layers[layer_idx]
        if isinstance(layer, PreviewPlaceholder):
            return
        layer.to("cpu")
        layers[layer_idx] = PreviewPlaceholder()

    def _load_preview_layer(self, model: nn.Module, layer_idx: int, device: torch.device) -> nn.Module:
        """Load one shared layer onto the preview device for the layer-major sweep."""
        name = f"model.language_model.layers.{layer_idx}"
        layer = self.load_decoder_if_not_exist(model, name, layer_idx)
        if layer.input_layernorm.weight.device != device:  # pragma: no cover - defensive
            layer = layer.to(device)
        return layer

    def _mtp_layer_ids(self, text_config) -> List[int]:
        count = nextn_layer_count(text_config)
        return [
            text_config.num_hidden_layers + offset
            for offset in range(count)
            if self._checkpoint_has_layer(text_config.num_hidden_layers + offset)
        ]

    def _checkpoint_has_layer(self, idx: int) -> bool:
        if not os.path.isdir(getattr(self, "model_path", "")):
            return False
        prefix = f"model.language_model.layers.{idx}."
        try:
            return any(key.startswith(prefix) for key in self.get_weight_map())
        except Exception as err:  # pylint: disable=broad-except
            get_logger().debug("Skip MTP layer %s: %s", idx, err)
            return False

    def _mtp_hidden(self, model, block, hidden_states, inputs):
        """Shift tokens, then project rotated embed and hidden halves into the MTP layer."""
        input_ids = _calibration_input_ids(inputs)
        if input_ids is None:
            raise InvalidModelError(
                "MTP needs input_ids from the calibration sample.",
                action="Pass input_ids in the calibration batch.",
            )
        device = block.input_layernorm.weight.device
        hidden_states = hidden_states.to(device)
        moved = []
        for module in (
            model.model.language_model.norm,
            model.lm_head,
        ):
            origin = next(module.parameters()).device
            module.to(device)
            moved.append((module, origin))
        try:
            # Only the final token is missing from the shifted calibration text.
            logits = model.lm_head(model.model.language_model.norm(hidden_states[:, -1:, :]))
            shifted = _remove_zero_and_shift(input_ids).to(device)
            shifted = shifted.clone()
            shifted[:, -1] = logits[:, -1, :].argmax(dim=-1)
            token_hidden = block.enorm(block.embed_tokens(shifted))
            state_hidden = block.hnorm(hidden_states)
            return block.eh_proj(torch.cat((token_hidden, state_hidden), dim=-1))
        finally:
            for module, origin in moved:
                module.to(origin)

    def _load_mtp_weights_from_main_checkpoint(self, decoder: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
        # Match GLM5.3: always replace MTP embedding/head with the main checkpoint weights.
        # MTP applies its own rotation, so do not copy the already transformed live model.
        for target, source in _MTP_SHARED_WEIGHTS.items():
            key = f"{target}.weight"
            shared = self.get_state_dict(decoder.get_submodule(target), prefix=source)
            if "weight" not in shared:
                raise InvalidModelError(
                    f"Missing main checkpoint weight {source}.weight required for MTP {key}.",
                    action="Check the GLM-5.4 safetensors index and weight shards.",
                )
            state_dict[key] = shared["weight"]

    def _get_vision_config(self):
        vision = getattr(self.config, "vision_config", None)
        if isinstance(vision, dict):
            return SimpleNamespace(**vision)
        return vision

    def _attach_visual_module(self, model: nn.Module) -> None:
        if not self._has_visual_module():
            return
        vision_config = self._get_vision_config()
        if vision_config is not None:
            visual_path = VISUAL_PREFIX.removesuffix(".")
            visual = VisionModel(vision_config)
            state_dict = self.get_state_dict(visual, prefix=visual_path)
            missing_keys = [VISUAL_PREFIX + name for name in visual.state_dict() if name not in state_dict]
            if missing_keys:
                raise InvalidModelError(f"Missing GLM-5.4 vision weights: {', '.join(missing_keys)}.")
            visual.load_state_dict(state_dict)
            self._convert_loaded_fp8(visual, state_dict, visual_path)
            visual.eval()
            model.model.visual = visual
            get_logger().info("Loaded GLM-5.4 vision tower with %s tensors.", len(state_dict))
            return
        visual_state = self._read_visual_state()
        if not visual_state:
            return
        scales = prepare_visual_fp8_weights(visual_state)
        visual = nn.Module()
        for key in sorted(visual_state):
            parts = key.removeprefix(VISUAL_PREFIX).split(".")
            parent = visual
            for part in parts[:-1]:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            parent.register_parameter(parts[-1], nn.Parameter(visual_state[key], requires_grad=False))
        self._convert_fp8_projections(visual, scales)
        model.model.visual = visual
        get_logger().info("Attached %s vision tensors as FLOAT weights.", len(visual_state))

    @lru_cache(maxsize=1)
    def _has_visual_module(self) -> bool:
        if os.path.isfile(os.path.join(self.model_path, _WEIGHT_INDEX)):
            if any(key.startswith(VISUAL_PREFIX) for key in self.get_weight_map()):
                return True
        # An incomplete index must still reach the strict vision weight check.
        return checkpoint.has_visual_weights(self.model_path)

    def _read_visual_state(self) -> Dict[str, torch.Tensor]:
        return checkpoint.read_visual_state(self.model_path)


def _hidden_and_topk(outputs):
    if torch.is_tensor(outputs):
        return outputs, None
    if not isinstance(outputs, tuple) or not outputs or not torch.is_tensor(outputs[0]):
        raise InvalidModelError(
            "GLM-5.4 decoder did not return a hidden state.",
            action="The layer forward must return the residual-stream hidden state.",
        )
    topk = None
    if len(outputs) > 1 and torch.is_tensor(outputs[1]) and not outputs[1].is_floating_point():
        topk = outputs[1]
    return outputs[0], topk
