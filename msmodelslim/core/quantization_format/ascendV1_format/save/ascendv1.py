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

# pylint: disable=too-many-lines

import os
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List, Literal, Annotated, Callable
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import Field, BaseModel, AfterValidator
from torch import nn

from msmodelslim import logger
import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.quantization_schema.activation import FakeQuantActivationPerTensor
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.model import IModel
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor
from msmodelslim.utils.distributed import DistHelper
from msmodelslim.utils.exception import ToDoError, SchemaValidateError
from msmodelslim.utils.logging import logger_setter
from msmodelslim.utils.security import safe_copy_file, get_write_directory
from msmodelslim.utils.security import json_safe_load, json_safe_dump
from msmodelslim.utils.validation.pydantic import in_range
from .interface import AscendV1SaveInterface, AscendV1GlobalModelDtypeInterface
from .saver import AutoSaverProcessor, AutoSaverBaseConfig, _convert_hookir_to_wrapper
from .utils.deqscale import deqscale2int64_by_dtype
from .utils.json import JsonWriter
from .utils.pack import (
    w4a8_pack_int4,
    process_scale,
    pack_fp4_to_uint8,
    pack_hif4_weight_to_uint8,
    pack_hif4_scale_to_fp32,
)
from .utils.safetensors import SafetensorsWriter, BufferedSafetensorsWriter


def copy_files(input_path, output_path):
    """
    复制模型配置文件
    @param input_path: 源目录
    @param output_path: 目标目录

    """
    for file in os.listdir(input_path):
        if not any((file.endswith(subfix) for subfix in ['.json', '.py', '.txt', '.jinja'])):
            continue

        if any((file.endswith(subfix) for subfix in ['index.json'])):
            continue
        if file == ASCENDV1_DESC_JSON_NAME:
            continue

        ori_file = os.path.join(input_path, file)
        dest_file = os.path.join(output_path, file)
        safe_copy_file(src_path=ori_file, dest_path=dest_file)
        os.chmod(dest_file, int("600", 8))


def remove_quantization_config(output_path):
    """
    从config.json文件中移除quantization_config字段（包括顶层和text_config中的）
    @param output_path: 目标目录
    """
    config_file = os.path.join(output_path, "config.json")

    if not os.path.exists(config_file):
        return

    try:
        config_data = json_safe_load(config_file, check_user_stat=True)

        removed = False
        if 'quantization_config' in config_data:
            del config_data['quantization_config']
            removed = True
        if 'text_config' in config_data and isinstance(config_data['text_config'], dict):
            if 'quantization_config' in config_data['text_config']:
                del config_data['text_config']['quantization_config']
                removed = True

        if removed:
            json_safe_dump(config_data, config_file, indent=2, check_user_stat=True)
    except Exception:
        logger.warning("Failed to remove quantization_config in config.json!")


class AscendV1Config(AutoSaverBaseConfig):
    """
    ascendV1 量化模型保存器配置。该配置用于配置ascendV1量化模型保存器。

    该配置包含以下字段：
        - type: 量化模型保存器类型，固定为"ascendv1_saver"
        - save_directory: 量化模型保存目录，默认为"."
        - part_file_size: 量化模型权重文件大小，默认为4，单位为GB，若part_file_size为0，则不进行分文件保存
        - ext: 扩展配置，用于配置量化模型保存器的扩展功能

    Notes:

    在ascendV1格式中，标准导出件包括：
        - 量化模型描述文件，使用json格式描述量化模型
        - 量化模型权重文件，使用safetensors格式保存量化模型权重（可能包含多个）
        - safetensors index文件，使用json格式保存safetensors文件的索引（可选）

    量化模型描述文件中，包含以下字段：
        - 量化模型权重键值对，键为权重名称，值为权重所属的量化类型
            example:
            {
                "model.layers.0.self_attn.q_proj.weight": "W8A8",
                "model.layers.0.self_attn.q_proj.input_scale": "W8A8",
                "model.layers.0.self_attn.q_proj.input_offset": "W8A8",
                "model.layers.0.self_attn.q_proj.deq_scale": "W8A8",
                "model.layers.0.self_attn.q_proj.quant_bias": "W8A8",
            }

            该例子中表明了model.layers.0.self_attn.q_proj所代表的nn.Linear被量化为W8A8类型，
            该类型由5个参数完全描述。

    量化模型权重文件以safetensors格式保存权重参数。考虑到文件大小的限制，可能会存在多个权重文件，
    此时则会生成safetensors index文件，用于记录各个权重所处的safetensors文件。

    """

    def set_save_directory(self, save_directory: str):
        self.save_directory = str(save_directory)

    type: Literal['ascendv1_saver'] = "ascendv1_saver"
    save_directory: str = Field(default=".", exclude=True)
    part_file_size: Annotated[int, AfterValidator(in_range(min_val=0))] = 4
    ext: Dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)


class QuaRotOptionalScopeInfo(BaseModel):
    rotation_map: Dict[str, str] = Field(default_factory=dict)


def _w4a8_mxfp_uint8(tensor: torch.Tensor) -> torch.Tensor:
    """vLLM 用 uint8 参数 copy_ 加载 W4A8_MXFP，int8 / E8M0 只换视图，字节不变。"""
    if tensor.dtype in (torch.int8, torch.float8_e8m0fnu):
        return tensor.detach().view(torch.uint8)
    return tensor


ASCENDV1_DESC_JSON_NAME = "quant_model_description.json"
ASCENDV1_SAFETENSORS_NAME = "quant_model_weights.safetensors"
# Rank/worker records. A tensor name cannot have an empty final component.
WEIGHT_GROUP_SIZES_KEY = "weight_group_sizes."
DTYPE_PREFIX_MAP = {}
for _dtype in QDType:
    if _dtype == QDType.PLACEHOLDER:
        continue
    if _dtype == QDType.FP8_E4M3:
        DTYPE_PREFIX_MAP[_dtype] = "FP8"
    else:
        DTYPE_PREFIX_MAP[_dtype] = _dtype.value.upper()

SCOPE_MAP = {}
for _scope in QScope:
    if _scope == QScope.PLACEHOLDER:
        continue
    SCOPE_MAP[_scope] = _scope.value.upper()
KV_BRANCH_LETTER = {"key_states_quantizer": "K", "value_states_quantizer": "V"}


def _kv_branch(name):
    if "key_states" in name or name == "fa_k":
        return "K"
    if "value_states" in name or name == "fa_v":
        return "V"
    return None


def merge_weight_group_sizes(
    group_sizes: Dict[str, int],
    records: object,
    source: str,
    action: str,
    *,
    include: Optional[Callable[[str], bool]] = None,
) -> None:
    """Validate one rank or stage's records and merge the selected weights."""
    if not isinstance(records, dict):
        raise SchemaValidateError(
            f"Invalid {source} weight group sizes: expected a mapping",
            action=action,
        )
    for prefix, size in records.items():
        if include is not None and not include(prefix):
            continue
        if not isinstance(prefix, str) or not prefix or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise SchemaValidateError(
                f"Invalid {source} weight group size for {prefix!r}: expected a module name and a non-negative integer",
                action=action,
            )
        if group_sizes.setdefault(prefix, size) != size:
            raise SchemaValidateError(f"Conflicting {source} weight group size: {prefix}", action=action)


def add_weight_group_size_fields(group_sizes: Dict[str, int], description: Dict[str, Any]) -> Dict[str, Any]:
    """Add group sizes to the final description, keeping existing tensor order."""
    sizes = set(group_sizes.values())
    if len(sizes) == 1:
        description["group_size"] = sizes.pop()
        return description
    fields: Dict[str, int] = {}
    for prefix, size in group_sizes.items():
        key = f"{prefix}.group_size"
        if isinstance(description.get(key), str):
            raise SchemaValidateError(f"Cannot export mixed group sizes: {key!r} is already used by a tensor")
        fields[key] = size
    if not fields:
        return description

    last_tensor_keys: Dict[str, str] = {}
    for key, value in description.items():
        prefix, _, field = key.rpartition(".")
        group_key = f"{prefix}.group_size"
        if group_key in fields and isinstance(value, str) and field != "quant_type":
            last_tensor_keys[group_key] = key
    fields_after = {key: group_key for group_key, key in last_tensor_keys.items()}

    ordered: Dict[str, Any] = {}
    for key, value in description.items():
        if key not in fields:
            ordered[key] = value
        group_key = fields_after.get(key)
        if group_key is not None:
            ordered[group_key] = fields[group_key]
    ordered.update(fields)
    return ordered


def _as_e4m3_tensor(codebook: torch.Tensor) -> torch.Tensor:
    """码本按字节视图转 E4M3（规范要求交付 dtype 为 FP8 E4M3FN）。

    IR 内部以 uint8 保存位码，落盘须用视图而非数值转换，否则会改掉位模式。
    """
    if codebook.dtype == torch.float8_e4m3fn:
        return codebook
    return codebook.to(torch.uint8).view(torch.float8_e4m3fn)


def _w2a8_out_dim_scale(scale: torch.Tensor) -> torch.Tensor:
    """W2A8 行尺度 -> U64：低 32 位存 FP32 位模式，低 13 位清零，高 32 位为 0。

    规范要求该 FP32 位模式的低 13 位为零（等效 10 位尾数），推理侧会直接校验并
    拒绝不符合的权重，因此这里显式截断而不是依赖下游。
    """
    bits = scale.detach().reshape(-1).to(torch.float32).cpu().numpy()
    bits = bits.view(np.uint32) & np.uint32(0xFFFFE000)
    return torch.from_numpy(bits.astype(np.uint64))


@QABCRegistry.register(dispatch_key=AscendV1Config, abc_class=AutoSessionProcessor)
@logger_setter(prefix='msmodelslim.saver.ascend_v1')  # 4-level: msmodelslim.app.quant.llm_quant
class AscendV1Saver(AutoSaverProcessor):
    """
    ascendV1 量化模型保存器。该保存器将量化模型保存为AscendV1格式。

    关于该格式的更多信息，请参考 AscendV1Config 中的说明。
    """

    # W4A8_DYNAMIC is hidden（不加入列表，混合时不作为 model_quant_type）。
    # 比特位数越低优先级越高（列表中越靠后 index 越大，混合时越优先被记录）。
    # 同比特内：W8A8 优先于 W8A8_DYNAMIC、W8A8_MIX，与 V0 一致。
    QUANT_TYPE_PRIORITY = [
        'FLOAT',
        'W16A16S',
        'W8A16',  # 高比特 → 低优先级
        'W8A8_DYNAMIC',
        'W8A8_MIX',
        'W8A8',  # 8w8a，W8A8 优先于 W8A8_DYNAMIC/W8A8_MIX
        'WFP8AFP8_DYNAMIC',
        'W8A8_MXFP8',  # 8-bit 浮点量化
        'W4A8_MXFP',  # 4w 浮点量化
        'W4A8_HIFP4_MXFP8',
        'W4A4_DYNAMIC',  # 4w4a → 高优先级
        'W4A4_MXFP4',
        'W4A4_MXFP4_DUALSCALE',
        'W4A4_MXFP4_SVD',
        'W4A4_HIFP4',
        'W4A4_MXFP4_PRQUANT',
        'W2A8',  # 2bit 码本权重（VPTQ），最低比特 → 最高优先级
    ]

    def __init__(self, model: nn.Module, config: AscendV1Config, adapter: object, **kwargs: Dict[str, Any]):
        super().__init__(model, config, adapter, **kwargs)
        self.json_append = dict()
        self.metadata = dict()
        self.json_optional_infos: Dict[str, BaseModel] = dict()
        self.save_directory = self.get_rank_save_directory() if dist.is_initialized() else config.save_directory
        self.optional_save_directory = os.path.join(config.save_directory, "optional")
        self.json_writer = JsonWriter(self.save_directory, ASCENDV1_DESC_JSON_NAME)
        self.safetensors_writer = self.get_safetensors_writer(config)
        self.dist_helper: Optional[DistHelper] = None
        self.shared_modules_slice: Optional[List[str]] = None
        self.quarot_info: Optional[qir.QuarotOnlineRotationInfo] = None
        self.desc_quant = None
        self.fa_quant_states = {}
        self._per_layer_kv_schemes: Dict[str, Dict[str, tuple]] = {}

        self.version = "1.0.0"
        self.model_quant_type = "Unknown"
        self.group_size = 0
        # If global torch dtype is bfloat16, convert deq_scale to int64.
        self._global_torch_dtype_is_bf16 = self._resolve_is_bf16_from_adapter(adapter)
        self.desc_quant: str = ''
        self._desc_transform = None

    def support_distributed(self) -> bool:
        return True

    def post_run(self) -> None:
        _convert_hookir_to_wrapper(self.model)
        for name, sub_module in self.model.named_modules(memo=self.processed_modules):
            self._process_module_maybe_wrapper_ir(name, sub_module)

        self.validate_attention_layer_types(self.fa_quant_states, self._per_layer_kv_schemes)
        self.update_global_kv_quant_type()

        for key, val in self.json_append.items():
            self.json_writer.write(key, val)

        # 注意: FA 分支状态(fa_layer_states/*)不在此落盘。
        # record_fa_layer_states 只在 DistributedAscendV1Saver.post_run 中调用(紧随 merge_ranks,
        # 内部 key 会被 _read_merged_metadata 消费清理)。普通 AscendV1Saver 无 merge 阶段,
        # 若在此落盘会在单卡/未转分布式配置的场景残留内部 key。

        if self.quarot_info is not None:
            self.metadata['quarot'] = self.quarot_info.get_quarot_save_info()

        self.json_writer.write("version", self.version)
        self.json_writer.write("model_quant_type", self.model_quant_type)
        self.json_writer.write("metadata", self.metadata)
        self.json_writer.write("group_size", self.group_size)
        self.json_writer.write(
            "optional",
            {scope: scope_info.model_dump(mode='json') for scope, scope_info in self.json_optional_infos.items()},
        )

        # Convert reads the partition's original records after the final description is written.
        partition = self.json_writer.value_map
        if WEIGHT_GROUP_SIZES_KEY in partition:
            description = partition.copy()
            sizes = description.pop(WEIGHT_GROUP_SIZES_KEY)
            self.json_writer.value_map = add_weight_group_size_fields(sizes, description)
        try:
            self.json_writer.close()
        finally:
            self.json_writer.value_map = partition
        self.safetensors_writer.close()

        if not isinstance(self.adapter, IModel):
            raise ToDoError('Model Adapter does NOT has attr model_path', action='Please implement IModel for saving')
        copy_files(self.adapter.model_path, self.config.save_directory)
        remove_quantization_config(self.config.save_directory)

        if isinstance(self.adapter, AscendV1SaveInterface):
            self.adapter.ascendv1_save_postprocess(self.model, self.config.save_directory)
        self._apply_prquant_expanded_config()

    def _apply_prquant_expanded_config(self) -> None:
        """Update the intermediate widths in the exported model configuration."""
        dimensions = getattr(self.model, "_prquant_expanded_dims", None)
        if not dimensions:
            return

        save_directory = self.config.save_directory
        config_path = os.path.join(save_directory, "config.json")
        config = json_safe_load(config_path, check_user_stat=True)
        if not isinstance(config, dict):
            raise SchemaValidateError("PRQuant expanded export requires a JSON object in config.json.")

        updates = {}
        for key, (original_width, expanded_width) in dimensions.items():
            if key not in ("intermediate_size", "moe_intermediate_size"):
                raise SchemaValidateError(f"Unsupported PRQuant expanded configuration field: {key!r}.")
            current_width = config.get(key)
            if (
                not isinstance(current_width, int)
                or isinstance(current_width, bool)
                or current_width not in (original_width, expanded_width)
            ):
                raise SchemaValidateError(
                    f"PRQuant expanded export expected {key}={original_width} or {expanded_width} in config.json, "
                    f"but found {current_width!r}."
                )
            if current_width != expanded_width:
                updates[key] = expanded_width

        if not updates:
            return

        config.update(updates)
        with tempfile.NamedTemporaryFile(
            dir=save_directory,
            prefix=".prquant-config-",
            suffix=".json",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
        try:
            json_safe_dump(config, str(temporary_path), indent=2, check_user_stat=True)
            os.replace(temporary_path, config_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def get_safetensors_writer(self, config: AscendV1Config) -> SafetensorsWriter:
        if config.part_file_size > 0:
            return BufferedSafetensorsWriter(
                logger=logger,
                max_gb_size=config.part_file_size,
                save_directory=self.save_directory,
                save_prefix=ASCENDV1_SAFETENSORS_NAME.removesuffix('.safetensors'),
            )
        else:
            return SafetensorsWriter(
                logger=logger,
                file_path=os.path.join(self.save_directory, ASCENDV1_SAFETENSORS_NAME),
            )

    def get_rank_save_directory(self) -> str:
        return os.path.join(self.config.save_directory, f"rank_{dist.get_rank()}")

    def merge_ranks(self) -> None:
        raise ToDoError(
            'AscendV1Saver does not implement merge_ranks',
            action='Please use AscendV1DistributedSaver for distributed saving',
        )

    def _resolve_is_bf16_from_adapter(self, adapter: object) -> bool:
        """从 adapter 的 AscendV1GlobalModelDtypeInterface 或 config 解析原始模型是否为 bfloat16，用于 deq_scale 是否转 int64。"""
        if isinstance(adapter, AscendV1GlobalModelDtypeInterface):
            try:
                return adapter.get_global_model_torch_dtype() == torch.bfloat16
            except Exception as e:
                logger.warning(
                    "Failed to resolve torch_dtype from adapter %s, falling back to config. Error: %s",
                    type(adapter).__name__,
                    e,
                )
        logger.warning("Can not resolve torch_dtype from model config, using False as default.")
        return False

    def write_tensor(self, prefix: str, desc: str, tensor: torch.Tensor):
        if self._desc_transform is not None:
            desc = self._desc_transform(desc)
        self.json_writer.write(prefix, desc)
        self.safetensors_writer.write(prefix, tensor)

    def write_quantized_weight(self, name: str, desc: str, tensor: torch.Tensor, group_size: int) -> None:
        """Write a weight and record its group size under the owning module."""
        group_size_type = type(group_size)
        if group_size_type is not int or group_size < 0:
            raise SchemaValidateError('Weight group size must be a non-negative integer')
        prefix = name.rpartition(".")[0]
        sizes = self.json_writer.value_map.setdefault(WEIGHT_GROUP_SIZES_KEY, {})
        if prefix and sizes.get(prefix, group_size) != group_size:
            raise SchemaValidateError(f'Conflicting weight group size: {prefix}')
        self.write_tensor(name, desc, tensor)
        if prefix:
            sizes[prefix] = group_size
        if group_size:
            self.group_size = group_size

    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        self.update_quant_type("W8A8")

        with torch.device(module.weight.device):
            input_scale, input_offset = module.input_scale, module.input_offset
            input_scale = input_scale.unsqueeze(0) if input_scale.ndim == 0 else input_scale
            input_offset = input_offset.unsqueeze(0) if input_offset.ndim == 0 else input_offset
            weight_scale = module.weight_scale
            quant_weight = module.weight
            deq_scale = input_scale * weight_scale
            deq_scale = deq_scale.squeeze(1) if deq_scale.ndim > 1 else deq_scale
            fp_weight_bias = module.bias if module.bias is not None else torch.zeros(module.weight.shape[0])
            fp_weight_bias = fp_weight_bias.unsqueeze(1) if deq_scale.ndim > 1 else fp_weight_bias
            correction = quant_weight.to(torch.float32).sum(dim=1) * input_offset.to(torch.float32)
            correction = correction.unsqueeze(1) if deq_scale.ndim > 1 else correction
            quant_bias = torch.round(fp_weight_bias / deq_scale - correction).to(torch.int32)
            deq_scale_to_write = deqscale2int64_by_dtype(deq_scale.to(torch.float32), self._global_torch_dtype_is_bf16)
            self.write_quantized_weight(prefix + ".weight", "W8A8", quant_weight.to(torch.int8), 0)
            self.write_tensor(prefix + ".quant_bias", "W8A8", quant_bias.to(torch.int32))
            self.write_tensor(prefix + ".input_scale", "W8A8", input_scale.to(torch.float32))
            self.write_tensor(prefix + ".input_offset", "W8A8", input_offset.to(torch.float32))
            self.write_tensor(prefix + ".deq_scale", "W8A8", deq_scale_to_write)
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a16_static_per_channel(self, prefix: str, module: qir.W8A16StaticPerChannelFakeQuantLinear):
        self.update_quant_type("W8A16")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1) if module.weight_scale.ndim == 1 else module.weight_scale
            weight_offset = (
                module.weight_offset.unsqueeze(-1) if module.weight_offset.ndim == 1 else module.weight_offset
            )
            self.write_quantized_weight(prefix + ".weight", "W8A16", module.weight.to(torch.int8), 0)
            self.write_tensor(prefix + ".weight_scale", "W8A16", weight_scale.to(torch.float32))
            self.write_tensor(prefix + ".weight_offset", "W8A16", weight_offset.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a16_static_per_group(self, prefix: str, module: qir.W8A16StaticPerGroupFakeQuantLinear):
        self.update_quant_type("W8A16")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1) if module.weight_scale.ndim == 1 else module.weight_scale
            weight_offset = (
                module.weight_offset.unsqueeze(-1) if module.weight_offset.ndim == 1 else module.weight_offset
            )
            self.write_quantized_weight(prefix + ".weight", "W8A16", module.weight.to(torch.int8), module.group_size)
            self.write_tensor(prefix + ".weight_scale", "W8A16", weight_scale.to(torch.float32))
            self.write_tensor(prefix + ".weight_offset", "W8A16", weight_offset.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear):
        self.update_quant_type("W8A8_DYNAMIC")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1)
            self.write_quantized_weight(prefix + ".weight", "W8A8_DYNAMIC", module.weight.to(torch.int8), 0)
            self.write_tensor(prefix + ".weight_scale", "W8A8_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(
                prefix + ".weight_offset", "W8A8_DYNAMIC", torch.zeros_like(weight_scale).to(torch.float32)
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a8_pd_mix(self, prefix: str, module: qir.W8A8PDMixFakeQuantLinear):
        self.update_quant_type("W8A8_MIX")

        with torch.device(module.weight.device):
            input_scale, input_offset = module.input_scale, module.input_offset
            input_scale = input_scale.unsqueeze(0) if input_scale.ndim == 0 else input_scale
            input_offset = input_offset.unsqueeze(0) if input_offset.ndim == 0 else input_offset
            weight_scale = module.weight_scale
            quant_weight = module.weight
            deq_scale = input_scale * weight_scale
            deq_scale = deq_scale.squeeze(1) if deq_scale.ndim > 1 else deq_scale
            fp_weight_bias = module.bias if module.bias is not None else torch.zeros(module.weight.shape[0])
            fp_weight_bias = fp_weight_bias.unsqueeze(1) if deq_scale.ndim > 1 else fp_weight_bias
            correction = quant_weight.to(torch.float32).sum(dim=1) * input_offset.to(torch.float32)
            correction = correction.unsqueeze(1) if deq_scale.ndim > 1 else correction
            quant_bias = torch.round(fp_weight_bias / deq_scale - correction).to(torch.int32)
            deq_scale_to_write = deqscale2int64_by_dtype(deq_scale.to(torch.float32), self._global_torch_dtype_is_bf16)
            self.write_quantized_weight(prefix + ".weight", "W8A8_MIX", quant_weight.to(torch.int8), 0)
            self.write_tensor(prefix + ".quant_bias", "W8A8_MIX", quant_bias.to(torch.int32))
            self.write_tensor(prefix + ".input_scale", "W8A8_MIX", input_scale.to(torch.float32))
            self.write_tensor(prefix + ".input_offset", "W8A8_MIX", input_offset.to(torch.float32))
            self.write_tensor(prefix + ".deq_scale", "W8A8_MIX", deq_scale_to_write)

            weight_scale = weight_scale.unsqueeze(-1)
            self.write_tensor(prefix + ".weight_scale", "W8A8_MIX", weight_scale.to(torch.float32))
            self.write_tensor(prefix + ".weight_offset", "W8A8_MIX", torch.zeros_like(weight_scale).to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a8_dynamic_per_group(self, prefix: str, module: qir.W8A8DynamicPerGroupFakeQuantLinear):
        self.update_quant_type("W8A8_DYNAMIC")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale
            self.write_quantized_weight(
                prefix + ".weight", "W8A8_DYNAMIC", module.weight.to(torch.int8), module.group_size
            )
            self.write_tensor(prefix + ".weight_scale", "W8A8_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(
                prefix + ".weight_offset", "W8A8_DYNAMIC", torch.zeros_like(weight_scale).to(torch.float32)
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_wfp8afp8_dynamic_per_channel(self, prefix: str, module: qir.WFP8AFP8DynamicPerChannelFakeQuantLinear):
        self.update_quant_type("WFP8AFP8_DYNAMIC")
        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1)
            self.write_quantized_weight(
                prefix + ".weight", "WFP8AFP8_DYNAMIC", module.weight.cpu().to(torch.float8_e4m3fn), 0
            )
            self.write_tensor(prefix + ".weight_scale", "WFP8AFP8_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(
                prefix + ".weight_offset", "WFP8AFP8_DYNAMIC", torch.zeros_like(weight_scale).to(torch.float32)
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w8a8_mx_dynamic_per_block(self, prefix: str, module: qir.W8A8MXDynamicPerBlockFakeQuantLinear):
        self.update_quant_type("W8A8_MXFP8")

        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            self.write_quantized_weight(
                prefix + ".weight", "W8A8_MXFP8", module.weight.cpu().to(torch.float8_e4m3fn), module.group_size
            )
            self.write_tensor(
                prefix + ".weight_scale",
                "W8A8_MXFP8",
                (weight_scale.squeeze(dim=module.w_axes) + 127).to(torch.uint8),
                # +127 是对 weight_scale 进行偏移处理，使其从-127~128偏移到0~255，正好覆盖torch_uint8的取值范围
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a8_dynamic(self, prefix: str, module: qir.W4A8DynamicFakeQuantLinear):
        self.update_quant_type("W4A8_DYNAMIC")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1)
            weight = module.weight.to(torch.float32)
            deq_weight = weight.T * module.weight_scale
            scale_bias = process_scale(prefix, deq_weight.T, 16)
            self.write_quantized_weight(
                prefix + ".weight", "W4A8_DYNAMIC", w4a8_pack_int4(module.weight.cpu().to(torch.int8)), 0
            )
            self.write_tensor(prefix + ".weight_scale", "W4A8_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(
                prefix + ".weight_offset", "W4A8_DYNAMIC", torch.zeros_like(weight_scale).to(torch.float32)
            )
            self.write_tensor(prefix + '.scale_bias', "W4A8_DYNAMIC", scale_bias.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a4_dynamic_per_channel(self, prefix: str, module: qir.W4A4DynamicPerChannelFakeQuantLinear):
        self.update_quant_type("W4A4_DYNAMIC")

        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1)
            weight_offset = module.weight_offset.unsqueeze(-1)
            self.write_quantized_weight(prefix + ".weight", "W4A4_DYNAMIC", module.weight.to(torch.int8), 0)
            self.write_tensor(prefix + ".weight_scale", "W4A4_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(prefix + ".weight_offset", "W4A4_DYNAMIC", weight_offset.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a4_dynamic_per_group(self, prefix: str, module: qir.W4A4DynamicPerGroupFakeQuantLinear):
        self.update_quant_type("W4A4_DYNAMIC")

        with torch.device(module.weight.device):
            self.write_quantized_weight(
                prefix + ".weight", "W4A4_DYNAMIC", module.weight.to(torch.int8), module.group_size
            )
            self.write_tensor(prefix + ".weight_scale", "W4A4_DYNAMIC", module.weight_scale.to(torch.float32))
            self.write_tensor(prefix + ".weight_offset", "W4A4_DYNAMIC", module.weight_offset.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a4_mx_dynamic_per_block(self, prefix: str, module: qir.W4A4MXDynamicPerBlockFakeQuantLinear):
        self.update_quant_type("W4A4_MXFP4")

        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            self.write_quantized_weight(
                prefix + ".weight", "W4A4_MXFP4", pack_fp4_to_uint8(module.weight.cpu()), module.group_size
            )
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A4_MXFP4",
                (weight_scale.squeeze(dim=module.w_axes) + 127).to(torch.uint8),
                # +127 是对 weight_scale 进行偏移处理，使其从-127~128偏移到0~255，正好覆盖torch_uint8的取值范围
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a4_mx_dynamic_dual_scale(self, prefix: str, module: qir.W4A4MXDynamicDualScaleFakeQuantLinear):
        self.update_quant_type("W4A4_MXFP4_DUALSCALE")

        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            weight_dual_scale = module.weight_dual_scale
            self.write_quantized_weight(
                prefix + ".weight", "W4A4_MXFP4_DUALSCALE", pack_fp4_to_uint8(module.weight.cpu()), module.group_size
            )
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A4_MXFP4_DUALSCALE",
                (weight_scale.squeeze(dim=module.w_axes) + 127).cpu().to(torch.uint8),
                # +127 是对 weight_scale 进行偏移处理，使其从-127~128偏移到0~255，正好覆盖torch_uint8的取值范围
            )
            self.write_tensor(
                prefix + ".weight_dual_scale", "W4A4_MXFP4_DUALSCALE", weight_dual_scale.cpu().to(torch.float32)
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "W4A4_MXFP4_DUALSCALE", module.bias.to(torch.float32))

    def on_w4a8_mx_dynamic_per_block(self, prefix: str, module: qir.W4A8MXDynamicPerBlockFakeQuantLinear):
        self.update_quant_type("W4A8_MXFP")

        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            self.write_quantized_weight(
                prefix + ".weight", "W4A8_MXFP", pack_fp4_to_uint8(module.weight.cpu()), module.group_size
            )
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A8_MXFP",
                (weight_scale.squeeze(dim=module.w_axes) + 127).to(torch.uint8),
                # +127 是对 weight_scale 进行偏移处理，使其从-127~128偏移到0~255，正好覆盖torch_uint8的取值范围
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w2a8_vptq(self, prefix: str, module: qir.W2A8VptqFakeQuantLinear):
        """W2A8：VPTQ 2bit 码本权重落盘。

        desc 协议（每个被量化的 Linear 写 3 个 weight 相关键，bias 单独标 FLOAT）：
            {prefix}.packed_indices  uint8   [O//tile_out, I//16, 16, n_b]   4bit 码字索引，2 个/字节
                                             （默认 32×32: [O//32, I//16, 16, 8]；n_b = tile_out//(2V)）
            {prefix}.codebooks       F8_E4M3 [O//tile_out, I//tile_in, K, V] E4M3 位码（tile 共享码本）
                                             （默认 32×32: [O//32, I//32, K, V]）
            {prefix}.out_dim_scale   uint64  [O]                             行尺度 s_v
        重建：W[o, i] = out_dim_scale[o] * codebook[i//tile_in, o//tile_out][k(o,i), v]
              其中 k 取自 packed_indices，v = o % V，V 固定为 2。
        码本与索引的 tile 口径可在加载侧由形状推断：
            tile_in = I // nt, tile_out = O // Tb, K = codebook.shape[-2]（tile_out 自适应到 16/8/4 时同样成立）。

        AscendV1 描述里没有 perm 字段，索引/码本按当前列序直接落盘，
        加载侧按恒等置换还原（量化侧默认 output.perm: identity）。

        激活口径固定为 ``mxfp8/per_block``，不落盘：描述文件里没有承载激活 scheme
        的字段，``W2A8`` 这个 label 对应的部署语义只有一种。

        注：这里**不写** group_size。码本的 tile 口径由 packed_indices/codebooks
        的形状推断，无需落字段。
        """
        self.update_quant_type("W2A8")

        with torch.device(module.weight_index.device):
            self.write_tensor(prefix + ".packed_indices", "W2A8", module.weight_index.data.cpu())
            self.write_tensor(prefix + ".codebooks", "W2A8", _as_e4m3_tensor(module.weight_codebook.data.cpu()))
            self.write_tensor(prefix + ".out_dim_scale", "W2A8", _w2a8_out_dim_scale(module.weight_scale.data))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.data.to(torch.float32).cpu())

    def on_packed_w4a8_mx_dynamic_per_block(self, prefix: str, module: qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear):
        """已打包字节按 checkpoint 叶子名落盘，描述符为 W4A8_MXFP。"""
        desc = "W4A8_MXFP"
        # A checkpoint tensor named group_size is passthrough data. The format defines the MX block size.
        group_size = QDType.MXFP4.mx_finfo.block_size
        self.update_quant_type(desc)
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            # Split passthrough nodes use the full tensor name as their prefix.
            tensor = _w4a8_mxfp_uint8(param)
            if name.rpartition(".")[2] in ("weight", "weight_packed"):
                self.write_quantized_weight(name, desc, tensor, group_size)
            else:
                self.write_tensor(name, desc, tensor)
        # A scale-only split still carries the legacy file-level MXFP group size.
        self.group_size = group_size

    def on_w4a8_hif4_mxfp8_dynamic_per_block(self, prefix: str, module: qir.W4A8HiFxMXDynamicPerBlockFakeQuantLinear):
        self.update_quant_type("W4A8_HIFP4_MXFP8")

        with torch.device(module.weight.device):
            self.write_quantized_weight(
                prefix + ".weight",
                "W4A8_HIFP4_MXFP8",
                pack_hif4_weight_to_uint8(module.weight.cpu()),
                QDType.HiF4.hifx_finfo.block_size,
            )

            self.write_tensor(
                prefix + ".weight_scale",
                "W4A8_HIFP4_MXFP8",
                (
                    pack_hif4_scale_to_fp32(
                        module.weight_scale_factor.cpu(), module.weight_scale_lv2.cpu(), module.weight_scale_lv3.cpu()
                    )
                ),
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_w4a4_hif4_dynamic_per_block(self, prefix: str, module: qir.W4A4Hif4DynamicPerBlockFakeQuantLinear):
        self.update_quant_type("W4A4_HIFP4")
        with torch.device(module.weight.device):
            self.write_quantized_weight(
                prefix + ".weight",
                "W4A4_HIFP4",
                pack_hif4_weight_to_uint8(module.weight.cpu()),
                QDType.HiF4.hifx_finfo.block_size,
            )
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A4_HIFP4",
                (
                    pack_hif4_scale_to_fp32(
                        module.weight_scale_factor.cpu(), module.weight_scale_lv2.cpu(), module.weight_scale_lv3.cpu()
                    )
                ),
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

    def on_float_linear(self, prefix: str, module: nn.Linear):
        self.update_quant_type("FLOAT")

        return self.on_float_module(prefix, module)

    def on_prquant_linear(self, prefix: str, module: qir.W4A4MXPRQuantLinear):
        quant_type = "W4A4_MXFP4_PRQUANT"
        self.update_quant_type(quant_type)
        for branch, weight, scale in (
            ("q1", module.q1_weight, module.q1_scale),
            ("q2", module.q2_weight, module.q2_scale),
        ):
            if not weight.numel():
                continue
            weight = weight.detach().cpu().contiguous()
            if weight.ndim != 2:
                raise SchemaValidateError("PRQuant branch weight must be a 2D tensor")
            padding = weight.shape[1] % 2
            packed = pack_fp4_to_uint8(F.pad(weight, (0, padding)))
            self.write_tensor(f"{prefix}.{branch}_weight", quant_type, packed)
            self.write_tensor(f"{prefix}.{branch}_scale", quant_type, (scale.detach().cpu() + 127).to(torch.uint8))

        if module.bias is not None:
            self.write_tensor(prefix + ".bias", "FLOAT", module.bias.detach().cpu().to(torch.float32))

        residual_width = torch.tensor(module.q2_weight.shape[-1], dtype=torch.int64)
        self.write_tensor(prefix + ".residual_width", quant_type, residual_width)

    def on_float_module(self, prefix: str, module: nn.Module):
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, "FLOAT", param)

    def _kv_cache_dtype_str(self, scheme) -> str:
        """拼装 KV cache 量化类型字符串。

        规则：
        - 输出格式：{精度格式}_{量化策略}
        - 精度格式：INT8, FP8, MXFP4, HiF4
        - 量化策略：PER_CHANNEL, PER_TOKEN, PER_BLOCK
        - INT8/FP8 支持 per_channel 静态量化；
        - MXFP4/HiF4 仅支持动态量化（per_block/per_token）；
        - 动态量化运行时计算 scale，工具侧不保存 scale。
        """
        dtype = DTYPE_PREFIX_MAP.get(scheme.dtype)
        if not dtype:
            raise SchemaValidateError(f"KV cache Unsupported dtype: {scheme.dtype}")

        scope_str = SCOPE_MAP.get(scheme.scope)
        if scope_str is None:
            raise SchemaValidateError(f"KV cache Unsupported scope: {scheme.scope}")

        return f"{dtype}_{scope_str}"

    def _merge_kv_schemes(self, layer_schemes: Dict[str, str]) -> str:
        """将当前层的 K/V 配置合并为 quant_type 字符串。

        规则：
        - 格式：{张量K}_{精度格式}_{量化策略}_{张量V}_{精度格式}_{量化策略}
        - 同样的 {精度格式}_{量化策略} 合并为 KV 前缀
        - 例如：K_FP8_PER_CHANNEL_V_FP8_PER_CHANNEL -> KV_FP8_PER_CHANNEL
        """
        config_to_branches = {}
        for expected_branch in ['K', 'V']:
            if expected_branch in layer_schemes:
                cfg = layer_schemes[expected_branch]
                if cfg not in config_to_branches:
                    config_to_branches[cfg] = []
                config_to_branches[cfg].append(expected_branch)
        parts = []
        for cfg_dtype, branches in config_to_branches.items():
            branch_prefix = "".join(branches)
            parts.append(f"{branch_prefix}_{cfg_dtype}")
        return "_".join(parts)

    def update_kv_cache_type(self, prefix: str, module) -> None:
        """收集 KV cache 各分支（K/V）的量化配置，写入当前层的 kv_quant_type。

        写入键格式: {layer_prefix}.quant_type （如 model.layers.0.self_attn.quant_type）。
        全局字段在 post_run 中通过 update_global_kv_quant_type 一次性写入。
        """
        parent_prefix, last = prefix.rsplit('.', 1)
        branch = _kv_branch(last)
        if branch is None:
            return
        scheme = getattr(module, 'x_q_scheme', None)
        if scheme is None:
            return
        dtype = self._kv_cache_dtype_str(scheme)

        if parent_prefix not in self._per_layer_kv_schemes:
            self._per_layer_kv_schemes[parent_prefix] = {}
        self._per_layer_kv_schemes[parent_prefix][branch] = dtype

        quant_type_key = f"{parent_prefix}.quant_type"
        merged = self._merge_kv_schemes(self._per_layer_kv_schemes[parent_prefix])
        self.json_writer.write(quant_type_key, merged)

    @staticmethod
    def validate_attention_layer_types(fa_layers: dict, kv_layers: dict) -> None:
        overlap = fa_layers.keys() & kv_layers.keys()
        if overlap:
            raise SchemaValidateError(
                f"FA3 and KV cache quantization both target the same layer(s): {', '.join(sorted(overlap))}",
                action="Use only one of fa3_quant and dynamic_cache on each attention layer.",
            )

    def update_global_kv_quant_type(self) -> None:
        """在 post_run 中调用一次，根据所有层的配置决定全局 kv_cache_type/kv_quant_type。"""
        if not self._per_layer_kv_schemes:
            return

        self.set_global_kv_metadata(self.json_append, self._per_layer_kv_schemes)

    @staticmethod
    def set_global_kv_metadata(metadata, layer_schemes):
        if not layer_schemes:
            return
        all_int8 = all(
            scheme == "INT8_PER_CHANNEL" for branches in layer_schemes.values() for scheme in branches.values()
        )
        for key in ("cache_type", "kv_cache_type", "kv_quant_type", "quant_type"):
            if all_int8:
                metadata[key] = "C8"
            elif metadata.get(key) == "C8":
                del metadata[key]

    def _resolve_scale_name(self, scale_name, project: str) -> str:
        """解析 scale/offset 参数名：支持常量名（各分支同名）或按 project 动态生成。"""
        if callable(scale_name):
            return scale_name(project)
        return scale_name

    def _is_dynamic_kv_branch(self, module) -> bool:
        """判断 KV cache 分支是否为动态量化（per_token/per_block，运行时计算 scale）。"""
        scope = getattr(getattr(module, 'x_q_scheme', None), 'scope', None)
        return scope in (QScope.PER_TOKEN, QScope.PER_BLOCK)

    def _save_kv_cache_scale(
        self,
        prefix: str,
        module,
        quant_type: str,
        scale_name,
        offset_name: Optional[callable] = None,
        scale_transform: Optional[callable] = None,
    ) -> None:
        """保存 per_channel 静态 KV cache 分支的 scale/offset。

        各方案通过 quant_type/scale_name/offset_name/scale_transform 灵活配置保存差异，
        无需为每个方案单独实现一套保存逻辑。

        - 动态分支（per_token/per_block）在运行时计算 scale，工具侧不保存，直接跳过；
        - 静态分支（per_channel）按分支写入 k_proj/v_proj 对应的 scale（及可选 offset）。
        - offset 字段仅为 INT8 类型存在；
        - scale_name/offset_name 可为常量名（各分支同名，如 "kv_cache_scale"），
          也可为接收 project（k_proj/v_proj）并返回参数名的函数（如 lambda p: f"{p[0]}_scale"）。
        """
        prefix_list = prefix.split(".")
        prefix_no_last = '.'.join(prefix_list[:-1])
        current_module_name = prefix_list[-1]

        # 动态配置（per_token/per_block）由部署侧运行时计算 scale，工具侧不保存 scale。
        if self._is_dynamic_kv_branch(module):
            logger.warning("Skip writing %s scale for dynamic branch: %s", quant_type, prefix)
            return

        branch = _kv_branch(current_module_name)
        if branch is None:
            raise ValueError(f"Unknown dynamic cache prefix: {prefix}")
        project = f"{branch.lower()}_proj"

        scale = module.kv_cache_scale
        if scale_transform is not None:
            scale = scale_transform(scale)

        self.write_tensor(
            f"{prefix_no_last}.{project}.{self._resolve_scale_name(scale_name, project)}", quant_type, scale
        )
        if offset_name:
            offset = self._resolve_scale_name(offset_name, project)
            self.write_tensor(f"{prefix_no_last}.{project}.{offset}", quant_type, module.kv_cache_offset)

    def on_dynamic_cache(self, prefix: str, module: qir.FakeQuantDynamicCache):
        """Dynamic KV cache (per-token/per-block) — no scale saved at export time."""
        self.update_kv_cache_type(prefix, module)

    def on_dynamic_cache_int8_per_channel(self, prefix: str, module: qir.FakeQuantCacheINT8PerChannel):
        """INT8 per_channel 静态 KV cache 保存。"""
        self._save_kv_cache_scale(prefix, module, "INT8_PER_CHANNEL", "kv_cache_scale", offset_name="kv_cache_offset")
        self.update_kv_cache_type(prefix, module)

    def on_dynamic_cache_fp8_per_channel(self, prefix: str, module: qir.FakeQuantCacheFP8PerChannel):
        """Save static per-channel FP8 KV scales."""
        self._save_kv_cache_scale(prefix, module, "FP8_PER_CHANNEL", lambda p: f"{p[0]}_scale")
        self.update_kv_cache_type(prefix, module)

    def on_dynamic_cache_fp4_per_channel(self, prefix: str, module: qir.FakeQuantCacheFP4PerChannel):
        """FP4_E2M1 per_channel 静态 KV cache 保存。
        仅静态分支（per_channel）保存 k_scale / v_scale（FP4_E2M1_PER_CHANNEL）；动态分支不保存 scale。
        """
        self._save_kv_cache_scale(prefix, module, "FP4_E2M1_PER_CHANNEL", lambda p: f"{p[0]}_scale")
        self.update_kv_cache_type(prefix, module)

    def on_w16a16s(self, prefix: str, module: qir.W16A16sLinear):
        self.update_quant_type("W16A16S")

        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, "W16A16S", param)

    def _save_activation_per_head(
        self, prefix: str, module: qir.FakeQuantActivationPerHead, offset_dtype: Optional[torch.dtype]
    ):
        """保存 per-head 静态激活量化参数，offset_dtype 为 None 时跳过 offset。"""
        scale = module.input_scale.to(torch.float32).unsqueeze(-1)
        if scale.dim() == 1:
            scale = scale.unsqueeze(-1)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        if offset_dtype is not None:
            self.write_tensor(prefix + ".offset", "FAQuant", torch.zeros_like(scale, dtype=offset_dtype))
        self.update_fa_quant_type(prefix, module)
        self.update_global_fa_quant_type('FAKQuant')

    def on_int8_activation_per_head(self, prefix: str, module: qir.INT8FakeQuantActivationPerHead):
        # FA3 INT8 静态策略保存
        self._save_activation_per_head(prefix, module, torch.int8)

    def on_fp8_activation_per_head(self, prefix: str, module: qir.FP8FakeQuantActivationPerHead):
        # FA3 FP8静态保存策略
        self._save_activation_per_head(prefix, module, torch.float32)

    def on_hif8_activation_per_head(self, prefix: str, module: qir.HIF8FakeQuantActivationPerHead):
        self._save_activation_per_head(prefix, module, None)

    def _save_activation_per_tensor(self, prefix: str, module: FakeQuantActivationPerTensor, *, save_offset: bool):
        scale = module.input_scale.to(torch.float32).reshape(1)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        if save_offset:
            self.write_tensor(prefix + ".offset", "FAQuant", torch.zeros_like(scale))
        self.update_fa_quant_type(prefix, module, scope_tag="PER_TENSOR")

    def on_hif8_activation_per_tensor(self, prefix: str, module: qir.HIF8FakeQuantActivationPerTensor):
        self._save_activation_per_tensor(prefix, module, save_offset=False)
        self.update_global_fa_quant_type('FAKQuant')

    def on_fp8_activation_per_tensor(self, prefix: str, module: qir.FP8FakeQuantActivationPerTensor):
        self._save_activation_per_tensor(prefix, module, save_offset=True)
        self.update_global_fa_quant_type('FAQuant')

    def on_activation_per_token(self, prefix: str, module: qir.FakeQuantActivationPerToken):
        # FA3动态量化保存策略
        self.update_fa_quant_type(prefix, module)

    def on_activation_per_block(self, prefix: str, module: qir.FakeQuantActivationPerBlock):
        # FA3 MXFP4/MXFP8/HiF4/FP4 per-block 动态量化保存策略
        self.update_fa_quant_type(prefix, module)

    def on_int8_activation_per_channel(self, prefix: str, module: qir.INT8FakeQuantActivationPerChannel):
        # FA INT8 per-channel 静态：scale 为 float32，offset 为全零 int8
        scale = module.input_scale.to(torch.float32).unsqueeze(-1)
        if scale.dim() == 1:
            scale = scale.unsqueeze(-1)
        offset = torch.zeros_like(scale, dtype=torch.int8)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        self.write_tensor(prefix + ".offset", "FAQuant", offset)
        self.update_fa_quant_type(prefix, module)
        self.update_global_fa_quant_type("FAKQuant")

    def on_hif4_activation_per_channel(self, prefix: str, module: qir.HIF4FakeQuantActivationPerChannel):
        # A channel has one calibrated range for every token. Repeat its two local shifts
        # in the 8 Lv2 and 16 Lv3 slots of the native 64-element HiF4 scale word.
        scale = pack_hif4_scale_to_fp32(
            module.scale_factor.cpu(),
            module.scale_lv2.cpu().reshape(-1, 1, 1, 1).expand(-1, 8, 1, 1),
            module.scale_lv3.cpu().reshape(-1, 1, 1, 1).expand(-1, 8, 2, 1),
        ).reshape(-1, 1)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        self.update_fa_quant_type(prefix, module)
        self.update_global_fa_quant_type('FAQuant')

    def _save_mxfp_activation_per_channel(self, prefix: str, module):
        """FA MXFP 静态 per-channel：scale 为 E8M0 shared_exp，导出为 uint8(exp + 127)。

        MXFP8（C8）与 MXFP4（C4）的 V 分支共用同一布局：每 (head, dim) 一个 shared_exp，
        区别只在 ``quant_type`` 串里的 dtype 前缀（``V_MXFP8_PER_CHANNEL`` /
        ``V_MXFP4_PER_CHANNEL``）。
        """
        shared_exp = module.input_scale.to(torch.float32)
        scale = (shared_exp + 127).to(torch.uint8).unsqueeze(-1)
        if scale.dim() == 1:
            scale = scale.unsqueeze(-1)
        offset = torch.zeros_like(scale, dtype=torch.uint8)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        self.write_tensor(prefix + ".offset", "FAQuant", offset)
        self.update_fa_quant_type(prefix, module)
        self.update_global_fa_quant_type('FAKQuant')

    def on_mxfp8_activation_per_channel(self, prefix: str, module: qir.MXFP8FakeQuantActivationPerChannel):
        self._save_mxfp_activation_per_channel(prefix, module)

    def on_mxfp4_activation_per_channel(self, prefix: str, module: qir.MXFP4FakeQuantActivationPerChannel):
        self._save_mxfp_activation_per_channel(prefix, module)

    def update_fa_quant_type(self, prefix: str, module, scope_tag: str = ""):
        """
        拼装和更新FA3量化策略字符串
        """
        parent_prefix, act_name_raw = prefix.rsplit('.', 1)
        quant_type_key = f"{parent_prefix}.quant_type"
        act = act_name_raw.split('_')[-1].upper()

        dtype = DTYPE_PREFIX_MAP.get(module.x_q_scheme.dtype)
        if not dtype:
            raise SchemaValidateError(f"AutoFakeQuantActivation Unsupported dtype: {module.x_q_scheme.dtype}")
        scope = module.x_q_scheme.scope
        is_dynamic = scope in (QScope.PER_TOKEN, QScope.PER_BLOCK)
        strategy = "DYNAMIC" if is_dynamic else "STATIC"
        # Preserve the per-channel tag and distinguish FP4 E2M1 dynamic scopes.
        if scope == QScope.PER_CHANNEL or (is_dynamic and module.x_q_scheme.dtype == QDType.FP4_E2M1):
            scope_tag = SCOPE_MAP[scope]

        if parent_prefix not in self.fa_quant_states:
            self.fa_quant_states[parent_prefix] = {}

        # 记录格式: parent_prefix -> { 'Q': ('FP8', 'DYNAMIC', ''), 'V': ('MXFP8', 'STATIC', 'PER_CHANNEL'), ... }
        self.fa_quant_states[parent_prefix][act] = (dtype, strategy, scope_tag)

        # 与分布式 merge 汇总共用同一拼串规则(见 assemble_fa_quant_type), 保证单卡/多卡结果一致
        final_quant_type = self.assemble_fa_quant_type(self.fa_quant_states[parent_prefix])
        self.json_writer.write(quant_type_key, final_quant_type)

    def update_global_fa_quant_type(self, states=None):
        if self.fa_quant_states:
            self.json_append['fa_quant_type'] = states

    # ---- 分布式 KV cache quant_type 聚合 ----
    # 多卡分发按子模块粒度(key_states_quantizer/value_states_quantizer 会分到不同 rank),
    # 单 rank 只能见到部分分支, 无法拼出完整 quant_type。因此把每层已见分支状态单独落为 json key,
    # 由 DistributedAscendV1Saver._read_merged_metadata 在合并时跨 rank 汇总后统一拼串。
    KV_LAYER_STATE_PREFIX = "kv_layer_states"

    def record_kv_layer_states(self) -> None:
        """把本 saver(本 rank)已见到的每层 KV 分支状态写成独立 json key, 供分布式 merge 聚合。

        分支状态结构: kv_layer_states/<parent> = {"K": "HIF4_PER_BLOCK", "V": "HIF4_PER_BLOCK"}
        (branch → dtype_str, 值可直接 json 序列化)
        无 KV 分支时跳过。
        """
        if not self._per_layer_kv_schemes:
            return
        for parent, layer_schemes in self._per_layer_kv_schemes.items():
            key = f"{self.KV_LAYER_STATE_PREFIX}/{parent}"
            self.json_writer.write(key, dict(layer_schemes))

    @classmethod
    def merge_kv_layer_states(cls, merged_meta: dict, per_rank_layer_states: dict) -> None:
        """把各 rank 的同层 KV 分支状态合并, 在 merged_meta 中写完整 quant_type。

        Args:
            merged_meta: 最终要写盘的顶层 json (已有各 rank 合并内容)。
            per_rank_layer_states: {parent: {"K": str, "V": str}} 已跨 rank 汇总的层状态。
        """
        kv_parents = sorted(set(per_rank_layer_states))
        for parent in kv_parents:
            parent_layer_state = per_rank_layer_states.get(parent, {})
            if not parent_layer_state:
                continue
            # 使用已有的 _merge_kv_schemes 逻辑重新拼装完整 quant_type
            config_to_branches = {}
            for expected_branch in ['K', 'V']:
                if expected_branch in parent_layer_state:
                    cfg = parent_layer_state[expected_branch]
                    if cfg not in config_to_branches:
                        config_to_branches[cfg] = []
                    config_to_branches[cfg].append(expected_branch)
            parts = []
            for cfg_dtype, branches in config_to_branches.items():
                branch_prefix = "".join(branches)
                parts.append(f"{branch_prefix}_{cfg_dtype}")
            merged_quant_type = "_".join(parts)
            merged_meta[f"{parent}.quant_type"] = merged_quant_type

    # ---- 分布式 FA quant_type 聚合 ----
    # 多卡分发按子模块粒度(fa_q/fa_k/fa_v 会分到不同 rank), 单 rank 只能见到部分分支,
    # 无法拼出完整 quant_type。因此把每层已见分支状态单独落为 json key,
    # 由 DistributedAscendV1Saver._read_merged_metadata 在合并时跨 rank 汇总后统一拼串。
    FA_LAYER_STATE_PREFIX = "fa_layer_states"

    def record_fa_layer_states(self) -> None:
        """把本 saver(本 rank)已见到的每层 fa 分支状态写成独立 json key, 供分布式 merge 聚合。

        分支状态结构: fa_layer_states/<parent> = {"Q": ["MXFP8", "DYNAMIC", ""], ...}
        (act → [dtype_str, strategy, scope_tag], 值可 json 序列化)
        无 fa 分支时跳过, 避免给每层都留空 key。
        """
        if not self.fa_quant_states:
            return
        for parent, layer_states in self.fa_quant_states.items():
            key = f"{self.FA_LAYER_STATE_PREFIX}/{parent}"
            self.json_writer.write(key, {act: list(cfg) for act, cfg in layer_states.items()})

    @classmethod
    def assemble_fa_quant_type(cls, merged_layer_states) -> str:
        """跨 rank 汇总后的某层 fa 分支状态 → 完整 quant_type 串。

        与 update_fa_quant_type 中拼串规则保持一致:
          - 相同配置的分支合并, 按 Q/K/V/P 顺序;  QKV 全一致则省略前缀
          - 动态使用 {格式}_DYNAMIC，FP4 E2M1 在 DYNAMIC 前追加粒度
        """
        config_to_acts = {}
        for expected_act in ['Q', 'K', 'V', 'P']:
            if expected_act not in merged_layer_states:
                continue
            cfg = tuple(merged_layer_states[expected_act])
            if cfg not in config_to_acts:
                config_to_acts[cfg] = []
            config_to_acts[cfg].append(expected_act)

        parts = []
        for (cfg_dtype, cfg_strategy, cfg_scope_tag), acts in config_to_acts.items():
            act_prefix = "".join(acts)
            if act_prefix == "QKV":
                act_prefix = ""
            suffixes = []
            if cfg_scope_tag:
                suffixes.append(cfg_scope_tag)
            if cfg_strategy == "DYNAMIC":
                suffixes.append("DYNAMIC")
            config_str = cfg_dtype if not suffixes else f"{cfg_dtype}_{'_'.join(suffixes)}"
            parts.append(f"{act_prefix}_{config_str}" if act_prefix else config_str)
        return "_".join(parts)

    @classmethod
    def merge_fa_layer_states(cls, merged_meta: dict, per_rank_layer_states: dict) -> None:
        """把各 rank 的同层 fa 分支状态合并, 在 merged_meta 中写完整 quant_type。

        Args:
            merged_meta: 最终要写盘的顶层 json (已有各 rank 合并内容)。
            per_rank_layer_states: {parent: {act: cfg}} 已跨 rank 汇总的层状态。
        """
        fa_parents = sorted(set(per_rank_layer_states))
        for parent in fa_parents:
            parent_layer_state = per_rank_layer_states.get(parent, {})
            if not parent_layer_state:
                continue
            merged_meta[f"{parent}.quant_type"] = cls.assemble_fa_quant_type(parent_layer_state)

    def on_online_rotation_wrapper(self, prefix: str, module: qir.OnlineRotationWrapper):
        """
        处理OnlineRotationWrapper类型的模块。
        """
        rotation_matrix = module.rotation_info.rotation_matrix
        # 保存旋转矩阵，标签为 FLOAT
        self.write_tensor(f"{prefix}", "FLOAT", rotation_matrix.clone())

    def on_rotation_wrapper(self, prefix: str, module: qir.QuarotOnlineHeadRotationWrapper):
        """
        处理RotationWrapper类型的模块。

        保存旋转矩阵到model.rotation，并在JSON中添加相应的描述。

        Args:
            prefix: 模块名称前缀
            module: RotationWrapper模块实例
        """
        self.quarot_info = module.rotation_info
        self.safetensors_writer.write(f"{prefix}.heads_rotation", self.quarot_info.heads_rotation.clone())

    def on_kronecker_rotation_wrapper(self, prefix: str, module: qir.QuarotOnlineKroneckerRotationWrapper):
        """
        处理KroneckerRotationWrapper类型的模块。

        保存旋转矩阵到model.rotation_m和model.rotation_n，并在JSON中添加相应的描述。

        Args:
            prefix: 模块名称前缀
            module: KroneckerRotationWrapper模块实例
        """
        self.quarot_info = module.rotation_info
        self.safetensors_writer.write(f"{prefix}.kronecker_rotation_m", self.quarot_info.kronecker_rotation_m.clone())
        self.safetensors_writer.write(f"{prefix}.kronecker_rotation_n", self.quarot_info.kronecker_rotation_n.clone())

    def on_quarot_extra_info_wrapper(self, prefix: str, module: qir.QuaRotExtraInfoWrapperIR):
        """
        导出 QuaRot 全局旋转矩阵到独立 safetensors 文件，并在 JSON 中写入 optional.quarot.global_rotation 路径。
        module.rotation_info 类型为 QuarotOfflineRotationInfo，其唯一成员 global_rotation 为 torch.Tensor。
        """
        self.optional_save_directory = get_write_directory(self.optional_save_directory)
        offline_info: qir.QuarotOfflineRotationInfo = module.rotation_info
        scope = "quarot"
        scope_tensor_file_name = f"{scope}.safetensors"
        scope_tensor_file_path = os.path.join(self.optional_save_directory, scope_tensor_file_name)
        # 分布式模式下 self.save_directory 是 rank_i 目录，写出的相对路径会变成
        # ../optional/quarot.safetensors，与合并后的顶层 JSON 错位；统一相对最终保存目录。
        relative_file_path = os.path.relpath(scope_tensor_file_path, self.config.save_directory)
        writer = SafetensorsWriter(logger=logger, file_path=scope_tensor_file_path)
        writer.write("global_rotation", offline_info.global_rotation)
        writer.close()
        scope_info = QuaRotOptionalScopeInfo(rotation_map={"global_rotation": relative_file_path})
        self.json_optional_infos.setdefault(scope, scope_info)

    def on_flat_clip_wrapper(self, prefix: str, module: qir.FlatQuantOnlineWrapper):
        """
        处理FlatQuantOnlineWrapper类型的模块。

        保存旋转矩阵到left_trans, right_trans, clip_factor, 并在JSON中添加相应的描述。

        Args:
            prefix: 模块名称前缀
            module: FlatQuantOnlineWrapper模块实例
        """
        wrapped_module = module.wrapped_module
        original_write_tensor = self.write_tensor
        self.desc_quant = ''

        def flat_write_tensor(prefix: str, desc: str, tensor: torch.Tensor):
            # FlatQuant INT 量化命名格式为：WXAX_FLATQUANT_DYNAMIC; MXFP 量化命名格式为：WXAX_MXFP_FLATQUANT
            if desc.endswith("_DYNAMIC"):
                desc = desc.replace("_DYNAMIC", "_FLATQUANT_DYNAMIC")
            else:
                desc += '_FLATQUANT'
            self.desc_quant = desc
            original_write_tensor(prefix, desc, tensor)

        with patch.object(self, 'write_tensor', wraps=flat_write_tensor):
            self._process_module(prefix, wrapped_module)
        self.update_quant_type(self.desc_quant)

        if module.save_trans is not None:
            save_trans = module.save_trans
            for key, trans in save_trans.items():
                self.write_tensor(f"{prefix}.{key}", self.desc_quant, trans)
            self.write_tensor(f"{prefix}.clip_ratio", self.desc_quant, module.clip_factor)

    def on_prquant_input_wrapper(self, prefix: str, module: qir.PRQuantInputWrapper):
        self.write_tensor(prefix + ".input_permutation", "W4A4_MXFP4_PRQUANT", module.permutation.cpu())
        self.on_non_fusion_smooth_quant_wrapper(prefix, module)

    def on_non_fusion_smooth_quant_wrapper(self, prefix: str, module: qir.NonFusionSmoothQuantWrapper):
        wrapped_module = module.wrapped_module
        self.write_tensor(prefix + ".div.mul_scale", "FLOAT", module.scales)
        prefix = prefix + ".linear"
        self._process_module(prefix, wrapped_module)

    def on_svd_wrapper(self, prefix: str, module: qir.SVDResidualWrapper):
        """
        处理 SVDResidualWrapper 类型的模块。

        保存 svd_lowrank_l1、svd_lowrank_l2 参数，并在JSON中添加相应的描述。

        Args:
            prefix: 模块名称前缀
            module: SVDResidualWrapper 模块实例
        """
        wrapped_module = module.wrapped_module
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, "FLOAT", param)

        self.desc_quant = ""

        def svd_desc_transform(desc):
            # 对非 FLOAT 类型（量化权重）追加 SVD 标记
            if desc != "FLOAT":
                if desc.endswith("_DYNAMIC"):
                    desc = desc.replace("_DYNAMIC", "_SVD_DYNAMIC")
                else:
                    desc += "_SVD"
                self.desc_quant = desc
            return desc

        prev_transform = self._desc_transform
        self._desc_transform = svd_desc_transform
        try:
            self._process_module(prefix, wrapped_module)
        finally:
            self._desc_transform = prev_transform

        if self.desc_quant:
            self.update_quant_type(self.desc_quant)

    def update_quant_type(self, quant_type: str):
        if quant_type not in self.QUANT_TYPE_PRIORITY:
            return
        if self.model_quant_type not in self.QUANT_TYPE_PRIORITY:
            self.model_quant_type = quant_type
            return
        if self.QUANT_TYPE_PRIORITY.index(quant_type) > self.QUANT_TYPE_PRIORITY.index(self.model_quant_type):
            self.model_quant_type = quant_type

    def _process_module(self, prefix: str, module: nn.Module):
        if isinstance(self.adapter, AscendV1SaveInterface):
            self.processed_modules.add(module)
            prefix, module = self.adapter.ascendv1_save_module_preprocess(prefix, module, self.model) or (
                prefix,
                module,
            )
        super()._process_module(prefix=prefix, module=module)
