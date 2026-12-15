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

import functools
import inspect
import os
from typing import Dict, Any, Optional, List, Literal, Annotated

import torch
import torch.distributed as dist
from pydantic import Field, AfterValidator
from torch import nn

import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.model import IModel
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.base import AutoSessionProcessor
from msmodelslim.utils.distributed import DistHelper
from msmodelslim.utils.exception import UnsupportedError, SchemaValidateError
from msmodelslim.utils.logging import logger
from msmodelslim.utils.security import safe_copy_file
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.utils.validation.pydantic import in_range
from .saver import AutoSaverProcessor, AutoSaverBaseConfig
from .utils.json import JsonWriter
from .utils.safetensors import SafetensorsWriter, BufferedSafetensorsWriter
from .utils.pack import pack_fp4_to_uint8, pack_hif4_weight_to_uint8, pack_hif4_scale_to_fp32


def copy_files(input_path, output_path):
    """
    复制模型配置文件
    @param input_path: 源目录
    @param output_path: 目标目录
    """
    for file in os.listdir(input_path):
        if not any((file.endswith(subfix) for subfix in ['.json', '.py'])):
            continue

        if any((file.endswith(subfix) for subfix in ['index.json'])):
            continue

        ori_file = os.path.join(input_path, file)
        dest_file = os.path.join(output_path, file)
        safe_copy_file(src_path=ori_file, dest_path=dest_file)
        os.chmod(dest_file, int("600", 8))


class ValidJsonExt:
    JSON_APPEND = "json_append"


class MindIEFormatConfig(AutoSaverBaseConfig):
    """
    MindIEFormat 量化模型保存器配置。该配置用于配置 MindIEFormat 量化模型保存器。

    该配置包含以下字段：
        - type: 量化模型保存器类型，固定为"mindie_format_saver"
        - save_directory: 量化模型保存目录，默认为"."
        - part_file_size: 量化模型权重文件大小，默认为4，单位为GB，若part_file_size为0，则不进行分文件保存
        - ext: 扩展配置，用于配置量化模型保存器的扩展功能

    Notes:

    在MindIEFormat格式中，标准导出件包括：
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
                "model.layers.0.self_attn.q_proj.bias": "FLOAT",
            }

            该例子中表明了model.layers.0.self_attn.q_proj所代表的nn.Linear被量化为W8A8类型。

    量化模型权重文件以safetensors格式保存权重参数。考虑到文件大小的限制，可能会存在多个权重文件，
    此时则会生成safetensors index文件，用于记录各个权重所处的safetensors文件。

    """

    type: Literal['mindie_format_saver'] = "mindie_format_saver"
    save_directory: str = Field(default=".", exclude=True)
    part_file_size: Annotated[int, AfterValidator(in_range(min_val=0))] = 4
    ext: Dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)

    def set_save_directory(self, save_directory: str):
        self.save_directory = str(save_directory)


DEFAULT_DESC_JSON_NAME = "quant_model_description.json"
DEFAULT_SAFETENSORS_NAME = "quant_model_weight.safetensors"
DEFAULT_GROUP_SIZE = 32

DTYPE_PREFIX_MAP = {
    QDType.FP8_E4M3: "FP8",
    QDType.INT8: "INT8",
    QDType.MXFP4: "MXFP4",
    QDType.MXFP8: "MXFP8",
    QDType.HiF4: "HIFP4",
}


def save_this_rank_only():
    """

    该函数用于装饰on_xxx系列方法，用于在分布式模式下，过滤掉不应属于当前rank的保存动作。

    example:

    @save_this_rank_only
    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        pass

    该装饰器会自动入参判断是否属于当前rank，若不属于当前rank，则不会调用被装饰的函数。

    """

    def decorator(func):
        # check function signature
        if inspect.signature(func).parameters.keys() != {'self', 'prefix', 'module'}:
            raise SchemaValidateError(
                f"Function {func.__name__} has incorrect signature that cannot be decorated by save_this_rank_only"
            )

        @functools.wraps(func)
        def wrapper(self_instance: 'MindIEFormatSaver', prefix: str, module: nn.Module) -> None:
            if not dist.is_initialized():
                func(self_instance, prefix, module)
                return

            is_local_only = self_instance.dist_helper.is_local_only(prefix)
            is_in_shared_modules_slice = prefix in self_instance.shared_modules_slice
            save_on_this_rank = is_local_only or is_in_shared_modules_slice

            if not save_on_this_rank:
                return

            func(self_instance, prefix, module)
            return

        return wrapper

    return decorator


@QABCRegistry.register(dispatch_key=MindIEFormatConfig, abc_class=AutoSessionProcessor)
class MindIEFormatSaver(  # pylint: disable=abstract-method
    AutoSaverProcessor
):
    """
    mindie_format 量化模型保存器。该保存器将量化模型保存为 MindieFormat 格式。

    关于该格式的更多信息，请参考 MindIEFormatConfig 中的说明。
    """

    def __init__(self, model: nn.Module, config: MindIEFormatConfig, adapter: object, **kwargs: Dict[str, Any]):
        super().__init__(model, config, adapter, **kwargs)
        self.config = config
        self.adapter: IModel = adapter
        self.json_append = dict()
        self.save_directory = self.get_rank_save_directory() if dist.is_initialized() else config.save_directory
        self.json_writer = JsonWriter(config.save_directory, DEFAULT_DESC_JSON_NAME)
        self.safetensors_writer = self.get_safetensors_writer(config)
        self.dist_helper: Optional[DistHelper] = None
        self.shared_modules_slice: Optional[List[str]] = None
        self.group_size = None
        self.fa_quant_states = {}
        self._desc_transform = None
        self.desc_quant = ""

    def support_distributed(self) -> bool:
        return True

    def post_run(self) -> None:
        super().post_run()

        if ValidJsonExt.JSON_APPEND in self.json_append:
            json_append = self.json_append.get(ValidJsonExt.JSON_APPEND)
            for key, val in json_append.items():
                self.json_writer.write(key, val)

            # 更改为 mindie_format 格式
            model_quant_type = self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type']
            self.json_writer.file_name = f"quant_model_description_{model_quant_type.lower()}.json"
            self.safetensors_writer.file_path = os.path.join(
                self.save_directory, f"quant_model_weight_{model_quant_type.lower()}.safetensors"
            )

        self.json_writer.close()
        self.safetensors_writer.close()

        copy_files(self.adapter.model_path, self.config.save_directory)

    def preprocess(self, request: BatchProcessRequest) -> None:
        if dist.is_initialized():
            self.prepare_for_distributed(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        super().postprocess(request)
        self.cleanup_for_distributed()

    def prepare_for_distributed(self, request: BatchProcessRequest) -> None:
        self.dist_helper = DistHelper(request.module)
        self.shared_modules_slice = self.dist_helper.get_shared_modules_slice(prefix=request.name)

    def cleanup_for_distributed(self) -> None:
        self.dist_helper = None

    def get_safetensors_writer(self, config: MindIEFormatConfig) -> SafetensorsWriter:
        if config.part_file_size > 0:
            return BufferedSafetensorsWriter(
                logger=logger,
                max_gb_size=config.part_file_size,
                save_directory=self.save_directory,
                save_prefix=DEFAULT_SAFETENSORS_NAME.removesuffix('.safetensors'),
            )
        elif config.part_file_size == 0:
            return SafetensorsWriter(
                logger=logger,
                file_path=os.path.join(self.save_directory, DEFAULT_SAFETENSORS_NAME),
            )
        else:
            raise SchemaValidateError(
                "The save parameter part_file_size must be greater than or equal to 0.Please check."
            )

    def get_rank_save_directory(self) -> str:
        return os.path.join(self.config.save_directory, f"rank_{dist.get_rank()}")

    def write_tensor(self, prefix: str, desc: str, tensor: torch.Tensor):
        if self._desc_transform is not None:
            desc = self._desc_transform(desc)
        self.json_writer.write(prefix, desc)
        self.safetensors_writer.write(prefix, tensor)

    def merge_ranks(self) -> None:
        if dist.get_rank() != 0:
            return
        raise UnsupportedError("merge_ranks for mindie_format is not implemented now")

    def _raise_ascendv1_saver_recommended(self, method_name: str) -> None:
        raise UnsupportedError(
            f"{method_name} is not supported by MindIEFormatSaver.",
            action="Please use AscendV1Saver instead.",
        )

    def on_w8a16_static_per_channel(self, prefix: str, module: qir.W8A16StaticPerChannelFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w8a16_static_per_channel")

    def on_w8a16_static_per_group(self, prefix: str, module: qir.W8A16StaticPerGroupFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w8a16_static_per_group")

    def on_w8a8_pd_mix(self, prefix: str, module: qir.W8A8PDMixFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w8a8_pd_mix")

    def on_w8a8_dynamic_per_group(self, prefix: str, module: qir.W8A8DynamicPerGroupFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w8a8_dynamic_per_group")

    def on_wfp8afp8_dynamic_per_channel(self, prefix: str, module: qir.WFP8AFP8DynamicPerChannelFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_wfp8afp8_dynamic_per_channel")

    def on_w4a4_dynamic_per_channel(self, prefix: str, module: qir.W4A4DynamicPerChannelFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w4a4_dynamic_per_channel")

    def on_w4a4_dynamic_per_group(self, prefix: str, module: qir.W4A4DynamicPerGroupFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w4a4_dynamic_per_group")

    def on_w4a8_mx_dynamic_per_block(self, prefix: str, module: qir.W4A8MXDynamicPerBlockFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w4a8_mx_dynamic_per_block")

    def on_packed_w4a8_mx_dynamic_per_block(self, prefix: str, module: qir.PackedW4A8MXDynamicPerBlockFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_packed_w4a8_mx_dynamic_per_block")

    def on_w4a8_dynamic(self, prefix: str, module: qir.W4A8DynamicFakeQuantLinear):
        self._raise_ascendv1_saver_recommended("on_w4a8_dynamic")

    def on_dynamic_cache(self, prefix: str, module: qir.FakeQuantDynamicCache):
        self._raise_ascendv1_saver_recommended("on_dynamic_cache")

    def _save_activation_per_head(self, prefix: str, module, offset_dtype: torch.dtype):
        """参考 AscendV1Saver._save_activation_per_head，保存 per-head scale/offset 张量。"""
        scale = module.input_scale.to(torch.float32).unsqueeze(-1)
        if scale.dim() == 1:
            scale = scale.unsqueeze(-1)
        offset = torch.zeros_like(scale, dtype=offset_dtype)
        self.write_tensor(prefix + ".scale", "FAQuant", scale)
        self.write_tensor(prefix + ".offset", "FAQuant", offset)
        self.update_fa_quant_type(prefix, module)
        self.update_global_fa_quant_type('FAKQuant')

    def on_int8_activation_per_head(self, prefix: str, module: qir.INT8FakeQuantActivationPerHead):
        self._save_activation_per_head(prefix, module, torch.int8)

    def on_fp8_activation_per_head(self, prefix: str, module: qir.FP8FakeQuantActivationPerHead):
        self._save_activation_per_head(prefix, module, torch.float32)

    def on_hif8_activation_per_head(self, prefix: str, module: qir.HIF8FakeQuantActivationPerHead):
        self._raise_ascendv1_saver_recommended("on_hif8_activation_per_head")

    def on_hif8_activation_per_tensor(self, prefix: str, module: qir.HIF8FakeQuantActivationPerTensor):
        self._raise_ascendv1_saver_recommended("on_hif8_activation_per_tensor")

    def on_quarot_extra_info_wrapper(self, prefix: str, module: qir.QuaRotExtraInfoWrapperIR):
        self._raise_ascendv1_saver_recommended("on_quarot_extra_info_wrapper")

    def on_non_fusion_smooth_quant_wrapper(self, prefix: str, module: qir.NonFusionSmoothQuantWrapper):
        wrapped_module = module.wrapped_module
        self.write_tensor(prefix + ".div.mul_scale", "FLOAT", module.scales)
        prefix = prefix + ".linear"
        self._process_module(prefix, wrapped_module)

    def on_w16a16s(self, prefix: str, module: qir.W16A16sLinear):
        self._raise_ascendv1_saver_recommended("on_w16a16s")

    @save_this_rank_only()
    def on_w8a8_static(self, prefix: str, module: qir.W8A8StaticFakeQuantLinear):
        with torch.device(module.weight.device):
            input_scale, input_offset = module.input_scale, module.input_offset
            input_scale = input_scale.unsqueeze(0) if input_scale.ndim == 0 else input_scale
            input_offset = input_offset.unsqueeze(0) if input_offset.ndim == 0 else input_offset
            weight_scale = module.weight_scale
            quant_weight = module.weight
            deq_scale = input_scale * weight_scale
            deq_scale = deq_scale.squeeze(1) if deq_scale.ndim > 1 else deq_scale
            fp_weight_bias = module.bias if module.bias is not None else torch.zeros(module.weight.shape[0])
            correction = quant_weight.to(torch.float32).sum(dim=1) * input_offset.to(torch.float32)
            quant_bias = torch.round(fp_weight_bias / deq_scale - correction).to(torch.int32)
            self.write_tensor(prefix + ".weight", "W8A8", quant_weight.to(torch.int8))
            self.write_tensor(prefix + ".quant_bias", "W8A8", quant_bias.to(torch.int32))
            self.write_tensor(prefix + ".input_scale", "W8A8", input_scale.to(torch.float32))
            self.write_tensor(prefix + ".input_offset", "W8A8", input_offset.to(torch.float32))
            self.write_tensor(prefix + ".deq_scale", "W8A8", deq_scale.to(torch.float32))
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W8A8"

    @save_this_rank_only()
    def on_w8a8_dynamic_per_channel(self, prefix: str, module: qir.W8A8DynamicPerChannelFakeQuantLinear):
        with torch.device(module.weight.device):
            weight_scale = module.weight_scale.unsqueeze(-1)
            self.write_tensor(prefix + ".weight", "W8A8_DYNAMIC", module.weight.to(torch.int8))
            self.write_tensor(prefix + ".weight_scale", "W8A8_DYNAMIC", weight_scale.to(torch.float32))
            self.write_tensor(
                prefix + ".weight_offset", "W8A8_DYNAMIC", torch.zeros_like(weight_scale).to(torch.float32)
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W8A8_DYNAMIC"

    @save_this_rank_only()
    def on_w8a8_mx_dynamic_per_block(self, prefix: str, module: qir.W8A8MXDynamicPerBlockFakeQuantLinear):
        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            self.group_size = DEFAULT_GROUP_SIZE
            self.write_tensor(prefix + ".weight", "W8A8_MXFP8", module.weight.cpu().to(torch.float8_e4m3fn))
            self.write_tensor(
                prefix + ".weight_scale",
                "W8A8_MXFP8",
                (weight_scale.squeeze(dim=module.w_axes) + 127).to(torch.uint8),
                # +127 将 e8m0 指数格式（signed int8 指数）偏移为 uint8，以适配 safetensors 存储
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W8A8_MXFP8"

    @save_this_rank_only()
    def on_w4a4_mx_dynamic_per_block(self, prefix: str, module: qir.W4A4MXDynamicPerBlockFakeQuantLinear):
        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            self.group_size = DEFAULT_GROUP_SIZE
            self.write_tensor(prefix + ".weight", "W4A4_MXFP4", pack_fp4_to_uint8(module.weight.cpu()))
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A4_MXFP4",
                (weight_scale.squeeze(dim=module.w_axes) + 127).to(torch.uint8),
                # +127 将 e8m0 指数格式（signed int8 指数）偏移为 uint8，以适配 safetensors 存储
            )
            if module.bias is not None:
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))
        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W4A4_MXFP4"

    def on_w4a4_mx_dynamic_dual_scale(self, prefix: str, module: qir.W4A4MXDynamicDualScaleFakeQuantLinear):
        with torch.device(module.weight.device):
            if not (isinstance(module.w_axes, (int, list))):
                raise SchemaValidateError("w_axes must be int or list[int].")
            weight_scale = module.weight_scale
            weight_dual_scale = module.weight_dual_scale
            self.group_size = DEFAULT_GROUP_SIZE
            self.write_tensor(prefix + ".weight", "W4A4_MXFP4_DUALSCALE", pack_fp4_to_uint8(module.weight.cpu()))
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
                self.write_tensor(prefix + ".bias", "FLOAT", module.bias.to(torch.float32))

        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W4A4_MXFP4_DUALSCALE"

    def on_w4a4_hif4_dynamic_per_block(self, prefix: str, module: qir.W4A4Hif4DynamicPerBlockFakeQuantLinear):
        with torch.device(module.weight.device):
            self.group_size = 64
            self.write_tensor(prefix + ".weight", "W4A4_HIFP4", pack_hif4_weight_to_uint8(module.weight.cpu()))
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A4_HIFP4",
                (
                    pack_hif4_scale_to_fp32(
                        module.weight_scale_factor.cpu(), module.weight_scale_lv2.cpu(), module.weight_scale_lv3.cpu()
                    )
                ),
            )
        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W4A4_HIFP4"

    def on_w4a8_hif4_mxfp8_dynamic_per_block(self, prefix: str, module: qir.W4A8HiFxMXDynamicPerBlockFakeQuantLinear):
        with torch.device(module.weight.device):
            self.group_size = 64
            self.write_tensor(prefix + ".weight", "W4A8_HIFP4_MXFP8", pack_hif4_weight_to_uint8(module.weight.cpu()))
            self.write_tensor(
                prefix + ".weight_scale",
                "W4A8_HIFP4_MXFP8",
                (
                    pack_hif4_scale_to_fp32(
                        module.weight_scale_factor.cpu(), module.weight_scale_lv2.cpu(), module.weight_scale_lv3.cpu()
                    )
                ),
            )
        if ValidJsonExt.JSON_APPEND not in self.json_append:
            self.json_append[ValidJsonExt.JSON_APPEND] = dict()
        self.json_append[ValidJsonExt.JSON_APPEND]['model_quant_type'] = "W4A8_HIFP4_MXFP8"

    def on_online_rotation_wrapper(self, prefix: str, module: qir.OnlineRotationWrapper):
        """
        处理OnlineRotationWrapper类型的模块。
        """
        rotation_matrix = module.rotation_info.rotation_matrix
        # 保存旋转矩阵，标签为 FLOAT
        self.write_tensor(f"{prefix}", "FLOAT", rotation_matrix.clone())

    @save_this_rank_only()
    def on_float_linear(self, prefix: str, module: nn.Linear):
        return self.on_float_module(prefix, module)

    @save_this_rank_only()
    def on_float_module(self, prefix: str, module: nn.Module):
        for name, param in module.named_parameters(recurse=False, prefix=prefix):
            self.write_tensor(name, "FLOAT", param)

    def update_fa_quant_type(self, prefix: str, module):
        """
        拼装和更新FA3量化策略字符串（参考 AscendV1Saver.update_fa_quant_type）。
        支持 per-head/per-token/per-block 混合场景，累积 Q/K/V/P 状态后合并输出。
        """
        parent_prefix, act_name_raw = prefix.rsplit('.', 1)
        quant_type_key = f"{parent_prefix}.quant_type"
        act = act_name_raw.split('_')[-1].upper()

        dtype = DTYPE_PREFIX_MAP.get(module.x_q_scheme.dtype)
        if not dtype:
            raise SchemaValidateError(f"AutoFakeQuantActivation Unsupported dtype: {module.x_q_scheme.dtype}")
        is_dynamic = module.x_q_scheme.scope in (QScope.PER_TOKEN, QScope.PER_BLOCK)
        strategy = "DYNAMIC" if is_dynamic else "STATIC"

        if parent_prefix not in self.fa_quant_states:
            self.fa_quant_states[parent_prefix] = {}

        self.fa_quant_states[parent_prefix][act] = (dtype, strategy)
        layer_states = self.fa_quant_states[parent_prefix]

        config_to_acts = {}
        for expected_act in ['Q', 'K', 'V', 'P']:
            if expected_act in layer_states:
                cfg = layer_states[expected_act]
                if cfg not in config_to_acts:
                    config_to_acts[cfg] = []
                config_to_acts[cfg].append(expected_act)

        parts = []
        for (cfg_dtype, cfg_strategy), acts in config_to_acts.items():
            act_prefix = "".join(acts)
            if act_prefix == "QKV":
                act_prefix = ""
            strat_suffix = "_DYNAMIC" if cfg_strategy == "DYNAMIC" else ""
            config_str = f"{cfg_dtype}{strat_suffix}"
            if act_prefix:
                parts.append(f"{act_prefix}_{config_str}")
            else:
                parts.append(config_str)

        final_quant_type = "_".join(parts)
        self.json_writer.write(quant_type_key, final_quant_type)

    def update_global_fa_quant_type(self, states=None):
        if self.fa_quant_states:
            self.json_writer.write('fa_quant_type', states)

    def on_activation_per_token(self, prefix: str, module: qir.FakeQuantActivationPerToken):
        self.update_fa_quant_type(prefix, module)

    def on_activation_per_block(self, prefix: str, module: qir.FakeQuantActivationPerBlock):
        self.update_fa_quant_type(prefix, module)

    def on_mxfp8_activation_per_channel(self, prefix: str, module: qir.MXFP8FakeQuantActivationPerChannel):
        self._raise_ascendv1_saver_recommended("on_mxfp8_activation_per_channel")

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

        self.desc_quant = ""  # pylint: disable=attribute-defined-outside-init

        def svd_desc_transform(desc):
            if desc != "FLOAT":
                if desc.endswith("_DYNAMIC"):
                    desc = desc.replace("_DYNAMIC", "_SVD_DYNAMIC")
                else:
                    desc += "_SVD"
                self.desc_quant = desc  # pylint: disable=attribute-defined-outside-init
            return desc

        prev_transform = self._desc_transform
        self._desc_transform = svd_desc_transform
        try:
            self._process_module(prefix, wrapped_module)
        finally:
            self._desc_transform = prev_transform

        if self.desc_quant:
            if ValidJsonExt.JSON_APPEND not in self.json_append:
                self.json_append[ValidJsonExt.JSON_APPEND] = dict()
            self.json_append[ValidJsonExt.JSON_APPEND]["model_quant_type"] = self.desc_quant
