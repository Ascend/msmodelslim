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

# Interface hub collects all the interfaces in the project to assist the model adapter's development.
#
# Each interface represents a series of demands to model for specific component dedicated to specific domain.
# It is unnecessary to implement all the interfaces in a model adapter.
# Just implement the interfaces for components you need.

from msmodelslim.app.auto_tuning.model_info_interface import ModelInfoInterface as atmi
from msmodelslim.app.quant.one_click_quant.model_info_interface import ModelInfoInterface as nami
from msmodelslim.app.quant.llm_quant.llm_quant_interface import LLMQuantInterface
from msmodelslim.core.quantization_format.ascendV1_format.save.interface import (
    AscendV1GlobalModelDtypeInterface,
    AscendV1SaveInterface,
)
from msmodelslim.app.quant.sd_quant.legacy_pipeline_interface import (
    LegacyMultimodalPipelineInterface,
)
from msmodelslim.app.quant.sd_quant.pipeline_interface import MultimodalPipelineInterface
from msmodelslim.app.quant.v0_quant.v0_quant_interface import V0QuantInterface
from msmodelslim.app.quant.vlm_quant.vlm_quant_interface import VLMQuantInterface
from msmodelslim.core.runner.optional_interface import LayerWiseOffloadOptionalInterface
from msmodelslim.core.tune_strategy.standing_high_with_experience.standing_high_with_experience_interface import (
    StandingHighWithExperienceInterface,
)
from msmodelslim.model import IModel
from msmodelslim.core.quantization_algorithm.adapt_rotation import AdaptRotationInterface
from msmodelslim.core.quantization_algorithm.analysis.binary_operator.metrics.attention_mse.interface import (
    AttentionMSEAnalysisInterface as amseai,
)
from msmodelslim.core.quantization_algorithm.analysis.binary_operator_model_wise.metrics.mse_model_wise.interface import (
    MSEModelWiseAnalysisInterface as mmseai,
)
from msmodelslim.core.quantization_algorithm.analysis.unary_operator.metrics.ra_compress.interface import (
    RaCompressAnalysisInterface,
)
from msmodelslim.core.quantization_algorithm.anti_outlier.awq import AWQInterface
from msmodelslim.core.quantization_algorithm.anti_outlier.flex_smooth.interface import FlexSmoothQuantInterface
from msmodelslim.core.quantization_algorithm.anti_outlier.iter_smooth.interface import IterSmoothInterface
from msmodelslim.core.quantization_algorithm.anti_outlier.oasq.interface import OASQInterface
from msmodelslim.core.quantization_algorithm.anti_outlier.smooth_quant.interface import SmoothQuantInterface
from msmodelslim.core.infer_engine.interface import FakeQuantInferenceInterface
from msmodelslim.core.quantization_algorithm.flat_quant import FlatQuantInterface
from msmodelslim.core.quantization_algorithm.kv_smooth import KVSmoothFusedInterface
from msmodelslim.core.quantization_algorithm.prquant.interface import PRQuantInterface
from msmodelslim.core.quantization_algorithm.quant.fa3.interface import FA3QuantAdapterInterface, FA3QuantPlaceHolder
from msmodelslim.core.quantization_algorithm.quant.kvcache.interface import DynamicCacheAdapterInterface
from msmodelslim.core.quantization_algorithm.quarot import (
    LAOSOnlineRotationInterface,
    OnlineQuaRotInterface,
    QuaRotInterface,
)
from msmodelslim.core.quantization_algorithm.trainable_linear_quant.interface import TLQBlockDataInterface
from msmodelslim.core.quantization_algorithm.oscar import OscarInterface
from msmodelslim.core.train.protocol import ITrainModelLoader


class ModelInfoInterface(nami, atmi): ...


class AttentionAnalysisInterface(amseai): ...


class MSEModelWiseAnalysisInterface(mmseai): ...


# 协议名兼容（旧名 → 当前标准协议）；适配器请优先使用各 App 的 *QuantInterface。
class ModelSlimPipelineInterfaceV1(LLMQuantInterface, VLMQuantInterface):
    """兼容旧名：合并 LLM/VLM 两套量化适配协议。"""


ModelSlimPipelineInterfaceV0 = V0QuantInterface
MultimodalSDPipelineInterface = LegacyMultimodalPipelineInterface


__all__ = [
    # base interface
    'IModel',  # Necessary, including model_type, model_path, trust_remote_code, etc.
    # app interface
    'ModelInfoInterface',  # For Naive Quantization, get model info from model.
    # train interface
    'ITrainModelLoader',  # For CoreTrainer tokenizer / model loading.
    # analysis_method interface
    'AttentionAnalysisInterface',  # For Attention Analysis (attn_mse); required when using attn_mse metric.
    'MSEModelWiseAnalysisInterface',  # For mse_model_wise sensitive layer analysis block I/O; optional.
    'RaCompressAnalysisInterface',  # For RA Compress Analysis; required: Q/K/QKV projection names and tokenizer.
    # algorithm interface
    'KVSmoothFusedInterface',  # For KV Smooth, describing the architecture of model.
    'SmoothQuantInterface',  # For Smooth Quant, describing the architecture of model.
    'IterSmoothInterface',  # For Iter Smooth, describing the architecture of model.
    'OASQInterface',  # For Outlier-Aware Smoothing Quantization, describing the architecture of model.
    'FlexSmoothQuantInterface',  # For Flex Smooth Quant, describing the architecture of model.
    'PRQuantInterface',  # For PRQuant, describing up-down subgraphs and projection groups for weight expansion.
    'AWQInterface',  # For AWQ, describing the architecture of model.
    'FlatQuantInterface',  # For FlatQuant, describing the architecture of model.
    'TLQBlockDataInterface',  # For TLQ block I/O (hidden extract/inject/loss mask); optional.
    # remaining interface
    'V0QuantInterface',  # V0 量化适配协议（当前标准接口）。
    'ModelSlimPipelineInterfaceV0',  # 兼容旧名，等同 V0QuantInterface。
    'LegacyMultimodalPipelineInterface',  # 主仓兼容的多模态生成 pipeline 接口。
    'MultimodalSDPipelineInterface',  # 迁移期别名，与 LegacyMultimodalPipelineInterface 相同。
    'MultimodalPipelineInterface',  # 多模态生成量化 pipeline（当前标准接口）。
    'LLMQuantInterface',  # LLM 量化 App 适配协议（继承 runner PipelineInterface）。
    'VLMQuantInterface',  # VLM 量化 App 适配协议（继承 runner PipelineInterface）。
    'ModelSlimPipelineInterfaceV1',  # 兼容旧名：合并 LLMQuantInterface + VLMQuantInterface。
    'LayerWiseOffloadOptionalInterface',  # Optional interface for layer-wise runner offload customization.
    'StandingHighWithExperienceInterface',  # For standing_high_with_experience anti_outlier capability probe.
    # FA3 activation quantization interface
    'FA3QuantAdapterInterface',  # For FA3 activation quantization, inject placeholders.
    'FA3QuantPlaceHolder',  # For FA3 activation quantization, placeholders.
    'DynamicCacheAdapterInterface',  # For KV cache quantization, inject placeholders.
    # Fake-quant inference
    'FakeQuantInferenceInterface',  # Adapter contract for fake-quant inference engines.
    # QuaRot interface
    'QuaRotInterface',  # For QuaRot.
    'OscarInterface',  # For OSCAR config, pre-fold and placeholders.
    'AdaptRotationInterface',  # For AdaptRotation stage1/stage2.
    'LAOSOnlineRotationInterface',  # For LAOS online rotation.
    'OnlineQuaRotInterface',  # For QuaRotOnline.
    # save interface
    'AscendV1SaveInterface',  # For AscendV1 save.
    'AscendV1GlobalModelDtypeInterface',  # For global model torch dtype (e.g. Saver deq_scale int64).
    # train interface
    'ITrainModelLoader',  # For CoreTrainer tokenizer / model loading.
]
