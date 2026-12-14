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

from pathlib import Path

from msmodelslim.core.practice.interface import Metadata
from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1QuantConfig
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.core.quantization_algorithm.quant.fa3 import FA3QuantProcessorConfig
from msmodelslim.utils.security import yaml_safe_load


def test_should_configure_w4a8c8_with_last3_experts_w8a8_bf16_attention_and_int8_cache():
    repo_root = Path(__file__).resolve().parents[4]
    practice_dir = repo_root / "lab_practice" / "minimax_m3"
    config_path = practice_dir / "minimax_m3dot1_w4a8c8.yaml"
    assert not (practice_dir / "minimax_m3dot1_w4a8c8_flex_awq_ssz_last3_experts_w8a8_attn_bf16.yaml").exists()

    raw_config = yaml_safe_load(str(config_path))
    metadata = Metadata.model_validate(raw_config["metadata"])
    config = ModelslimV1QuantConfig.model_validate(raw_config)

    assert metadata.config_id == config_path.stem
    assert metadata.label["w_bit"] == 4
    assert metadata.label["a_bit"] == 8
    assert metadata.label["kv_cache"] is True
    assert metadata.verified_tags["MiniMax-M3.1"] == [
        ["vLLM-Ascend", "Atlas_A2_Inference"],
        ["vLLM-Ascend", "Atlas_A3_Inference"],
    ]

    process = config.spec.process
    assert [item.type for item in process] == ["quarot", "flex_awq_ssz", "group", "fa3_quant"]

    raw_process = raw_config["spec"]["process"]
    assert raw_process[1]["include"] == ["*post_attention_layernorm*"]
    linear_fallbacks = raw_process[2]["configs"]
    assert linear_fallbacks[0]["exclude"] == [
        "*layers.57.mlp.experts*",
        "*layers.58.mlp.experts*",
        "*layers.59.mlp.experts*",
    ]
    catch_all_excludes = linear_fallbacks[1]["exclude"]
    assert "*self_attn.q_proj" in catch_all_excludes
    assert "*self_attn.k_proj" in catch_all_excludes
    assert "*self_attn.v_proj" in catch_all_excludes
    assert "*self_attn.o_proj" in catch_all_excludes
    assert "*self_attn.indexer.q_proj" in catch_all_excludes
    assert "*self_attn.indexer.k_proj" in catch_all_excludes

    fa3_quant = process[3]
    assert isinstance(fa3_quant, FA3QuantProcessorConfig)
    assert fa3_quant.qconfig is None
    assert fa3_quant.details.fa_q.dtype == QDType.INT8
    assert fa3_quant.details.fa_q.scope == QScope.PER_TOKEN
    assert fa3_quant.details.fa_q.symmetric is True
    assert fa3_quant.details.fa_q.method == "minmax"
    assert fa3_quant.details.fa_k.dtype == QDType.INT8
    assert fa3_quant.details.fa_k.scope == QScope.PER_TOKEN
    assert fa3_quant.details.fa_k.symmetric is True
    assert fa3_quant.details.fa_k.method == "minmax"
    assert fa3_quant.details.fa_v.dtype == QDType.INT8
    assert fa3_quant.details.fa_v.scope == QScope.PER_CHANNEL
    assert fa3_quant.details.fa_v.symmetric is True
    assert fa3_quant.details.fa_v.method == "minmax"
    assert fa3_quant.include == ["*self_attn*"]
    assert fa3_quant.exclude == ["*vision_tower*"]
