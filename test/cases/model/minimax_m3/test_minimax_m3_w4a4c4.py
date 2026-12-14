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

from msmodelslim.core.quant_service.modelslim_v1.quant_config import ModelslimV1QuantConfig
from msmodelslim.core.quantization_algorithm.quant.linear import LinearProcessorConfig
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.utils.security import yaml_safe_load


def test_should_keep_only_ceil_725_w4a4_yaml_and_configure_expert_ceil_x():
    repo_root = Path(__file__).resolve().parents[4]
    practice_dir = repo_root / "lab_practice" / "minimax_m3"
    w4a4_files = sorted(path.name for path in practice_dir.glob("*w4a4*.yaml"))

    assert w4a4_files == ["minimax_m3dot1_w4a4c4.yaml"]

    config_path = practice_dir / w4a4_files[0]
    config = ModelslimV1QuantConfig.model_validate(yaml_safe_load(str(config_path)))
    assert config.metadata["config_id"] == config_path.stem
    assert config.metadata["label"]["w_bit"] == 4
    assert config.metadata["label"]["a_bit"] == 4
    assert config.metadata["label"]["kv_cache"] is False
    assert config.metadata["verified_tags"]["MiniMax-M3.1"] == [["vLLM-Ascend", "Ascend_950"]]

    group = config.spec.process[0]
    assert group.type == "group"
    catch_all, expert = group.configs
    assert isinstance(catch_all, LinearProcessorConfig)
    assert isinstance(expert, LinearProcessorConfig)

    assert catch_all.qconfig.act.dtype == QDType.MXFP8
    assert catch_all.qconfig.act.scope == QScope.PER_BLOCK
    assert catch_all.qconfig.act.method == "minmax"
    assert catch_all.qconfig.weight.dtype == QDType.MXFP8
    assert catch_all.qconfig.weight.scope == QScope.PER_BLOCK
    assert catch_all.qconfig.weight.method == "minmax"

    assert expert.qconfig.act.dtype == QDType.MXFP4
    assert expert.qconfig.act.scope == QScope.PER_BLOCK
    assert expert.qconfig.act.method == "minmax"
    assert expert.qconfig.weight.dtype == QDType.MXFP4
    assert expert.qconfig.weight.scope == QScope.PER_BLOCK
    assert expert.qconfig.weight.method == "ceil_x"
    assert expert.qconfig.weight.ext["ceil_x_value"] == 7.25
    assert expert.qconfig.weight.ext["enable_search"] is True
