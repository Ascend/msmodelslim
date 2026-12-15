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

import pytest

from msmodelslim.infra.yaml_quant_config_loader import YamlQuantConfigLoader
from msmodelslim.utils.exception import SchemaValidateError


class TestYamlQuantConfigLoader:
    """测试 YamlQuantConfigLoader 从 YAML 路径加载量化任务 payload。"""

    def test_load_quant_config_returns_apiversion_and_spec_when_metadata_present(self, tmp_path):
        """场景：YAML 含 metadata 与任务字段。预期：只返回 apiversion/spec。"""
        config_path = tmp_path / "task.yaml"
        config_path.write_text(
            "metadata:\n  config_id: legacy\napiversion: modelslim_v1\nspec:\n  runner: auto\n",
            encoding="utf-8",
        )

        payload = YamlQuantConfigLoader().load_quant_config(config_path)

        assert payload == {"apiversion": "modelslim_v1", "spec": {"runner": "auto"}}

    def test_load_quant_config_reads_nested_task_when_present(self, tmp_path):
        """场景：YAML 使用嵌套 task。预期：从 task 抽取 apiversion/spec。"""
        config_path = tmp_path / "practice.yaml"
        config_path.write_text(
            "metadata:\n  config_id: x\ntask:\n  apiversion: modelslim_v0\n  spec: {}\n  ignored: true\n",
            encoding="utf-8",
        )

        payload = YamlQuantConfigLoader().load_quant_config(config_path)

        assert payload == {"apiversion": "modelslim_v0", "spec": {}}

    def test_load_quant_config_raises_error_when_yaml_not_mapping(self, tmp_path):
        """场景：YAML 根节点不是 mapping。预期：SchemaValidateError。"""
        config_path = tmp_path / "bad.yaml"
        config_path.write_text("- only\n- list\n", encoding="utf-8")

        with pytest.raises(SchemaValidateError, match="quant config must be a mapping"):
            YamlQuantConfigLoader().load_quant_config(config_path)
