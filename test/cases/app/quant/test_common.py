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

from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.common import (  # noqa: E402
    adapt_processor_for_runner,
    apply_model_adapter_spec,
    create_quant_task_from_path,
    require_injected,
)
from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra  # noqa: E402
from msmodelslim.core.task.quant.interface import IQuantTaskFactory  # noqa: E402
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import AscendV1Config  # noqa: E402
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed import (  # noqa: E402
    DistributedAscendV1Config,
    upgrade_ascendv1_for_distributed,
)
from msmodelslim.core.const import RunnerType  # noqa: E402
from msmodelslim.utils.exception import SchemaValidateError, ToDoError  # noqa: E402


class _DemoAdapterConfig(BaseModel):
    scale: int = Field(ge=1)


class TestRequireInjected:
    def test_require_injected_return_value_when_type_matches(self):
        sentinel = ["ok"]
        assert require_injected("dataset_loader", sentinel, "ModelQuantApplication", list) is sentinel

    def test_require_injected_raise_todo_error_when_value_none(self):
        with pytest.raises(ToDoError, match="dataset_loader is required") as ctx:
            require_injected("dataset_loader", None, "ModelQuantApplication", list)
        assert "inject dataset_loader" in (ctx.value.action or "")

    def test_require_injected_raise_todo_error_when_type_mismatches(self):
        with pytest.raises(ToDoError, match="dataset_loader must be list") as ctx:
            require_injected("dataset_loader", object(), "ModelQuantApplication", list)
        assert "valid list" in (ctx.value.action or "")


class TestCreateQuantTaskFromPath:
    """测试 create_quant_task_from_path：infra 读配置 + factory 创建任务。"""

    def test_create_quant_task_from_path_returns_task_when_infra_and_factory_ok(self, tmp_path):
        """场景：注入 load infra 与 factory。预期：先 load 再 create。"""
        config_path = tmp_path / "task.yaml"
        load_infra = MagicMock(spec=QuantConfigLoadInfra)
        load_infra.load_quant_config.return_value = {"apiversion": "modelslim_v1", "spec": {}}
        task_factory = MagicMock(spec=IQuantTaskFactory)
        expected = MagicMock(name="task")
        task_factory.create.return_value = expected

        result = create_quant_task_from_path(config_path, task_factory, load_infra, "LLMQuantApplication")

        load_infra.load_quant_config.assert_called_once_with(config_path)
        task_factory.create.assert_called_once_with({"apiversion": "modelslim_v1", "spec": {}})
        assert result is expected

    def test_create_quant_task_from_path_raise_todo_error_when_load_infra_none(self, tmp_path):
        """场景：未注入 load infra。预期：ToDoError。"""
        with pytest.raises(ToDoError, match="quant_config_load_infra is required"):
            create_quant_task_from_path(
                tmp_path / "task.yaml",
                MagicMock(spec=IQuantTaskFactory),
                None,
                "LLMQuantApplication",
            )


class TestUpgradeAscendV1ForDistributed:
    def test_upgrade_ascendv1_for_distributed_return_distributed_config_when_plain_ascendv1(self):
        original = AscendV1Config(save_directory="/test", part_file_size=4, ext={"k": "v"})
        converted = upgrade_ascendv1_for_distributed(original)
        assert isinstance(converted, DistributedAscendV1Config)
        assert converted.save_directory == "/test"
        assert converted.part_file_size == 4
        assert converted.ext == {"k": "v"}
        assert converted.type == "ascendv1_saver_distributed"

    def test_upgrade_ascendv1_for_distributed_return_same_instance_when_already_distributed(self):
        original = DistributedAscendV1Config(save_directory="/test")
        assert upgrade_ascendv1_for_distributed(original) is original

    def test_upgrade_ascendv1_for_distributed_return_original_when_not_ascendv1(self):
        original = {"type": "other"}
        assert upgrade_ascendv1_for_distributed(original) is original


class TestAdaptProcessorForRunner:
    def test_adapt_processor_for_runner_return_distributed_config_when_dp_layer_wise(self):
        original = AscendV1Config(save_directory="/test", part_file_size=2)
        converted = adapt_processor_for_runner(original, RunnerType.DP_LAYER_WISE)
        assert isinstance(converted, DistributedAscendV1Config)
        assert converted.save_directory == "/test"
        assert converted.part_file_size == 2

    def test_adapt_processor_for_runner_return_original_when_runner_not_dp(self):
        original = AscendV1Config(save_directory="/test")
        assert adapt_processor_for_runner(original, RunnerType.LAYER_WISE) is original

    def test_adapt_processor_for_runner_return_same_instance_when_already_distributed(self):
        original = DistributedAscendV1Config(save_directory="/test")
        assert adapt_processor_for_runner(original, RunnerType.DP_LAYER_WISE) is original


class TestApplyModelAdapterSpec:
    def test_apply_model_adapter_spec_noop_when_empty(self):
        factory = MagicMock()
        adapter = MagicMock()
        spec = MagicMock()
        spec.model_adapter = {}
        apply_model_adapter_spec(factory, adapter, "demo", spec)
        adapter.apply_adapter_config.assert_not_called()
        factory.get_adapter_config_class.assert_not_called()

    def test_apply_model_adapter_spec_apply_when_valid(self):
        factory = MagicMock()
        factory.get_adapter_config_class.return_value = _DemoAdapterConfig
        adapter = MagicMock()
        spec = MagicMock()
        spec.model_adapter = {"scale": 2}
        apply_model_adapter_spec(factory, adapter, "demo", spec)
        factory.get_adapter_config_class.assert_called_once_with("demo")
        adapter.apply_adapter_config.assert_called_once()
        cfg = adapter.apply_adapter_config.call_args.args[0]
        assert isinstance(cfg, _DemoAdapterConfig)
        assert cfg.scale == 2

    def test_apply_model_adapter_spec_raise_when_invalid_params(self):
        factory = MagicMock()
        factory.get_adapter_config_class.return_value = _DemoAdapterConfig
        adapter = MagicMock()
        spec = MagicMock()
        spec.model_adapter = {"scale": 0}
        with pytest.raises(Exception):
            apply_model_adapter_spec(factory, adapter, "demo", spec)
        adapter.apply_adapter_config.assert_not_called()

    def test_apply_model_adapter_spec_raise_when_adapter_rejects(self):
        factory = MagicMock()
        factory.get_adapter_config_class.return_value = _DemoAdapterConfig
        adapter = object()
        spec = MagicMock()
        spec.model_adapter = {"scale": 2}
        with pytest.raises(SchemaValidateError, match="does not accept model-adapter"):
            apply_model_adapter_spec(factory, adapter, "demo", spec)
