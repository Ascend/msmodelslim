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

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.quant_config_export_infra import QuantConfigExportInfra  # noqa: E402


class TestQuantConfigExportInfra:
    def test_export_quant_config_is_abstractmethod_when_not_implemented(self):
        class IncompleteExporter(QuantConfigExportInfra):
            pass

        with pytest.raises(TypeError):
            IncompleteExporter()  # pylint: disable=abstract-class-instantiated

    def test_concrete_exporter_implements_protocol_when_method_defined(self, tmp_path):
        class DummyExporter(QuantConfigExportInfra):
            def __init__(self):
                self.called = None

            def export_quant_config(self, quant_task, model_type: str, save_path: Path) -> None:
                self.called = (quant_task, model_type, save_path)

        exporter = DummyExporter()
        exporter.export_quant_config(object(), "transformers", tmp_path)
        assert exporter.called[1] == "transformers"
