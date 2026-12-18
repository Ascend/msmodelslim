# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from types import SimpleNamespace

import pytest
from torch import nn

from msmodelslim.core.graph import AdapterConfig, MappingConfig
from msmodelslim.core.quantization_algorithm.anti_outlier.flex_smooth.interface import FlexSmoothQuantInterface
from msmodelslim.core.quantization_algorithm.prquant.interface import PRQuantInterface


class _SubgraphAdapter(PRQuantInterface, FlexSmoothQuantInterface):
    def __init__(self, config):
        self.config = config

    def get_adapter_config_for_subgraph(self):
        return [self.config]

    def get_prquant_subgraph_configs(self):
        return self.get_adapter_config_for_subgraph()


@pytest.fixture
def up_down_adapter():
    def make(gate_name, up_name, down_name):
        config = AdapterConfig(
            subgraph_type="up-down",
            mapping=MappingConfig(source=up_name, targets=[down_name]),
            extra_config={"gate_proj_name": gate_name},
        )
        return _SubgraphAdapter(config)

    return make


@pytest.fixture
def non_fusion_adapter():
    def make(*targets):
        config = AdapterConfig(
            subgraph_type="up-down",
            mapping=MappingConfig(source=None, targets=list(targets)),
        )
        return _SubgraphAdapter(config)

    return make


@pytest.fixture
def qwen3_dense_adapter():
    from msmodelslim.model.qwen3.model_adapter import Qwen3ModelAdapter

    adapter = object.__new__(Qwen3ModelAdapter)
    adapter.config = SimpleNamespace(num_hidden_layers=1)
    return adapter


@pytest.fixture
def qwen3_moe_adapter():
    from msmodelslim.model.qwen3_moe.model_adapter import Qwen3MoeModelAdapter

    def make(config):
        adapter = object.__new__(Qwen3MoeModelAdapter)
        adapter.config = config
        return adapter

    return make


@pytest.fixture
def decoder_model():
    def make(layer):
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([layer])
        return model

    return make
