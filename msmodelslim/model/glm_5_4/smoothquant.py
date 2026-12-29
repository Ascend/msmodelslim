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

from typing import List

from msmodelslim.core.graph import AdapterConfig, FusionConfig, MappingConfig

from .model import expert_ep_range, has_indexer, is_sparse_mlp
from .quarot import nextn_layer_count


def build_subgraph_config(text_config) -> List[AdapterConfig]:
    _, _, expert_start, expert_end = expert_ep_range(text_config)
    num_kv_heads = getattr(text_config, "num_key_value_heads", text_config.num_attention_heads)
    adapter_config = []
    extra_layers = nextn_layer_count(text_config)
    for layer_idx in range(text_config.num_hidden_layers + extra_layers):
        prefix = f"model.language_model.layers.{layer_idx}"
        input_targets = [
            f"{prefix}.self_attn.q_a_proj",
            f"{prefix}.self_attn.kv_a_proj_with_mqa",
        ]
        qa_targets = [f"{prefix}.self_attn.q_b_proj"]
        if has_indexer(text_config, layer_idx):
            input_targets.extend([f"{prefix}.self_attn.indexer.wk", f"{prefix}.self_attn.indexer.weights_proj"])
            qa_targets.append(f"{prefix}.self_attn.indexer.wq_b")
        adapter_config.extend(
            [
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=MappingConfig(
                        source=f"{prefix}.self_attn.kv_b_proj",
                        targets=[f"{prefix}.self_attn.o_proj"],
                    ),
                    extra_config={"group_method": "max"},
                    fusion=FusionConfig(
                        fusion_type="kv",
                        num_attention_heads=text_config.num_attention_heads,
                        num_key_value_heads=num_kv_heads,
                        custom_config={
                            "qk_nope_head_dim": text_config.qk_nope_head_dim,
                            "v_head_dim": text_config.v_head_dim,
                        },
                    ),
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(source=f"{prefix}.input_layernorm", targets=input_targets),
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=MappingConfig(source=f"{prefix}.self_attn.q_a_layernorm", targets=qa_targets),
                ),
            ]
        )
        if is_sparse_mlp(text_config, layer_idx):
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"{prefix}.mlp.shared_experts.up_proj",
                        targets=[f"{prefix}.mlp.shared_experts.down_proj"],
                    ),
                )
            )
            for expert in range(expert_start, expert_end):
                adapter_config.append(
                    AdapterConfig(
                        subgraph_type="up-down",
                        mapping=MappingConfig(
                            source=f"{prefix}.mlp.experts.{expert}.up_proj",
                            targets=[f"{prefix}.mlp.experts.{expert}.down_proj"],
                        ),
                    )
                )
        else:
            adapter_config.append(
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=MappingConfig(
                        source=f"{prefix}.mlp.up_proj",
                        targets=[f"{prefix}.mlp.down_proj"],
                    ),
                )
            )
    return adapter_config
