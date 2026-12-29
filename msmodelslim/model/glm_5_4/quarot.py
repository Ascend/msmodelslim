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

import torch

from msmodelslim.model.interface_hub import QuaRotInterface

from .model import expert_ep_range, has_indexer, is_sparse_mlp

PREFIX = "model.language_model.layers"


def _expert_range(config):
    """Local routed-expert range for this rank (full range in single-card mode)."""
    _, _, start, end = expert_ep_range(config)
    return start, end


def nextn_layer_count(config) -> int:
    """MTP layers stored after the physical stack.

    The reference loader ignores them. Set ``include_nextn_quant`` to False to
    leave them out. The default follows ``num_nextn_predict_layers``.
    """
    if getattr(config, "include_nextn_quant", True) is False:
        return 0
    return int(getattr(config, "num_nextn_predict_layers", 0) or 0)


def _layer_span(config):
    return range(int(config.num_hidden_layers) + nextn_layer_count(config))


def get_ln_fuse_map(config):
    """Norm fusion map; the adapter schedules the main output norm in pre_run.

    Shared layers stay in this map. Their weights are still on disk when pre_run
    executes, and fusing them there would materialize the whole loop block.
    """
    ln_linear_map = {}
    expert_start, expert_end = _expert_range(config)
    for layer_idx in _layer_span(config):
        prefix = f"{PREFIX}.{layer_idx}"
        input_targets = [
            f"{prefix}.self_attn.q_a_proj",
            f"{prefix}.self_attn.kv_a_proj_with_mqa",
        ]
        qa_targets = [f"{prefix}.self_attn.q_b_proj"]
        if has_indexer(config, layer_idx):
            input_targets.extend(
                [
                    f"{prefix}.self_attn.indexer.wk",
                    f"{prefix}.self_attn.indexer.weights_proj",
                ]
            )
            qa_targets.append(f"{prefix}.self_attn.indexer.wq_b")
        ln_linear_map[f"{prefix}.input_layernorm"] = input_targets
        ln_linear_map[f"{prefix}.self_attn.q_a_layernorm"] = qa_targets
        ln_linear_map[f"{prefix}.self_attn.kv_a_layernorm"] = [f"{prefix}.self_attn.kv_b_proj"]
        if is_sparse_mlp(config, layer_idx):
            post_targets = [
                f"{prefix}.mlp.experts.{expert}.{proj}"
                for proj in ("gate_proj", "up_proj")
                for expert in range(expert_start, expert_end)
            ]
            post_targets.extend(f"{prefix}.mlp.shared_experts.{proj}" for proj in ("gate_proj", "up_proj"))
            post_targets.append(f"{prefix}.mlp.gate")
        else:
            post_targets = [f"{prefix}.mlp.gate_proj", f"{prefix}.mlp.up_proj"]
        ln_linear_map[f"{prefix}.post_attention_layernorm"] = post_targets
        if layer_idx >= int(config.num_hidden_layers):
            ln_linear_map[(f"{prefix}.enorm", f"{prefix}.hnorm")] = [f"{prefix}.eh_proj"]
            ln_linear_map[f"{prefix}.shared_head.norm"] = [f"{prefix}.shared_head.head"]
    ln_linear_map["model.language_model.norm"] = ["lm_head"]
    return ln_linear_map


def get_rotate_map(config, block_size):
    """Pre-run rotates the embedding, main head and damp gates. Decoders rotate on yield.

    Damp gates are already on the skeleton, so one pre_run right-rotation keeps the
    saved weights in the same basis as the residual stream. Shared layers stay out of
    pre_run: their weights are not loaded yet. The float preview rotates a temporary
    copy of each shared layer and drops it; the yielded copy is rotated once.
    """
    rot = QuaRotInterface.get_rotate_command(
        size=config.hidden_size,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_b_proj = QuaRotInterface.get_rotate_command(
        size=config.q_lora_rank,
        mode=QuaRotInterface.QuaRotMode.BLOCK_HADAMARD_SHIFTED,
        block_size=block_size,
    )
    rot_uv = QuaRotInterface.get_rotate_command(
        size=config.v_head_dim,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    rot_kv_b_proj = QuaRotInterface.get_rotate_command(
        size=config.kv_lora_rank,
        mode=QuaRotInterface.QuaRotMode.HADAMARD,
        block_size=block_size,
    )
    pre_run_right = {"model.language_model.embed_tokens": rot}
    for cycle in range(int(config.loop_cycles)):
        pre_run_right[f"model.language_model.loop_damp_gates.{cycle}"] = rot
    # MTP calibration uses the main head to choose the final shifted token.
    # It must already accept rotated hidden states when that forward runs.
    pre_run_right["lm_head"] = rot
    pre_run = QuaRotInterface.RotatePair(left_rot={}, right_rot=pre_run_right)
    left_rot = {}
    right_rot = {}
    expert_start, expert_end = _expert_range(config)
    for layer_idx in _layer_span(config):
        prefix = f"{PREFIX}.{layer_idx}"
        right_rot[f"{prefix}.self_attn.q_a_proj"] = rot
        right_rot[f"{prefix}.self_attn.kv_a_proj_with_mqa"] = rot
        left_rot[f"{prefix}.self_attn.o_proj"] = rot
        if has_indexer(config, layer_idx):
            right_rot[f"{prefix}.self_attn.indexer.wk"] = rot
            right_rot[f"{prefix}.self_attn.indexer.weights_proj"] = rot
        if is_sparse_mlp(config, layer_idx):
            for expert in range(expert_start, expert_end):
                right_rot[f"{prefix}.mlp.experts.{expert}.gate_proj"] = rot
                right_rot[f"{prefix}.mlp.experts.{expert}.up_proj"] = rot
                left_rot[f"{prefix}.mlp.experts.{expert}.down_proj"] = rot
            right_rot[f"{prefix}.mlp.shared_experts.gate_proj"] = rot
            right_rot[f"{prefix}.mlp.shared_experts.up_proj"] = rot
            left_rot[f"{prefix}.mlp.shared_experts.down_proj"] = rot
            right_rot[f"{prefix}.mlp.gate"] = rot
        else:
            right_rot[f"{prefix}.mlp.gate_proj"] = rot
            right_rot[f"{prefix}.mlp.up_proj"] = rot
            left_rot[f"{prefix}.mlp.down_proj"] = rot
        if layer_idx >= int(config.num_hidden_layers):
            # eh_proj reads rotated embed and hidden halves, and writes a rotated residual.
            right_rot[f"{prefix}.embed_tokens"] = rot
            right_rot[f"{prefix}.eh_proj"] = torch.block_diag(rot, rot)
            left_rot[f"{prefix}.eh_proj"] = rot
            right_rot[f"{prefix}.shared_head.head"] = rot
    rot_pairs = {"rot": QuaRotInterface.RotatePair(left_rot=left_rot, right_rot=right_rot)}

    left_b, right_b = {}, {}
    for layer_idx in _layer_span(config):
        prefix = f"{PREFIX}.{layer_idx}"
        left_b[f"{prefix}.self_attn.q_a_proj"] = rot_b_proj
        right_b[f"{prefix}.self_attn.q_b_proj"] = rot_b_proj
        if has_indexer(config, layer_idx):
            right_b[f"{prefix}.self_attn.indexer.wq_b"] = rot_b_proj
    rot_pairs["rot_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_b, right_rot=right_b)

    left_uv, right_uv = {}, {}
    for layer_idx in _layer_span(config):
        prefix = f"{PREFIX}.{layer_idx}"
        left_uv[f"{prefix}.self_attn.kv_b_proj"] = [
            torch.eye(config.qk_nope_head_dim, dtype=rot_uv.dtype, device=rot_uv.device),
            rot_uv,
        ]
        right_uv[f"{prefix}.self_attn.o_proj"] = rot_uv
    rot_pairs["rot_uv"] = QuaRotInterface.RotatePair(left_rot=left_uv, right_rot=right_uv)

    left_kv, right_kv = {}, {}
    for layer_idx in _layer_span(config):
        prefix = f"{PREFIX}.{layer_idx}"
        left_kv[f"{prefix}.self_attn.kv_a_proj_with_mqa"] = [
            rot_kv_b_proj,
            torch.eye(config.qk_rope_head_dim, dtype=rot_kv_b_proj.dtype, device=rot_kv_b_proj.device),
        ]
        right_kv[f"{prefix}.self_attn.kv_b_proj"] = rot_kv_b_proj
    rot_pairs["rot_kv_b_proj"] = QuaRotInterface.RotatePair(left_rot=left_kv, right_rot=right_kv)
    return pre_run, rot_pairs, rot
