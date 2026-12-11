#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:
        http://license.coscl.org.cn/MulanPSL2
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.

"""

# Device placement helpers for MiniMax-H3 calibration pipelines.

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _place_calibration_components(pipeline: Any, transformer_name: str, device_ids: list[int]) -> None:
    from accelerate import dispatch_model, infer_auto_device_map
    from accelerate.utils import get_balanced_memory

    primary_device = torch.device("npu", device_ids[0])
    no_split_classes = list(
        {
            type(module).__name__
            for module in pipeline.text_encoder.modules()
            if "DecoderLayer" in type(module).__name__ or "VisionBlock" in type(module).__name__
        }
    )
    # 66.7GB BF16 text_encoder 无法整载单卡（单卡可用约 61GiB）：
    # - 多卡：每卡限 40GiB，全量上 NPU，卡间由 accelerate device_map 搬运；
    # - 单卡：显式给 CPU 大预算，超出的层走 CPU offload（逐层上卡执行），避免 infer_auto_device_map 落到 disk。
    max_memory = {"cpu": "1024GiB", **{device_id: "40GiB" for device_id in device_ids}}
    max_memory = get_balanced_memory(
        pipeline.text_encoder,
        max_memory=max_memory,
        no_split_module_classes=no_split_classes,
        dtype=torch.bfloat16,
    )
    device_map = infer_auto_device_map(
        pipeline.text_encoder,
        max_memory=max_memory,
        no_split_module_classes=no_split_classes,
        dtype=torch.bfloat16,
    )
    for module_name, device_index in device_map.items():
        if device_index in ("cpu", "disk"):
            continue
        pipeline.text_encoder.get_submodule(module_name).to(torch.device("npu", int(device_index)))
    dispatch_model(
        pipeline.text_encoder,
        device_map=device_map,
        main_device=primary_device,
    )

    for component_name in ("vae", "audio_vae"):
        component = getattr(pipeline, component_name, None)
        if isinstance(component, nn.Module):
            component.to(primary_device, torch.bfloat16)

    transformer = getattr(pipeline, transformer_name)
    # 66.7GB BF16 text_encoder + 62GB transformer 无法整载单卡。transformer 同样走
    # NPU 分片 + CPU offload：给每卡一个小预算，其余 Block 由 accelerate hook 在
    # 前向时逐块上卡执行，避免整模型驻留 NPU 导致 OOM，也避免输入在 NPU、
    # 权重在 CPU 的设备不一致。
    no_split_transformer_classes = list(
        {type(module).__name__ for module in transformer.modules() if "Block" in type(module).__name__}
    )
    transformer_memory = {"cpu": "1024GiB", **{device_id: "12GiB" for device_id in device_ids}}
    transformer_memory = get_balanced_memory(
        transformer,
        max_memory=transformer_memory,
        no_split_module_classes=no_split_transformer_classes,
        dtype=torch.bfloat16,
    )
    transformer_device_map = infer_auto_device_map(
        transformer,
        max_memory=transformer_memory,
        no_split_module_classes=no_split_transformer_classes,
        dtype=torch.bfloat16,
    )
    # 多卡分片下，forward 里用输入创建的 index 张量（video_indices 等）留在主卡，
    # 与分布在其他卡的 proj_out/norm_out 等错位；固定顶层模块到主卡规避。
    top_primary_modules = [
        "rope",
        "proj_in",
        "audio_proj_in",
        "context_embedder",
        "token_refiner",
        "time_proj",
        "time_embedder",
        "norm_out",
        "proj_out",
        "audio_proj_out",
    ]
    for module_name in top_primary_modules:
        if module_name in transformer_device_map:
            transformer_device_map[module_name] = device_ids[0]
            transformer.get_submodule(module_name).to(primary_device, torch.bfloat16)
    for module_name, device_index in transformer_device_map.items():
        if device_index in ("cpu", "disk"):
            continue
        transformer.get_submodule(module_name).to(torch.device("npu", int(device_index)))
    dispatch_model(
        transformer,
        device_map=transformer_device_map,
        main_device=primary_device,
    )
    # rope 等 buffer-only 子模块不会获得 accelerate hook，必须显式放到执行设备，
    # 否则 rope 的 inv_freq 停留在 CPU 而 position_ids 在 NPU，前向报设备不一致。
    for module_name, buffer in transformer.named_buffers():
        if buffer.device.type != "npu":
            parent_name, _, leaf = module_name.rpartition(".")
            parent = transformer.get_submodule(parent_name) if parent_name else transformer
            parent.register_buffer(leaf, buffer.to(primary_device), persistent=False)
