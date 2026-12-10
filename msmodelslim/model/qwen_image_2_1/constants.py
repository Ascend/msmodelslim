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

# Qwen-Image-2.1 常量定义：目录布局 / 适配器标识 / block 匹配关键字 / 量化默认推理参数。

# 权重目录内的子目录（与 model_index.json 的 component 名一致）
TRANSFORMER_DIR = "transformer"
TEXT_ENCODER_DIR = "text_encoder"
VAE_DIR = "vae"
MODEL_INDEX_FILE = "model_index.json"
TRANSFORMER_CONFIG_FILE = "config.json"

# diffusers 侧类名（model_index.json / transformer/config.json 的 _class_name）
TRANSFORMER_CLASS_NAME = "QwenImage21Transformer2DModel"
PIPELINE_CLASS_NAME = "QwenImage21Pipeline"

# QwenImage21TransformerBlock -> 小写后命中 "transformerblock"
# 说明：must 与 generate_model_visit / generate_model_forward 使用同一关键字，保证二者序列一致。
TRANSFORMER_BLOCK_KEYWORD = "transformerblock"
# QwenImage21Transformer2DModel 下承载 32 个 block 的 ModuleList 属性名（用于逐层装载时留在 CPU）
TRANSFORMER_BLOCKS_ATTR = "transformer_blocks"

# 适配器标识
MODEL_PEDIGREE = "qwen_image_2_1"
TASK_TYPE = "qwen_image_2_1"
MODEL_TYPE = "Qwen-Image-2.1"

# 量化/校准默认推理参数（data-free 量化不实际推理时仅作为 model_args 兜底值）
DEFAULT_HEIGHT = 2048
DEFAULT_WIDTH = 2048
DEFAULT_OUTPUT_RESOLUTION = 2048
DEFAULT_NUM_INFERENCE_STEPS = 40
DEFAULT_TRUE_CFG_SCALE = 1.0
DEFAULT_SEED = 0
DEFAULT_NUM_IMAGES_PER_PROMPT = 1
DEFAULT_TORCH_DTYPE = "bfloat16"
# 量化校准不使用前缀 KV cache：开 cache 时 block 会额外收/回 layer_cache，
# 与逐层量化的“单 block 输入 -> 单 block 输出”模型不符，故固定关闭。
DEFAULT_USE_KV_CACHE = False

# 量化期逐层卸载（layer-wise）上下文使用的占位 prompt（仅在 enable_dump=True 时可能被用到）
PLACEHOLDER_PROMPT = "A ceramic teapot on a wooden table, soft window light, photorealistic."
