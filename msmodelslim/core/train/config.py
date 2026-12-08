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

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TrainConfig(BaseModel):
    """通用 ``train`` 段；字段名与 ``transformers.TrainingArguments`` 对齐。

    ``bf16``、``save_strategy``、``eval_strategy``、``metric_for_best_model`` 和
    ``greater_is_better`` 由 ``CoreTrainer`` 写死。这里使用 ``extra=forbid``，
    因此用户 YAML 写入这些字段会在配置校验阶段被拒绝。

    ``load_best_model_at_end`` 仅用于兼容 YAML 输入；``CoreTrainer`` 始终将
    ``TrainingArguments.load_best_model_at_end`` 写死为 ``False``。
    """

    model_config = ConfigDict(extra="forbid")

    num_train_epochs: float = Field(default=1.0, gt=0.0, description="训练轮数。")
    max_steps: int = Field(default=-1, ge=-1, description="最多优化器步数；-1 表示按 epoch 训练。")
    learning_rate: float = Field(default=1e-5, gt=0.0, description="普通权重的基础学习率。")
    lr_scheduler_type: str = Field(
        default="cosine",
        min_length=1,
        description="HuggingFace 学习率调度器，例如 linear、cosine。",
    )
    per_device_train_batch_size: int = Field(default=1, ge=1, description="单卡训练 batch size。")
    per_device_eval_batch_size: int = Field(default=1, ge=1, description="单卡评估 batch size。")
    gradient_accumulation_steps: int = Field(default=8, ge=1, description="梯度累积步数。")
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0, description="warmup 步数占比。")
    save_steps: int = Field(default=500, ge=1, description="每隔多少优化器步保存一次。")
    eval_steps: int = Field(default=500, ge=1, description="每隔多少优化器步评估一次。")
    eval_on_start: bool = Field(default=False, description="训练开始前是否先评估一次。")
    save_total_limit: Optional[int] = Field(default=None, ge=1, description="磁盘最多保留的 checkpoint 数。")
    load_best_model_at_end: bool = Field(
        default=False,
        description="兼容字段；后端固定为 false，不载回 best checkpoint。",
    )
    early_stopping_patience: int = Field(
        default=0,
        ge=0,
        description="连续多少次 eval 无改善后自动停止训练；0 表示关闭。",
    )
    early_stopping_threshold: float = Field(
        default=0.0,
        ge=0.0,
        description="判定 eval 指标改善所需的最小绝对幅度。",
    )
    save_only_model: bool = Field(default=False, description="仅保存模型权重，不保存优化器与调度器状态。")


__all__ = [
    "TrainConfig",
]
