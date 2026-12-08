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

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from torch import nn

from msmodelslim.core.const import DeviceType
from msmodelslim.core.train.config import TrainConfig
from msmodelslim.core.train.dataset.supervised_data_module import SupervisedDataModule
from msmodelslim.core.train.dataset.train_dataset_builder import TrainDatasetBuilder
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.core.train.hf_trainer import _CoreHFTrainer
from msmodelslim.core.train.protocol import ITrainModelLoader
from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.core.train.worker import (
    configure_worker_logging,
    initialize_process_group,
)
from msmodelslim.model import PluginModelFactory
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger

try:
    from transformers import TrainingArguments
except ImportError as _exc:  # pragma: no cover - environment guard
    raise UnsupportedError(
        "transformers is required for msmodelslim training",
        action="Please install transformers (and accelerate) before running msmodelslim train.",
    ) from _exc


class CoreTrainer:
    """Generic training entry: adapter, distributed setup, data/model, TrainerParts, loop."""

    def __init__(
        self,
        *,
        model_type: str,
        model_path: Path,
        train_cfg: TrainConfig,
        dataset_cfg: TrainDatasetConfig,
        output_dir: Path,
        device: DeviceType = DeviceType.NPU,
        build_parts: Optional[Callable[[nn.Module], TrainerParts]] = None,
    ) -> None:
        self.model_type = str(model_type)
        self.model_path = Path(model_path)
        self.train_cfg = train_cfg
        self.dataset_cfg = dataset_cfg
        self.output_dir = Path(output_dir)
        self.device = device
        self.build_parts = build_parts
        self.adapter: Any = None
        self.dist_info: Mapping[str, Any] = {}
        self.tokenizer: Any = None
        self.data_module: Optional[SupervisedDataModule] = None
        self.train_dataset: Any = None
        self.eval_dataset: Any = None
        self.model: Optional[nn.Module] = None
        self.parts: Optional[TrainerParts] = None
        self.args: Optional[TrainingArguments] = None
        self.trainer: Optional[_CoreHFTrainer] = None

    def train(self) -> Any:
        """Run the generic training lifecycle and return the HF ``TrainResult``."""
        # 1. 对齐本 rank 日志级别，并创建实现 ITrainModelLoader 的模型 adapter。
        configure_worker_logging()
        adapter = PluginModelFactory().create(
            model_type=self.model_type,
            model_path=self.model_path,
            trust_remote_code=False,
        )
        if not isinstance(adapter, ITrainModelLoader):
            raise SchemaValidateError(
                f"Model adapter {type(adapter).__name__} does not implement ITrainModelLoader",
                action="Please implement load_tokenizer_for_train / load_model_for_train on the adapter.",
            )
        self.adapter = adapter

        # 2. 选择本 rank 设备；多卡时初始化进程组。
        self.dist_info = initialize_process_group(self.device)

        # 3. 加载 tokenizer，并按 rank 分片构建 train/eval 数据集。
        model_max_length = int(self.dataset_cfg.model_max_length)
        tokenizer = adapter.load_tokenizer_for_train(model_max_length=model_max_length)
        self.tokenizer = tokenizer

        builder = TrainDatasetBuilder(
            self.dataset_cfg,
            tokenizer=tokenizer,
            max_length=model_max_length,
            rank=int(self.dist_info.get("process_index") or 0),
            world_size=int(self.dist_info.get("world_size") or 1),
        )
        self.data_module = SupervisedDataModule.from_builder(builder, tokenizer=tokenizer)
        self.train_dataset = self.data_module.train_dataset
        self.eval_dataset = self.data_module.eval_dataset

        # 4. 加载可训练模型（不含 device_map，设备放置交给 Accelerate/FSDP）。
        model = adapter.load_model_for_train()
        self.model = model

        # 5. 任务侧注入 TrainerParts（优化器、loss、checkpoint、eval 等）；未注入则用空壳。
        if self.build_parts is None:
            self.parts = TrainerParts(
                optimizer_cls=None,
                optimizer_groups=(),
                loss_fn=None,
                checkpoint_save=None,
            )
        else:
            self.parts = self.build_parts(model)
        if not isinstance(self.parts, TrainerParts):
            raise SchemaValidateError(
                f"build_parts must return TrainerParts, got {type(self.parts).__name__}",
                action="Please return TrainerParts from the task entry build_parts callback.",
            )
        # 数据与 collator 由数据模块统一提供；任务侧只在其未指定时被注入，
        # 避免每个任务各自复制一份「按 label_mode 掩码 + padding -100」的逻辑。
        if self.parts.data_collator is None:
            self.parts = dataclasses.replace(self.parts, data_collator=self.data_module.data_collator)

        # 6. 组装 TrainingArguments 与 HF Trainer，进入训练循环。
        self.args = self._build_training_args(has_eval_dataset=self.eval_dataset is not None)
        self.trainer = _CoreHFTrainer(
            parts=self.parts,
            model=model,
            args=self.args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=tokenizer,
            checkpoint_keep_limit=self.train_cfg.save_total_limit,
        )
        get_logger().info(
            "===========TRAIN LOOP=========== output_dir=%s model_type=%s train_samples=%s eval_samples=%s",
            self.output_dir,
            self.model_type,
            len(self.train_dataset) if self.train_dataset is not None else 0,
            len(self.eval_dataset) if self.eval_dataset is not None else 0,
        )
        return self.trainer.train()

    def _build_training_args(self, *, has_eval_dataset: bool) -> TrainingArguments:
        cfg = self.train_cfg
        valid_fields = {field.name for field in dataclasses.fields(TrainingArguments)}
        eval_strategy_key = "eval_strategy" if "eval_strategy" in valid_fields else "evaluation_strategy"

        values: Dict[str, Any] = {
            "output_dir": str(self.output_dir),
            "use_cpu": self.device == DeviceType.CPU,
            "num_train_epochs": float(cfg.num_train_epochs),
            "max_steps": int(cfg.max_steps),
            "learning_rate": float(cfg.learning_rate),
            "lr_scheduler_type": str(cfg.lr_scheduler_type),
            "per_device_train_batch_size": int(cfg.per_device_train_batch_size),
            "per_device_eval_batch_size": int(cfg.per_device_eval_batch_size),
            "gradient_accumulation_steps": int(cfg.gradient_accumulation_steps),
            "save_strategy": "steps",
            "save_steps": int(cfg.save_steps),
            "save_total_limit": cfg.save_total_limit,
            "load_best_model_at_end": False,
            "eval_on_start": bool(cfg.eval_on_start and has_eval_dataset),
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "bf16": True,
            "logging_steps": 1,
            "report_to": [],
            "remove_unused_columns": True,
            "save_safetensors": True,
            "group_by_length": True,
            "prediction_loss_only": True,
            "save_only_model": bool(cfg.save_only_model),
        }
        if cfg.load_best_model_at_end:
            get_logger().warning(
                "train.load_best_model_at_end=%s is accepted for compatibility but forced to false.",
                cfg.load_best_model_at_end,
            )
        if has_eval_dataset:
            values[eval_strategy_key] = "steps"
            values["eval_steps"] = int(cfg.eval_steps)
        else:
            values[eval_strategy_key] = "no"

        if "warmup_ratio" in valid_fields:
            values["warmup_ratio"] = float(cfg.warmup_ratio)
        else:
            values["warmup_steps"] = 0
            get_logger().warning(
                "TrainingArguments has no warmup_ratio field; using warmup_steps=0 (configured warmup_ratio=%s).",
                cfg.warmup_ratio,
            )

        kwargs = {key: value for key, value in values.items() if key in valid_fields and value is not None}
        return TrainingArguments(**kwargs)


__all__ = ["CoreTrainer", "_CoreHFTrainer"]
