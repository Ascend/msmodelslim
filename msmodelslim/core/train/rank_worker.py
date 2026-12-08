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

Generic default entry for a training rank. Task-specific processes (for example
QAT) provide their own entry module and never import this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from msmodelslim.core.train.config import TrainConfig
from msmodelslim.core.train.dataset.train_dataset_config import TrainDatasetConfig
from msmodelslim.core.train.trainer import CoreTrainer
from msmodelslim.core.train.worker import configure_worker_logging, parse_worker_args
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.validation.conversion import (
    convert_to_readable_dir,
    convert_to_readable_file,
    convert_to_writable_dir,
)


def _load_generic_sections(config_path: Path) -> Tuple[TrainConfig, TrainDatasetConfig]:
    """Load the task-agnostic ``train`` and ``dataset`` sections from YAML."""
    payload = yaml_safe_load(str(config_path))
    if not isinstance(payload, dict):
        raise SchemaValidateError(
            "train YAML root must be a mapping",
            action="Please provide a YAML document with train and dataset sections.",
        )
    if "train" not in payload or "dataset" not in payload:
        raise SchemaValidateError(
            "generic rank worker requires train and dataset sections",
            action="Please add both train and dataset sections to the YAML, or use a task-specific entry module.",
        )

    try:
        train_cfg = TrainConfig.model_validate(payload["train"])
        dataset_cfg = TrainDatasetConfig.model_validate(payload["dataset"])
    except Exception as exc:
        raise SchemaValidateError(
            f"invalid generic train YAML: {exc}",
            action="Please check the train and dataset sections against the generic training schema.",
        ) from exc
    return train_cfg, dataset_cfg


def train(argv: Optional[Sequence[str]] = None) -> Any:
    """Run the generic training lifecycle in one fresh rank process."""
    args = parse_worker_args(argv)
    configure_worker_logging()

    config_path = convert_to_readable_file(args.config, param_name="config")
    model_path = convert_to_readable_dir(args.model_path, param_name="model_path")
    save_path = convert_to_writable_dir(args.save_path, param_name="save_path")
    train_cfg, dataset_cfg = _load_generic_sections(config_path)

    get_logger().info(
        "generic rank worker: config=%s model_type=%s model_path=%s save_path=%s device=%s",
        config_path,
        args.model_type,
        model_path,
        save_path,
        args.device,
    )
    return CoreTrainer(
        model_type=args.model_type,
        model_path=model_path,
        train_cfg=train_cfg,
        dataset_cfg=dataset_cfg,
        output_dir=save_path,
        device=args.device,
    ).train()


if __name__ == "__main__":
    train()


__all__ = ["train"]
