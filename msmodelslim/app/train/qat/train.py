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

from typing import Optional, Sequence

from msmodelslim.app.train.proxy.task import load_train_task_config
from msmodelslim.app.train.qat.trainer_parts import build_qat_trainer_parts
from msmodelslim.core.train.trainer import CoreTrainer
from msmodelslim.core.train.worker import configure_worker_logging, parse_worker_args
from msmodelslim.utils.validation.conversion import (
    convert_to_readable_dir,
    convert_to_writable_dir,
)


def train(argv: Optional[Sequence[str]] = None) -> None:
    """QAT per-rank entry: parse args, rebuild YAML, inject QAT parts into CoreTrainer."""
    # 解析 accelerate launch 透传的路径、设备和 YAML 参数，并按父进程日志级别配置本 rank。
    args = parse_worker_args(argv)
    configure_worker_logging()
    # 子进程重新读取同一份 YAML。活的配置对象过不了进程边界。
    config = load_train_task_config(args.config)

    # 只确认模型目录可读、保存目录可写，不在这里加载权重。
    model_path = convert_to_readable_dir(args.model_path, param_name="model_path")
    save_path = convert_to_writable_dir(args.save_path, param_name="save_path")

    # CoreTrainer 加载模型后才调用。pre_train 需要已加载的模型，optimizer groups 依赖它写出的 qparam_names。
    def build_parts(model):
        return build_qat_trainer_parts(
            config,
            model=model,
            source_model_path=str(model_path),
        )

    # 通用准备留在 CoreTrainer：创建 adapter、初始化进程组、加载 tokenizer / 数据集 / 模型，再进入训练循环。
    CoreTrainer(
        model_type=args.model_type,
        model_path=model_path,
        train_cfg=config.train,
        dataset_cfg=config.dataset,
        output_dir=save_path,
        device=args.device,
        build_parts=build_parts,
    ).train()


if __name__ == "__main__":
    train()


__all__ = ["train"]
