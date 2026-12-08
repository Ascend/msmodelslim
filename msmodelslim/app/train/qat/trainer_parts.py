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

from typing import Any, Dict, List, Optional, Sequence

from msmodelslim.app.train.qat.algorithm_train_hook import AlgorithmTrainHook
from msmodelslim.app.train.qat.checkpoint import QATCheckpointSaver
from msmodelslim.app.train.qat.fake_quant_schedule import (
    FakeQuantScheduleCallback,
    QATEarlyStoppingCallback,
    WeightClipClampCallback,
)
from msmodelslim.app.train.qat.loss.registry import require as require_loss
from msmodelslim.app.train.qat.metrics import QATLogMetrics
from msmodelslim.app.train.qat.optimizer.qparam_group_builder import (
    QParamGroupBuilder,
    matches_qparam,
)
from msmodelslim.app.train.qat.optimizer.registry import resolve as resolve_optimizer
from msmodelslim.app.train.qat.protocol import ITrainHook, TrainHookContext
from msmodelslim.core.quantization_algorithm.qat.config import TrainAlgorithmConfig
from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.plugin import TypedFactory


def _algorithm_configs(config: Any) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for algorithm in config.algorithm:
        if hasattr(algorithm, "model_dump"):
            payload.append(algorithm.model_dump(mode="python", by_alias=False))
        elif isinstance(algorithm, dict):
            payload.append(dict(algorithm))
    return payload


def _assemble_hooks(config: Any) -> List[ITrainHook]:
    if len(config.algorithm) != 1:
        raise SchemaValidateError(
            f"MVP supports exactly one algorithm, got {len(config.algorithm)}",
            action="Please set algorithm to a single paretoq block.",
        )
    factory = TypedFactory[Any](config_base_class=TrainAlgorithmConfig)
    return [AlgorithmTrainHook(config.algorithm[0], factory)]


def _apply_trainable_scope(
    model: Any,
    scope: str,
    qparam_names: Sequence[str],
) -> None:
    """Restrict trainable parameters according to ``qat.trainable_scope``.

    qparam / 量化层权重的识别依赖算法回报的 ``qparam_names``，不写死参数名。
    """
    normalized = str(scope or "all").strip().lower()
    qnames = tuple(qparam_names)
    # 带有任一 qparam 属性的模块，其 ``.weight`` 视为量化权重。
    quantized_weight_names = {
        f"{module_name}.weight"
        for module_name, module in model.named_modules()
        if any(getattr(module, qname, None) is not None for qname in qnames)
    }
    trainable = 0
    frozen = 0
    for name, param in model.named_parameters():
        is_qparam = matches_qparam(name, qnames)
        if normalized == "all":
            keep = True
        elif normalized == "quantized_only":
            keep = is_qparam or name in quantized_weight_names
        elif normalized == "qparam_only":
            keep = is_qparam
        elif normalized == "float_only":
            keep = (
                not is_qparam
                and name not in quantized_weight_names
                and not name.startswith("lm_head.")
                and not name.startswith("model.embed_tokens.")
            )
        else:  # freeze_head
            keep = not (name.startswith("lm_head.") or name.startswith("model.embed_tokens."))
        param.requires_grad = bool(keep)
        if keep:
            trainable += param.numel()
        else:
            frozen += param.numel()
    trainable_names = [name for name, param in model.named_parameters() if param.requires_grad]
    get_logger().info(
        "QAT trainable_scope=%s qparam_names=%s: trainable_tensors=%s trainable_elems=%s "
        "frozen_tensors=%s frozen_elems=%s",
        normalized,
        list(qnames),
        len(trainable_names),
        trainable,
        sum(1 for _name, param in model.named_parameters() if not param.requires_grad),
        frozen,
    )


def _build_callbacks(config):
    """装配回调：伪量化调度 + （可选）按 eval_loss 早停。"""
    callbacks = [
        FakeQuantScheduleCallback(config.qat.fake_quant_after_n_steps),
        WeightClipClampCallback(),
    ]
    patience = int(getattr(config.train, "early_stopping_patience", 0) or 0)
    if patience > 0:
        threshold = float(getattr(config.train, "early_stopping_threshold", 0.0) or 0.0)
        callbacks.append(QATEarlyStoppingCallback(patience=patience, threshold=threshold))
        get_logger().info(
            "QAT early stopping enabled: patience=%d threshold=%.6f (metric=eval_loss)",
            patience,
            threshold,
        )
    return tuple(callbacks)


def build_qat_trainer_parts(
    config: Any,
    *,
    model: Any,
    source_model_path: Optional[str] = None,
) -> TrainerParts:
    # 按 algorithm 配置组装训练 hooks，并在已加载的模型上执行 pre_train。
    hooks = _assemble_hooks(config)
    ctx = TrainHookContext(model=model)
    for hook in hooks:
        hook.pre_train(ctx)
    # pre_train 把可训练量化参数名写回上下文；空名单说明算法没有完成注入。
    qparam_names = list(ctx.extra.get("qparam_names") or [])
    if not qparam_names:
        raise SchemaValidateError(
            "qparam_names is empty; algorithm inject did not report trainable quant params",
            action="Please ensure the QAT algorithm rewrites the model and reports qparam_names.",
        )
    # 训练阶段关闭 KV cache，避免和伪量化前向互相干扰。
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False

    # 按 qat.trainable_scope 设置 requires_grad
    _apply_trainable_scope(model, config.qat.trainable_scope, qparam_names)

    # 量化参数单独成组，学习率按 qparam_lr_scale 缩放，权重衰减为 0。
    update_cfg = config.qat.optimizer.qparam_update
    lr_group_rules = (
        (rule.patterns, rule.model_dump(exclude_none=True, exclude={"patterns"}))
        for rule in config.qat.optimizer.lr_groups
    )
    groups = QParamGroupBuilder(
        qparam_names,
        config.qat.optimizer.qparam_lr_scale,
        lr_groups=lr_group_rules,
    ).build(
        model,
        base_lr=float(config.train.learning_rate),
        weight_decay=0.0,
    )
    # 按 YAML 的 qparam_update.type 取出已绑定构造参数的优化器。
    optimizer_cls = resolve_optimizer(update_cfg)
    # 按 YAML 选择 loss，并构造携带 qparam 元数据的 checkpoint 保存器。
    loss_cls = require_loss(config.qat.loss.type)
    loss_fn = loss_cls(chunk_size=config.qat.loss.ce_chunk_size)
    # 构造 QAT checkpoint 保存器（携带 qparam 名、算法配置与源模型路径）。
    checkpoint_saver = QATCheckpointSaver(
        qparam_names=qparam_names,
        algorithm_cfg=_algorithm_configs(config),
        source_model_path=source_model_path,
    )
    # 打包成通用 TrainerParts。CoreTrainer 只消费这些对象，不认识 QAT 类型。
    parts = TrainerParts(
        optimizer_cls=optimizer_cls,
        optimizer_groups=groups,
        loss_fn=loss_fn,
        checkpoint_save=checkpoint_saver.save,
        hooks=tuple(hook.pre_train for hook in hooks),
        callbacks=_build_callbacks(config),
        log_metrics=QATLogMetrics(qparam_names),
    )
    get_logger().info(
        "QAT TrainerParts ready: qparam_names=%s optimizer=%s loss=%s qparam_groups=%d",
        qparam_names,
        optimizer_cls.__name__ if optimizer_cls is not None else "default AdamW",
        type(loss_fn).__name__,
        sum(len(group["params"]) for group in groups if group.get("qat_group") == "qparam"),
    )
    return parts


__all__ = ["build_qat_trainer_parts"]
