#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.app.train.qat.checkpoint import QATCheckpointSaver
from msmodelslim.app.train.qat.config import QATConfig
from msmodelslim.app.train.qat.loss.chunked_ce import ChunkedCrossEntropyLoss
from msmodelslim.app.train.qat.optimizer.log_space import RelativeAlphaAdamW
from msmodelslim.app.train.qat.trainer_parts import build_qat_trainer_parts
from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.utils.exception import SchemaValidateError


def _model():
    model = nn.Linear(2, 2)
    model.config = SimpleNamespace(use_cache=True)
    model.register_parameter("weight_clip_val", nn.Parameter(torch.ones(1)))
    return model


def _config(update_type="log_space"):
    return SimpleNamespace(
        algorithm=["paretoq"],
        train=SimpleNamespace(learning_rate=0.01),
        qat=QATConfig.model_validate(
            {
                "fake_quant_after_n_steps": 5,
                "optimizer": {"qparam_update": {"type": update_type}},
                "loss": {"type": "chunked_ce", "ce_chunk_size": 8},
            }
        ),
    )


def _install_hook(monkeypatch, qparam_names=("weight_clip_val",)):
    calls = []

    class _Hook:
        def pre_train(self, ctx):
            calls.append(ctx.model)
            ctx.extra["qparam_names"] = list(qparam_names)

    hook = _Hook()
    monkeypatch.setattr(
        "msmodelslim.app.train.qat.trainer_parts._assemble_hooks",
        lambda config: [hook],
    )
    return hook, calls


def test_build_qat_trainer_parts_returns_log_space_objects(monkeypatch):
    hook, calls = _install_hook(monkeypatch)
    model = _model()

    parts = build_qat_trainer_parts(
        _config("log_space"),
        model=model,
        source_model_path="/model",
    )

    assert isinstance(parts, TrainerParts)
    assert calls == [model]
    assert parts.hooks == (hook.pre_train,)
    param = nn.Parameter(torch.zeros(1))
    optimizer = parts.optimizer_cls([{"params": [param]}], lr=1e-4)
    assert isinstance(optimizer, RelativeAlphaAdamW)
    assert optimizer._alpha_min_ratio == 0.5
    assert optimizer._alpha_max_ratio == 2.0
    assert isinstance(parts.loss_fn, ChunkedCrossEntropyLoss)
    assert parts.loss_fn.chunk_size == 8
    assert isinstance(parts.checkpoint_save.__self__, QATCheckpointSaver)
    assert parts.checkpoint_save.__self__.source_model_path == "/model"
    assert parts.callbacks
    assert parts.log_metrics is not None
    assert parts.data_collator is None  # 由 CoreTrainer 注入数据模块的 collator
    assert any(group["qat_group"] == "qparam" for group in parts.optimizer_groups)
    assert model.config.use_cache is False


@pytest.mark.parametrize("update_type", ["adamw", "sgd"])
def test_build_qat_trainer_parts_keeps_groups_with_default_adamw(monkeypatch, update_type):
    _install_hook(monkeypatch)

    parts = build_qat_trainer_parts(
        _config(update_type),
        model=_model(),
    )

    assert parts.optimizer_cls is None
    assert parts.optimizer_groups


def test_build_qat_trainer_parts_rejects_empty_qparam_names(monkeypatch):
    _install_hook(monkeypatch, qparam_names=())

    with pytest.raises(SchemaValidateError, match="qparam_names"):
        build_qat_trainer_parts(
            _config(),
            model=_model(),
        )


def test_build_qat_trainer_parts_rejects_multiple_algorithms():
    config = _config()
    config.algorithm = ["paretoq", "paretoq"]

    with pytest.raises(SchemaValidateError, match="exactly one algorithm"):
        build_qat_trainer_parts(
            config,
            model=_model(),
        )
