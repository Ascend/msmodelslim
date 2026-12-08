#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=unnecessary-lambda,use-implicit-booleaness-not-comparison

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import nn

from msmodelslim.app.train.qat import metrics as metrics_module
from msmodelslim.app.train.qat.metrics import (
    QATLogMetrics,
    QParamStats,
    QParamStatsCollector,
    qparam_summary_distributed,
)


class _QParamModel(nn.Module):
    def __init__(self, values=(1.0, 2.0, 3.0)):
        super().__init__()
        self.proj = nn.Linear(2, 1, bias=False)
        self.proj.weight_clip_val = nn.Parameter(torch.tensor(list(values)))


def test_QParamStats_is_frozen_value_object_when_constructed():
    stats = QParamStats(count=3, mean=2.0, vmin=1.0, vmax=3.0)

    assert (stats.count, stats.mean, stats.vmin, stats.vmax) == (3, 2.0, 1.0, 3.0)
    with pytest.raises(Exception):
        stats.count = 4


def test_qparam_summary_distributed_returns_none_when_no_param_matches(monkeypatch):
    model = nn.Linear(2, 2)

    result = qparam_summary_distributed(model, ["weight_clip_val"])

    assert result is None


def test_qparam_summary_distributed_returns_local_stats_when_not_distributed(monkeypatch):
    model = _QParamModel((1.0, 2.0, 3.0))
    monkeypatch.setattr(dist, "is_available", lambda: False)
    monkeypatch.setattr(metrics_module, "accelerator_device", lambda: torch.device("cpu"))

    stats = qparam_summary_distributed(model, ["weight_clip_val"])

    assert stats == QParamStats(count=3, mean=2.0, vmin=1.0, vmax=3.0)


def test_qparam_summary_distributed_sums_count_mean_and_extremes_when_world_size_gt_one(monkeypatch):
    model = _QParamModel((1.0, 3.0))
    reduce_ops = []
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(metrics_module, "accelerator_device", lambda: torch.device("cpu"))

    def _all_reduce(tensor, op):
        reduce_ops.append(op)
        if op == dist.ReduceOp.SUM:
            tensor.add_(torch.tensor([1.0, 1.0]))
        elif op == dist.ReduceOp.MIN:
            tensor.copy_(torch.tensor(0.5))
        else:
            tensor.copy_(torch.tensor(4.0))

    monkeypatch.setattr(dist, "all_reduce", _all_reduce)

    stats = qparam_summary_distributed(model, ["weight_clip_val"])

    assert stats == QParamStats(count=3, mean=5.0 / 3.0, vmin=0.5, vmax=4.0)
    assert reduce_ops == [dist.ReduceOp.SUM, dist.ReduceOp.MIN, dist.ReduceOp.MAX]


def test_qparam_summary_distributed_falls_back_to_local_when_all_reduce_fails(monkeypatch):
    model = _QParamModel((2.0, 4.0))
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(metrics_module, "accelerator_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dist, "all_reduce", MagicMock(side_effect=RuntimeError("backend down")))
    monkeypatch.setattr(metrics_module, "get_logger", lambda: MagicMock())

    stats = qparam_summary_distributed(model, ["weight_clip_val"])

    assert stats == QParamStats(count=2, mean=3.0, vmin=2.0, vmax=4.0)


def test_QParamStatsCollector_reuses_cache_between_min_interval_when_not_eval(monkeypatch):
    calls = []
    monkeypatch.setattr(
        metrics_module,
        "qparam_summary_distributed",
        lambda model, names: calls.append(tuple(names)) or QParamStats(1, 1.0, 1.0, 1.0),
    )
    collector = QParamStatsCollector(["weight_clip_val"])
    model = nn.Linear(1, 1)

    first = collector.summary(model, step=0, is_eval=False)
    second = collector.summary(model, step=5, is_eval=False)
    third = collector.summary(model, step=10, is_eval=False)

    assert first is second
    assert third is not second
    assert len(calls) == 2


def test_QParamStatsCollector_refreshes_on_eval_even_within_interval(monkeypatch):
    values = iter((QParamStats(1, 1.0, 1.0, 1.0), QParamStats(2, 2.0, 2.0, 2.0)))
    monkeypatch.setattr(
        metrics_module,
        "qparam_summary_distributed",
        lambda model, names: next(values),
    )
    collector = QParamStatsCollector(["weight_clip_val"])
    model = nn.Linear(1, 1)

    first = collector.summary(model, step=0, is_eval=False)
    second = collector.summary(model, step=1, is_eval=True)
    third = collector.summary(model, step=2, is_eval=False)

    assert first.count == 1
    assert second.count == 2
    assert third is second


def test_QParamStatsCollector_enforces_minimum_refresh_interval(monkeypatch):
    calls = []
    monkeypatch.setattr(
        metrics_module,
        "qparam_summary_distributed",
        lambda model, names: calls.append(1) or QParamStats(1, 1.0, 1.0, 1.0),
    )
    collector = QParamStatsCollector(["weight_clip_val"])
    model = nn.Linear(1, 1)

    collector.summary(model, step=0, is_eval=False, min_interval=1)
    collector.summary(model, step=9, is_eval=False, min_interval=1)

    assert len(calls) == 1


def test_QATLogMetrics_logs_weight_and_qparam_learning_rates_when_optimizer_present():
    trainer = SimpleNamespace(
        optimizer=SimpleNamespace(
            param_groups=[
                {"qat_group": "weight", "lr": 0.01},
                {"qat_group": "qparam", "lr": 0.1},
            ]
        ),
        model=None,
    )
    logs = {}

    QATLogMetrics([])(trainer, logs)

    assert logs == {"lr_weight": 0.01, "lr_qparam": 0.1}


def test_QATLogMetrics_keeps_existing_weight_lr_when_already_logged():
    trainer = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"qat_group": "weight", "lr": 0.01}]),
        model=None,
    )
    logs = {"lr_weight": 9.0}

    QATLogMetrics([])(trainer, logs)

    assert logs["lr_weight"] == 9.0


def test_QATLogMetrics_ignores_optimizer_groups_without_lr_when_logging():
    trainer = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"qat_group": "weight"}, {"qat_group": "other", "lr": 2.0}]),
        model=None,
    )
    logs = {}

    QATLogMetrics([])(trainer, logs)

    assert logs == {}


def test_QATLogMetrics_adds_clip_val_statistics_when_stats_available(monkeypatch):
    monkeypatch.setattr(
        metrics_module.QParamStatsCollector,
        "summary",
        lambda self, model, **kwargs: QParamStats(count=4, mean=1.5, vmin=1.0, vmax=2.0),
    )
    trainer = SimpleNamespace(
        optimizer=None,
        model=nn.Linear(1, 1),
        state=SimpleNamespace(global_step=7),
        args=SimpleNamespace(logging_steps=2),
    )
    logs = {"eval_loss": 1.0}

    QATLogMetrics(["weight_clip_val"])(trainer, logs)

    assert logs["clip_val_n"] == 4.0
    assert logs["clip_val_mean"] == 1.5
    assert logs["clip_val_min"] == 1.0
    assert logs["clip_val_max"] == 2.0


def test_QATLogMetrics_leaves_clip_val_keys_absent_when_no_stats(monkeypatch):
    monkeypatch.setattr(
        metrics_module.QParamStatsCollector,
        "summary",
        lambda self, model, **kwargs: None,
    )
    trainer = SimpleNamespace(
        optimizer=None,
        model=nn.Linear(1, 1),
        state=SimpleNamespace(global_step=0),
        args=SimpleNamespace(logging_steps=1),
    )
    logs = {}

    QATLogMetrics([])(trainer, logs)

    assert logs == {}
