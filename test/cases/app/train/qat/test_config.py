#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from unittest.mock import MagicMock

import pytest

from msmodelslim.app.train.qat.config import (
    LossConfig,
    LrGroupConfig,
    QATConfig,
    QatOptimizerConfig,
    QparamUpdateConfig,
)
from msmodelslim.app.train.qat.loss.registry import registered_types as registered_losses
from msmodelslim.app.train.qat.optimizer.registry import registered_types as registered_optimizers
from msmodelslim.core.train.accelerate_launch_command import WORKER_LOG_LEVEL_ENV


def test_builtin_qat_loss_and_optimizer_are_registered():
    assert "chunked_ce" in registered_losses()
    assert "log_space" in registered_optimizers()


def test_QATConfig_uses_documented_defaults():
    cfg = QATConfig()
    assert cfg.fake_quant_after_n_steps is None
    assert cfg.optimizer.qparam_lr_scale == pytest.approx(10.0)
    assert cfg.optimizer.qparam_update.type == "adamw"
    assert cfg.optimizer.lr_groups == []
    assert cfg.loss.type == "chunked_ce"
    assert cfg.loss.ce_chunk_size == 512


def test_LrGroupConfig_accepts_string_or_list_patterns():
    as_string = LrGroupConfig(patterns="*mlp*", lr=1e-5, weight_decay=0.0)
    as_list = LrGroupConfig(patterns=["*embed_tokens*", "*lm_head*"], lr=1e-5)

    assert as_string.patterns == ["*mlp*"]
    assert as_list.patterns == ["*embed_tokens*", "*lm_head*"]


def test_LrGroupConfig_rejects_empty_patterns():
    with pytest.raises(Exception, match="empty pattern"):
        LrGroupConfig(patterns=["*mlp*", ""], lr=1e-5)


def test_QatOptimizerConfig_parses_list_lr_groups():
    cfg = QatOptimizerConfig(
        lr_groups=[
            {"patterns": ["*embed_tokens*", "*lm_head*"], "lr": 2.5e-8, "weight_decay": 0.0},
            {"patterns": ["*mlp*"], "lr": 5.0e-8, "weight_decay": 0.05},
        ]
    )

    assert len(cfg.lr_groups) == 2
    assert cfg.lr_groups[0].patterns == ["*embed_tokens*", "*lm_head*"]
    assert cfg.lr_groups[1].weight_decay == pytest.approx(0.05)


def test_LossConfig_rejects_unregistered_loss_type():
    with pytest.raises(Exception, match="not registered"):
        LossConfig(type="mse")


def test_QparamUpdateConfig_adamw_does_not_warn(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr("msmodelslim.app.train.qat.config.get_logger", lambda: logger)

    cfg = QparamUpdateConfig(type="adamw")

    assert cfg.type == "adamw"
    logger.warning.assert_not_called()


def test_QparamUpdateConfig_unknown_type_warns_once_in_parent(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr("msmodelslim.app.train.qat.config.get_logger", lambda: logger)
    monkeypatch.delenv(WORKER_LOG_LEVEL_ENV, raising=False)

    cfg = QparamUpdateConfig(type="sgd")

    assert cfg.type == "sgd"
    logger.warning.assert_called_once()


def test_QparamUpdateConfig_unknown_type_does_not_duplicate_worker_warning(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr("msmodelslim.app.train.qat.config.get_logger", lambda: logger)
    monkeypatch.setenv(WORKER_LOG_LEVEL_ENV, "info")

    QparamUpdateConfig(type="sgd")

    logger.warning.assert_not_called()
