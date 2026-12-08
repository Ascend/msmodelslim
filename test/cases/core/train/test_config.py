#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest

from msmodelslim.core.train.config import TrainConfig
from msmodelslim.utils.exception import SchemaValidateError


def test_TrainConfig_defaults_match_generic_training_section():
    cfg = TrainConfig()
    assert cfg.learning_rate == pytest.approx(1e-5)
    assert cfg.gradient_accumulation_steps == 8
    assert cfg.save_steps == 500
    assert cfg.eval_steps == 500
    assert cfg.load_best_model_at_end is False


def test_TrainConfig_rejects_nested_training_arguments():
    with pytest.raises(SchemaValidateError, match="Extra inputs are not permitted"):
        TrainConfig.model_validate({"training_arguments": {"max_steps": 1}})
