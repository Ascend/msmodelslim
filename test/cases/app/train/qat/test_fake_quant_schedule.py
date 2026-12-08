#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.app.train.qat.fake_quant_schedule import FakeQuantScheduleCallback
from msmodelslim.utils.exception import SchemaValidateError


class _FakeQuant(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_bits = 4
        self.weight_clip_val = nn.Parameter(torch.ones(1))


def _model():
    model = nn.Module()
    model.proj = _FakeQuant()
    return model


def _state(step):
    return SimpleNamespace(global_step=step, is_world_process_zero=True)


def test_FakeQuantScheduleCallback_rejects_negative_threshold():
    with pytest.raises(SchemaValidateError, match="must be >= 0"):
        FakeQuantScheduleCallback(-1)


def test_FakeQuantScheduleCallback_disables_then_enables_at_threshold():
    model = _model()
    module = model.proj
    callback = FakeQuantScheduleCallback(3)

    callback.on_train_begin(None, _state(0), None, model=model)
    assert module.w_bits == 16
    assert callback._fake_quant_disabled is True

    callback.on_step_begin(None, _state(2), None, model=model)
    assert module.w_bits == 16

    callback.on_step_begin(None, _state(3), None, model=model)
    assert module.w_bits == 4
    assert callback._fake_quant_disabled is False


def test_FakeQuantScheduleCallback_keeps_fake_quant_on_when_threshold_none():
    model = _model()
    callback = FakeQuantScheduleCallback(None)

    callback.on_train_begin(None, _state(0), None, model=model)

    assert model.proj.w_bits == 4
