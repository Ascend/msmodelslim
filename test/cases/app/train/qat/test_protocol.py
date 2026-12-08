#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=abstract-class-instantiated,useless-parent-delegation

import pytest
from torch import nn

from msmodelslim.app.train.qat.protocol import ITrainHook, TrainHookContext
from msmodelslim.utils.exception import UnsupportedError


def test_TrainHookContext_defaults_to_empty_state_when_constructed():
    ctx = TrainHookContext()

    assert ctx.model is None
    assert ctx.extra == {}


def test_TrainHookContext_creates_independent_extra_dicts_when_constructed_twice():
    first = TrainHookContext()
    second = TrainHookContext()

    first.extra["qparam_names"] = ["weight_clip_val"]

    assert second.extra == {}


def test_ITrainHook_rejects_instantiation_when_pre_train_not_implemented():
    with pytest.raises(TypeError):
        ITrainHook()


def test_ITrainHook_pre_train_raises_unsupported_when_base_implementation_called():
    class _Hook(ITrainHook):
        def pre_train(self, ctx):
            return super().pre_train(ctx)

    with pytest.raises(UnsupportedError, match="does not support pre_train"):
        _Hook().pre_train(TrainHookContext())


def test_ITrainHook_pre_train_rewrites_model_and_extra_when_implemented():
    class _Hook(ITrainHook):
        def pre_train(self, ctx):
            ctx.model = nn.Linear(2, 2)
            ctx.extra["qparam_names"] = ["weight_clip_val"]

    ctx = TrainHookContext()
    _Hook().pre_train(ctx)

    assert isinstance(ctx.model, nn.Linear)
    assert ctx.extra == {"qparam_names": ["weight_clip_val"]}
