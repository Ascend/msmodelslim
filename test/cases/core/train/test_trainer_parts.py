#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from dataclasses import FrozenInstanceError

import pytest

from msmodelslim.core.train.trainer_parts import TrainerParts


def _parts(**overrides):
    defaults = dict(
        optimizer_cls=None,
        optimizer_groups=(),
        loss_fn=None,
        checkpoint_save=None,
    )
    defaults.update(overrides)
    return TrainerParts(**defaults)


def test_TrainerParts_defaults_optional_hooks_and_metrics_when_constructed():
    parts = _parts()

    assert parts.hooks == ()
    assert parts.callbacks == ()
    assert parts.log_metrics is None
    assert parts.data_collator is None
    assert parts.eval_fn is None


def test_TrainerParts_preserves_injected_callables_when_constructed():
    optimizer = object()
    groups = [{"params": [1]}]
    loss_fn = object()
    checkpoint = object()
    collator = object()
    eval_fn = object()

    parts = _parts(
        optimizer_cls=optimizer,
        optimizer_groups=groups,
        loss_fn=loss_fn,
        checkpoint_save=checkpoint,
        data_collator=collator,
        eval_fn=eval_fn,
    )

    assert parts.optimizer_cls is optimizer
    assert parts.optimizer_groups is groups
    assert parts.loss_fn is loss_fn
    assert parts.checkpoint_save is checkpoint
    assert parts.data_collator is collator
    assert parts.eval_fn is eval_fn


def test_TrainerParts_rejects_mutation_when_frozen():
    with pytest.raises(FrozenInstanceError):
        _parts().hooks = ()
