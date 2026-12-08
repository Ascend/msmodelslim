#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import pytest

from msmodelslim.app.train.qat.optimizer import registry


class _Optimizer:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


def test_register_rejects_empty_name_when_called():
    with pytest.raises(ValueError, match="must not be empty"):
        registry.register("  ", _Optimizer)


def test_register_and_lookup_return_optimizer_when_name_present():
    registry.register("dummy_lookup", _Optimizer)

    assert registry.lookup("dummy_lookup") is _Optimizer
    assert registry.is_registered("dummy_lookup") is True
    assert registry.lookup("missing-optimizer") is None


def test_resolve_returns_class_directly_when_no_kwargs_builder_registered():
    registry.register("dummy_plain", _Optimizer)

    resolved = registry.resolve(SimpleNamespace(type="dummy_plain"))

    assert resolved is _Optimizer


def test_resolve_binds_config_kwargs_and_allows_call_override():
    registry.register(
        "dummy_bound",
        _Optimizer,
        kwargs_from_config=lambda cfg: {"alpha_min_ratio": cfg.alpha_min_ratio, "alpha_max_ratio": 2.0},
    )
    resolved = registry.resolve(SimpleNamespace(type="dummy_bound", alpha_min_ratio=0.25))

    instance = resolved([], lr=1e-3, alpha_max_ratio=3.0)

    assert instance.kwargs == {"alpha_min_ratio": 0.25, "alpha_max_ratio": 3.0, "lr": 1e-3}
    assert resolved.__name__ == "_Optimizer"


def test_resolve_returns_none_when_type_unknown():
    assert registry.resolve(SimpleNamespace(type="not-registered")) is None


def test_registered_types_returns_defensive_copy_when_called():
    registry.register("dummy_snapshot", _Optimizer)

    snapshot = registry.registered_types()
    snapshot.pop("dummy_snapshot")

    assert registry.lookup("dummy_snapshot") is _Optimizer
