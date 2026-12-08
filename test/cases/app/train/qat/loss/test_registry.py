#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest

from msmodelslim.app.train.qat.loss import registry
from msmodelslim.utils.exception import SchemaValidateError


class _DummyLoss:
    pass


def test_register_strips_name_and_lookup_returns_class_when_registered():
    registry.register("  dummy  ", _DummyLoss)

    assert registry.lookup("dummy") is _DummyLoss


def test_register_rejects_empty_name_when_called():
    with pytest.raises(ValueError, match="must not be empty"):
        registry.register("   ", _DummyLoss)


def test_lookup_returns_none_when_name_unknown():
    assert registry.lookup("not-registered") is None


def test_require_returns_registered_class_when_present():
    registry.register("dummy-require", _DummyLoss)

    assert registry.require("dummy-require") is _DummyLoss


def test_require_raises_schema_error_listing_available_types_when_missing():
    registry.register("dummy-visible", _DummyLoss)

    with pytest.raises(SchemaValidateError, match="not registered; available: .*dummy-visible"):
        registry.require("missing-type")


def test_registered_types_returns_defensive_copy_when_called():
    registry.register("dummy-copy", _DummyLoss)

    snapshot = registry.registered_types()
    snapshot.pop("dummy-copy")

    assert registry.lookup("dummy-copy") is _DummyLoss
