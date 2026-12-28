#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import pickle

import pytest
from torch import nn

from msmodelslim.app.quant.common.quant_summary import (
    FAQuantSummary,
    KVQuantSummary,
    LinearQuantSummary,
    QuantSummaryHook,
    summary_state,
)
from msmodelslim.app.quant.common.quant_summary.quant_summary_hook import SUMMARY_NAMESPACE
from msmodelslim.core.context import ContextFactory, ContextManager
from msmodelslim.core.devkit.summary import TimeSummary, finish_summaries


class _BrokenContext:
    def get(self, key, default=None):
        raise RuntimeError("shared context unavailable")

    def __getitem__(self, key):
        raise RuntimeError("shared context unavailable")


def _make_hook(ctx, model_path=""):
    return QuantSummaryHook(
        ctx,
        model_path=model_path,
        linear=LinearQuantSummary(),
        fa=FAQuantSummary(),
        kv=KVQuantSummary(),
        time=TimeSummary(unit="layer", label="quant", unit_plural="layers"),
    )


def test_quant_summary_hook_precreates_namespace_when_constructed_with_context():
    ctx = ContextFactory().create(is_distributed=False)

    assert SUMMARY_NAMESPACE not in ctx
    hook = _make_hook(ctx, model_path="/source/model")

    assert SUMMARY_NAMESPACE in ctx
    assert len(ctx[SUMMARY_NAMESPACE].state) == 0
    assert hook._model_path == "/source/model"
    assert len(hook.summaries) == 4


def test_quant_summary_hook_forwards_events_to_summary():
    ctx = ContextFactory().create(is_distributed=False)
    model = nn.Linear(2, 2)

    with ContextManager(ctx):
        hook = _make_hook(ctx)
        hook.on_layer_start("layer0", model)
        hook.on_layer_end("layer0", model, 1.5)
        result = finish_summaries(hook.summaries, summary_state(ctx))

    state = summary_state(ctx)
    assert result["time"].count == 1
    assert result["linear"].original_bytes == pytest.approx(16.0)
    assert state["time"]["layer0"]["elapsed"] == pytest.approx(1.5)


def test_quant_summary_hook_records_only_assembled_dimensions_when_some_are_omitted():
    ctx = ContextFactory().create(is_distributed=False)
    linear = LinearQuantSummary()
    hook = QuantSummaryHook(ctx, linear=linear)
    model = nn.Linear(2, 2)

    with ContextManager(ctx):
        hook.on_layer_start("layer0", model)
        hook.on_layer_end("layer0", model, 1.5)
        values = finish_summaries(hook.summaries, summary_state(ctx))

    state = summary_state(ctx)
    assert hook.summaries == (linear,)
    assert set(values) == {"linear"}
    assert "linear@rank_0" in state
    assert "time" not in state
    assert "fa@rank_0" not in state
    assert "kv@rank_0" not in state


def test_quant_summary_hook_is_noop_when_context_is_missing():
    hook = _make_hook(None)
    model = nn.Linear(2, 2)

    hook.on_layer_start("layer0", model)
    hook.on_layer_end("layer0", model, 0.5)

    assert summary_state(None) is None
    assert not finish_summaries(hook.summaries, None)


def test_quant_summary_hook_is_noop_when_context_is_broken():
    assert summary_state(_BrokenContext()) is None

    hook = _make_hook(_BrokenContext())
    model = nn.Linear(2, 2)
    hook.on_layer_start("layer0", model)
    hook.on_layer_end("layer0", model, 0.5)

    assert not finish_summaries(hook.summaries, summary_state(_BrokenContext()))


def test_quant_summary_hook_drops_source_bits_cache_when_pickled():
    ctx = ContextFactory().create(is_distributed=False)
    hook = _make_hook(ctx, model_path="/source/model")
    hook._source_bits = {"layer0.proj": 8}

    restored = pickle.loads(pickle.dumps(hook))

    assert restored._source_bits is None
    assert restored._ctx is not None
    assert len(restored.summaries) == 4


def test_quant_summary_hook_loads_source_weight_bits_lazily(monkeypatch):
    calls = []

    def fake_load(path):
        calls.append(path)
        return {}

    monkeypatch.setattr(
        "msmodelslim.app.quant.common.quant_summary.quant_summary_hook.load_source_weight_bits", fake_load
    )
    ctx = ContextFactory().create(is_distributed=False)
    model = nn.Linear(2, 2)

    with ContextManager(ctx):
        hook = _make_hook(ctx, model_path="/source/model")
        assert not calls

        hook.on_layer_start("layer0", model)
        assert calls == ["/source/model"]

        hook.on_layer_end("layer0", model, 0.1)
        assert calls == ["/source/model"]
