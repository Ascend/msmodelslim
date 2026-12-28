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

import pytest

from msmodelslim.core.devkit.summary import TimeSummary, TimeStats, format_duration


class _RecordingLogger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        self.messages.append(message % args if args else message)

    def warning(self, message, *args):
        self.messages.append(message % args if args else message)


def _make_summary(unit="layer", label="", unit_plural="", unit_scale=True):
    return TimeSummary(unit=unit, label=label, unit_plural=unit_plural, unit_scale=unit_scale)


def test_time_summary_records_elapsed_and_running_average_when_layers_are_recorded(summary_state):
    state = summary_state
    summary = _make_summary()

    summary.record(state, "model.layers.0", 1.0)
    summary.record(state, "model.layers.1", 3.0)

    time_state = summary_state["time"]
    assert time_state["model.layers.0"] == {"elapsed": 1.0, "avg": 1.0}
    assert time_state["model.layers.1"] == {"elapsed": 3.0, "avg": 2.0}


def test_time_summary_does_not_write_when_rank_is_not_zero(summary_state, monkeypatch):
    monkeypatch.setattr("msmodelslim.core.devkit.summary.time_summary.time_summary.is_rank_zero", lambda: False)
    state = summary_state
    summary = _make_summary()

    summary.record(state, "model.layers.0", 1.0)

    assert summary_state == {}


def test_time_summary_prints_quant_line_when_quant_label_and_layer_are_recorded(summary_state, monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.time_summary.time_summary.logger", recorder)
    state = summary_state
    summary = _make_summary(unit="layer", label="quant", unit_plural="layers")

    summary.record(state, "model.layers.0", 1.0)
    summary.record(state, "model.layers.1", 3.0)

    assert recorder.messages == [
        "model.layers.0 quant done, this layer elapsed 1.00s, overall avg 1.00s",
        "model.layers.1 quant done, this layer elapsed 3.00s, overall avg 2.00s",
    ]


def test_time_summary_uses_custom_unit_when_created_for_epochs(summary_state, monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.time_summary.time_summary.logger", recorder)
    state = summary_state
    summary = _make_summary(unit="epoch", label="train", unit_plural="epochs")

    summary.record(state, "epoch 1", 1.0)
    summary.record(state, "epoch 2", 3.0)

    assert recorder.messages == [
        "epoch 1 train done, this epoch elapsed 1.00s, overall avg 1.00s",
        "epoch 2 train done, this epoch elapsed 3.00s, overall avg 2.00s",
    ]
    result = summary.aggregate(state)
    assert result == TimeStats(count=2, total_elapsed=4.0)
    assert summary.format(result) == "[Time] 2 epochs total 4.00s, avg 2.00s/epoch"


def test_time_summary_defaults_to_generic_unit_when_unit_is_omitted():
    summary = TimeSummary()

    assert summary.unit == "item"
    assert summary.unit_plural == "item"
    assert summary.format(TimeStats(count=2, total_elapsed=4.0)) == ("[Time] 2 item total 4.00s, avg 2.00s/item")


def test_time_summary_preserves_layer_summary_format_when_count_is_one():
    summary = _make_summary(unit_plural="layers")

    assert summary.format(TimeStats(count=1, total_elapsed=2.0)) == ("[Time] 1 layers total 2.00s, avg 2.00s/layer")


@pytest.mark.parametrize("unit", ["", "   ", None])
def test_time_summary_rejects_empty_unit_when_created(unit):
    with pytest.raises(ValueError, match="unit must be a non-empty string"):
        TimeSummary(unit=unit)


def test_time_summary_aggregate_sums_items_and_elapsed_when_data_exists(summary_state):
    state = summary_state
    summary = _make_summary()

    summary.record(state, "model.layers.0", 1.0)
    summary.record(state, "model.layers.1", 3.0)

    result = summary.aggregate(state)

    assert result == TimeStats(count=2, total_elapsed=4.0)
    assert result.avg_elapsed == pytest.approx(2.0)


def test_time_summary_aggregate_returns_none_when_no_data(summary_state):
    assert _make_summary().aggregate(summary_state) is None
    assert _make_summary().aggregate(None) is None


def test_time_summary_format_reports_layers_total_and_average_when_stats_exist():
    summary = _make_summary(unit_plural="layers")

    assert summary.format(TimeStats(count=2, total_elapsed=4.0)) == ("[Time] 2 layers total 4.00s, avg 2.00s/layer")


def test_time_summary_rejects_non_string_unit_plural_when_created():
    with pytest.raises(ValueError, match="unit_plural must be a string"):
        TimeSummary(unit="layer", unit_plural=None)


def test_time_summary_rejects_non_bool_unit_scale_when_created():
    with pytest.raises(ValueError, match="unit_scale must be a bool"):
        TimeSummary(unit="layer", unit_scale="false")


def test_format_duration_scales_units_when_unit_scale_enabled():
    assert format_duration(90) == "1.50min"
    assert format_duration(7200) == "2.00h"


def test_time_summary_keeps_seconds_when_unit_scale_disabled(summary_state, monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.time_summary.time_summary.logger", recorder)
    summary = _make_summary(unit_plural="layers", unit_scale=False)

    summary.record(summary_state, "model.layers.0", 120.0)

    assert recorder.messages == [
        "model.layers.0 done, this layer elapsed 120.00s, overall avg 120.00s",
    ]
    result = summary.aggregate(summary_state)
    assert summary.format(result) == "[Time] 1 layers total 120.00s, avg 120.00s/layer"


def test_time_summary_record_is_a_no_op_when_container_is_missing():
    state = None
    summary = _make_summary()

    summary.record(state, "model.layers.0", 1.0)
