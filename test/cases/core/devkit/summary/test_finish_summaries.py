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

from msmodelslim.core.devkit.summary import BaseSummary, finish_summaries


class _RecordingLogger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        self.messages.append(message % args if args else message)

    def warning(self, message, *args):
        self.messages.append(message % args if args else message)


class _FixedSummary(BaseSummary):
    def __init__(self, key, value):
        self.key = key
        self._value = value

    def aggregate(self, state):
        return self._value

    def format(self, result):
        return "line-%s" % result


class _BrokenSummary(BaseSummary):
    def __init__(self, key, fail_on):
        self.key = key
        self._fail_on = fail_on

    def aggregate(self, state):
        if self._fail_on == "aggregate":
            raise RuntimeError("aggregate boom")
        return "value"

    def format(self, result):
        if self._fail_on == "format":
            raise RuntimeError("format boom")
        return "line-%s" % result


def _recorder(monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.report.logger", recorder)
    monkeypatch.setattr("msmodelslim.core.devkit.summary.base_summary.logger", recorder)
    return recorder


def test_finish_summaries_aggregates_summaries_in_order_when_state_is_given(monkeypatch):
    recorder = _recorder(monkeypatch)
    summaries = (_FixedSummary("first", "a"), _FixedSummary("second", "b"))

    values = finish_summaries(summaries, {"unused": True})

    assert values == {"first": "a", "second": "b"}
    assert list(values) == ["first", "second"]
    assert recorder.messages == [
        "==================== SUMMARY ====================",
        "line-a",
        "line-b",
        "=================================================",
    ]


def test_finish_summaries_skips_logging_when_no_summary_has_data(monkeypatch):
    recorder = _recorder(monkeypatch)
    summaries = (_FixedSummary("empty", None),)

    assert not finish_summaries(summaries, {})
    assert not recorder.messages


def test_finish_summaries_warns_and_continues_when_summary_fails(monkeypatch):
    recorder = _recorder(monkeypatch)
    summaries = (
        _BrokenSummary("aggregate_failed", "aggregate"),
        _BrokenSummary("format_failed", "format"),
        _FixedSummary("ok", "value"),
    )

    values = finish_summaries(summaries, {})

    assert values == {"format_failed": "value", "ok": "value"}
    assert "aggregate_failed" not in values
    assert "Failed to aggregate aggregate_failed summary: aggregate boom" in recorder.messages
    assert "Failed to format format_failed summary: format boom" in recorder.messages
    assert "line-value" in recorder.messages
    assert "line-format_failed" not in recorder.messages


def test_finish_summaries_uses_custom_title_when_title_is_given(monkeypatch):
    recorder = _recorder(monkeypatch)
    summaries = (_FixedSummary("ok", "value"),)

    finish_summaries(summaries, {}, title="TEST SUMMARY")

    assert recorder.messages[0] == "==================== TEST SUMMARY ===================="
    assert recorder.messages[-1] == "=" * len(recorder.messages[0])


def test_finish_summaries_skips_logging_when_rank_is_not_zero(monkeypatch):
    recorder = _recorder(monkeypatch)
    monkeypatch.setattr("msmodelslim.core.devkit.summary.report.is_rank_zero", lambda: False)
    summaries = (_FixedSummary("ok", "value"),)

    values = finish_summaries(summaries, {})

    assert values == {"ok": "value"}
    assert not recorder.messages
