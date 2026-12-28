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

from msmodelslim.core.devkit.summary import BaseSummary


class _RecordingLogger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        self.messages.append(message % args if args else message)

    def warning(self, message, *args):
        self.messages.append(message % args if args else message)


def test_base_summary_cannot_be_instantiated_when_contract_is_unimplemented():
    with pytest.raises(TypeError):
        BaseSummary()  # pylint: disable=abstract-class-instantiated


def test_subclass_cannot_be_instantiated_when_format_is_missing():
    class _WithoutFormat(BaseSummary):
        key = "demo"

        def aggregate(self, state):
            return None

    with pytest.raises(TypeError):
        _WithoutFormat()  # pylint: disable=abstract-class-instantiated


def test_subclass_is_accepted_when_key_aggregate_and_format_are_declared():
    class _DemoSummary(BaseSummary):
        key = "demo"

        def aggregate(self, state):
            return None

        def format(self, result):
            return "demo"

    summary = _DemoSummary()
    assert summary.key == "demo"
    assert summary.aggregate(None) is None
    assert summary.format(None) == "demo"


def test_base_summary_finish_returns_result_when_aggregate_and_format_succeed():
    class _DemoSummary(BaseSummary):
        key = "demo"

        def aggregate(self, state):
            return "stats"

        def format(self, result):
            return "line-%s" % result

    result = _DemoSummary().finish({})
    assert result is not None
    assert (result.key, result.value, result.line) == ("demo", "stats", "line-stats")


def test_base_summary_finish_returns_none_when_aggregate_returns_none():
    class _EmptySummary(BaseSummary):
        key = "empty"

        def aggregate(self, state):
            return None

        def format(self, result):
            return "unused"

    assert _EmptySummary().finish({}) is None


def test_base_summary_finish_warns_and_returns_none_when_aggregate_fails(monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.base_summary.logger", recorder)

    class _BrokenSummary(BaseSummary):
        key = "broken"

        def aggregate(self, state):
            raise RuntimeError("aggregate boom")

        def format(self, result):
            return "unused"

    assert _BrokenSummary().finish({}) is None
    assert recorder.messages == ["Failed to aggregate broken summary: aggregate boom"]


def test_base_summary_finish_warns_and_keeps_value_when_format_fails(monkeypatch):
    recorder = _RecordingLogger()
    monkeypatch.setattr("msmodelslim.core.devkit.summary.base_summary.logger", recorder)

    class _BrokenSummary(BaseSummary):
        key = "broken"

        def aggregate(self, state):
            return "value"

        def format(self, result):
            raise RuntimeError("format boom")

    result = _BrokenSummary().finish({})
    assert result is not None
    assert (result.key, result.value, result.line) == ("broken", "value", None)
    assert recorder.messages == ["Failed to format broken summary: format boom"]
