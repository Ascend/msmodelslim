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

from msmodelslim.core.devkit.summary.state import current_rank_key, iter_sections, ranked_key


def test_current_rank_key_returns_rank_0_when_distributed_is_not_available(monkeypatch):
    monkeypatch.setattr("msmodelslim.core.devkit.summary.state.dist.is_available", lambda: False)

    assert current_rank_key() == "rank_0"


def test_current_rank_key_returns_distributed_rank_when_distributed_is_initialized(monkeypatch):
    monkeypatch.setattr("msmodelslim.core.devkit.summary.state.dist.is_available", lambda: True)
    monkeypatch.setattr("msmodelslim.core.devkit.summary.state.dist.is_initialized", lambda: True)
    monkeypatch.setattr("msmodelslim.core.devkit.summary.state.dist.get_rank", lambda: 3)

    assert current_rank_key() == "rank_3"


def test_ranked_key_suffixes_key_when_called(monkeypatch):
    monkeypatch.setattr("msmodelslim.core.devkit.summary.state.current_rank_key", lambda: "rank_2")

    assert ranked_key("linear") == "linear@rank_2"


def test_iter_sections_yields_plain_and_ranked_sections_when_present():
    plain = {"layer0": {"a": 1}}
    rank_0 = {"layer0": {"b": 2}}
    container = {"fa": plain, "fa@rank_0": rank_0, "fa2": {}, "kv@rank_0": {}}

    assert list(iter_sections(container, "fa")) == [plain, rank_0]


def test_iter_sections_ignores_non_dict_sections_and_missing_container():
    assert not list(iter_sections({"fa@rank_0": None}, "fa"))
    assert not list(iter_sections(None, "fa"))
