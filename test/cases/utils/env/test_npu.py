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

Tests for ``msmodelslim.utils.env.npu``: per-card free/total memory probing.

The memory query runs in a short-lived subprocess so the parent process
never initializes (and latches onto) any NPU device, therefore these
tests mock ``subprocess.run`` rather than injecting a fake ``torch_npu``.
"""

import pytest

import msmodelslim.utils.env.npu as env_npu


class _FakeResult:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode


def test_get_npu_memory_returns_integer_pair(monkeypatch):
    def fake_run(cmd, **kwargs):
        assert cmd[1] == "-c"
        assert cmd[2] == env_npu._QUERY
        assert cmd[3] == "2"
        return _FakeResult("NPU_MEM 100 200\n")

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    free, total = env_npu.get_npu_memory(2)

    assert (free, total) == (100, 200)
    assert isinstance(free, int)
    assert isinstance(total, int)


@pytest.mark.parametrize("stdout", ["NPU_MEM 0 200\n", "NPU_MEM 200 200\n"])
def test_get_npu_memory_accepts_boundary_values(monkeypatch, stdout):
    def fake_run(cmd, **kwargs):
        assert cmd[3] == "0"
        return _FakeResult(stdout)

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == tuple(int(value) for value in stdout.split()[1:])
    assert all(isinstance(value, int) for value in result)


def test_get_npu_memory_is_robust_to_log_noise_on_stdout(monkeypatch):
    def fake_run(cmd, **kwargs):
        return _FakeResult("some torch_npu init log\nNPU_MEM 100 200\nmore noise\n")

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (100, 200)


def test_get_npu_memory_rejects_non_zero_returncode(monkeypatch):
    def fake_run(cmd, **kwargs):
        return _FakeResult("NPU_MEM 100 200\n", returncode=1)

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)


@pytest.mark.parametrize("invalid_index", [None, -1, True, False, "0", 1.5])
def test_get_npu_memory_returns_minus_one_for_invalid_index(monkeypatch, invalid_index):
    def unexpected_run(*args, **kwargs):
        pytest.fail("subprocess should not run for an invalid index")

    monkeypatch.setattr(env_npu.subprocess, "run", unexpected_run)

    result = env_npu.get_npu_memory(invalid_index)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)


def test_get_npu_memory_returns_minus_one_when_dependency_missing(monkeypatch):
    # The child process cannot import torch_npu, so it emits no result line.
    def fake_run(cmd, **kwargs):
        return _FakeResult("")

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)


def test_get_npu_memory_returns_minus_one_when_query_fails(monkeypatch):
    def fake_run(*args, **kwargs):
        raise RuntimeError("NPU query failed")

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)


def test_get_npu_memory_returns_minus_one_when_conversion_fails(monkeypatch):
    def fake_run(*args, **kwargs):
        return _FakeResult("NPU_MEM not-a-number not-a-number\n")

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)


@pytest.mark.parametrize(
    "stdout",
    [
        "NPU_MEM -1 200\n",
        "NPU_MEM 100 0\n",
        "NPU_MEM 100 -1\n",
        "NPU_MEM 201 200\n",
        "NPU_MEM 100\n",
        "NPU_MEM 100 200 300\n",
        "NPU_MEM 100.5 200\n",
        "NPU_MEM True 200\n",
        "no-result-line-at-all\n",
        "",
    ],
)
def test_get_npu_memory_returns_minus_one_for_invalid_backend_output(monkeypatch, stdout):
    def fake_run(*args, **kwargs):
        return _FakeResult(stdout)

    monkeypatch.setattr(env_npu.subprocess, "run", fake_run)

    result = env_npu.get_npu_memory(0)

    assert result == (-1, -1)
    assert all(isinstance(value, int) for value in result)
