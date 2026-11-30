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
import torch

import msmodelslim.core.quantization_schema as _ir  # noqa: F401 — break circular import via quantizer package
from msmodelslim.core.observer.histogram import (
    HistogramObserver,
    HistogramObserverConfig,
    SearchMethod,
    _merge_histogram,
)
from msmodelslim.utils.exception import SpecError, SchemaValidateError


class TestSearchMethod:
    """Tests for SearchMethod enum."""

    def test_enum_contains_l2_norm_and_kl_divergence_when_accessed(self):
        """场景：访问 SearchMethod 成员。预期：包含 l2_norm 与 kl_divergence。"""
        assert SearchMethod.L2_NORM.value == "l2_norm"
        assert SearchMethod.KL_DIVERGENCE.value == "kl_divergence"
        assert SearchMethod("l2_norm") is SearchMethod.L2_NORM


class TestHistogramObserverConfig:
    """Tests for HistogramObserverConfig."""

    def test_default_config_when_constructed(self):
        """场景：默认构造。预期：symmetric=False，search_method=L2_NORM。"""
        config = HistogramObserverConfig()
        assert config.symmetric is False
        assert config.search_method == SearchMethod.L2_NORM

    def test_raises_schema_validate_error_when_invalid_dtype(self):
        """场景：无效 dtype。预期：SchemaValidateError。"""
        with pytest.raises(SchemaValidateError):
            HistogramObserverConfig(dtype="int16")


class TestHistogramObserver:
    """Tests for HistogramObserver."""

    def test_update_then_get_clip_bounds_returns_tensors_when_valid_tensor(self):
        """场景：update 合法张量后查询 clip bounds。预期：返回非 None 的 min/max。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]))
        clip_min, clip_max = observer.get_clip_bounds()
        assert isinstance(clip_min, torch.Tensor)
        assert isinstance(clip_max, torch.Tensor)
        assert clip_min <= clip_max

    def test_get_clip_bounds_raises_spec_error_when_not_updated(self):
        """场景：未 update 直接查询。预期：SpecError。"""
        observer = HistogramObserver(HistogramObserverConfig())
        with pytest.raises(SpecError, match="Clip min or clip max is not set"):
            observer.get_clip_bounds()

    def test_update_skips_when_empty_tensor(self):
        """场景：空张量。预期：不抛错，保留未设置的 clip（MoE expert 未收到 token）。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([]))
        with pytest.raises(SpecError, match="Clip min or clip max is not set"):
            observer.get_clip_bounds()

    def test_update_keeps_previous_clip_when_empty_after_valid_update(self):
        """场景：先合法 update，再空张量。预期：保留先前 clip。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        prev_min, prev_max = observer.get_clip_bounds()
        observer.update(torch.tensor([]))
        clip_min, clip_max = observer.get_clip_bounds()
        assert clip_min.item() == pytest.approx(prev_min.item())
        assert clip_max.item() == pytest.approx(prev_max.item())

    def test_update_sets_clip_bounds_when_all_same_value(self):
        """场景：张量元素全相同。预期：update 成功且 clip bounds 等于该值。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([2.0, 2.0, 2.0]))
        clip_min, clip_max = observer.get_clip_bounds()
        assert clip_min.item() == pytest.approx(2.0)
        assert clip_max.item() == pytest.approx(2.0)

    def test_update_all_same_value_does_not_call_forward_when_constant(self, monkeypatch):
        """场景：全相同值不走 histc；正常分布只 forward 一次。"""
        observer = HistogramObserver(HistogramObserverConfig())
        calls = {"n": 0}
        orig_forward = observer.forward

        def counting_forward(x):
            calls["n"] += 1
            return orig_forward(x)

        monkeypatch.setattr(observer, "forward", counting_forward)
        observer.update(torch.tensor([2.0, 2.0, 2.0]))
        assert calls["n"] == 0

        observer2 = HistogramObserver(HistogramObserverConfig())
        calls2 = {"n": 0}
        orig2 = observer2.forward

        def counting_forward2(x):
            calls2["n"] += 1
            return orig2(x)

        monkeypatch.setattr(observer2, "forward", counting_forward2)
        observer2.update(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        assert calls2["n"] == 1


class TestMergeHistogram:
    """Tests for _merge_histogram（多卡合并数学正确性与空 rank 防护）。"""

    @staticmethod
    def _make_rank_data(x: torch.Tensor, bins: int = 2048):
        """用 update() 构造一个 rank 的 (histogram, min_val, max_val)，与 finalize_sync 收集到的格式一致。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(x)
        return observer.histogram, observer.min_val, observer.max_val

    def test_merge_two_ranks_totals_match_sum_of_inputs(self):
        """场景：两个非空 rank 合并。预期：合并直方图总数等于各 rank 样本数之和（质量守恒）。"""
        h1, lo1, hi1 = self._make_rank_data(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        h2, lo2, hi2 = self._make_rank_data(torch.tensor([10.0, 11.0, 12.0]))

        merged, new_min, new_max = _merge_histogram([h1, h2], [lo1, lo2], [hi1, hi2])

        assert float(merged.sum()) == pytest.approx(7.0)
        assert new_min.item() == pytest.approx(0.0)
        assert new_max.item() == pytest.approx(12.0)

    def test_merge_skips_empty_rank_without_nan(self):
        """场景：一个非空 rank + 一个空直方图 rank（min=inf, max=-inf，MoE unused expert）。
        预期：空 rank 被剔除，合并结果无非空 rank 单独合并时一致，无 NaN。
        """
        h1, lo1, hi1 = self._make_rank_data(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        h_empty = torch.zeros_like(h1)
        lo_empty = torch.tensor(float("inf"))
        hi_empty = torch.tensor(float("-inf"))

        merged, new_min, new_max = _merge_histogram([h1, h_empty], [lo1, lo_empty], [hi1, hi_empty])

        merged_single, single_min, single_max = _merge_histogram([h1], [lo1], [hi1])
        assert not torch.isnan(merged).any()
        assert torch.allclose(merged, merged_single)
        assert new_min.item() == pytest.approx(single_min.item())
        assert new_max.item() == pytest.approx(single_max.item())

    def test_merge_all_empty_ranks_returns_zero_histogram(self):
        """场景：所有 rank 直方图均为空。预期：返回全 0 直方图，不抛错、无 NaN。"""
        h1 = torch.zeros(4)
        lo1 = torch.tensor(float("inf"))
        hi1 = torch.tensor(float("-inf"))
        h2 = torch.zeros(4)
        lo2 = torch.tensor(float("inf"))
        hi2 = torch.tensor(float("-inf"))

        merged, _, _ = _merge_histogram([h1, h2], [lo1, lo2], [hi1, hi2])

        assert float(merged.sum()) == 0.0
        assert not torch.isnan(merged).any()

    def test_merge_preserves_binned_mass_in_clip_window(self):
        """场景：同一分布、不同 rank 数据范围合并后，clip 窗口内质量应接近总质量。"""
        torch.manual_seed(0)
        h1, lo1, hi1 = self._make_rank_data(torch.randn(1000))
        h2, lo2, hi2 = self._make_rank_data(torch.randn(1000) * 0.5 + 5.0)

        merged, _, _ = _merge_histogram([h1, h2], [lo1, lo2], [hi1, hi2])
        assert float(merged.sum()) == pytest.approx(2000.0)


class TestFinalizeSyncIdempotent:
    """Tests for HistogramObserver.finalize_sync 幂等防护与空直方图行为。"""

    def test_finalize_sync_noop_without_dist(self):
        """场景：未初始化 dist 时调用 finalize_sync。预期：直接返回，不抛错。"""
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0]))
        observer.finalize_sync()  # dist 未初始化，直接 return
        clip_min, clip_max = observer.get_clip_bounds()
        assert clip_min is not None and clip_max is not None

    @staticmethod
    def _mock_dist(monkeypatch):
        """模拟 dist 已初始化且 sync_gather_tensors 返回单元素列表（world_size=1）。

        同时 mock torch.npu：CPU 版 torch 无该属性，finalize_sync 会访问
        torch.npu.is_available() 做 HCCL 设备 staging 判断。
        """
        from types import SimpleNamespace

        import torch.distributed as dist

        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: False), raising=False)
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        observer_mod = __import__("msmodelslim.core.observer.histogram", fromlist=["sync_gather_tensors"])

        def fake_gather(tensor, variable_shapes=False, on_cpu=False, group=None):
            return [tensor]

        monkeypatch.setattr(observer_mod, "sync_gather_tensors", fake_gather)

    def test_finalize_sync_idempotent_with_mocked_dist(self, monkeypatch):
        """场景：world_size=1 的 mock dist 下两次调用 finalize_sync。
        预期：第二次被 _synced 标志短路，sync_gather_tensors 不再被调用。
        """
        self._mock_dist(monkeypatch)
        observer_mod = __import__("msmodelslim.core.observer.histogram", fromlist=["sync_gather_tensors"])
        calls = {"n": 0}
        real_gather = observer_mod.sync_gather_tensors

        def counting_gather(tensor, **kwargs):
            calls["n"] += 1
            return real_gather(tensor, **kwargs)

        monkeypatch.setattr(observer_mod, "sync_gather_tensors", counting_gather)

        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0]))
        observer.finalize_sync()
        assert calls["n"] == 3  # histogram/min_val/max_val 各一次
        assert observer._synced
        hist_after_first = observer.histogram.clone()

        observer.finalize_sync()
        assert calls["n"] == 3  # 第二次短路，无新增 gather
        assert torch.equal(observer.histogram, hist_after_first)

    def test_reset_clears_synced_flag(self, monkeypatch):
        """场景：finalize_sync 后 reset。预期：_synced 被清除，可再次参与同步。"""
        self._mock_dist(monkeypatch)
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0]))
        observer.finalize_sync()
        assert observer._synced
        observer.reset()
        assert not observer._synced

    def test_update_after_reset_then_finalize_again(self, monkeypatch):
        """场景：reset 后重新 update 并再次 finalize_sync。预期：流程可重复执行。"""
        self._mock_dist(monkeypatch)
        observer = HistogramObserver(HistogramObserverConfig())
        observer.update(torch.tensor([0.0, 1.0, 2.0]))
        observer.finalize_sync()
        observer.reset()
        observer.update(torch.tensor([5.0, 6.0, 7.0]))
        observer.finalize_sync()
        clip_min, clip_max = observer.get_clip_bounds()
        assert clip_min.item() == pytest.approx(5.0, abs=1e-3)
        assert clip_max.item() == pytest.approx(7.0, abs=1e-3)
