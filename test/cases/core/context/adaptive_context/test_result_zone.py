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

test_result_zone
================

ResultZone 镜像测试（#62 结果区，R16）。

覆盖点：
- blake2b 完整性校验（pack/load 往返、字节损坏检测、诊断明细、摘要伪造）；
- 发布/拉取（publish/fetch/fetch_all，含未发布 rank 跳过）；
- 补偿策略（损坏 rank 隔离丢弃、全损 fail-fast）；
- 未装配边界（store=None：fetch_all 空、publish fail-fast）。

store 以普通 dict 模拟：ResultZone 只依赖 ``__contains__/__getitem__/keys``
协议，与 Peercred validated_dict 代理接口一致（并发保护在 server 端，
不属于本单测范围；真实 IPC 路径由 test_shared_context/test_manager 覆盖）。
"""

from types import SimpleNamespace

import pytest

from msmodelslim.core.context.adaptive_context.result_zone import (
    ResultZone,
    load_result_with_digest,
    pack_result_with_digest,
)
from msmodelslim.utils.exception import UnexpectedError


def _sample_payload():
    return {
        "layer_scores": [
            {"name": "model.layers.0.mlp.down_proj", "score": 0.0},
            {"name": "model.layers.1.mlp.down_proj", "score": 0.2},
        ],
        "method": "std",
        "patterns": ["*mlp*"],
        "quant_modules": None,
    }


class TestPackResultWithDigest:
    """blake2b 完整性校验（自 #42 IPC 回传语义迁移，传输通道改为结果区）。"""

    def test_roundtrip_preserves_payload(self):
        payload = _sample_payload()
        data, digest = pack_result_with_digest(payload)
        assert load_result_with_digest(data, digest) == payload

    def test_digest_is_deterministic_for_same_payload(self):
        payload = _sample_payload()
        _, digest1 = pack_result_with_digest(payload)
        _, digest2 = pack_result_with_digest(payload)
        assert digest1 == digest2

    def test_detects_byte_corruption(self):
        payload = _sample_payload()
        data, digest = pack_result_with_digest(payload)
        corrupted = bytearray(data)
        corrupted[len(corrupted) // 2] ^= 0xFF
        with pytest.raises(UnexpectedError, match="integrity check failed"):
            load_result_with_digest(bytes(corrupted), digest)

    def test_error_carries_diagnostic_details(self):
        """诊断增强：异常信息包含 rank、期望/实际摘要、载荷大小。"""
        payload = _sample_payload()
        data, digest = pack_result_with_digest(payload)
        with pytest.raises(UnexpectedError) as exc_info:
            load_result_with_digest(data[:-1] + bytes([data[-1] ^ 0xFF]), digest, rank=2)
        message = str(exc_info.value)
        assert "rank 2" in message
        assert f"expected digest {digest}" in message
        assert "actual digest" in message
        assert f"payload {len(data)} bytes" in message

    def test_detects_digest_mismatch(self):
        payload = _sample_payload()
        data, _ = pack_result_with_digest(payload)
        forged = "0" * 32
        with pytest.raises(UnexpectedError, match="integrity check failed"):
            load_result_with_digest(data, forged)


class TestResultZonePublishFetch:
    def test_publish_then_fetch_roundtrips_payload(self):
        zone = ResultZone(store={})
        payload = _sample_payload()
        zone.publish(rank=0, payload=payload)
        assert zone.fetch(rank=0) == payload

    def test_fetch_returns_none_when_rank_not_published(self):
        zone = ResultZone(store={})
        assert zone.fetch(rank=3) is None

    def test_publish_stores_bytes_and_digest_tuple(self):
        """存储格式契约：value 为 (bytes, digest)，key 为 str(rank)。"""
        zone = ResultZone(store={})
        payload = _sample_payload()
        zone.publish(rank=2, payload=payload)
        data, digest = zone._store["2"]
        assert isinstance(data, bytes)
        assert load_result_with_digest(data, digest, rank=2) == payload


class TestResultZoneFetchAll:
    def test_returns_empty_dict_when_nothing_published(self):
        zone = ResultZone(store={})
        assert not zone.fetch_all(ranks=[0, 1, 2, 3])

    def test_returns_empty_dict_when_store_absent(self):
        assert not ResultZone(store=None).fetch_all()

    def test_enumerates_store_keys_when_ranks_omitted(self):
        zone = ResultZone(store={})
        payload = _sample_payload()
        zone.publish(rank=1, payload=payload)
        zone.publish(rank=0, payload=payload)
        assert zone.fetch_all() == {0: payload, 1: payload}

    def test_skips_unpublished_ranks_when_ranks_given(self):
        zone = ResultZone(store={})
        payload = _sample_payload()
        zone.publish(rank=0, payload=payload)
        assert zone.fetch_all(ranks=[0, 1, 2, 3]) == {0: payload}

    def test_isolates_corrupted_rank_and_proceeds_with_valid(self):
        """补偿策略：损坏 rank 隔离丢弃，其余 rank 的有效结果不受牵连。"""
        store = {}
        zone = ResultZone(store=store)
        payload = _sample_payload()
        zone.publish(rank=0, payload=payload)
        data, _ = store["0"]
        corrupted = bytearray(data)
        corrupted[0] ^= 0xFF
        store["1"] = (bytes(corrupted), "f" * 32)  # 伪造损坏载荷

        payloads = zone.fetch_all(ranks=[0, 1])
        assert payloads == {0: payload}

    def test_raises_fail_fast_when_all_published_corrupted(self):
        """全损 fail-fast：异常携带 rank 诊断。"""
        store = {}
        zone = ResultZone(store=store)
        payload = _sample_payload()
        zone.publish(rank=1, payload=payload)
        data, _ = store["1"]
        corrupted = bytearray(data)
        corrupted[0] ^= 0xFF
        store["1"] = (bytes(corrupted), "f" * 32)

        with pytest.raises(UnexpectedError, match="rank 1: expected digest"):
            zone.fetch_all(ranks=[0, 1])


class TestResultZoneNotAvailable:
    def test_publish_raises_when_store_absent(self):
        zone = ResultZone(store=None)
        with pytest.raises(UnexpectedError, match="Result zone is not available"):
            zone.publish(rank=0, payload=_sample_payload())

    def test_fetch_returns_none_when_store_absent(self):
        assert ResultZone(store=None).fetch(rank=0) is None

    def test_available_reflects_store_presence(self):
        assert ResultZone(store={}).available is True
        assert ResultZone(store=None).available is False


class TestSharedContextResultZoneContract:
    """装配契约（鸭子类型口径）：adaptive 分布式 ctx 暴露 result_zone，
    default（SharedDictContext）无该属性——worker publish 点以 getattr 判断。
    """

    def test_result_zone_attr_contract(self):
        adaptive_like = SimpleNamespace(result_zone=ResultZone(store={}))
        assert getattr(adaptive_like, "result_zone", None) is not None

    def test_default_context_has_no_result_zone(self):
        default_like = SimpleNamespace()  # SharedDictContext 无 result_zone 属性
        assert getattr(default_like, "result_zone", None) is None


class TestResultZoneErrorSlot:
    """错误槽（#62 拍板）：worker 异常经结果区回传原始异常对象，类型保真。

    背景：torch mp.spawn 跨进程异常只带 traceback 字符串（原异常类型丢失），
    父进程侧工程异常（如 Code 205）会被顶层兜底装饰器误包为 500——错误槽
    让父进程解包后原样 raise。
    """

    def test_publish_error_roundtrips_modelslim_error(self):
        """场景：发布工程异常（Code 205）。预期：fetch_errors 原样返回同类型。"""
        from msmodelslim.utils.exception import ContextCapacityError, ModelslimError

        zone = ResultZone(store={})
        exc = ContextCapacityError(
            "Context capacity exhausted across all storage tiers.",
            action="Please increase capacity limits.",
        )
        assert zone.publish_error(rank=0, exc=exc) is True
        got = zone.fetch_errors(ranks=[0])
        assert isinstance(got, ModelslimError)
        assert got.code == exc.code  # 205 语义保留
        assert "Context capacity exhausted" in str(got)

    def test_publish_error_persists_across_pickle_boundary(self):
        """场景：模拟跨进程——publish 后经 pickle 往返再 fetch（容器序列化路径）。"""
        import pickle

        from msmodelslim.utils.exception import ContextCapacityError

        zone = ResultZone(store={})
        exc = ContextCapacityError("boom: 205", action="check capacity")
        zone.publish_error(rank=1, exc=exc)
        # Peercred 容器 value 经 pickle 传输：模拟 (data, digest) 元组往返
        zone._store["__error__1"] = pickle.loads(pickle.dumps(zone._store["__error__1"]))
        got = zone.fetch_errors(ranks=[1])
        assert isinstance(got, ContextCapacityError)

    def test_publish_error_returns_false_when_unpicklable(self):
        """场景：异常携带不可 pickle 属性。预期：发布失败返回 False（尽力而为）。"""
        import threading

        class _UnpicklableError(Exception):
            def __init__(self):
                super().__init__("hold a lock")
                self.lock = threading.Lock()  # Lock 不可 pickle

        zone = ResultZone(store={})
        assert zone.publish_error(rank=0, exc=_UnpicklableError()) is False
        assert zone.fetch_errors(ranks=[0]) is None

    def test_fetch_errors_returns_none_when_no_error_published(self):
        zone = ResultZone(store={})
        assert zone.fetch_errors(ranks=[0, 1]) is None

    def test_fetch_errors_ignores_non_modelslim_error_payload(self):
        """场景：错误槽载荷非工程异常。预期：忽略（不劫持父进程现状行为）。"""
        zone = ResultZone(store={})
        zone.publish_error(rank=0, exc=RuntimeError("plain error"))
        assert zone.fetch_errors(ranks=[0]) is None

    def test_fetch_errors_picks_lowest_rank_first(self):
        """父进程按 rank 序查询：多 rank 同错时取最低 rank 的原始异常。"""
        from msmodelslim.utils.exception import ContextCapacityError

        zone = ResultZone(store={})
        for rank in (2, 0, 1):
            zone.publish_error(rank=rank, exc=ContextCapacityError(f"rank{rank}", action="x"))
        got = zone.fetch_errors(ranks=list(range(3)))
        assert "rank0" in str(got)

    def test_fetch_all_skips_error_slot_keys(self):
        """场景：错误槽与正常结果共存。预期：fetch_all 数字枚举不含错误槽。"""
        zone = ResultZone(store={})
        payload = _sample_payload()
        zone.publish(rank=0, payload=payload)
        zone.publish_error(rank=1, exc=RuntimeError("err"))
        assert zone.fetch_all() == {0: payload}

    def test_try_publish_error_skips_when_zone_missing(self):
        """场景：ctx 无 result_zone（default/单进程）。预期：静默跳过不抛。"""

        from msmodelslim.core.context.adaptive_context.result_zone import try_publish_error

        try_publish_error(SimpleNamespace(), 0, RuntimeError("x"))  # 不应抛

    def test_try_publish_error_publishes_when_attached(self, caplog):
        from msmodelslim.core.context.adaptive_context.result_zone import try_publish_error
        from msmodelslim.utils.exception import ContextCapacityError

        zone = ResultZone(store={})
        ctx = SimpleNamespace(result_zone=zone)
        try_publish_error(ctx, 0, ContextCapacityError("cap", action="x"))
        assert isinstance(zone.fetch_errors(ranks=[0]), ContextCapacityError)
