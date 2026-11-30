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

adaptive_context.cache_store.tiered_cache_store
==============================================

三级缓存调度器基类（review p16 拆分自 cache_store.py）。

实现 :class:`IValidatedState`（即 ``MutableMapping`` 协议），对上层提供与
:class:`ValidatedDict` 完全一致的 ``__getitem__/__setitem__/__delitem__/__iter__/__len__`` 用法。

写入流程：校验 → 选层 → 驱逐旧值 → 写入 → 更新索引/容量。
读取流程：定位层 → 读取 → （state 读时提升）→ 返回。
删除流程：定位层 → 删除 → 回退容量。

多个 :class:`TieredCacheStore` 实例可共享同一组 :class:`StorageTier` 与
:class:`CapacityMonitor`（全局容量），通过 ``store_id`` 前缀隔离键空间。

并发约定（review p10）：
    ``self._lock``（RLock）是本组件唯一的并发保护点，串行化所有读写路径；
    后端 :class:`StorageTier` 自身不加锁，请勿绕过容器层直接调用后端。
"""

import pickle  # nosec B403 - 缓存非张量对象序列化，数据为本组件自写入（与分层后端一致）
import uuid
import threading
from typing import Any, Dict, Optional, Tuple

from msmodelslim.core.context.interface import IValidatedState
from msmodelslim.core.context.base import _validate_namespace_value
from msmodelslim.utils.logging import get_logger

from ..capacity_monitor import (
    CapacityMonitor,
    DEVICE_TIER,
    MEMORY_TIER,
    DISK_TIER,
)
from ..storage_tier import StorageTier

logger = get_logger()

_INDEXEntry = tuple  # (tier_name: str, size: int, is_tensor: bool)

# 层级高低：device(2) > memory(1) > disk(0)，读时提升仅允许向更高层搬动
_TIER_RANK = {DEVICE_TIER: 2, MEMORY_TIER: 1, DISK_TIER: 0}

# 读时提升失败的冷却状态（两级状态机，防止容量临界时反复白搬放大拷贝/IO）：
# - _PHY_OOM：物理容量不足（如 .to(npu) HBM OOM）——下次提升前先物理探测，恢复才重试
# - _UNKNOWN：物理充足仍失败（未知问题）——计数退避，连续跳过 _UNKNOWN_SKIP 次后再重试
_PHY_OOM = "phy_oom"
_UNKNOWN = "unknown"
_UNKNOWN_SKIP = 20


class TieredCacheStore(IValidatedState):
    """三级缓存调度器。

    Args:
        tiers: ``{"device": StorageTier, "memory": StorageTier, "disk": StorageTier}``。
        monitor: 共享的 :class:`CapacityMonitor`。
        promote_on_read: 读时是否提升至更高层（state=True, debug=False）。
        write_low_first: 写入是否优先低级层（debug=True, state=False）。
        store_id: 键空间隔离标识；留空则自动生成。同一组 tiers 下不同 store 需不同 id。
    """

    def __init__(
        self,
        tiers: Dict[str, StorageTier],
        monitor: CapacityMonitor,
        promote_on_read: bool = True,
        write_low_first: bool = False,
        store_id: Optional[str] = None,
    ) -> None:
        self._tiers = tiers
        self._monitor = monitor
        self._promote_on_read = promote_on_read
        self._write_low_first = write_low_first
        self._store_id = store_id or uuid.uuid4().hex
        self._index: Dict[str, _INDEXEntry] = {}
        # key -> (冷却状态, 失败目标层, 剩余跳过次数)，仅 _UNKNOWN 用 counter
        self._promote_failed: Dict[str, Tuple[str, str, int]] = {}
        self._lock = threading.RLock()

    def _internal_key(self, key: str) -> str:
        return "%s::%s" % (self._store_id, key)

    def __setitem__(self, key, value) -> None:
        _validate_namespace_value(value, allow_npu_tensor=True)
        is_tensor = self._monitor.is_tensor(value)
        if is_tensor:
            size = value.nbytes
            payload = value
        else:
            payload = pickle.dumps(value)
            size = len(payload)
        with self._lock:
            tier = self._monitor.select_tier_with_policy(value, size, self._write_low_first)
            old = self._index.get(key)
            # 先写后删（security_audit VULN-03 修复，与 _try_promote 策略一致）：
            # put 失败时旧值/_index/冷却记录全未动，不丢数据，异常直接抛给调用方
            self._tiers[tier].put(self._internal_key(key), payload)
            # put 成功：切换索引
            self._index[key] = (tier, size, is_tensor)
            self._post_write(tier, size)
            self._promote_failed.pop(key, None)
            # 旧值清理：物理删除仅跨层需要（同层 put 已覆盖，再删会误删新值）；
            # 记账回退始终需要（全局计数 -old，否则分布式全局账漂移）
            if old is not None:
                old_tier, old_size, _ = old
                if old_tier != tier and self._tiers[old_tier].contains(self._internal_key(key)):
                    self._tiers[old_tier].delete(self._internal_key(key))
                self._post_delete(old_tier, old_size)

    def __getitem__(self, key):
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            tier_name, size, is_tensor = self._index[key]
            value = self._tiers[tier_name].get(self._internal_key(key))
            if self._promote_on_read:
                self._try_promote(key, value, tier_name, size, is_tensor)
            return value

    def __delitem__(self, key) -> None:
        with self._lock:
            if key not in self._index:
                raise KeyError(key)
            tier_name, size, _ = self._index.pop(key)
            self._tiers[tier_name].delete(self._internal_key(key))
            self._post_delete(tier_name, size)
            # key 生命周期终点：清理提升冷却记录，防止残留记录错误拦截后续同 key 新数据
            self._promote_failed.pop(key, None)

    def __iter__(self):
        with self._lock:
            return iter(list(self._index))

    def __len__(self) -> int:
        with self._lock:
            return len(self._index)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._index

    def _post_write(self, tier: str, size: int) -> None:
        """写入完成后的同步钩子（在 ``self._lock`` 内调用）。

        基类为空实现；分布式子类 :class:`LocalTieredCacheStore` 覆写以同步全局计数器。
        """

    def _post_delete(self, tier: str, size: int) -> None:
        """删除/驱逐完成后的同步钩子（在 ``self._lock`` 内调用）。

        基类为空实现；分布式子类 :class:`LocalTieredCacheStore` 覆写以同步全局计数器。
        """

    def _try_promote(self, key: str, value: Any, cur_tier: str, size: int, is_tensor: bool) -> None:
        target = self._monitor.best_available_tier(is_tensor, size)
        if not target or target == cur_tier:
            return
        # 仅向更高层提升；目标层不高于当前层时不搬动
        # （否则 device 满时会把数据从 device "降级"到 memory/disk，违背读时提升语义且白搬一次）
        if _TIER_RANK.get(target, -1) <= _TIER_RANK.get(cur_tier, -1):
            return
        # device 仅允许张量；非张量不能提升到 device
        if target == DEVICE_TIER and not is_tensor:
            return
        # === 冷却检查（两级状态机，防止容量临界时反复白搬）===
        failed = self._promote_failed.get(key)
        if failed is not None:
            state, failed_target, counter = failed
            if state == _PHY_OOM:
                # 物理 OOM 冷却：先物理探测，仍不足则跳过（记账容量此时必显示充足，无参考价值）
                if not self._tiers[failed_target].probe(size):
                    return
                # 物理已恢复，放行重试（成功在下方清除记录，再失败重新分类）
            else:
                # 未知错误冷却：计数退避，连续跳过 _UNKNOWN_SKIP 次后才重试
                if counter > 0:
                    self._promote_failed[key] = (state, failed_target, counter - 1)
                    return
                # counter 用尽，放行重试
        old_internal = self._internal_key(key)
        # 非张量统一 pickle 包装：get 返回的是反序列化后的原始对象，不能按
        # isinstance(value, bytes) 短路——用户值本身可能是 bytes（白名单合法），
        # 会被误当已序列化 payload 直存目标层，下次 get 时 pickle.loads 损坏
        payload = value if is_tensor else pickle.dumps(value)
        # 先写后删：put 失败时旧数据仍在原层，仅放弃本次提升（提升是读时优化，不应破坏语义）
        try:
            self._tiers[target].put(old_internal, payload)
        except Exception as exc:
            # === 失败分类：物理探测定级 ===
            if self._tiers[target].probe(size):
                # 物理充足仍失败 → 未知问题，进入计数冷却
                self._promote_failed[key] = (_UNKNOWN, target, _UNKNOWN_SKIP)
                reason = "unknown"
            else:
                # 物理不足 → 标记物理 OOM，下次提升前先探测
                self._promote_failed[key] = (_PHY_OOM, target, 0)
                reason = "physical OOM"
            logger.warning(
                "promote key=%s from %s to %s failed (%s), cooldown, keep in %s: %s",
                key,
                cur_tier,
                target,
                reason,
                cur_tier,
                exc,
            )
            return
        # === 提升成功：清除冷却记录（状态自愈）===
        self._promote_failed.pop(key, None)
        self._index[key] = (target, size, is_tensor)
        self._post_write(target, size)
        # delete 成功才回退旧层：失败时残留副本仍占旧层空间，保留账目避免漏减导致超容
        try:
            self._tiers[cur_tier].delete(old_internal)
            self._post_delete(cur_tier, size)
        except Exception as exc:
            logger.warning(
                "promote key=%s: delete stale copy in %s failed: %s",
                key,
                cur_tier,
                exc,
            )

    def keys(self):
        with self._lock:
            return list(self._index.keys())

    def items(self):
        # 锁内取键快照（与 __iter__/keys 一致），锁外逐键读（yield 不能持锁）
        with self._lock:
            keys = list(self._index)
        for key in keys:
            try:
                yield key, self[key]
            except KeyError:
                # 弱一致迭代语义：跳过迭代期间被并发删除的键
                continue

    def values(self):
        with self._lock:
            keys = list(self._index)
        for key in keys:
            try:
                yield self[key]
            except KeyError:
                continue

    def __repr__(self) -> str:
        return "%s(store_id=%s, keys=%d)" % (self.__class__.__name__, self._store_id, len(self._index))
