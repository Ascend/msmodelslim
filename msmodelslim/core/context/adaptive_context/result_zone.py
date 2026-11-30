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

adaptive_context.result_zone
============================

低频结果区：分布式场景下跨进程发布/拉取分析结果的 context 原生能力（#62）。

设计边界（拍板 D2/D4）：
- 仅承载**低频小载荷**结果（KB 级分析结果）；激活张量本体等高频大载荷数据面
  维持各 rank 本地三级缓存（零 IPC），永不进结果区。通道按"频率×载荷"分级：
  高频大载荷 → 进程内三级缓存；高频小数据（存储水位记账）→ 共享内存
  ``mp.Lock + mp.Value``；低频结果（本模块）→ Peercred 结果区。
- ResultZone 只做通用传输：发布/拉取**原样载荷** + blake2b 完整性校验 +
  损坏按 rank 隔离 + 全损 fail-fast；**不含业务合并语义**（多 rank 均值等
  留在消费方），避免业务渗入基础设施。
- 传输复用 Peercred ``validated_dict`` 容器（SO_PEERCRED 鉴权 + 方法白名单 +
  pickle 前后校验 + server 端 ``threading.Lock`` 并发保护 + 30s socket 超时），
  server 进程不碰 NPU、不持有三级后端，fork 安全前提不变。

跨进程可见性对照：
- ``default``（SharedDictContext）：state 位于 manager 共享字典，子写父可见，
  无需结果区；
- ``adaptive``（AdaptiveSharedContext）：数据面进程内，父进程经本结果区回读
  子进程发布的结果。
"""

from __future__ import annotations

import hashlib
import pickle  # nosec B403 - 结果区 IPC 序列化，数据为本组件自写入且经 blake2b 校验
from typing import Any, Dict, List, Optional, Tuple

from msmodelslim.utils.exception import ModelslimError, UnexpectedError
from msmodelslim.utils.logging import get_logger

IPC_DIGEST_SIZE = 16  # blake2b 摘要字节数（128-bit），完整性校验碰撞概率可忽略

# 错误槽 key 前缀（#62 拍板：worker 异常经结果区回传原始异常对象，类型保真）。
# 与正常 rank 数字 key 空间隔离：fetch_all 的数字枚举不受影响。
_ERROR_KEY_PREFIX = "__error__"


def _error_key(rank: int) -> str:
    return f"{_ERROR_KEY_PREFIX}{rank}"


def pack_result_with_digest(payload: Dict[str, Any]) -> Tuple[bytes, str]:
    """Serialize payload and compute a blake2b digest over the exact IPC bytes.

    摘要针对序列化字节而非对象本身：校验的就是实际传输内容，
    且规避对象重新序列化的不确定性（字典序、集合等）。
    """
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.blake2b(data, digest_size=IPC_DIGEST_SIZE).hexdigest()
    return data, digest


def verify_result_digest(data: bytes, digest: str, rank: Optional[int] = None) -> None:
    """Verify the blake2b digest of the received bytes; raise on mismatch.

    异常信息携带定位诊断：rank 序号、期望/实际摘要、载荷字节数。
    """
    actual = hashlib.blake2b(data, digest_size=IPC_DIGEST_SIZE).hexdigest()
    if actual == digest:
        return
    detail = f"expected digest {digest}, actual digest {actual}, payload {len(data)} bytes"
    if rank is not None:
        detail = f"rank {rank}: {detail}"
    raise UnexpectedError(
        f"Analysis result integrity check failed over the result zone ({detail}).",
        action="Rerun the analysis; if reproducible, collect a full log and report it.",
    )


def load_result_with_digest(data: bytes, digest: str, rank: Optional[int] = None) -> Dict[str, Any]:
    """Verify integrity first, then deserialize."""
    verify_result_digest(data, digest, rank=rank)
    return pickle.loads(data)  # nosec B301 - blake2b 已校验字节完整性，数据为本组件自写入


class ResultZone:
    """结果区：跨进程发布/拉取**原样载荷**（低频小载荷专用，无业务语义）。

    ``store`` 为 Peercred ``validated_dict`` 容器代理（key 白名单类型用 str，
    value 为 ``(bytes, digest)`` 元组）。``store=None`` 表示结果区未装配
    （单进程或调用方未接入），此时 ``available`` 为 False：
    - ``fetch_all`` 返回空 dict（无结果可拉）；
    - ``publish`` 抛 ``UnexpectedError``（装配缺失属编程错误，fail-fast）。
    """

    def __init__(self, store: Any = None):
        self._store = store

    @property
    def available(self) -> bool:
        """结果区是否已装配（接入 Peercred 容器）。"""
        return self._store is not None

    def publish(self, rank: int, payload: Dict[str, Any]) -> None:
        """发布本 rank 的结果载荷：序列化 + blake2b 摘要后写入结果区。"""
        if not self.available:
            raise UnexpectedError(
                "Result zone is not available (store is None); cannot publish analysis result.",
                action="Publish only from a distributed adaptive context with a result zone attached.",
            )
        data, digest = pack_result_with_digest(payload)
        self._store[str(rank)] = (data, digest)

    def fetch(self, rank: int) -> Optional[Dict[str, Any]]:
        """拉取指定 rank 的结果载荷；未发布返回 ``None``。

        完整性校验失败向上抛 ``UnexpectedError``（由 ``fetch_all`` 做 rank 隔离）。
        """
        if not self.available:
            return None
        key = str(rank)
        if key not in self._store:
            return None
        data, digest = self._store[key]
        return load_result_with_digest(data, digest, rank=rank)

    def fetch_all(self, ranks: Optional[List[int]] = None) -> Dict[int, Dict[str, Any]]:
        """拉取所有已发布 rank 的结果载荷，返回 ``{rank: payload}``。

        - ``ranks`` 未指定时按结果区现有 key 枚举；指定时逐 rank 拉取
          （未发布的 rank 跳过）。
        - 补偿策略：某 rank 载荷校验失败时按 rank 隔离丢弃并记错误日志，
          其余 rank 的有效结果不受牵连；所有已发布载荷均损坏时向上重抛
          最后一个完整性错误（fail-fast，异常自带 rank/摘要/大小诊断）。
        - 无任何结果返回空 dict。
        """
        if not self.available:
            return {}

        if ranks is None:
            # 仅枚举数字 rank key；跳过错误槽等非数字 key（int 转换失败容忍）
            rank_list = sorted(int(key) for key in self._store.keys() if str(key).isdigit())
        else:
            rank_list = list(ranks)

        payloads: Dict[int, Dict[str, Any]] = {}
        corrupted_ranks: List[int] = []
        last_error: Optional[UnexpectedError] = None
        for rank in rank_list:
            try:
                payload = self.fetch(rank)
            except UnexpectedError as err:
                last_error = err
                corrupted_ranks.append(rank)
                get_logger().error(
                    "Rank %s analysis result failed result-zone integrity verification; payload discarded.",
                    rank,
                )
                continue
            if payload is not None:
                payloads[rank] = payload

        if not payloads:
            if last_error is not None:
                raise last_error
            return {}
        if corrupted_ranks:
            get_logger().warning(
                "Proceeding with analysis results from ranks %s; corrupted ranks %s discarded.",
                sorted(payloads.keys()),
                corrupted_ranks,
            )
        return payloads

    def publish_error(self, rank: int, exc: Exception) -> bool:
        """发布 worker 原始异常到错误槽（类型保真，#62 拍板）。

        背景：torch ``mp.spawn`` 跨进程异常回传只带 traceback 字符串（原异常
        对象类型丢失），父进程侧工程异常（如 Code 205）会被顶层兜底装饰器
        包装为 UnexpectedError(500)。worker 在退出前经本槽回传原异常对象，
        父进程解包后原样 raise。

        尽力而为语义：发布失败（异常不可 pickle、通道断开等）返回 False，
        调用方仅告警放弃——父进程拿不到错误槽则维持现状（ProcessRaisedException
        → 500），不比回退前更差。
        """
        if not self.available:
            return False
        try:
            data, digest = pack_result_with_digest(exc)
            self._store[_error_key(rank)] = (data, digest)
            return True
        except Exception:  # pylint: disable=broad-except
            return False

    def fetch_errors(self, ranks: List[int]) -> Optional[ModelslimError]:
        """按 rank 序取错误槽中第一个工程异常（ModelslimError）；无则 ``None``。

        非 ModelslimError 的错误槽载荷忽略（保持父进程现状行为，不被未知
        异常劫持）。槽内载荷损坏按单槽丢弃（与 fetch_all 隔离语义一致）。
        """
        if not self.available:
            return None
        for rank in ranks:
            key = _error_key(rank)
            try:
                if key not in self._store:
                    continue
                data, digest = self._store[key]
                exc = load_result_with_digest(data, digest, rank=rank)
            except (UnexpectedError, TypeError, KeyError):
                continue
            if isinstance(exc, ModelslimError):
                return exc
        return None


def try_publish_error(shared_ctx: Any, rank: int, exc: Exception) -> None:
    """模块级 helper：worker 退出前尽力把原始异常回传到结果区错误槽。

    - ctx 无结果区（default/单进程/未装配）→ 静默跳过（现状行为）；
    - 发布失败 → 仅告警，不改变异常传播路径（raise 仍由调用方执行）。
    """
    zone = getattr(shared_ctx, "result_zone", None)
    if zone is None or not getattr(zone, "available", False):
        return
    try:
        published = zone.publish_error(rank, exc)
    except Exception as publish_err:  # pylint: disable=broad-except
        get_logger().warning("Failed to publish worker error via result zone (rank %s): %s", rank, publish_err)
        return
    if not published:
        get_logger().warning(
            "Worker error (rank %s) not published to result zone; "
            "parent will fall back to ProcessRaisedException handling.",
            rank,
        )
