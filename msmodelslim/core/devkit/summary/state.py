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

import contextlib

from typing import Any, Dict, Iterable, Optional, Protocol

import torch.distributed as dist

SUMMARY_LOGGER_NAME = "msmodelslim.core.devkit.summary"


class SummaryStateProtocol(Protocol):
    """统计容器的结构化契约。

    单进程 ``ValidatedDict``、分布式 RPC 代理与测试用 ``dict`` 均满足该协议；
    仅声明 summary 实际使用的映射操作。
    """

    def __getitem__(self, key: str) -> Any: ...

    def __setitem__(self, key: str, value: Any) -> None: ...

    def get(self, key: str, default: Any = None) -> Any: ...

    def keys(self) -> Iterable[str]: ...


def current_rank_key() -> str:
    rank = 0
    with contextlib.suppress(Exception):
        if dist.is_available() and dist.is_initialized():
            rank = int(dist.get_rank())
    return "rank_%d" % rank


def ranked_key(key: str) -> str:
    """维度在该 rank 上的独占顶层 key。

    共享 dict 的读改写跨多次 RPC，无原子性；每个 rank 只写自己的 key，
    避免并发整段回写互相覆盖。
    """
    return "%s@%s" % (key, current_rank_key())


def iter_sections(container: Optional[SummaryStateProtocol], key: str) -> Iterable[Dict[str, Any]]:
    """遍历某维度的全部 rank 分片，聚合时按内容去重合并。"""
    if container is None:
        return
    for name in list(container.keys()):
        if name == key or name.startswith(key + "@"):
            section = container.get(name)
            if isinstance(section, dict):
                yield section
