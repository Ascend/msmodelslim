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

adaptive_context.manager
========================

分布式自适应上下文的多进程管理器，复用
:mod:`msmodelslim.core.context.shared_dict_context.peercred_manager` 已验证的
Peercred IPC 基础设施（SO_PEERCRED 鉴权 + 抽象命名空间 socket + 方法白名单 +
pickle 前后校验）。

设计要点：
- 服务端进程仅维持进程管理所需的抽象命名空间 socket（不持有三级后端、不碰 NPU），fork 安全。
- 统计变量走共享内存（``mp.Lock`` + ``mp.Value``），不走 server；高频数据读写在各 rank 本地完成（零 IPC）。
- 低频结果区（#62）：经 server 注册的 validated_dict 容器跨进程发布/拉取分析结果
  （仅低频小载荷，激活数据面不在此通道），见 result_zone.py。
"""

from multiprocessing import Process
from typing import Optional

from msmodelslim.core.context.shared_dict_context.peercred_manager import (
    SERVER_SOCKET_WAIT_TIMEOUT,
    PeercredManager,
    PeercredServer,
    format_address_for_log,
    util,
    wait_for_server_socket,
)
from msmodelslim.utils.logging import get_logger

from .config_loader import AdaptiveConfig

logger = get_logger()


class AdaptivePeercredServer(PeercredServer):
    """自适应上下文服务端：纯进程管理 + 低频结果容器，无高频数据面。

    server 端不持有三级后端（device/memory/disk 均在各 rank 本地），
    不持有统计变量（走共享内存 ``mp.Lock`` + ``mp.Value``）；
    持有低频结果区容器（validated_dict，仅 KB 级分析结果，#62）。
    详见设计文档 3.6.6 及第 9 章"设计约束"。
    """

    def __init__(self, address, allowed_uids, config: AdaptiveConfig, save_path: Optional[str]):
        super().__init__(address, allowed_uids)
        self._adaptive_config = config
        self._save_path = save_path


def _run_adaptive_server_process(address, allowed_uids, config, save_path):
    """服务端进程入口：构建自适应 server 并服务。"""
    server = AdaptivePeercredServer(address, allowed_uids, config, save_path)
    server.serve_forever()


class AdaptiveManager(PeercredManager):
    """自适应上下文管理器，复用 PeercredManager 的进程管理/抽象命名空间 socket。

    server 进程做进程管理与低频结果容器（不持有三级后端、不碰 NPU）。
    统计变量走共享内存（主进程创建 ``mp.Lock`` + ``mp.Value``，pickle 下发各 rank），
    高频数据读写全在各 rank 本地 :class:`LocalTieredCacheStore` 完成（零 IPC）；
    低频分析结果经 ``validated_dict`` 结果区跨进程回传（#62）。
    """

    def __init__(
        self, config: AdaptiveConfig, save_path: Optional[str] = None, address: Optional[str] = None, allowed_uids=None
    ):
        super().__init__(address=address, allowed_uids=allowed_uids)
        self._adaptive_config = config
        self._save_path = save_path

    def start(self):
        if self._is_client:
            # client 模式：不启动 server，直接返回（server 已在主进程启动）
            return

        self._process = Process(
            target=_run_adaptive_server_process,
            args=(self.address, self.allowed_uids, self._adaptive_config, self._save_path),
        )
        self._process.start()
        # 启动等待 + socket 轮询复用父类模块的公共函数（review #46：单一来源，
        # 消除轮询块复制与函数内 import 父类私有成员）
        wait_for_server_socket(self.address, self._process, SERVER_SOCKET_WAIT_TIMEOUT, "adaptive")
        logger.debug("AdaptiveManager started at %s", format_address_for_log(self.address))
        util.Finalize(self, PeercredManager._finalize_manager, args=(self._process,), exitpriority=0)
