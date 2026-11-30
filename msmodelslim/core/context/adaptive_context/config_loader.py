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

adaptive_context.config_loader
==============================

读取 ``config/config.ini`` 构建上下文配置：
``[Context]`` 通用段承载选型开关 ``context_type``（与实现名解耦，review #33），
``[Context:Adaptive]`` 实现专属段承载容量与缓存目录，构建 :class:`AdaptiveConfig`。

支持的容量写法：纯数字（字节）或带 ``K/M/G/T`` 后缀（不区分大小写，1024 进制）。
段或选项缺失时使用设计文档默认值（片上 500M / 内存 5G / 硬盘 20G）。
"""

import os
import re
from configparser import ConfigParser
from dataclasses import dataclass
from typing import Optional

from msmodelslim.utils.exception import ConfigError
from msmodelslim.utils.logging import get_logger

logger = get_logger()

SECTION_CONTEXT = "Context"  # 通用选型段（context_type，与实现名解耦，review #33）
SECTION_CONTEXT_ADAPTIVE = "Context:Adaptive"  # adaptive 实现专属段（容量/缓存目录）

DEFAULT_DEVICE_CAPACITY = 500 * 1024 * 1024
DEFAULT_MEMORY_CAPACITY = 5 * 1024 * 1024 * 1024
DEFAULT_DISK_CAPACITY = 20 * 1024 * 1024 * 1024
DEFAULT_STATE_PROMOTE_ON_READ = True

# context_type 合法值
VALID_CONTEXT_TYPES = ("default", "adaptive")

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?)\s*$", re.IGNORECASE)
_UNIT_FACTOR = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def resolve_context_type(raw: Optional[str]) -> str:
    """校验并归一化 context_type，非法值报错（fail-fast，review #49）。

    - ``default`` → 走存量 LocalDictContext
    - ``adaptive`` → 走 #216 AdaptiveContext
    - 大小写不敏感（``Adaptive`` → ``adaptive``）
    - 非法值 → ``ConfigError``（选型是重大行为开关，typo 静默切换实现并
      带入新实现的容量默认值，危害大于显式报错；对齐 parse_size 的
      fail-fast 口径）
    - None → ``default``（配置段/键缺失时向后兼容）
    """
    if raw is None:
        return "default"
    val = str(raw).strip().lower()
    if val in VALID_CONTEXT_TYPES:
        return val
    raise ConfigError(
        "Unknown context_type %r in [%s]. Valid values: %s." % (raw, SECTION_CONTEXT, VALID_CONTEXT_TYPES),
        action="Please fix the context_type value in the config file.",
    )


def parse_size(raw: str) -> int:
    """将 ``"500M"`` / ``"5G"`` / ``"1024"`` 解析为字节数。"""
    if raw is None:
        raise ConfigError("Capacity value is None.")
    match = _SIZE_RE.match(str(raw))
    if not match:
        raise ConfigError(
            "Invalid capacity value: %r. Expected like '500M', '5G' or '1024'." % raw,
            action="Please check [Context:Adaptive] in config.ini.",
        )
    number = float(match.group(1))
    unit = match.group(2).upper()
    return int(number * _UNIT_FACTOR[unit])


def _config_path() -> str:
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(cur_dir, "..", "..", "..", "..", "config", "config.ini"))


@dataclass
class AdaptiveConfig:
    """自适应上下文配置。

    容量作用域（review #35）：``device_capacity_limit`` 为每 rank 独立预算
    （显存不共享）；分布式下 ``memory_capacity_limit``/``disk_capacity_limit``
    为跨 rank 全局预算（remaining 按 mp.Value 全局计数器计算），
    单进程即本地预算。
    """

    device_capacity_limit: int = DEFAULT_DEVICE_CAPACITY  # 每 rank 独立预算
    memory_capacity_limit: int = DEFAULT_MEMORY_CAPACITY  # 分布式：跨 rank 全局预算
    disk_capacity_limit: int = DEFAULT_DISK_CAPACITY  # 分布式：跨 rank 全局预算
    disk_cache_dir: str = ""
    state_promote_on_read: bool = DEFAULT_STATE_PROMOTE_ON_READ

    def resolve_disk_dir(self, save_path: Optional[str] = None) -> str:
        """返回硬盘缓存根目录。留空则用 ``<save_path>/.adaptive_context_cache``。"""
        if self.disk_cache_dir:
            return self.disk_cache_dir
        base = save_path or os.getcwd()
        return os.path.join(base, ".adaptive_context_cache")


def _get_bool(value: str, default: bool) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def load_context_type(file_config: Optional[ConfigParser] = None, config_path: Optional[str] = None) -> str:
    """从 ``config.ini`` 读取 ``context_type`` 并归一化。

    选型开关是通用配置，落在 ``[Context]`` 通用段（review #33，与实现名解耦）。
    向后兼容：旧版把 ``context_type`` 写在 ``[Context:Adaptive]`` 段内，
    通用段缺失时回退读旧位置并告警提示迁移。

    供 CLI 调用，替代直接依赖私有 ``_config_path``。
    """
    if file_config is None:
        file_config = ConfigParser()
        path = config_path or _config_path()
        if os.path.exists(path):
            file_config.read(path, encoding="utf-8")
    if file_config.has_section(SECTION_CONTEXT) and file_config.has_option(SECTION_CONTEXT, "context_type"):
        return resolve_context_type(file_config.get(SECTION_CONTEXT, "context_type"))
    # 向后兼容：旧版 context_type 写在 [Context:Adaptive] 段内（实现专属段）
    if file_config.has_section(SECTION_CONTEXT_ADAPTIVE) and file_config.has_option(
        SECTION_CONTEXT_ADAPTIVE, "context_type"
    ):
        raw = file_config.get(SECTION_CONTEXT_ADAPTIVE, "context_type")
        logger.warning(
            "context_type found in legacy [%s] section; please move it to the [%s] section.",
            SECTION_CONTEXT_ADAPTIVE,
            SECTION_CONTEXT,
        )
        return resolve_context_type(raw)
    return resolve_context_type(None)


def load_adaptive_config(
    file_config: Optional[ConfigParser] = None, config_path: Optional[str] = None
) -> AdaptiveConfig:
    """加载 ``[Context:Adaptive]`` 配置；段缺失时返回全默认值。

    Args:
        file_config: 已读取的 ``ConfigParser``；留空则自行读取 ``config/config.ini``。
        config_path: 指定配置文件路径；留空则用默认路径。
    """
    if file_config is None:
        file_config = ConfigParser()
        path = config_path or _config_path()
        if os.path.exists(path):
            file_config.read(path, encoding="utf-8")

    cfg = AdaptiveConfig()
    if not file_config.has_section(SECTION_CONTEXT_ADAPTIVE):
        return cfg

    def _get(key: str, fallback: str = "") -> str:
        if file_config.has_option(SECTION_CONTEXT_ADAPTIVE, key):
            return file_config.get(SECTION_CONTEXT_ADAPTIVE, key)
        return fallback

    raw_device = _get("device_capacity_limit")
    if raw_device.strip():
        cfg.device_capacity_limit = parse_size(raw_device)
    raw_memory = _get("memory_capacity_limit")
    if raw_memory.strip():
        cfg.memory_capacity_limit = parse_size(raw_memory)
    raw_disk = _get("disk_capacity_limit")
    if raw_disk.strip():
        cfg.disk_capacity_limit = parse_size(raw_disk)
    cfg.disk_cache_dir = _get("disk_cache_dir").strip()
    # state_promote_on_read 不作为用户配置（误关会静默改变性能语义），
    # 代码内置默认 True，仅测试通过构造参数注入。
    return cfg
