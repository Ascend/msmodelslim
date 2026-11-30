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

__all__ = [
    'AdaptiveLocalContext',
    'AdaptiveSharedContext',
    'AdaptiveNamespace',
    'AdaptiveContextFactory',
    'TieredCacheStore',
    'DebugTieredStore',
    'ContextCapacityError',
    'build_tiers',
    'load_adaptive_config',
    'load_context_type',
    'resolve_context_type',
    'AdaptiveConfig',
]

from .cache_store import TieredCacheStore, DebugTieredStore
from .namespace import AdaptiveNamespace
from .context import AdaptiveLocalContext, build_tiers
from .shared_context import AdaptiveSharedContext
from .factory import AdaptiveContextFactory
from .config_loader import (
    load_adaptive_config,
    load_context_type,
    resolve_context_type,
    AdaptiveConfig,
)
from msmodelslim.utils.exception import ContextCapacityError

# 向后兼容：保留旧名 AdaptiveContext = AdaptiveLocalContext
AdaptiveContext = AdaptiveLocalContext
