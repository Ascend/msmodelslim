#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of the Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

__all__ = [
    'IContextFactory',
    'IContext',
    'INamespace',
    'Namespace',
    'LocalDictContext',
    'ContextFactory',
    'ContextConfig',
    'AdaptiveContextConfig',
    'ContextManager',
    'get_current_context',
    'AdaptiveContext',
    'AdaptiveSharedContext',
    'AdaptiveNamespace',
    'AdaptiveContextFactory',
    'TieredCacheStore',
    'ContextCapacityError',
]

from .local_dict_context.context import LocalDictContext, Namespace
from .interface import IContextFactory, IContext, INamespace, ContextManager, get_current_context
from .context_config import AdaptiveContextConfig, ContextConfig
from .context_factory import ContextFactory
from .adaptive_context import (
    AdaptiveContext,
    AdaptiveSharedContext,
    AdaptiveNamespace,
    AdaptiveContextFactory,
    TieredCacheStore,
)
from msmodelslim.utils.exception import ContextCapacityError
