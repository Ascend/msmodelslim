#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import Any, Dict, Optional, Type

from msmodelslim.utils.exception import SchemaValidateError

_LOSS_REGISTRY: Dict[str, Type[Any]] = {}


def register(name: str, loss_cls: Type[Any]) -> None:
    key = str(name).strip()
    if not key:
        raise ValueError("loss registry name must not be empty")
    _LOSS_REGISTRY[key] = loss_cls


def lookup(name: str) -> Optional[Type[Any]]:
    return _LOSS_REGISTRY.get(str(name))


def require(name: str) -> Type[Any]:
    loss_cls = lookup(name)
    if loss_cls is None:
        available = ", ".join(sorted(_LOSS_REGISTRY)) or "<empty>"
        raise SchemaValidateError(
            f"qat.loss.type={name!r} is not registered; available: {available}",
            action="Please use a loss type registered under qat.loss.registry.",
        )
    return loss_cls


def registered_types() -> Dict[str, Type[Any]]:
    return dict(_LOSS_REGISTRY)


__all__ = ["lookup", "register", "registered_types", "require"]
