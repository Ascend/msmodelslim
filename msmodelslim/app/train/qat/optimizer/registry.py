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

from typing import Any, Callable, Dict, Optional, Type

_OPTIMIZER_REGISTRY: Dict[str, Type[Any]] = {}
_OPTIMIZER_KWARGS: Dict[str, Callable[[Any], Dict[str, Any]]] = {}


def register(
    name: str,
    optimizer_cls: Type[Any],
    *,
    kwargs_from_config: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> None:
    """Register a QAT optimizer implementation under ``qparam_update.type``."""
    key = str(name).strip()
    if not key:
        raise ValueError("optimizer registry name must not be empty")
    _OPTIMIZER_REGISTRY[key] = optimizer_cls
    if kwargs_from_config is None:
        _OPTIMIZER_KWARGS.pop(key, None)
        return
    _OPTIMIZER_KWARGS[key] = kwargs_from_config


def lookup(name: str) -> Optional[Type[Any]]:
    """Return the registered optimizer class, or ``None`` for adamw/unknown types."""
    return _OPTIMIZER_REGISTRY.get(str(name))


def resolve(update_cfg: Any) -> Optional[Callable[..., Any]]:
    """Return a constructor for ``update_cfg.type``, with its registered kwargs already bound."""
    name = str(getattr(update_cfg, "type", ""))
    optimizer_cls = _OPTIMIZER_REGISTRY.get(name)
    if optimizer_cls is None:
        return None
    builder = _OPTIMIZER_KWARGS.get(name)
    if builder is None:
        return optimizer_cls
    kwargs = dict[str, Any](builder(update_cfg))
    if not kwargs:
        return optimizer_cls

    def bound(*args: Any, **call_kwargs: Any) -> Any:
        return optimizer_cls(*args, **{**kwargs, **call_kwargs})

    bound.__name__ = getattr(optimizer_cls, "__name__", "optimizer")
    return bound


def is_registered(name: str) -> bool:
    return str(name) in _OPTIMIZER_REGISTRY


def registered_types() -> Dict[str, Type[Any]]:
    return dict(_OPTIMIZER_REGISTRY)


__all__ = ["is_registered", "lookup", "register", "registered_types", "resolve"]
