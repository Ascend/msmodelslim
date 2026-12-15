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

量化应用共用工具：构造期注入校验、入口日志、入口预检。
任务 YAML 加载见 ``QuantConfigLoadInfra`` + ``IQuantTaskFactory.create``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple, Type, TypeVar, Union

from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.const import DeviceType, QuantType, RunnerType
from msmodelslim.core.task.quant.interface import IQuantTask, IQuantTaskFactory
from msmodelslim.model import IModel
from msmodelslim.utils.config import msmodelslim_config
from msmodelslim.utils.exception import SchemaValidateError, ToDoError
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.precheck import (
    DISK_SPACE_GROUP,
    NPU_OCCUPANCY_GROUP,
    PrecheckManager,
    check_disk_space,
    npu_index_check,
    npu_occupancy_check,
    precheck_rule,
    readable_path_check,
    string_field_check,
    writable_path_check,
)

T = TypeVar("T")
ExpectedType = Union[Type[Any], Tuple[Type[Any], ...]]


def _expected_type_name(expected_type: ExpectedType) -> str:
    if isinstance(expected_type, tuple):
        return " | ".join(item.__name__ for item in expected_type)
    return expected_type.__name__


QUANT_ARGUMENT_GROUP = "quant.arguments"
QUANT_PRECHECK_ITEM_KEY = "quant_precheck_item"
# ``quant_precheck_item`` 配置里可声明启停的 skippable 组（与 utils.precheck 规则 group 对齐）。
QUANT_SKIPPABLE_PRECHECK_GROUPS = frozenset({DISK_SPACE_GROUP, NPU_OCCUPANCY_GROUP})
NPU_FREE_MEMORY_RATIO_MIN = 0.9


def require_injected(name: str, value: Optional[T], owner: str, expected_type: ExpectedType) -> T:
    """构造期依赖校验：必填注入项不得为 None，且须为约定类型（接线缺口，非用户入参 schema）。"""
    if value is None:
        raise ToDoError(
            f"{name} is required",
            action=f"Please inject {name} when constructing {owner}.",
        )
    if not isinstance(value, expected_type):
        raise ToDoError(
            f"{name} must be {_expected_type_name(expected_type)}, got {type(value).__name__}",
            action=f"Please inject a valid {_expected_type_name(expected_type)} when constructing {owner}.",
        )
    return value


def create_quant_task_from_path(
    config_path: Path,
    task_factory: IQuantTaskFactory,
    quant_config_load_infra: Optional[QuantConfigLoadInfra],
    owner: str,
) -> IQuantTask:
    """经 infra 读 YAML payload，再由 factory 创建任务。"""
    loader = require_injected("quant_config_load_infra", quant_config_load_infra, owner, QuantConfigLoadInfra)
    return task_factory.create(loader.load_quant_config(config_path))


def adapt_processor_for_runner(processor_cfg, runner_type: RunnerType):
    """选用 DP runner 时，将 AscendV1 保存配置升级为分布式保存配置。"""
    from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed import (
        upgrade_ascendv1_for_distributed,
    )

    if runner_type != RunnerType.DP_LAYER_WISE:
        return processor_cfg
    converted = upgrade_ascendv1_for_distributed(processor_cfg)
    if converted is not processor_cfg:
        get_logger().info("Upgraded AscendV1Config to DistributedAscendV1Config for DP runner")
    return converted


def apply_model_adapter_spec(
    model_factory: Any,
    model_adapter: IModel,
    model_type: Optional[str],
    spec: Any,
) -> None:
    """校验并应用 ``spec.model_adapter``（须在权重加载前完成）。

    配置声明了控制参数时，按适配器 Loader 的 pydantic 配置类校验，再调用
    ``apply_adapter_config``；空 dict / 未声明则跳过。
    """
    adapter_spec = getattr(spec, "model_adapter", None)
    if not isinstance(adapter_spec, dict) or not adapter_spec:
        return
    if not hasattr(model_adapter, "apply_adapter_config"):
        raise SchemaValidateError(
            "spec.model_adapter is declared but the model adapter does not accept model-adapter control parameters",
            action="Remove spec.model_adapter, or make the adapter loader "
            "provide a config class via get_adapter_config_class().",
        )
    if model_factory is None or not hasattr(model_factory, "get_adapter_config_class"):
        raise SchemaValidateError(
            "spec.model_adapter is declared but model_factory cannot resolve adapter config class",
            action="Inject model_factory that implements get_adapter_config_class().",
        )
    config_cls = model_factory.get_adapter_config_class(model_type)
    if config_cls is None:
        raise SchemaValidateError(
            "spec.model_adapter is declared but the adapter loader does not provide a config class",
            action="Implement get_adapter_config_class() on the adapter loader, or remove spec.model_adapter.",
        )
    adapter_config = config_cls.model_validate(adapter_spec)
    model_adapter.apply_adapter_config(adapter_config)
    get_logger().info(
        "Applied spec.model_adapter to %s: %s",
        model_adapter.__class__.__name__,
        adapter_config,
    )


def log_entry_params(
    model_type: Optional[str],
    model_path: Path,
    save_path: Path,
    device_type: DeviceType,
    device_index: Optional[List[int]],
    quant_type: Optional[str] = None,
    config_path: Optional[Path] = None,
    trust_remote_code: Optional[bool] = None,
    tag: Optional[str] = None,
) -> None:
    """记录产品入口参数（量化 / 权重转换等共用）。"""
    get_logger().info("quantization with following parameters:")
    get_logger().info("model_type: %s", model_type)
    get_logger().info("model_path: %s", model_path)
    get_logger().info("save_path: %s", save_path)
    get_logger().info("device_type: %s", device_type)
    if device_index is not None and len(device_index) > 1:
        device_list = ",".join(map(str, device_index))
        get_logger().info(
            "using %d devices: %s:%s",
            len(device_index),
            device_type.value,
            device_list,
        )
    elif device_index is not None and len(device_index) == 1:
        get_logger().info("using single device: %s:%s", device_type.value, device_index[0])
    else:
        get_logger().info("using single device (default): %s", device_type.value)
    if quant_type is not None:
        get_logger().info("quant_type: %s", quant_type)
    if config_path is not None:
        get_logger().info("config_path: %s", config_path)
    if trust_remote_code is not None:
        get_logger().info("trust_remote_code: %s", trust_remote_code)
    if tag:
        get_logger().info("tag: %s", tag)


@precheck_rule(group=QUANT_ARGUMENT_GROUP, rule_id="device_type")
def check_device_type(device_type):
    if not isinstance(device_type, DeviceType):
        raise SchemaValidateError(
            "device_type must be a DeviceType, but got %s" % type(device_type),
            action="Please use DeviceType.NPU or DeviceType.CPU.",
        )


@precheck_rule(group=QUANT_ARGUMENT_GROUP, rule_id="trust_remote_code")
def check_trust_remote_code(trust_remote_code):
    if not isinstance(trust_remote_code, bool):
        raise SchemaValidateError("trust_remote_code must be a bool")


@precheck_rule(group=QUANT_ARGUMENT_GROUP, rule_id="quant_type")
def check_quant_type(quant_type=None, skip_when_none: bool = True):
    if quant_type is None:
        if skip_when_none:
            return False
        raise SchemaValidateError("quant_type must be a QuantType")
    if not isinstance(quant_type, QuantType):
        raise SchemaValidateError("quant_type must be a QuantType")
    return True


@precheck_rule(group=QUANT_ARGUMENT_GROUP, rule_id="tag")
def check_tag(tag=None):
    if tag is not None and not isinstance(tag, list):
        raise SchemaValidateError("tag must be a list or None, but got %s" % type(tag))


@precheck_rule(group=QUANT_ARGUMENT_GROUP, rule_id="quant_type_config_mutex")
def check_quant_type_config_mutex(quant_type=None, config_path=None):
    """``quant_type`` and ``config`` are mutually exclusive entry modes."""
    if quant_type is not None and config_path is not None:
        raise SchemaValidateError("quant_type and config only one can be provided")


def run_quant_entry_precheck(
    *,
    model_type: Optional[str],
    model_path: str,
    save_path: str,
    device_type: DeviceType,
    device_index: Optional[List[int]] = None,
    config_path: Optional[str] = None,
    quant_type: Optional[QuantType] = None,
    trust_remote_code: bool = False,
    tag: Optional[List[str]] = None,
    require_model_type: bool = False,
    require_config_path: bool = False,
) -> None:
    """Run shared quant entry precheck; raise on failure.

    ``config_path`` / ``model_type`` 仅在对应 ``require_*`` 为 True 时强制校验
    （由 string/path 规则的 ``skip_when_none`` 控制）；参数语义拆成独立 rule。
    """
    get_logger().info("===========PRECHECK===========")
    configured_items = msmodelslim_config.precheck_items.get(QUANT_PRECHECK_ITEM_KEY, set())
    invalid_items = configured_items - QUANT_SKIPPABLE_PRECHECK_GROUPS
    if invalid_items:
        get_logger().warning(
            "Ignoring unknown precheck items: %s; supported items are: %s",
            sorted(invalid_items),
            sorted(QUANT_SKIPPABLE_PRECHECK_GROUPS),
        )

    manager = PrecheckManager()
    # 字段名用 ``config`` 作 rule_id，与 CLI ``--config`` 及预检文案对齐；形参仍叫 config_path。
    # id 不重复 group：同名字段的 string/path 用后缀区分，避免 manager 内 id 冲突。
    for name, value in (("model_path", model_path), ("save_path", save_path)):
        manager.register(string_field_check.bind(value, name, rule_id=name))
    manager.register(
        string_field_check.bind(model_type, "model_type", skip_when_none=not require_model_type, rule_id="model_type")
    )
    manager.register(
        string_field_check.bind(config_path, "config", skip_when_none=not require_config_path, rule_id="config")
    )
    manager.register(readable_path_check.bind(model_path, rule_id="model_path_readable"))
    manager.register(writable_path_check.bind(save_path, rule_id="save_path_writable"))
    manager.register(
        readable_path_check.bind(
            config_path, file=True, skip_when_none=not require_config_path, rule_id="config_readable"
        )
    )
    manager.register(check_device_type.bind(device_type))
    manager.register(check_trust_remote_code.bind(trust_remote_code))
    manager.register(check_quant_type.bind(quant_type, skip_when_none=True))
    manager.register(check_tag.bind(tag))
    manager.register(check_quant_type_config_mutex.bind(quant_type=quant_type, config_path=config_path))
    manager.register(check_disk_space.bind(model_path, save_path))
    manager.register(npu_index_check.bind(device_type, device_index))
    requested = (device_index or [0]) if device_index is None or isinstance(device_index, list) else []
    for index in dict.fromkeys(
        value for value in requested if isinstance(value, int) and not isinstance(value, bool) and value >= 0
    ):
        manager.register(
            npu_occupancy_check.bind(
                device_type,
                index,
                free_ratio_min=NPU_FREE_MEMORY_RATIO_MIN,
                rule_id=f"NPU:{index}",
            )
        )

    report = manager.run(configured_items, precheck_item_key=QUANT_PRECHECK_ITEM_KEY)
    report.log_config_skips()
    report.raise_if_failed()
