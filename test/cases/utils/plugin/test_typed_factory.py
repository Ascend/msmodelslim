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

msmodelslim.utils.plugin.typed_factory 模块的单元测试。

通过 register_plugin 注册真实 Demo 插件，覆盖工厂创建与失败路径；不 mock 加载器。
"""

import unittest

from pydantic import BaseModel

from msmodelslim.utils.exception import ToDoError, UnsupportedError
from msmodelslim.utils.plugin import TypedConfig, TypedFactory, register_plugin


@TypedConfig.plugin_entry(entry_point_group="test.typed_factory.demo")
class DemoConfig(TypedConfig):
    kind: TypedConfig.TypeField = "demo"
    value: int = 0


class DemoComponent:
    def __init__(self, config: DemoConfig, **kwargs):
        self.config = config
        self.kwargs = kwargs


@TypedConfig.plugin_entry(entry_point_group="test.typed_factory.keyword")
class KeywordDemoConfig(TypedConfig):
    kind: TypedConfig.TypeField = "keyword_demo"
    value: int = 0


class KeywordOnlyComponent:
    """仅接受 config= 关键字，用于看护 positional 失败后的 keyword 回退。"""

    def __init__(self, *, config: KeywordDemoConfig, **kwargs):
        self.config = config
        self.kwargs = kwargs


@TypedConfig.plugin_entry(entry_point_group="test.typed_factory.bad")
class BadDemoConfig(TypedConfig):
    kind: TypedConfig.TypeField = "bad_demo"
    value: int = 0


class FieldOnlyComponent:
    """既不接受位置 config 也不接受 config=，用于看护实例化失败。"""

    def __init__(self, kind: str, value: int, **kwargs):
        self.kind = kind
        self.value = value
        self.kwargs = kwargs


def _get_demo_plugin():
    return DemoConfig, DemoComponent


def _get_keyword_plugin():
    return KeywordDemoConfig, KeywordOnlyComponent


def _get_bad_plugin():
    return BadDemoConfig, FieldOnlyComponent


register_plugin(_get_demo_plugin)
register_plugin(_get_keyword_plugin)
register_plugin(_get_bad_plugin)


class TestTypedFactory(unittest.TestCase):
    def test_init_raise_todo_error_when_config_base_class_not_plugin_entry(self):
        class PlainConfig(BaseModel):
            kind: TypedConfig.TypeField
            value: int = 0

        with self.assertRaises(ToDoError) as cm:
            TypedFactory[DemoComponent](config_base_class=PlainConfig)
        self.assertIn("must be decorated with", str(cm.exception))
        self.assertIn("plugin_entry", str(cm.exception))

    def test_create_raise_unsupported_error_when_config_type_mismatch(self):
        class OtherConfig(BaseModel):
            x: int = 0

        factory = TypedFactory[DemoComponent](config_base_class=DemoConfig)
        with self.assertRaises(UnsupportedError) as cm:
            factory.create(OtherConfig())
        self.assertIn("Config must be an instance of DemoConfig", str(cm.exception))

    def test_create_raise_todo_error_when_missing_type_field_value(self):
        factory = TypedFactory[DemoComponent](config_base_class=DemoConfig)
        cfg = DemoConfig.model_construct(kind="", value=0)

        with self.assertRaises(ToDoError) as cm:
            factory.create(cfg)
        self.assertIn("Attr kind is required in the configuration", str(cm.exception))

    def test_create_return_demo_component_when_plugin_registered(self):
        factory = TypedFactory[DemoComponent](config_base_class=DemoConfig)
        cfg = DemoConfig(kind="demo", value=5)

        inst = factory.create(cfg, flag=True)

        self.assertIsInstance(inst, DemoComponent)
        self.assertIs(cfg, inst.config)
        self.assertEqual({"flag": True}, inst.kwargs)
        self.assertEqual(5, inst.config.value)

    def test_create_return_instance_when_plugin_accepts_config_keyword_only(self):
        factory = TypedFactory[KeywordOnlyComponent](config_base_class=KeywordDemoConfig)
        cfg = KeywordDemoConfig(kind="keyword_demo", value=7)

        inst = factory.create(cfg, x="x", y=2)

        self.assertIsInstance(inst, KeywordOnlyComponent)
        self.assertIs(cfg, inst.config)
        self.assertEqual({"x": "x", "y": 2}, inst.kwargs)

    def test_create_raise_todo_error_when_plugin_accepts_only_field_args(self):
        factory = TypedFactory[FieldOnlyComponent](config_base_class=BadDemoConfig)
        cfg = BadDemoConfig(kind="bad_demo", value=3)

        with self.assertRaises(ToDoError) as cm:
            factory.create(cfg, extra="ok")
        self.assertIn("Failed to instantiate", str(cm.exception))
        self.assertIn("FieldOnlyComponent", str(cm.exception))
