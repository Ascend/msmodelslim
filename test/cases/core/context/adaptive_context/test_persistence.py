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

test_persistence
================

KeyedPersistence 诉求协议镜像用例（review #59 逐文件镜像口径）：
协议不可实例化、子类契约（8 个抽象方法）与领域层依赖的最小接口面。
文件系统实现的行为由 test/cases/infra/test_file_keyed_persistence.py 覆盖。
"""

import pytest

from msmodelslim.core.context.adaptive_context.storage_tier.persistence import KeyedPersistence
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence


class TestKeyedPersistenceProtocol:
    def test_protocol_cannot_be_instantiated(self):
        """场景：直接实例化抽象协议。预期：抛 TypeError。"""
        with pytest.raises(TypeError):
            KeyedPersistence()  # pylint: disable=abstract-class-instantiated  # 用例即验证抽象性

    def test_file_keyed_persistence_satisfies_protocol(self):
        """场景：FileKeyedPersistence 是协议的合法实现。预期：isinstance 成立。"""
        assert issubclass(FileKeyedPersistence, KeyedPersistence)
        persistence = FileKeyedPersistence(root_dir="/tmp/keyed_persistence_protocol_check")
        assert isinstance(persistence, KeyedPersistence)

    def test_protocol_declares_eight_abstract_methods(self):
        """场景：协议接口面。预期：8 个抽象方法（领域层依赖的最小接口）。"""
        abstract_methods = KeyedPersistence.__abstractmethods__
        assert set(abstract_methods) == {
            "save_tensor",
            "load_tensor",
            "save_bytes",
            "load_bytes",
            "delete_tensor",
            "delete_bytes",
            "exists_tensor",
            "exists_bytes",
        }

    def test_partial_implementation_cannot_be_instantiated(self):
        """场景：只实现部分抽象方法的子类。预期：仍不可实例化。"""

        class _Partial(KeyedPersistence):
            def save_tensor(self, key, tensor):
                return 0

        with pytest.raises(TypeError):
            _Partial()  # pylint: disable=abstract-class-instantiated  # 用例即验证抽象性
