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

test_file_keyed_persistence
===========================

FileKeyedPersistence 与 run 隔离 helper 的行为测试（review #47）。
"""

import os

import pytest
from unittest.mock import patch

from msmodelslim.infra.file_keyed_persistence import (
    _HAS_GETUID,
    FileKeyedPersistence,
    create_run_scoped_persistence,
)


class TestCreateRunScopedPersistence:
    """review #47：缓存目录按运行隔离 + 启动清理陈旧条目。"""

    def test_persistence_rooted_at_run_subdir(self, tmp_path):
        """场景：构造后 root_dir 应指向 base/<run_id> 子目录。"""
        persistence = create_run_scoped_persistence(str(tmp_path), run_id="run-a")
        assert persistence.root_dir == os.path.join(str(tmp_path), "run-a")
        assert os.path.isdir(persistence.root_dir)

    def test_cleans_stale_run_dirs_and_flat_files(self, tmp_path):
        """场景：base 下已有上一轮 run 子目录与旧扁平布局文件。

        预期：构造时全部清除（键含每轮随机 store_id，残留不可复用、
        纯垃圾），仅保留当前 run_id 目录。
        """
        stale_run = tmp_path / "old-run"
        stale_run.mkdir()
        (stale_run / "junk.pkl").write_bytes(b"x")
        (tmp_path / "legacy-flat.safetensors").write_bytes(b"y")  # 旧扁平布局残留

        create_run_scoped_persistence(str(tmp_path), run_id="run-a")

        assert not stale_run.exists()
        assert not (tmp_path / "legacy-flat.safetensors").exists()

    def test_current_run_dir_survives_reconstruction(self, tmp_path):
        """场景：同 run_id 二次构造（模拟多卡各 rank 先后构造）。

        预期：当前 run 目录内容保留，不互删。
        """
        first = create_run_scoped_persistence(str(tmp_path), run_id="run-a")
        first.save_bytes("k", b"payload")

        second = create_run_scoped_persistence(str(tmp_path), run_id="run-a")
        assert second.load_bytes("k") == b"payload"

    def test_shared_run_id_across_instances(self, tmp_path):
        """场景：多卡同 run_id 并发构造（同基目录）。预期：两实例同根、互不清理。"""
        first = create_run_scoped_persistence(str(tmp_path), run_id="shared")
        second = create_run_scoped_persistence(str(tmp_path), run_id="shared")
        first.save_bytes("k1", b"a")
        second.save_bytes("k2", b"b")
        assert second.load_bytes("k1") == b"a"
        assert first.load_bytes("k2") == b"b"

    def test_auto_generates_run_id_when_absent(self, tmp_path):
        """场景：不传 run_id。预期：自动生成并在 base 下建目录。"""
        persistence = create_run_scoped_persistence(str(tmp_path))
        assert persistence.root_dir.startswith(str(tmp_path))
        assert os.path.basename(persistence.root_dir)  # 非空目录名

    def test_pickle_roundtrip_preserves_scoped_root(self, tmp_path):
        """场景：分布式下发需可 pickle（仅持 root_dir 字符串）。"""
        import pickle

        persistence = create_run_scoped_persistence(str(tmp_path), run_id="run-a")
        restored = pickle.loads(pickle.dumps(persistence))
        assert restored.root_dir == persistence.root_dir
        restored.save_bytes("k", b"v")
        assert persistence.load_bytes("k") == b"v"


class TestOwnerCheckPlatformGuard:
    """review #48：属主校验的平台守卫——POSIX 生效、非 POSIX 跳过不崩溃。"""

    def test_load_bytes_works_when_getuid_unavailable(self, tmp_path):
        """场景：非 POSIX 平台（os.getuid 不存在，_HAS_GETUID=False）。

        预期：load_bytes 跳过属主校验正常读取，不抛 AttributeError。
        """
        persistence = FileKeyedPersistence(root_dir=str(tmp_path))
        persistence.save_bytes("k", b"payload")
        with patch("msmodelslim.infra.file_keyed_persistence._HAS_GETUID", False):
            assert persistence.load_bytes("k") == b"payload"  # 修复前此处 AttributeError

    def test_owner_check_still_active_on_posix(self, tmp_path):
        """场景：POSIX 上属主不一致（chown 到其它 uid）。预期：抛 SecurityError。"""
        from msmodelslim.utils.exception import SecurityError

        if not _HAS_GETUID:
            pytest.skip("非 POSIX 平台")
        persistence = FileKeyedPersistence(root_dir=str(tmp_path))
        persistence.save_bytes("k", b"payload")
        path = persistence._path("k", ".pkl")
        os.chown(path, 12345, -1)  # 需 root；测试环境为 root
        with pytest.raises(SecurityError, match="owner mismatch"):
            persistence.load_bytes("k")

    def test_size_limit_enforced_independent_of_platform_guard(self, tmp_path):
        """场景：守卫关闭（模拟非 POSIX）时大小上限仍生效（平台无关防护不松）。"""
        from msmodelslim.utils.exception import SecurityError

        persistence = FileKeyedPersistence(root_dir=str(tmp_path))
        persistence.save_bytes("k", b"payload")
        path = persistence._path("k", ".pkl")
        with open(path, "wb") as fp:
            fp.truncate(513 * 1024 * 1024)
        with patch("msmodelslim.infra.file_keyed_persistence._HAS_GETUID", False):
            with pytest.raises(SecurityError, match="too large"):
                persistence.load_bytes("k")
