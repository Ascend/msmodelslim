#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""共享测试 fixture。skip 标记因 importlib 模式不可跨模块导入，各测试文件内联定义。"""

import pytest


@pytest.fixture
def tmp_disk_dir(tmp_path):
    """临时硬盘缓存目录（基于 pytest tmp_path，框架自动清理）。"""
    d = tmp_path / "disk_cache"
    d.mkdir()
    yield str(d)
