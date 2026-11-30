#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""config_loader 单元测试。"""

import pytest

import os

from msmodelslim.core.context.adaptive_context.config_loader import (
    AdaptiveConfig,
    parse_size,
    load_adaptive_config,
    load_context_type,
    resolve_context_type,
    DEFAULT_DEVICE_CAPACITY,
    DEFAULT_MEMORY_CAPACITY,
    DEFAULT_DISK_CAPACITY,
)
from msmodelslim.utils.exception import ConfigError


class TestParseSize:
    def test_parse_size_returns_bytes_when_plain_number(self):
        """场景：纯数字。预期：按字节解析。"""
        assert parse_size("1024") == 1024

    def test_parse_size_returns_bytes_when_k_suffix(self):
        """场景：K 后缀。预期：1024 进制。"""
        assert parse_size("1K") == 1024
        assert parse_size("1k") == 1024

    def test_parse_size_returns_bytes_when_m_suffix(self):
        """场景：M 后缀。"""
        assert parse_size("500M") == 500 * 1024 * 1024

    def test_parse_size_returns_bytes_when_g_suffix(self):
        """场景：G 后缀。"""
        assert parse_size("5G") == 5 * 1024 * 1024 * 1024

    def test_parse_size_returns_bytes_when_t_suffix(self):
        """场景：T 后缀。"""
        assert parse_size("1T") == 1024**4

    def test_parse_size_raises_when_invalid_suffix(self):
        """场景：非法值。预期：抛 ConfigError。"""
        with pytest.raises(ConfigError):
            parse_size("abc")
        with pytest.raises(ConfigError):
            parse_size("100X")


class TestLoadAdaptiveConfig:
    def test_load_returns_defaults_when_section_missing(self):
        """场景：配置文件无 [Context:Adaptive] 段。预期：返回全默认值。"""
        from configparser import ConfigParser

        cfg = load_adaptive_config(file_config=ConfigParser())
        assert cfg.device_capacity_limit == DEFAULT_DEVICE_CAPACITY
        assert cfg.memory_capacity_limit == DEFAULT_MEMORY_CAPACITY
        assert cfg.disk_capacity_limit == DEFAULT_DISK_CAPACITY
        assert cfg.state_promote_on_read is True

    def test_load_reads_values_when_section_present(self):
        """场景：配置文件含 [Context:Adaptive] 段。预期：按配置解析（段内仅实现专属配置）。"""
        from configparser import ConfigParser

        cp = ConfigParser()
        cp.read_string(
            "[Context:Adaptive]\ndevice_capacity_limit = 50M\nmemory_capacity_limit = 500M\ndisk_capacity_limit = 5G\n"
        )
        cfg = load_adaptive_config(file_config=cp)
        assert cfg.device_capacity_limit == 50 * 1024 * 1024
        assert cfg.memory_capacity_limit == 500 * 1024 * 1024
        assert cfg.disk_capacity_limit == 5 * 1024 * 1024 * 1024
        # state_promote_on_read 不从 ini 读，代码内置默认 True
        assert cfg.state_promote_on_read is True

    def test_resolve_disk_dir_defaults_to_save_path_when_dir_empty(self):
        """场景：disk_cache_dir 留空。预期：用 <save_path>/.adaptive_context_cache。"""
        cfg = AdaptiveConfig(disk_cache_dir="")
        assert cfg.resolve_disk_dir(save_path="/tmp/quant_out") == os.path.join(
            "/tmp/quant_out", ".adaptive_context_cache"
        )


class TestResolveContextType:
    def test_resolve_returns_default_when_raw_is_default(self):
        """场景：raw='default'。预期：返回 default。"""
        assert resolve_context_type("default") == "default"

    def test_resolve_returns_adaptive_when_raw_is_adaptive(self):
        """场景：raw='adaptive'。预期：返回 adaptive。"""
        assert resolve_context_type("adaptive") == "adaptive"

    def test_resolve_normalizes_when_mixed_case(self):
        """场景：大小写不敏感。预期：Adaptive → adaptive。"""
        assert resolve_context_type("Adaptive") == "adaptive"
        assert resolve_context_type("DEFAULT") == "default"

    def test_resolve_raises_when_invalid(self):
        """场景：非法值（含空串）。预期：抛 ConfigError（review #49 fail-fast）。"""
        with pytest.raises(ConfigError):
            resolve_context_type("typo")
        with pytest.raises(ConfigError):
            resolve_context_type("")

    def test_resolve_returns_default_when_none(self):
        """场景：None（配置段缺失）。预期：返回 default（向后兼容）。"""
        assert resolve_context_type(None) == "default"


class TestLoadContextType:
    """load_context_type 段位置：通用 [Context] 段承载选型，[Context:Adaptive] 旧位置兼容回退（review #33）。"""

    def test_load_context_type_reads_general_section_when_present(self):
        """场景：[Context] 通用段含 context_type。预期：从通用段读取。"""
        from configparser import ConfigParser

        cp = ConfigParser()
        cp.read_string("[Context]\ncontext_type = adaptive\n")
        assert load_context_type(file_config=cp) == "adaptive"

    def test_load_context_type_falls_back_to_legacy_section_when_general_section_missing(self):
        """场景：无 [Context] 段，旧版 [Context:Adaptive] 段内有 context_type。预期：兼容回退读取。"""
        from configparser import ConfigParser

        cp = ConfigParser()
        cp.read_string("[Context:Adaptive]\ncontext_type = default\n")
        assert load_context_type(file_config=cp) == "default"

    def test_load_context_type_returns_default_when_no_section(self):
        """场景：两个段都缺失。预期：返回 default（向后兼容）。"""
        from configparser import ConfigParser

        assert load_context_type(file_config=ConfigParser()) == "default"

    def test_load_context_type_prefers_general_section_when_both_present(self):
        """场景：通用段与旧段同时存在。预期：以通用段为准。"""
        from configparser import ConfigParser

        cp = ConfigParser()
        cp.read_string("[Context]\ncontext_type = default\n[Context:Adaptive]\ncontext_type = adaptive\n")
        assert load_context_type(file_config=cp) == "default"

    def test_load_context_type_reads_utf8_file_when_chinese_comments_present(self, tmp_path):
        """场景：配置文件含 utf-8 中文注释。预期：显式 encoding 读取，不抛 UnicodeDecodeError。"""
        cfg_file = tmp_path / "config.ini"
        cfg_file.write_text(
            "# 中文注释：验证 utf-8 编码声明\n[Context]\ncontext_type = adaptive\n",
            encoding="utf-8",
        )
        assert load_context_type(config_path=str(cfg_file)) == "adaptive"
