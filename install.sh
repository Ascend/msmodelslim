#!/usr/bin/env bash
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

# 清理构建缓存，确保重新构建包
echo "cleaning build cache to ensure fresh build"
rm -rf build/ dist/ *.egg-info/

# 先准备预编译二进制制品；下载或校验失败时保留当前已安装版本
if [[ "${MSMODELSLIM_SKIP_BINARY_DOWNLOAD:-0}" != "1" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/download_prebuilt_binaries.py"; then
    echo "failed to prepare prebuilt binary artifacts" >&2
    exit 1
  fi
fi

# 制品准备完成后再卸载，确保完全清理已移除的文件
echo "uninstalling existing msmodelslim package"
pip uninstall msmodelslim -y

# 重新安装包（不使用缓存；FULL UT 场景由构建入口跳过依赖解析）
echo "installing msmodelslim package without cache"
install_args=(install . --no-cache-dir)
if [[ "${MSMODELSLIM_NO_DEPS:-0}" == "1" ]]; then
  install_args+=(--no-deps)
fi
umask 027 && pip "${install_args[@]}"
