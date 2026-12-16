#!/usr/bin/python3
# -*- coding: utf-8 -*-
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
import argparse
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class BuildManager:
    """
    统一构建管理：预编译制品与依赖拉取 → 编译 → 安装 / 测试。

    用法:
        python build.py                             完整构建（拉取依赖 + Release 编译 + 安装）
        python build.py local                       本地构建（跳过依赖与制品拉取, Release 编译 + 安装）
        python build.py test                        单元测试（拉取依赖 + Debug 编译 + 执行测试）
        python build.py test local                  单元测试（跳过依赖与制品拉取, Debug 编译 + 执行测试）
        python build.py test -e full_ut=true        全量 UT（拉取全量依赖 + 安装 + 执行全部测试用例）
        python build.py test local -e full_ut=true  全量 UT（跳过依赖拉取, 执行全部测试用例）
        python build.py --version/-v <version>      指定构建版本号（用于 run/exe/dmg 包）
        python build.py --extra/-e KEY=VALUE        指定额外构建选项，可多次使用

    参数说明:
        - 参数: command    : 构建动作: 为空时为全构建, local 为跳过依赖和预编译制品下载, test 为运行单元测试。
        - 参数: --version  : 构建版本号，不传时默认 1.0.0。
        - 参数: --extra    : 额外构建选项，格式为 KEY=VALUE，可多次指定。
                             预设选项: full_ut=true 全量单元测试（仅与 test 命令组合使用）。
    """

    def __init__(self):
        self.project_root = Path(__file__).resolve().parent
        ap = argparse.ArgumentParser(description='Build the project and optionally run tests.')
        ap.add_argument(
            'command',
            nargs='*',
            default=[],
            choices=[[], 'local', 'test'],
            help='Build action: omit for full build, "local" to skip dependency and artifact download, "test" to run tests',
        )
        ap.add_argument(
            '-v', '--version', type=str, default='1.0.0', help='Build version for run/exe/dmg packages (default: 1.0.0)'
        )
        ap.add_argument(
            '-e',
            '--extra',
            metavar='KEY=VALUE',
            action='append',
            default=[],
            help='Extra build options in KEY=VALUE format, can be specified multiple times',
        )
        self.args = ap.parse_args()

    def _execute_command(self, cmd, timeout_seconds=36000, cwd=None, env=None):
        logging.info("Running: %s", " ".join(cmd))
        subprocess.run(cmd, timeout=timeout_seconds, check=True, cwd=cwd, env=env)

    def _archive_artifacts(self):
        artifact_patterns = ("*.whl",)
        dist_dir = self.project_root / "dist"
        artifacts_dir = self.project_root / "artifacts"
        artifacts_dir.mkdir(exist_ok=True)
        for pattern in artifact_patterns:
            for artifact in dist_dir.glob(pattern):
                destination = artifacts_dir / artifact.name
                logging.info("Archiving: %s -> %s", artifact, destination)
                shutil.copy2(artifact, destination)

    def _prepare_prebuilt_binaries(self):
        """下载并校验构建所需的预编译二进制制品。"""
        self._execute_command(
            [sys.executable, str(self.project_root / "scripts" / "download_prebuilt_binaries.py")],
            cwd=self.project_root,
        )

    def _install_runtime_package(self, skip_dependencies: bool = False):
        """安装 msmodelslim 包，可选跳过依赖解析。"""
        env = os.environ.copy()
        if skip_dependencies:
            env["MSMODELSLIM_NO_DEPS"] = "1"
        # 构建入口已经完成制品准备，避免 install.sh 重复下载和校验。
        env["MSMODELSLIM_SKIP_BINARY_DOWNLOAD"] = "1"
        self._execute_command(["bash", "install.sh"], cwd=self.project_root, env=env)

    def _install_built_wheel(self):
        """local 模式下直接安装本次构建生成的 wheel，不解析运行时依赖。

        不走 install.sh：其内部的 pip 安装会对运行时依赖做解析，
        离线环境会因拉不到依赖而失败，在线环境可能升级/降级环境中已有依赖，
        与 local 模式跳过依赖安装的语义相悖。
        """
        artifacts_dir = self.project_root / "artifacts"
        newest_wheel = max(artifacts_dir.glob("*.whl"), key=lambda p: p.stat().st_mtime)
        self._execute_command(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", str(newest_wheel)],
            cwd=self.project_root,
        )

    def _prepare_test_dependencies(self):
        """安装测试专用依赖（来源 test/requirements.txt）。"""
        self._execute_command(
            ["pip", "install", "-r", str(self.project_root / "test" / "requirements.txt")],
            cwd=self.project_root,
        )

    def _prepare_all_dependencies(self):
        """安装全量 UT 依赖，并避免运行时依赖重复解析。

        torch CPU wheel 单独从 PyTorch CPU 索引安装，避免 extra-index 污染
        numpy 等普通依赖的源选择；其余依赖统一从华为云源安装。
        mindformers==1.3.2 依赖 tokenizers==0.15.0，但 UT 环境需要 tokenizers==0.21.2，
        因此先安装 requirements_all.txt，再以 --no-deps 安装 mindformers，避免版本冲突。
        """
        self._execute_command(
            [
                "pip",
                "install",
                "--no-deps",
                "torch==2.7.1+cpu",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ],
            cwd=self.project_root,
        )
        self._execute_command(
            ["pip", "install", "-r", str(self.project_root / "test" / "requirements_all.txt")],
            cwd=self.project_root,
        )
        self._execute_command(
            ["pip", "install", "--no-deps", "mindformers==1.3.2"],
            cwd=self.project_root,
        )
        self._install_runtime_package(skip_dependencies=True)

    def _check_torch_npu_conflict(self):
        """检测环境是否安装了 torch_npu，存在则告警。

        UT 基于“纯 torch + mock torch_npu”运行，若环境真实安装了 torch_npu，
        测试用例中的 mock 兜底逻辑会被跳过，torch_npu 指向真实 NPU 后端，
        在无 NPU 硬件的 UT 环境下可能导致用例失败或行为异常。
        此处仅告警，不卸载，避免隐式修改系统级环境。
        """
        if importlib.util.find_spec("torch_npu") is not None:
            logging.warning(
                "torch_npu is installed in the current environment. "
                "UT runs on pure torch with mocked torch.npu; "
                "a real torch_npu may cause test failures."
            )

    def run(self):
        os.chdir(self.project_root)
        is_local = 'local' in self.args.command
        is_test = 'test' in self.args.command

        # 解析 -e 额外构建选项为字典（大小写不敏感）
        extra_opts = {}
        for opt in self.args.extra:
            key, _, val = opt.partition('=')
            extra_opts[key.upper()] = val
        is_full_ut = extra_opts.get('FULL_UT', '').lower() == 'true'

        # 在非 local 场景下按需更新依赖和预编译制品；local 场景仅使用本地已有文件。
        # 产品构建（非 test）的安装统一放到构建完成之后执行，保证装上的就是本次构建的包：
        # local 模式直接安装本次生成的 wheel（不解析依赖），完整模式仍通过 install.sh 安装。
        if not is_local:
            self._prepare_prebuilt_binaries()
            if is_test and is_full_ut:
                self._prepare_all_dependencies()
            elif is_test:
                self._prepare_test_dependencies()
                self._install_runtime_package()

        if is_test:
            if is_full_ut:
                # -------------------- 全量单元测试 --------------------
                # 运行全部测试用例（pytorch, app, core, ir, mindspore, common, onnx, processor, quant, utils, model, infra, format + smoke）
                self._check_torch_npu_conflict()
                self._execute_command(["bash", "run_ut.sh"], cwd=self.project_root / "test")
            else:
                # -------------------- 单元测试（精简） --------------------
                self._check_torch_npu_conflict()
                self._execute_command(["bash", "run_ut.sh", "--modelslim_v1"], cwd=self.project_root / "test")
        else:
            # -------------------- 产品构建 --------------------
            logging.info("--version: %s", self.args.version)
            for k, v in extra_opts.items():
                logging.info("--extra: %s = %s", k, v)

            build_env = os.environ.copy()
            build_env["BUILD_VERSION"] = self.args.version
            build_env["WHL_VERSION"] = self.args.version
            self._execute_command(["python3", "setup.py", "bdist_wheel"], cwd=self.project_root, env=build_env)
            self._archive_artifacts()
            if is_local:
                self._install_built_wheel()
            else:
                self._install_runtime_package()


if __name__ == "__main__":
    try:
        BuildManager().run()
    except Exception:
        logging.error("Unexpected error: %s", traceback.format_exc())
        sys.exit(1)
