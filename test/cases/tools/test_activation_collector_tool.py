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

test_activation_collector_processor
===================================

ActivationCollectorProcessor 专属用例集（review #50）：生命周期正向链路、
patterns 匹配（含无匹配）、detach 开关、容量耗尽抛 ContextCapacityError、
pre_run 无上下文异常。`_capture_hook` 按评审口径经公开生命周期间接覆盖。
"""

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import ContextCapacityError, ContextManager
from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveLocalContext
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence
from msmodelslim.utils.exception import UnexpectedError
import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

_TOOL_PATH = _Path(__file__).resolve().parent / "activation_collector_tool.py"
# 幂等加载：QABCRegistry 按 type 注册 + pydantic discriminated union 不允许
# 同名 type 二次注册——必须复用 sys.modules 缓存（跨测试文件/CLI 注入共用在
# 同一进程内多次 import 时只执行一次模块级注册）。
_tool = _sys.modules.get("activation_collector_tool")
if _tool is None:
    _spec = _ilu.spec_from_file_location("activation_collector_tool", _TOOL_PATH)
    _tool = _ilu.module_from_spec(_spec)
    _sys.modules["activation_collector_tool"] = _tool
    _spec.loader.exec_module(_tool)
ActivationCollectorProcessor = _tool.ActivationCollectorProcessor
ActivationCollectorProcessorConfig = _tool.ActivationCollectorProcessorConfig


class _InnerBlock(nn.Module):
    """两级 Linear + ReLU 的目标块。"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 4)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _OuterModel(nn.Module):
    """外层容器：blk 为被处理的块（request.name 指向它）。"""

    def __init__(self):
        super().__init__()
        self.blk = _InnerBlock()

    def forward(self, x):
        return self.blk(x)


def _make_processor(patterns=None, detach=True) -> ActivationCollectorProcessor:
    model = _OuterModel()
    config = ActivationCollectorProcessorConfig(patterns=patterns if patterns is not None else ["*"], detach=detach)
    return ActivationCollectorProcessor(model=model, config=config), model


def _make_request(model, name="blk") -> BatchProcessRequest:
    # 语义对齐真实链路：module 为 name 指向的块本身（PyTorch named_modules(prefix)
    # 会把 prefix 盲目前缀到子树名上，传外层容器会得到 blk.blk.xxx 双前缀）
    return BatchProcessRequest(name=name, module=model.blk)


def _make_context(tmp_path, device_cap=1024 * 1024, memory_cap=4 * 1024 * 1024, disk_cap=8 * 1024 * 1024):
    cfg = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=memory_cap,
        disk_capacity_limit=disk_cap,
        disk_cache_dir=str(tmp_path),
    )
    return AdaptiveLocalContext(
        config=cfg,
        save_path=str(tmp_path),
        disk_persistence=FileKeyedPersistence(root_dir=str(tmp_path)),
        device="cpu",
    )


class TestActivationCollectorLifecycle:
    """生命周期正向链路：pre_run → preprocess → 前向(hook) → postprocess → post_run。"""

    def test_full_lifecycle_collects_activations_into_context(self, tmp_path):
        """场景：全生命周期跑通。预期：Linear 层激活写入 ctx[layer].state['act']。"""
        processor, model = _make_processor()
        ctx = _make_context(tmp_path)
        with ContextManager(ctx=ctx):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))
            processor.post_run()

            assert processor.get_collected_layers() == ["blk.fc1", "blk.fc2"]
            for layer in ("blk.fc1", "blk.fc2"):
                act = ctx[layer].state["act"]
                assert isinstance(act, torch.Tensor)
                assert act.shape == (2, 4)

    def test_preprocess_registers_hooks_on_target_layers(self, tmp_path):
        """场景：patterns=['*']。预期：仅 nn.Linear 层注册 hook（ReLU 不注册）。"""
        processor, model = _make_processor()
        with ContextManager(ctx=_make_context(tmp_path)):
            processor.pre_run()
            processor.preprocess(_make_request(model))

        assert processor._target_layers == ["blk.fc1", "blk.fc2"]
        assert set(processor._hook_handles) == {"blk.fc1", "blk.fc2"}

    def test_postprocess_removes_registered_hooks(self, tmp_path):
        """场景：postprocess 后。预期：hook 全部移除，再次前向不再采集。"""
        processor, model = _make_processor()
        with ContextManager(ctx=_make_context(tmp_path)):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))

        assert model.blk.fc1._forward_hooks == {}
        assert model.blk.fc2._forward_hooks == {}
        _ = model.blk(torch.randn(2, 4))
        processor.postprocess(_make_request(model))
        assert processor.get_collected_layers() == ["blk.fc1", "blk.fc2"]  # 无新增

    def test_support_distributed_returns_true(self):
        """场景：查询分布式支持。预期：True（每 rank 采集自己的层）。"""
        processor, _ = _make_processor()
        assert processor.support_distributed() is True


class TestActivationCollectorPatterns:
    """patterns 匹配：多模式过滤与无匹配路径。"""

    def test_filters_layers_by_patterns(self, tmp_path):
        """场景：patterns=['blk.fc1']。预期：仅 fc1 注册 hook 与采集。"""
        processor, model = _make_processor(patterns=["blk.fc1"])
        with ContextManager(ctx=_make_context(tmp_path)):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))

        assert processor._target_layers == ["blk.fc1"]
        assert processor.get_collected_layers() == ["blk.fc1"]

    def test_preprocess_skips_hooks_when_no_layer_matches(self, tmp_path):
        """场景：patterns 无任何匹配。预期：不注册 hook、不采集、不抛错（告警路径）。"""
        processor, model = _make_processor(patterns=["nomatch*"])
        with ContextManager(ctx=_make_context(tmp_path)):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))

        assert not processor._target_layers
        assert not processor._hook_handles
        assert not processor.get_collected_layers()


class TestActivationCollectorDetach:
    """detach 开关：经公开生命周期间接覆盖 _capture_hook 的 detach 分支。"""

    def test_detach_true_breaks_grad_graph(self, tmp_path):
        """场景：detach=True（默认）。预期：采集的激活无 grad_fn（脱离计算图）。"""
        processor, model = _make_processor(detach=True)
        ctx = _make_context(tmp_path)
        with ContextManager(ctx=ctx):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))

            assert ctx["blk.fc1"].state["act"].grad_fn is None

    def test_detach_false_keeps_grad_graph(self, tmp_path):
        """场景：detach=False。预期：采集的激活保留 grad_fn。"""
        processor, model = _make_processor(detach=False)
        ctx = _make_context(tmp_path)
        with ContextManager(ctx=ctx):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            _ = model.blk(torch.randn(2, 4))
            processor.postprocess(_make_request(model))

            assert ctx["blk.fc1"].state["act"].grad_fn is not None


class TestActivationCollectorErrors:
    """异常路径：容量耗尽与无上下文。"""

    def test_pre_run_raises_when_no_context(self):
        """场景：无工作上下文调用 pre_run。预期：抛 UnexpectedError。"""
        processor, _ = _make_processor()
        with pytest.raises(UnexpectedError, match="No context is working"):
            processor.pre_run()

    def test_forward_raises_capacity_error_when_tiers_exhausted(self, tmp_path):
        """场景：三级容量全部打满（合计 3KB）后前向采集 4KB 激活。

        预期：hook 即时写 ctx 在 forward 中途抛 ContextCapacityError（验收
        约束的"容量耗尽抛 ContextCapacityError"直接用例），异常经 torch
        hook 机制传播中断 forward。
        """
        processor, model = _make_processor()
        tiny_ctx = _make_context(tmp_path, device_cap=1024, memory_cap=1024, disk_cap=1024)
        with ContextManager(ctx=tiny_ctx):
            processor.pre_run()
            processor.preprocess(_make_request(model))
            with pytest.raises(ContextCapacityError):
                _ = model.blk(torch.randn(256, 4))
            processor.postprocess(_make_request(model))  # forward 中断后句柄仍可清理

    def test_post_run_does_not_raise_when_nothing_collected(self):
        """场景：零采集调用 post_run。预期：仅告警不抛错。"""
        processor, _ = _make_processor()
        processor.post_run()  # 不抛错即通过
        assert not processor.get_collected_layers()
