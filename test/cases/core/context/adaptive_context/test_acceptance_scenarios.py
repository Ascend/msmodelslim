#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""上下文容量自适应拓展 - 端到端验收场景测试。

对齐 issue #216 验收规格（8 场景），通过激活值采集 Processor 将 64 层激活写入
AdaptiveContext，验证多级缓存在不同序列长度/容量配置下的下放与容量耗尽行为。
模型使用 _FakeModel（64 层 nn.Linear），只跑前向激活采集。

单卡场景（s1-s4）：hidden=5120、bf16、容量 500M/5G/20G（总 25.49GB），
序列长度 200/2k/20k/42k token。
  - s4 取 42k token：总激活 25.64GB，刚超过三级总量 25.49GB，稳定触发容量不足。
    （#216 原始定义 40k，但 40k 总激活 24.4GB < 25.49GB 不触发。）

四卡场景（s5-s8）：hidden=5120、bf16、每卡完整 64 层。
容量语义（review #35）：device 为每 rank 独立预算 50M；memory/disk 为跨 rank
全局预算 500M/5G（remaining 按 mp.Value 全局计数器计算），
全局总容量 = 4×50M + 500M + 5G ≈ 5.7GB。
序列长度 20/200/2k/20k token（对齐 CLI 真实多卡验收规格，每卡完整 64 层非分片）。
  - s5: 每卡 20token×64层=12.5MB < device 50M（每 rank），无下放
  - s6: 每卡 200token×64层=125MB > device 50M，下放 memory；
        4 rank 共约 300MB < memory 全局 500M ✓
  - s7: 每卡 2k token×64层=1.22GB；全局总需求 4×1.22GB≈4.9GB
        < 全局总容量 ≈5.7GB，超出 device+memory 份额的部分下放 disk ✓
  - s8: 全局总需求 4×12.2GB≈48.8GB >> 全局总容量 ≈5.7GB，三级耗尽
"""

import sys

import pytest
import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.context import ContextManager
from msmodelslim.core.context.adaptive_context.capacity_monitor import (
    DEVICE_TIER,
    DISK_TIER,
    MEMORY_TIER,
)
from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
from msmodelslim.core.context.adaptive_context.context import AdaptiveLocalContext
from msmodelslim.infra.file_keyed_persistence import FileKeyedPersistence
from msmodelslim.utils.exception import ContextCapacityError
import importlib.util as _ilu
from pathlib import Path as _Path

_TOOL_PATH = _Path(__file__).resolve().parents[3] / "tools" / "activation_collector_tool.py"
# 幂等加载：QABCRegistry 按 type 注册 + pydantic discriminated union 不允许
# 同名 type 二次注册——必须复用 sys.modules 缓存（同进程多次 import 只执行
# 一次模块级注册，避免与其它测试文件的工具加载冲突）。
_tool = sys.modules.get("activation_collector_tool")
if _tool is None:
    _spec = _ilu.spec_from_file_location("activation_collector_tool", _TOOL_PATH)
    _tool = _ilu.module_from_spec(_spec)
    sys.modules["activation_collector_tool"] = _tool
    _spec.loader.exec_module(_tool)
ActivationCollectorProcessor = _tool.ActivationCollectorProcessor
ActivationCollectorProcessorConfig = _tool.ActivationCollectorProcessorConfig

try:
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pylint: disable=broad-except
    _HAS_NPU = False

npu_required = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
linux_required = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux")

KB = 1024
MB = 1024 * 1024

# 单卡规格（hidden=5120，容量 500M/5G/20G，总 25.49GB）。
REAL_HIDDEN = 5120
REAL_DEVICE = 500 * MB  # 500M（二进制 524288000B）
REAL_MEMORY = 5 * 1024 * MB  # 5G
REAL_DISK = 20 * 1024 * MB  # 20G

# 多卡规格（每卡完整 64 层）。容量语义（review #35）：device 每 rank 独立预算；
# memory/disk 为跨 rank 全局预算（remaining 按全局计数器计算），
# 全局总容量 = 4×50M + 500M + 5G ≈ 5.7GB。
PER_CARD_DEVICE = 50 * MB
GLOBAL_MEMORY = 500 * MB
GLOBAL_DISK = 5 * 1024 * MB  # 5G

NUM_LAYERS = 64
HIDDEN = REAL_HIDDEN  # 单卡/多卡均用 hidden=5120（对齐真实 Qwen3-32B）
DTYPE = torch.bfloat16  # 每层激活 = seq_len * hidden * 2 字节


class _FakeModel(nn.Module):
    """64 层堆叠 Linear，用于驱动激活值采集。"""

    def __init__(self, num_layers, hidden):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden, dtype=DTYPE) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# (id, 标签, seq_len, device_cap, memory_cap, disk_cap, 预期, hidden)
SCENARIOS = [
    # 单卡：hidden=5120，容量 500M/5G/20G
    ("s1", "单卡-200token-无下放", 200, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "no_spill", REAL_HIDDEN),
    ("s2", "单卡-2ktoken-下放内存", 2000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "spill_memory", REAL_HIDDEN),
    ("s3", "单卡-20ktoken-下放硬盘", 20000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "spill_disk", REAL_HIDDEN),
    ("s4", "单卡-42ktoken-容量不足", 42000, REAL_DEVICE, REAL_MEMORY, REAL_DISK, "capacity_error", REAL_HIDDEN),
    # 多卡：hidden=5120（每卡完整 64 层），device 每卡 50M；memory/disk 全局 500M/5G
    ("s5", "四卡-20token-无下放", 20, PER_CARD_DEVICE, GLOBAL_MEMORY, GLOBAL_DISK, "no_spill", HIDDEN),
    ("s6", "四卡-200token-下放内存", 200, PER_CARD_DEVICE, GLOBAL_MEMORY, GLOBAL_DISK, "spill_memory", HIDDEN),
    ("s7", "四卡-2ktoken-下放硬盘", 2000, PER_CARD_DEVICE, GLOBAL_MEMORY, GLOBAL_DISK, "spill_disk", HIDDEN),
    ("s8", "四卡-20ktoken-容量不足", 20000, PER_CARD_DEVICE, GLOBAL_MEMORY, GLOBAL_DISK, "capacity_error", HIDDEN),
]


def _tier_of(ctx, layer_name):
    """返回某层激活当前所在 tier。"""
    return ctx[layer_name].state._index["act"][0]


def _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=HIDDEN):
    """执行一次激活值采集，返回 (ctx, collected_layers) 或抛出 ContextCapacityError。"""
    # 语义对齐生产（R3）：真实校准链路经 GeneratedRunner.generated_schedule 的
    # @torch.no_grad() 包裹。缺 no_grad 时 nn.Linear 权重的计算图会钉住全部
    # 64 层 NPU 激活，与 hook 写入时机无关地撑爆物理 HBM（910B4 32GB 上 42k 必现）。
    with torch.no_grad():
        model = _FakeModel(NUM_LAYERS, hidden).npu()
        x = torch.randn(seq_len, hidden, dtype=DTYPE, device="npu:0")
        cfg = AdaptiveConfig(
            device_capacity_limit=device_cap,
            memory_capacity_limit=memory_cap,
            disk_capacity_limit=disk_cap,
            disk_cache_dir=tmp_disk_dir,
            state_promote_on_read=True,
        )
        ctx = AdaptiveLocalContext(
            config=cfg, device="npu:0", disk_persistence=FileKeyedPersistence(root_dir=tmp_disk_dir)
        )
        with ContextManager(ctx):
            processor = ActivationCollectorProcessor(model, ActivationCollectorProcessorConfig())
            request = BatchProcessRequest(module=model, name="model", datas=[((x,), {})])
            processor.pre_run()
            processor.preprocess(request)
            processor.process(request)
            processor.postprocess(request)  # 容量不足时在 hook 写入处抛出 ContextCapacityError
            processor.post_run()
            return ctx, processor.get_collected_layers()


@pytest.mark.parametrize(
    "sid, label, seq_len, device_cap, memory_cap, disk_cap, expected, hidden",
    SCENARIOS,
    ids=[s[0] for s in SCENARIOS],
)
@npu_required
@linux_required
@pytest.mark.forked
class TestAcceptanceScenarios:
    """8 个验收场景：验证 device→memory→disk 下放与容量耗尽。

    forked 隔离：NPU init 隔离到本 fork 子进程，不污染主进程——否则同会话
    后续 forked NPU 用例（test_shared_context 置顶契约，#60）因主进程已
    init NPU 而 "Cannot re-initialize NPU in forked subprocess"。
    """

    def test_scenario_matches_expectation_when_capacities_parametrized(
        self, tmp_disk_dir, sid, label, seq_len, device_cap, memory_cap, disk_cap, expected, hidden
    ):
        per_layer = seq_len * hidden * 2  # bf16
        total = per_layer * NUM_LAYERS
        capacity = device_cap + memory_cap + disk_cap

        if expected == "capacity_error":
            # 预期：总量超过三级总和，postprocess 抛 ContextCapacityError
            assert total > capacity, f"[{sid}] 场景构造错误：期望容量不足，但 total={total} <= capacity={capacity}"
            with pytest.raises(ContextCapacityError):
                _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=hidden)
            return

        # 非异常场景：总量必须不超过三级总和
        assert total <= capacity, f"[{sid}] 场景构造错误：期望可容纳，但 total={total} > capacity={capacity}"
        ctx, collected = _run_scenario(tmp_disk_dir, seq_len, device_cap, memory_cap, disk_cap, hidden=hidden)

        assert len(collected) == NUM_LAYERS, f"[{sid}] 采集层数 {len(collected)} != {NUM_LAYERS}"
        tiers_used = {_tier_of(ctx, name) for name in collected}

        if expected == "no_spill":
            assert tiers_used == {DEVICE_TIER}, f"[{sid}] {label} 预期全部在 device，实际 tiers={tiers_used}"
        elif expected == "spill_memory":
            assert MEMORY_TIER in tiers_used and DISK_TIER not in tiers_used, (
                f"[{sid}] {label} 预期下放内存且不下放硬盘，实际 tiers={tiers_used}"
            )
            assert DEVICE_TIER in tiers_used, f"[{sid}] {label} 预期部分仍在 device，实际 tiers={tiers_used}"
        elif expected == "spill_disk":
            assert DISK_TIER in tiers_used, f"[{sid}] {label} 预期下放硬盘，实际 tiers={tiers_used}"
        else:
            pytest.fail(f"[{sid}] 未知预期值: {expected}")
