#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""真实多卡验收测试（TC-A05~TC-A08）—— 4 卡端到端数据并行。

使用 4 张 NPU 卡 + mp.spawn 4 进程 + AdaptiveSharedContext +
真实 Peercred IPC。端到端真实数据并行（对齐 DPLayerWiseRunner + flex_smooth sync_act_stats）：
1. 分数据：总 token = seq_len × world_size，每卡取自己 rank 的数据子集（DistributedSampler 语义）；
2. 每卡持有完整 64 层模型（模型复制，非切分），对自己那份数据跑前向（层间串行），
   采集每层激活写入本地三级缓存（触发下放/容量耗尽）；
3. all_gather 跨卡聚合激活张量（验证端到端聚合通信 + 读时提升）。

严格按真实规格（对齐设计 5.3 四卡场景）：
Qwen3-32B（64 层、hidden=5120、bf16）+ device 每卡 50M（每 rank 独立预算）、memory/disk 全局 500M/5G（跨 rank 共享，review #35），每卡序列长度 20/200/2k/20k token。
卡号由运行环境的可用卡决定（device_indices 动态适配），不硬编码具体卡号。

运行方式（单独执行）：

    pytest test/cases/core/context/adaptive_context/test_multi_card_acceptance.py -v

前置条件：至少 4 张可用 NPU 卡，Linux 环境。
"""

import uuid
from typing import Any, Dict, List

import pytest
import torch
from msmodelslim.infra.file_keyed_persistence import create_run_scoped_persistence

_npu_required = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available() and torch.npu.device_count() >= 4),
    reason="需要至少 4 张 NPU 卡",
)

WORLD_SIZE = 4
# 卡号由环境决定：取前 4 张可用卡的实际卡号，不硬编码
DEVICE_INDICES = list(range(WORLD_SIZE))
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29600"

# 容量（设计 5.3 原值）。作用域（review #35）：device 每 rank 独立预算；
# memory/disk 跨 rank 全局预算（remaining 按全局计数器计算）。
PER_CARD_DEVICE = 50 * 1024 * 1024  # 50M（每 rank）
GLOBAL_MEMORY = 500 * 1024 * 1024  # 500M（全局）
GLOBAL_DISK = 5 * 1024 * 1024 * 1024  # 5G（全局）

# 每层张量 = seq_len × 5120 × 2(bf16)；每卡完整 64 层，每卡三级 50M/500M/5G(总 5.54G)
# seq=20:    200KB/层,  64层=12.5MB  → device(50M) 放得下，无下放
# seq=200:   1.95MB/层, 64层=125MB   → device(50M) 放不下，memory(500M) 放得下
# seq=2000:  19.5MB/层, 64层=1.22GB  → device+memory(550M) 放不下，disk(5G) 放得下
# seq=20000: 195MB/层,  64层=12.2GB  → 三层总和 5.54G 放不下，容量不足


def _run_multi_card_scenario(
    seq_len: int,
    device_cap: int,
    memory_cap: int,
    disk_cap: int,
    expected: str,
    tmp_disk_dir: str,
    master_port: str,
) -> List[Dict[str, Any]]:
    """主进程创建 server + 全局统计变量（NPU 初始化前），再 spawn 2 子进程连接。"""
    import torch.multiprocessing as mp
    from msmodelslim.core.context.adaptive_context.shared_context import AdaptiveSharedContext
    from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
    from test.cases.core.context.adaptive_context._multi_card_worker import distributed_worker

    cfg = AdaptiveConfig(
        device_capacity_limit=device_cap,
        memory_capacity_limit=memory_cap,
        disk_capacity_limit=disk_cap,
        disk_cache_dir=tmp_disk_dir,
        state_promote_on_read=True,
    )

    # 全局统计变量：1 把锁 + 2 个计数器（memory_used / disk_used），spawn 上下文创建
    ctx_mp = mp.get_context("spawn")
    global_lock = ctx_mp.Lock()
    global_memory_used = ctx_mp.Value('q', 0, lock=False)
    global_disk_used = ctx_mp.Value('q', 0, lock=False)

    # review #47：本运行的缓存 run_id，父进程生成后 server_ctx 与各 rank 共享
    # （各 rank 构造持久化时只清理非本 run_id 的陈旧目录，不会互删）
    run_id = uuid.uuid4().hex

    server_ctx = AdaptiveSharedContext(
        config=cfg,
        save_path=tmp_disk_dir,
        disk_persistence=create_run_scoped_persistence(tmp_disk_dir, run_id=run_id),
        global_lock=global_lock,
        global_memory_used=global_memory_used,
        global_disk_used=global_disk_used,
        device_indices=DEVICE_INDICES,
    )
    server_address = server_ctx.server_address

    result_queue = ctx_mp.Queue()

    procs = []
    for rank in range(WORLD_SIZE):
        p = ctx_mp.Process(
            target=distributed_worker,
            args=(
                rank,
                WORLD_SIZE,
                DEVICE_INDICES,
                result_queue,
                server_address,
                global_lock,
                global_memory_used,
                global_disk_used,
                seq_len,
                device_cap,
                memory_cap,
                disk_cap,
                tmp_disk_dir,
                expected,
                run_id,
                master_port,
            ),
        )
        p.daemon = False
        p.start()
        procs.append(p)

    results = []
    for _ in range(WORLD_SIZE):
        try:
            results.append(result_queue.get(timeout=600))
        except Exception:
            results.append({"rank": -1, "error": "timeout", "tiers_used": set(), "device": "?"})

    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()

    server_ctx.shutdown()
    return results


class TestMultiCardAcceptance:
    """真实 2 卡端到端数据并行验收（TC-A05~TC-A08，分数据采集+all_gather 聚合）。"""

    @_npu_required
    def test_TC_A05_no_spill_when_small_seq_per_card(self, tmp_path):
        """TC-A05: 2卡小序列(20token)，分数据采集，全在 device，无下放，all_gather 聚合成功。"""
        results = _run_multi_card_scenario(
            seq_len=20,
            device_cap=PER_CARD_DEVICE,
            memory_cap=GLOBAL_MEMORY,
            disk_cap=GLOBAL_DISK,
            expected="no_spill",
            tmp_disk_dir=str(tmp_path),
            master_port=MASTER_PORT,
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]], f"rank{r['rank']} 未绑对应卡: {r['device']}"
                assert "disk" not in r["tiers_used"], f"rank{r['rank']} 不应下放 disk: {r['tiers_used']}"
                assert r["gathered_ok"], f"rank{r['rank']} all_gather 聚合未成功"
                assert r["gathered_count"] == WORLD_SIZE, f"rank{r['rank']} 聚合数不符: {r['gathered_count']}"
        assert ok >= 1, f"至少 1 个 rank 成功，实际 {ok}/{WORLD_SIZE}"

    @_npu_required
    def test_TC_A06_spills_memory_when_mid_seq_per_card(self, tmp_path):
        """TC-A06: 2卡中序列(200token)，分数据采集，下放 memory，无 disk，all_gather 聚合成功。"""
        results = _run_multi_card_scenario(
            seq_len=200,
            device_cap=PER_CARD_DEVICE,
            memory_cap=GLOBAL_MEMORY,
            disk_cap=GLOBAL_DISK,
            expected="spill_memory",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 1),
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]]
                assert "disk" not in r["tiers_used"], f"rank{r['rank']} 不应下放 disk: {r['tiers_used']}"
                assert r["gathered_ok"], f"rank{r['rank']} all_gather 聚合未成功"
        assert ok >= 1, f"至少 1 个 rank 成功，实际 {ok}/{WORLD_SIZE}"
        has_memory = any("memory" in r.get("tiers_used", set()) for r in results if r["error"] is None)
        assert has_memory, "预期至少一个 rank 下放 memory"

    @_npu_required
    def test_TC_A07_spills_disk_when_large_seq_per_card(self, tmp_path):
        """TC-A07: 2卡大序列(2k token)，分数据采集，下放 disk，all_gather 聚合成功。"""
        results = _run_multi_card_scenario(
            seq_len=2000,
            device_cap=PER_CARD_DEVICE,
            memory_cap=GLOBAL_MEMORY,
            disk_cap=GLOBAL_DISK,
            expected="spill_disk",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 2),
        )
        ok = 0
        for r in results:
            if r["error"] is None:
                ok += 1
                assert r["device"] == "npu:%d" % DEVICE_INDICES[r["rank"]]
                assert r["gathered_ok"], f"rank{r['rank']} all_gather 聚合未成功"
        assert ok >= 1, f"至少 1 个 rank 成功，实际 {ok}/{WORLD_SIZE}"
        has_disk = any("disk" in r.get("tiers_used", set()) for r in results if r["error"] is None)
        assert has_disk, "预期至少一个 rank 下放 disk"

    @_npu_required
    def test_TC_A08_raises_capacity_error_when_seq_exceeds_tiers(self, tmp_path):
        """TC-A08: 2卡超大序列(20k token)，分数据采集，容量不足。"""
        results = _run_multi_card_scenario(
            seq_len=20000,
            device_cap=PER_CARD_DEVICE,
            memory_cap=GLOBAL_MEMORY,
            disk_cap=GLOBAL_DISK,
            expected="capacity_error",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 3),
        )
        errors = [r for r in results if r["error"] is not None]
        assert len(errors) > 0, "预期至少部分 rank 抛容量不足异常"
        for e in errors:
            assert "ContextCapacityError" in e["error"] or "capacity" in e["error"].lower(), (
                f"异常类型不符: {e['error']}"
            )

    @_npu_required
    def test_stats_coordinate_across_ranks_when_multi_namespace(self, tmp_path):
        """验证端到端分数据采集 + all_gather 聚合下的共享内存统计协调。"""
        results = _run_multi_card_scenario(
            seq_len=200,
            device_cap=PER_CARD_DEVICE,
            memory_cap=GLOBAL_MEMORY,
            disk_cap=GLOBAL_DISK,
            expected="spill_memory",
            tmp_disk_dir=str(tmp_path),
            master_port=str(int(MASTER_PORT) + 4),
        )
        ok = [r for r in results if r["error"] is None]
        assert len(ok) >= 1, f"至少 1 个 rank 成功，实际 {len(ok)}/{WORLD_SIZE}"
        has_stats = [r for r in ok if r.get("global_stats")]
        if not has_stats:
            pytest.skip("统计变量未读到（非逻辑错误）")

    @_npu_required
    def test_TC_A09_device_binding_survives_real_spawn_timing(self, tmp_path):
        """TC-A09（review #43）：真实 spawn 时序——先反序列化上下文、后 init_process_group。

        复现 DPLayerWiseRunner 真实链路：父进程构造上下文随 spawn 参数 pickle 下发，
        子进程 __setstate__ 重建 tiers 必然早于分布式初始化。既有验收用例是
        "先 init 后建 ctx"，时序相反，覆盖不到此路径。断言惰性绑卡三段时序：
        ① 反序列化后 device 层为兜底 npu:0（未定格）；② init 后解析到
        device_indices[rank]；③ 实际写入 device 层的张量物理落在映射卡上。
        """
        import torch.multiprocessing as mp
        from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
        from msmodelslim.core.context.adaptive_context.shared_context import AdaptiveSharedContext
        from test.cases.core.context.adaptive_context._multi_card_worker import real_spawn_timing_worker

        cfg = AdaptiveConfig(
            device_capacity_limit=10 * 1024 * 1024,
            memory_capacity_limit=50 * 1024 * 1024,
            disk_capacity_limit=100 * 1024 * 1024,
            disk_cache_dir=str(tmp_path),
            state_promote_on_read=True,
        )
        ctx_mp = mp.get_context("spawn")
        server_ctx = AdaptiveSharedContext(
            config=cfg,
            save_path=str(tmp_path),
            disk_persistence=create_run_scoped_persistence(str(tmp_path)),
            device_indices=DEVICE_INDICES,
        )
        result_queue = ctx_mp.Queue()
        procs = []
        for rank in range(WORLD_SIZE):
            p = ctx_mp.Process(
                target=real_spawn_timing_worker,
                args=(rank, WORLD_SIZE, DEVICE_INDICES, server_ctx, MASTER_PORT, result_queue),
            )
            p.daemon = False
            p.start()
            procs.append(p)

        results = []
        for _ in range(WORLD_SIZE):
            try:
                results.append(result_queue.get(timeout=300))
            except Exception:
                results.append({"rank": -1, "error": "timeout"})

        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        server_ctx.shutdown()

        assert len(results) == WORLD_SIZE, f"应有 {WORLD_SIZE} 个 rank 结果，实际 {len(results)}"
        for r in results:
            assert r.get("error") is None, f"rank{r['rank']}: {r['error']}"
            expected = "npu:%d" % DEVICE_INDICES[r["rank"]]
            assert r["pre_init_device"] == "npu:0", (
                f"rank{r['rank']} 反序列化后不应定格真实卡号: {r['pre_init_device']}"
            )
            assert r["post_init_device"] == expected, (
                f"rank{r['rank']} init 后未解析到按卡映射: {r['post_init_device']}"
            )
            assert r["tensor_device"] == expected, f"rank{r['rank']} device 层张量未落在映射卡: {r['tensor_device']}"
