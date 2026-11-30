#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""多卡测试 worker 函数（独立模块，供 mp.spawn pickle）。

端到端真实数据并行（对齐真实 DPLayerWiseRunner + flex_smooth sync_act_stats）：
1. 分数据：总 token = seq_len × world_size，每卡取自己 rank 的数据子集（DistributedSampler 语义）；
2. 每卡持有完整 64 层模型（模型复制，非切分），对自己那份数据跑前向（层间串行），
   hook 采集每层激活写入本地 AdaptiveSharedContext 三级缓存（触发下放/容量耗尽）；
3. all_gather 跨卡聚合激活张量（验证端到端聚合通信 + 读时提升），对齐真实 sync_act_stats。

无流水线、无 send/recv 的层间通信；卡间仅协调统计水位 + all_gather 聚合。
"""

import os


def distributed_worker(
    rank,
    world_size,
    device_indices,
    result_queue,
    server_address,
    global_lock,
    global_memory_used,
    global_disk_used,
    seq_len,
    device_cap,
    memory_cap,
    disk_cap,
    disk_dir,
    expected,
    run_id,
    master_port,
):
    import torch
    import torch.distributed as dist
    from msmodelslim.core.context.adaptive_context.shared_context import AdaptiveSharedContext
    from msmodelslim.core.context.adaptive_context.config_loader import AdaptiveConfig
    from msmodelslim.core.context import ContextManager
    from msmodelslim.infra.file_keyed_persistence import create_run_scoped_persistence

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    os.environ["HCCL_CONNECT_TIMEOUT"] = "120"

    actual_device = "npu:%d" % device_indices[rank]
    torch.npu.set_device(device_indices[rank])  # 用实际卡号，非 rank
    print("[rank%d] device set to %s" % (rank, actual_device), flush=True)

    dist.init_process_group(
        backend="hccl",
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )
    print("[rank%d] hccl init done" % rank, flush=True)

    try:
        HIDDEN = 5120
        DTYPE = torch.bfloat16
        NUM_LAYERS = 64
        # 数据并行：每卡完整 64 层模型（模型复制，非切分）
        model = torch.nn.Sequential(
            *[torch.nn.Linear(HIDDEN, HIDDEN, dtype=DTYPE, device=actual_device) for _ in range(NUM_LAYERS)]
        )

        # 分数据：总 token = seq_len × world_size，每卡取自己 rank 的数据子集。
        # 固定种子保证两卡切分自同一份总数据，各 rank 取不重叠的子集（DistributedSampler 语义）。
        torch.manual_seed(42)
        total_tokens = seq_len * world_size
        full_x = torch.randn(total_tokens, HIDDEN, dtype=DTYPE, device=actual_device)
        local_x = full_x[rank * seq_len : (rank + 1) * seq_len].contiguous()
        print("[rank%d] data split: total=%d, local=%d" % (rank, total_tokens, local_x.shape[0]), flush=True)

        cfg = AdaptiveConfig(
            device_capacity_limit=device_cap,
            memory_capacity_limit=memory_cap,
            disk_capacity_limit=disk_cap,
            disk_cache_dir=disk_dir,
            state_promote_on_read=True,
        )
        ctx = AdaptiveSharedContext(
            config=cfg,
            save_path=disk_dir,
            disk_persistence=create_run_scoped_persistence(disk_dir, run_id=run_id),
            server_address=server_address,
            global_lock=global_lock,
            global_memory_used=global_memory_used,
            global_disk_used=global_disk_used,
            device_indices=device_indices,
        )
        from msmodelslim.core.context.adaptive_context.capacity_monitor import DEVICE_TIER

        _bound = ctx._tiers[DEVICE_TIER].device
        print(
            "[rank%d] ctx created (client mode), device bound=%s, full %d layers" % (rank, _bound, NUM_LAYERS),
            flush=True,
        )

        tiers_used = set()
        error = None
        gathered_ok = False
        gathered_count = 0
        try:
            with ContextManager(ctx):
                # 每卡前向采集自己数据子集的激活，写入本地三级缓存
                for i in range(NUM_LAYERS):
                    act = model[i](local_x).detach()
                    ctx["layer_%d" % i].state["act"] = act
                    tier = ctx["layer_%d" % i].state._index["act"][0]
                    tiers_used.add(tier)
                print("[rank%d] write done, tiers=%s" % (rank, tiers_used), flush=True)

                # 端到端真实：all_gather 跨卡聚合激活张量（对齐 flex_smooth sync_act_stats）。
                # 对 layer_0 做聚合（避免 64 层全聚合过重），验证跨卡通信 + 读时提升。
                if expected != "capacity_error":
                    local_act0 = ctx["layer_0"].state["act"]  # 读触发提升
                    local_act0 = local_act0.contiguous().to(actual_device)
                    gathered = [torch.zeros_like(local_act0) for _ in range(world_size)]
                    dist.all_gather(gathered, local_act0)
                    gathered_ok = all(g is not None for g in gathered)
                    gathered_count = len(gathered)
                    print("[rank%d] all_gather done, count=%d" % (rank, gathered_count), flush=True)
        except Exception as e:
            error = "%s: %s" % (type(e).__name__, e)
            print("[rank%d] error: %s" % (rank, error), flush=True)

        global_stats = None
        try:
            global_stats = ctx._monitor.get_global_stats()
        except Exception:
            pass

        result_queue.put(
            {
                "rank": rank,
                "device": actual_device,
                "tiers_used": tiers_used,
                "error": error,
                "global_stats": global_stats,
                "expected": expected,
                "gathered_ok": gathered_ok,
                "gathered_count": gathered_count,
                "local_tokens": seq_len,
            }
        )
    finally:
        dist.destroy_process_group()
        print("[rank%d] done" % rank, flush=True)


def real_spawn_timing_worker(rank, world_size, device_indices, ctx, master_port, result_queue):
    """真实 spawn 时序绑卡用例 worker（review #43 TC-A09）。

    ctx 由父进程构造并随 spawn 参数 pickle 下发——子进程反序列化（__setstate__
    重建 tiers）必然早于 init_process_group，精确复现 DPLayerWiseRunner 的
    真实链路。断言三段时序：
    ① 反序列化后（dist 未就绪）device 层为兜底 npu:0（未定格真实卡号）；
    ② init_process_group 之后 device 层解析到 device_indices[rank]（惰性解析生效）；
    ③ 经上下文写入 device 层的张量物理落在映射卡上。
    """
    import torch
    import torch.distributed as dist
    from msmodelslim.core.context.adaptive_context.capacity_monitor import DEVICE_TIER

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    os.environ["HCCL_CONNECT_TIMEOUT"] = "120"

    pre_init_device = ctx._tiers[DEVICE_TIER].device  # dist 未就绪：兜底 npu:0
    print("[rank%d] ctx unpickled, pre-init device=%s" % (rank, pre_init_device), flush=True)

    torch.npu.set_device(device_indices[rank])
    dist.init_process_group(backend="hccl", init_method="env://", world_size=world_size, rank=rank)
    try:
        post_init_device = ctx._tiers[DEVICE_TIER].device  # 就绪后：惰性解析到实际卡
        cpu_tensor = torch.randn(16, 16, dtype=torch.float32)
        ctx["probe_timing"].state["t"] = cpu_tensor  # device 层 put → tensor.to(self.device)
        stored_device = str(ctx["probe_timing"].state["t"].device)
        print(
            "[rank%d] post-init device=%s, stored tensor on %s" % (rank, post_init_device, stored_device),
            flush=True,
        )
        result_queue.put(
            {
                "rank": rank,
                "pre_init_device": pre_init_device,
                "post_init_device": post_init_device,
                "tensor_device": stored_device,
                "error": None,
            }
        )
    except Exception as e:  # pylint: disable=broad-except
        result_queue.put({"rank": rank, "error": "%s: %s" % (type(e).__name__, e)})
    finally:
        dist.destroy_process_group()
        print("[rank%d] timing worker done" % rank, flush=True)
