#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

# 多卡 DP GPTQ 数学一致性验证测试
#
# 背景：
#     多卡 DP 量化的做法是：各 rank 在 forward 阶段本地累加 Gram 统计量
#     （``gram_sum += x^T x`` 与 token 数 ``nsamples``），校准结束后对两者
#     做 ``all_reduce(SUM)`` 得到全局统计量，再构造 Hessian
#     ``H = (2/N) * gram_sum``。由于 ``Σ x^T x`` 与 ``N`` 对数据分片满足
#     可加性，只要各 rank 的校准数据分片互斥且并集为全量数据（DP 语义），
#     合并后的 Hessian 与单卡全量校准在数学上严格等价。
#
#     量化计算仅在 executor rank 执行一次，其余 rank 通过 DTS 广播
#     ``scale / offset / storage`` 重建结果，因此各 rank 的量化结果
#     完全一致。
#
# 本测试验证三件事：
#     1. Hessian 构造等价：模拟多卡 all_reduce 合并后的 Hessian 与单卡
#        全量校准的 Hessian 一致（纯数学，无需分布式环境）。
#     2. 端到端量化结果等价：合并 Gram 后跑完整 GPTQ（per-channel /
#        per-group），量化结果与单卡全量路径一致（纯数学模拟）。
#     3. 真实分布式一致性：``torch.multiprocessing.spawn`` + gloo 起
#        ``world_size=2`` 进程，走真实 ``all_reduce`` 与广播路径，验证
#        各 rank 结果一致且与单卡全量参考一致（含空激活分片场景）。

import os  # noqa: E402

# 部分环境装了 torch_npu 但缺少运行时库时，torch 的 device backend auto-load 会导致 import torch 失败。
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch  # noqa: E402
import pytest  # noqa: E402

from msmodelslim.core.quantizer.base import QConfig  # noqa: E402
from msmodelslim.core.quantizer.impl.gptq import (  # noqa: E402
    WeightPerChannelGPTQ,
    WeightPerGroupGPTQ,
    accumulate_gram,
    broadcast_gptq_quantizer_state,
    finalize_hessian_from_gram,
)
from msmodelslim.core.quantization_schema.qal.qbase import QDType, QStorage  # noqa: E402

from test.cases.utils.distributed.dts_distributed_spawn import (  # noqa: E402
    run_distributed_spawn,
    spawn_queue,
    start_queue_result_collector,
)


def _gen_calib_batches(seed: int, n_batches: int, batch_size: int, d: int):
    """生成确定性的校准数据批次（2D 输入）。"""
    torch.manual_seed(seed)
    return [torch.randn(batch_size, d) for _ in range(n_batches)]


_TENSOR_FIELDS = ("storage", "scale", "offset", "ref_storage", "ref_scale", "ref_offset")


def _encode_tensor(tensor: torch.Tensor) -> dict:
    """把张量编码为纯 Python 结构后再跨进程传递。

    子进程向 ``multiprocessing.Queue`` 放入 torch 张量时依赖共享内存 FD 转发，
    子进程退出后父进程再反序列化会因 resource sharer 已关闭而失败；改为
    ``tolist()`` + dtype 名称传递，与进程生命周期解耦。
    """
    return {"data": tensor.detach().cpu().tolist(), "dtype": str(tensor.dtype).replace("torch.", "")}


def _decode_tensor(payload: dict) -> torch.Tensor:
    return torch.tensor(payload["data"], dtype=getattr(torch, payload["dtype"]))


def _decode_results(results):
    """把 worker 回传的编码张量还原为 torch 张量。"""
    for item in results:
        for field in _TENSOR_FIELDS:
            value = item.get(field)
            if isinstance(value, dict) and "data" in value:
                item[field] = _decode_tensor(value)
    return results


def _shard_batches(batches, world_size):
    """把校准数据按 DP 语义切成互斥分片（每个 rank 拿到不相交的数据）。"""
    return [batches[i::world_size] for i in range(world_size)]


def _merge_shards_gram(shards):
    """模拟多卡：各 rank 本地累加 Gram，再对 gram_sum 与 nsamples 求和（等价 all_reduce SUM）。"""
    grams = [None] * len(shards)
    nsamples_list = [0.0] * len(shards)
    for r, shard in enumerate(shards):
        for x in shard:
            grams[r], nsamples_list[r] = accumulate_gram(grams[r], nsamples_list[r], x)
    gram_global = None
    for g in grams:
        gram_global = g if gram_global is None else gram_global + g
    return gram_global, float(sum(nsamples_list))


class TestMulticardHessianConsistency:
    """Hessian 构造的数学一致性（纯数学验证，无需分布式环境）"""

    def test_gram_allreduce_sum_equals_single_card_full_data(self):
        """多卡 all_reduce(SUM) 合并后的 gram_sum / nsamples 与单卡全量累加一致。"""
        d = 16
        batches = _gen_calib_batches(seed=0, n_batches=8, batch_size=10, d=d)

        # 单卡：全量数据顺序累加
        gram_single, nsamples_single = 0.0, 0.0
        gram_single = None
        for x in batches:
            gram_single, nsamples_single = accumulate_gram(gram_single, nsamples_single, x)

        # 多卡：4 个 rank 互斥分片，本地累加后合并（模拟 all_reduce SUM）
        world_size = 4
        shards = _shard_batches(batches, world_size)
        gram_global, nsamples_global = _merge_shards_gram(shards)

        assert nsamples_global == pytest.approx(nsamples_single, abs=1e-3)
        assert torch.allclose(gram_global, gram_single, rtol=1e-5, atol=1e-6)

    def test_hessian_equals_single_card_full_calib(self):
        """合并 Gram 后构造的 Hessian 与单卡全量校准的 Hessian 等价。"""
        d = 12
        batches = _gen_calib_batches(seed=1, n_batches=6, batch_size=8, d=d)

        # 单卡 Hessian
        gram_single, nsamples_single = 0.0, 0.0
        gram_single = None
        for x in batches:
            gram_single, nsamples_single = accumulate_gram(gram_single, nsamples_single, x)
        hessian_single, n_single = finalize_hessian_from_gram(gram_single, nsamples_single, sync=False)

        # 多卡 Hessian（模拟 3 卡 all_reduce 后构造）
        world_size = 3
        shards = _shard_batches(batches, world_size)
        gram_global, nsamples_global = _merge_shards_gram(shards)
        hessian_multi, n_multi = finalize_hessian_from_gram(gram_global, nsamples_global, sync=False)

        assert n_multi == pytest.approx(n_single, abs=1e-3)
        assert torch.allclose(hessian_multi, hessian_single, rtol=1e-5, atol=1e-6)

    def test_hessian_with_3d_input_counts_all_tokens(self):
        """3D 输入 (batch, seq, hidden) 在单卡/多卡下 token 计数一致。"""
        d = 8
        batches = [torch.randn(2, 3, d), torch.randn(4, 5, d)]  # 6 + 20 = 26 tokens

        gram_single, nsamples_single = 0.0, 0.0
        gram_single = None
        for x in batches:
            gram_single, nsamples_single = accumulate_gram(gram_single, nsamples_single, x)

        world_size = 2
        shards = _shard_batches(batches, world_size)
        gram_global, nsamples_global = _merge_shards_gram(shards)

        assert nsamples_single == 26
        assert nsamples_global == pytest.approx(26, abs=1e-3)
        assert torch.allclose(gram_global, gram_single, rtol=1e-5, atol=1e-6)


def _assert_quant_result_consistent(storage_multi, param_multi, storage_single, param_single):
    """断言多卡（合并 Gram 后量化）与单卡全量的量化结果一致。"""
    # scale / offset 由权重 MinMax 统计得出，与激活无关，应完全一致
    assert torch.allclose(param_multi.ext["scale"], param_single.ext["scale"], rtol=1e-6, atol=1e-9)
    assert torch.allclose(param_multi.ext["offset"], param_single.ext["offset"], rtol=1e-6, atol=1e-9)
    if "group_size" in param_single.ext:
        assert param_multi.ext["group_size"] == param_single.ext["group_size"]
    # 量化后的整型权重：Hessian 浮点求和顺序差异可能导致个别元素在取整边界
    # 翻转 1 个 LSB，因此允许 atol=1；若多卡 Hessian 语义错误则差异会远大于此
    assert torch.allclose(storage_multi.value, storage_single.value, atol=1)
    assert (storage_multi.value - storage_single.value).abs().max().item() <= 1


def _run_simulated_multicard_quantize(quantizer, batches, world_size):
    """模拟多卡量化：只喂本 rank 分片数据，注入合并后的 Gram 统计量后完成量化。"""
    shards = _shard_batches(batches, world_size)
    for x in shards[0]:  # 本 rank 只看到自己的分片
        quantizer(x)
    gram_global, nsamples_global = _merge_shards_gram(shards)
    quantizer.gram_sum = gram_global
    quantizer.nsamples = nsamples_global
    quantizer._hessian_finalized = False
    assert quantizer.finalize_hessian_for_quant() is True
    return quantizer.get_q_storage(), quantizer.get_q_param()


class TestMulticardQuantizeConsistencySimulated:
    """端到端量化结果等价性（纯数学模拟，无需分布式环境）"""

    def test_per_channel_quantize_equals_single_card(self):
        config = QConfig(dtype="int8", scope="per_channel", method="gptq", symmetric=True)
        weight = torch.randn(6, 12)
        batches = _gen_calib_batches(seed=2, n_batches=6, batch_size=8, d=12)

        # 单卡全量路径
        wq_single = WeightPerChannelGPTQ(config)
        wq_single.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        for x in batches:
            wq_single(x)
        wq_single.finalize_hessian_for_quant()
        storage_single, param_single = wq_single.get_q_storage(), wq_single.get_q_param()

        # 模拟多卡路径（3 卡）
        wq_multi = WeightPerChannelGPTQ(config)
        wq_multi.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        storage_multi, param_multi = _run_simulated_multicard_quantize(wq_multi, batches, world_size=3)

        _assert_quant_result_consistent(storage_multi, param_multi, storage_single, param_single)

    def test_per_channel_asymmetric_quantize_equals_single_card(self):
        config = QConfig(dtype="int8", scope="per_channel", method="gptq", symmetric=False)
        weight = torch.randn(6, 12)
        batches = _gen_calib_batches(seed=3, n_batches=6, batch_size=8, d=12)

        wq_single = WeightPerChannelGPTQ(config)
        wq_single.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        for x in batches:
            wq_single(x)
        wq_single.finalize_hessian_for_quant()
        storage_single, param_single = wq_single.get_q_storage(), wq_single.get_q_param()

        wq_multi = WeightPerChannelGPTQ(config)
        wq_multi.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        storage_multi, param_multi = _run_simulated_multicard_quantize(wq_multi, batches, world_size=2)

        _assert_quant_result_consistent(storage_multi, param_multi, storage_single, param_single)

    def test_per_group_quantize_equals_single_card(self):
        config = QConfig(dtype="int8", scope="per_group", method="gptq", symmetric=True)
        config.ext["group_size"] = 4
        weight = torch.randn(6, 16)
        batches = _gen_calib_batches(seed=4, n_batches=6, batch_size=8, d=16)

        wq_single = WeightPerGroupGPTQ(config)
        wq_single.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        for x in batches:
            wq_single(x)
        wq_single.finalize_hessian_for_quant()
        storage_single, param_single = wq_single.get_q_storage(), wq_single.get_q_param()

        wq_multi = WeightPerGroupGPTQ(config)
        wq_multi.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        storage_multi, param_multi = _run_simulated_multicard_quantize(wq_multi, batches, world_size=4)

        _assert_quant_result_consistent(storage_multi, param_multi, storage_single, param_single)


# ---------------------------------------------------------------------------
# 真实分布式一致性验证（spawn + gloo，world_size=2）
# ---------------------------------------------------------------------------


def _gptq_multicard_worker(rank, world_size, config, weight, batches, executor_rank, results_queue):
    """分布式 worker：各 rank 持相同权重与互斥校准分片，走真实 all_reduce + 广播。"""
    import torch.distributed as dist

    try:
        torch.manual_seed(1234 + rank)
        assert dist.is_initialized() and dist.get_world_size() == world_size

        # ---- 单卡全量参考：本 rank 独立用全部数据（sync=False，不通信）----
        ref = WeightPerChannelGPTQ(config)
        ref.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        for x in batches:
            ref(x)
        ref.finalize_hessian_for_quant()
        ref_storage = ref.get_q_storage().value.clone()
        ref_scale = ref.get_q_param().ext["scale"].clone()
        ref_offset = ref.get_q_param().ext["offset"].clone()

        # ---- 多卡路径：只喂本 rank 分片，sync=True 触发真实 all_reduce ----
        shards = _shard_batches(batches, world_size)
        wq = WeightPerChannelGPTQ(config)
        wq.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        wq.enable_sync()  # sync=True → finalize 时 all_reduce(SUM) gram + nsamples
        for x in shards[rank]:
            wq(x)
        ready = wq.finalize_hessian_for_quant()
        assert ready is True, "多卡路径 Hessian 构造失败"

        # executor rank 执行量化，其余 rank 保持未量化状态，再统一广播
        if rank == executor_rank:
            _ = wq.get_q_storage()
            _ = wq.get_q_param()
        broadcast_gptq_quantizer_state(wq, executor_rank)

        # 广播后所有 rank 的量化结果应完全一致
        storage = wq.get_q_storage().value.clone()
        scale = wq.get_q_param().ext["scale"].clone()
        offset = wq.get_q_param().ext["offset"].clone()

        results_queue.put(
            {
                "rank": rank,
                "ok": True,
                "storage": _encode_tensor(storage),
                "scale": _encode_tensor(scale),
                "offset": _encode_tensor(offset),
                "ref_storage": _encode_tensor(ref_storage),
                "ref_scale": _encode_tensor(ref_scale),
                "ref_offset": _encode_tensor(ref_offset),
            }
        )
    except Exception as exc:  # pylint: disable=broad-except
        results_queue.put({"rank": rank, "ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _gptq_multicard_empty_shard_worker(rank, world_size, config, weight, batches, results_queue):
    """分布式 worker：rank 1 分片为空（无校准激活），验证空分片参与 all_reduce 的一致性。"""
    import torch.distributed as dist

    try:
        torch.manual_seed(1234 + rank)
        assert dist.is_initialized() and dist.get_world_size() == world_size

        # 单卡参考（全量数据，不通信）
        ref = WeightPerChannelGPTQ(config)
        ref.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        for x in batches:
            ref(x)
        ref.finalize_hessian_for_quant()
        ref_storage = ref.get_q_storage().value.clone()

        # 多卡路径：本 rank 只处理自己的分片（rank 1 无数据）
        shards = [[], batches]
        wq = WeightPerChannelGPTQ(config)
        wq.init_weight(QStorage(QDType.FLOAT, weight.clone()))
        wq.enable_sync()
        for x in shards[rank]:
            wq(x)
        ready = wq.finalize_hessian_for_quant()  # rank 1 本地 gram 为 None → 零张量参与 all_reduce
        assert ready is True, f"rank {rank} Hessian 构造失败"

        if rank == 0:
            _ = wq.get_q_storage()
            _ = wq.get_q_param()
        broadcast_gptq_quantizer_state(wq, 0)
        storage = wq.get_q_storage().value.clone()
        results_queue.put(
            {"rank": rank, "ok": True, "storage": _encode_tensor(storage), "ref_storage": _encode_tensor(ref_storage)}
        )
    except Exception as exc:  # pylint: disable=broad-except
        results_queue.put({"rank": rank, "ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _run_gptq_multicard_dist(world_size=2, executor_rank=0, n_batches=6):
    """启动真实分布式验证并返回各 rank 结果。"""
    config = QConfig(dtype="int8", scope="per_channel", method="gptq", symmetric=True)
    weight = torch.randn(6, 12)
    batches = _gen_calib_batches(seed=5, n_batches=n_batches, batch_size=8, d=12)

    results_queue = spawn_queue()
    results_future = start_queue_result_collector(results_queue, expected_results=world_size)

    run_distributed_spawn(
        world_size,
        _gptq_multicard_worker,
        (config, weight, batches, executor_rank, results_queue),
        init_dir_prefix="gptq_mc_consistency_",
    )
    results = results_future.result(timeout_s=120.0)
    results = _decode_results(results)

    for r in results:
        if not r.get("ok", True):
            raise AssertionError(f"GPTQ multicard worker rank {r.get('rank')} failed: {r.get('error')}")
    return results


class TestMulticardQuantizeConsistencyRealDist:
    """真实多进程（gloo）下的多卡 GPTQ 一致性"""

    def test_multicard_result_equals_single_card_reference(self):
        results = _run_gptq_multicard_dist(world_size=2, executor_rank=0)

        # 1) 各 rank 广播后的量化结果完全一致
        ref_rank = results[0]["rank"]
        for r in results[1:]:
            assert torch.equal(r["storage"], results[0]["storage"]), (
                f"rank {r['rank']} storage 与 rank {ref_rank} 不一致"
            )
            assert torch.equal(r["scale"], results[0]["scale"]), f"rank {r['rank']} scale 与 rank {ref_rank} 不一致"
            assert torch.equal(r["offset"], results[0]["offset"]), f"rank {r['rank']} offset 与 rank {ref_rank} 不一致"

        # 2) 每个 rank 的多卡结果与单卡全量参考一致（浮点求和顺序差异容忍 1 LSB）
        for r in results:
            assert torch.allclose(r["storage"], r["ref_storage"], atol=1), f"rank {r['rank']} storage 偏离单卡参考"
            assert (r["storage"] - r["ref_storage"]).abs().max().item() <= 1
            assert torch.allclose(r["scale"], r["ref_scale"], rtol=1e-5, atol=1e-9), (
                f"rank {r['rank']} scale 偏离单卡参考"
            )
            assert torch.allclose(r["offset"], r["ref_offset"], rtol=1e-5, atol=1e-9), (
                f"rank {r['rank']} offset 偏离单卡参考"
            )

    def test_multicard_with_empty_shard_rank(self):
        """rank 1 无校准数据（空激活分片）时，合并后结果仍与单卡全量一致。"""
        world_size = 2
        config = QConfig(dtype="int8", scope="per_channel", method="gptq", symmetric=True)
        weight = torch.randn(6, 12)
        batches = _gen_calib_batches(seed=5, n_batches=6, batch_size=8, d=12)

        results_queue = spawn_queue()
        results_future = start_queue_result_collector(results_queue, expected_results=world_size)

        run_distributed_spawn(
            world_size,
            _gptq_multicard_empty_shard_worker,
            (config, weight, batches, results_queue),
            init_dir_prefix="gptq_mc_empty_",
        )
        results = results_future.result(timeout_s=120.0)
        results = _decode_results(results)

        for r in results:
            if not r.get("ok", True):
                raise AssertionError(f"empty-shard worker rank {r.get('rank')} failed: {r.get('error')}")

        assert torch.equal(results[0]["storage"], results[1]["storage"]), "空分片 rank 与其他 rank 结果不一致"
        for r in results:
            assert torch.allclose(r["storage"], r["ref_storage"], atol=1), f"rank {r['rank']} storage 偏离单卡参考"
            assert (r["storage"] - r["ref_storage"]).abs().max().item() <= 1
