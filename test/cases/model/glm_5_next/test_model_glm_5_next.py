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
"""

import unittest

import torch
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.quant.fa3 import (
    FA3QuantPlaceHolder,
    FA3QuantProcessor,
    FA3QuantProcessorConfig,
)
from msmodelslim.model.glm_5_next.model import DeepseekSparseAttention, Indexer
from msmodelslim.model.glm_5_next.model_adapter import Glm5NextModelAdapter
from msmodelslim.utils.exception import UnsupportedError


class _TinyAttentionConfig:
    """最小可实例化 DeepseekSparseAttention 与 Indexer 的配置。"""

    num_hidden_layers = 1
    layer_types = ("deepseek_sparse_attention",)
    mlp_layer_types = ("dense",)
    indexer_types = ("full",)
    hidden_size = 48
    intermediate_size = 32
    hc_mult = 2
    hc_sinkhorn_iters = 2
    hc_eps = 1e-6
    num_attention_heads = 4
    q_lora_rank = 24
    kv_lora_rank = 16
    qk_nope_head_dim = 8
    v_head_dim = 8
    rms_norm_eps = 1e-6
    index_n_heads = 2
    index_head_dim = 8
    index_topk = 4
    index_kpool = 2
    index_kpool_always_select_tail = True

    def __init__(self, qk_rope_head_dim=0):
        self.qk_rope_head_dim = qk_rope_head_dim


def _make_fa3_adapter() -> Glm5NextModelAdapter:
    adapter = Glm5NextModelAdapter.__new__(Glm5NextModelAdapter)
    adapter.config = _TinyAttentionConfig()
    return adapter


def _inject_fa3(module: nn.Module) -> None:
    _make_fa3_adapter().inject_fa3_placeholders("", module, lambda _name: True)


class _Recorder(nn.Module):
    def __init__(self, fn=None):
        super().__init__()
        self.fn = fn
        self.shapes = []

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        return x if self.fn is None else self.fn(x)


def _make_dsa(qk_rope_head_dim=0):
    torch.manual_seed(0)
    return DeepseekSparseAttention(_TinyAttentionConfig(qk_rope_head_dim), 0).float().eval()


class TestGlm5NextIndexer(unittest.TestCase):
    @torch.no_grad()
    def test_forward_shouldRankCompletePoolsKeepTailAndMaskPadding_when_called(self):
        config = _TinyAttentionConfig()
        config.hidden_size = config.q_lora_rank = config.index_head_dim = 2
        config.index_n_heads = 1
        config.index_topk = config.index_kpool = 2
        indexer = Indexer(config, 0).eval()
        indexer.wq_b.weight.copy_(torch.eye(2))
        indexer.wk.weight.copy_(torch.eye(2))
        indexer.weights_proj.weight.fill_(1.0)

        hidden = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]]])
        query = hidden[:, -1:].expand_as(hidden)
        mask = torch.tensor([[0, 1, 1, 1, 1, 1]])

        indices = indexer(hidden, query, mask)
        self.assertEqual(indices[0, -1].tolist(), [1, 2, 5])
        self.assertEqual(indexer(hidden, -query, mask)[0, -1].tolist(), [3, 4, 5])
        self.assertTrue(bool((indices[0, 0] == -1).all()))
        self.assertFalse(bool((indices == 0).any()))
        self.assertTrue(bool((indices <= torch.arange(6).view(1, 6, 1)).all()))

    @torch.no_grad()
    def test_forward_shouldApplyFaQAndFaKBoundaries_when_installed(self):
        indexer = _make_dsa().indexer
        indexer.fa_q, indexer.fa_k = _Recorder(), _Recorder()
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        residual = torch.randn(1, 4, _TinyAttentionConfig.q_lora_rank)

        # 未经 inject_fa3_placeholders 包装 forward 时，model.py 保持纯净前向，不触发 fa_q/fa_k
        indexer(hidden, residual)
        self.assertEqual(indexer.fa_q.shapes, [])
        self.assertEqual(indexer.fa_k.shapes, [])

        # 重复注入后，每个量化边界每次前向只执行一次
        _inject_fa3(indexer)
        _inject_fa3(indexer)
        indexer(hidden, residual)

        self.assertEqual(indexer.fa_q.shapes, [(1, 2, 4, 8)])
        self.assertEqual(indexer.fa_k.shapes, [(1, 1, 2, 8)])

    def test_forward_shouldRaise_when_qkRopeHeadDimIsNonZero(self):
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        residual = torch.randn(1, 4, _TinyAttentionConfig.q_lora_rank)

        with self.assertRaises(ValueError):
            Indexer(_TinyAttentionConfig(qk_rope_head_dim=4), 0)(hidden, residual)

    def test_forward_shouldRaise_when_attentionMaskShapeMismatches(self):
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        residual = torch.randn(1, 4, _TinyAttentionConfig.q_lora_rank)
        indexer = Indexer(_TinyAttentionConfig(), 0)

        with self.assertRaises(ValueError):
            indexer(hidden, residual, attention_mask=torch.ones(1, 3))

    def test_forward_shouldRaise_when_indexTopkNotDivisibleByKpool(self):
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        residual = torch.randn(1, 4, _TinyAttentionConfig.q_lora_rank)
        indexer = Indexer(_TinyAttentionConfig(), 0)
        indexer.index_topk = 3

        with self.assertRaises(ValueError):
            indexer(hidden, residual)


class TestGlm5NextDeepseekSparseAttention(unittest.TestCase):
    @torch.no_grad()
    def test_forward_shouldMatchOriginal_when_boundariesAreIdentity(self):
        for rope in (0, 4):
            with self.subTest(qk_rope_head_dim=rope):
                attn = _make_dsa(rope)
                attn.fa_q, attn.fa_k = _Recorder(), _Recorder()
                hidden = torch.randn(2, 5, _TinyAttentionConfig.hidden_size)
                topk = torch.tensor([0, 1, 2, 3]).expand(2, 5, 4)

                expected = attn(hidden, prev_topk_indices=topk)
                self.assertEqual(attn.fa_q.shapes, [])
                self.assertEqual(attn.fa_k.shapes, [])

                _inject_fa3(attn)
                _inject_fa3(attn)
                actual = attn(hidden, prev_topk_indices=topk)

                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                self.assertEqual(attn.fa_q.shapes, [(2, 4, 5, 16)])
                self.assertEqual(attn.fa_k.shapes, [(2, 1, 5, 16)])

    @torch.no_grad()
    def test_forward_shouldSkipQueryAbsorption_when_faQIsPlaceholder(self):
        attn = _make_dsa()
        _inject_fa3(attn)
        attn.kv_b_proj = nn.Sequential(attn.kv_b_proj)
        attn.fa_q = FA3QuantPlaceHolder(ratio=1.0, num_heads=attn.num_heads)
        attn.fa_k = _Recorder(lambda x: torch.round(x * 4) / 4)
        hidden = torch.randn(1, 3, _TinyAttentionConfig.hidden_size)

        output = attn(hidden)
        self.assertEqual(attn.fa_k.shapes, [(1, 1, 3, 16)])
        del attn.fa_q
        torch.testing.assert_close(output, attn(hidden), rtol=0, atol=0)

    @torch.no_grad()
    def test_forward_shouldUseQuantizedLatentForKAndV_when_faKIsInstalled(self):
        attn = _make_dsa()
        hidden = torch.randn(1, 3, _TinyAttentionConfig.hidden_size)
        reference = attn(hidden)

        _inject_fa3(attn)
        attn.fa_k = _Recorder(torch.zeros_like)
        self.assertEqual(float(attn(hidden).abs().max()), 0.0)

        attn.fa_k = _Recorder(lambda x: torch.round(x * 4) / 4)
        attn.fa_q = _Recorder(lambda x: torch.round(x * 4) / 4)
        quantized = attn(hidden)
        self.assertTrue(bool(torch.isfinite(quantized).all()))
        self.assertFalse(torch.allclose(quantized, reference, atol=1e-4))

    @torch.no_grad()
    def test_forward_shouldAttendCausallyAndReturnZeroOnEmptyMask_when_called(self):
        attn = _make_dsa()
        hidden = torch.randn(2, 6, _TinyAttentionConfig.hidden_size)
        changed = hidden.clone()
        changed[:, -1] += 1.0

        reference = attn(hidden, prev_topk_indices=None)
        perturbed = attn(changed, prev_topk_indices=None)
        _inject_fa3(attn)
        attn.fa_q = _Recorder(torch.round)
        quantized = attn(hidden, prev_topk_indices=None)

        self.assertFalse(torch.allclose(reference[:, :1].expand_as(reference), reference, atol=1e-5))
        torch.testing.assert_close(perturbed[:, :-1], reference[:, :-1])
        self.assertFalse(torch.allclose(perturbed[:, -1], reference[:, -1], atol=1e-5))
        self.assertFalse(torch.allclose(quantized, reference, atol=1e-4))

        empty_indices = torch.full((2, 6, 2), -1)
        for fa_q in (None, _Recorder()):
            attn.fa_q = fa_q
            self.assertEqual(attn(hidden, prev_topk_indices=empty_indices).count_nonzero().item(), 0)

    def test_forward_shouldRaise_when_kvBProjIsNotFloatLinear(self):
        class _WeightOnlyModule(nn.Module):
            def __init__(self, linear):
                super().__init__()
                self.weight = nn.Parameter(linear.weight.detach().clone())

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight)

        for wrapper in (nn.Sequential, _WeightOnlyModule):
            with self.subTest(wrapper=wrapper.__name__):
                attn = _make_dsa()
                _inject_fa3(attn)
                attn.kv_b_proj = wrapper(attn.kv_b_proj)
                attn.fa_q = _Recorder()
                with self.assertRaises(UnsupportedError):
                    attn(torch.randn(1, 3, _TinyAttentionConfig.hidden_size))

    @torch.no_grad()
    def test_forward_shouldMatchSoloScaleAndOutput_when_calibratedWithPaddedBatch(self):
        torch.manual_seed(7)
        short_hidden = 1e-4 * torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        long_hidden = torch.cat([short_hidden, short_hidden[:, :2]], dim=1)
        pad_outliers = 10.0 * torch.randn(1, 2, _TinyAttentionConfig.hidden_size)
        padded_short = torch.cat([short_hidden, pad_outliers], dim=1)
        batch_hidden = torch.cat([padded_short, long_hidden], dim=0)
        batch_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])

        def calibrate(inputs, dtype, scope, mask=None):
            model = nn.Module()
            model.attn = _make_dsa()
            request = BatchProcessRequest(name="", module=model, datas=[])
            qconfig = {"dtype": dtype, "scope": scope, "symmetric": True, "method": "minmax"}
            processor = FA3QuantProcessor(model, FA3QuantProcessorConfig(qconfig=qconfig), _make_fa3_adapter())
            processor.preprocess(request)
            model.attn(inputs, attention_mask=mask)
            processor.postprocess(request)
            return model.attn

        for dtype, scope in (("int8", "per_head"), ("hif8", "per_tensor")):
            with self.subTest(dtype=dtype, scope=scope):
                solo = calibrate(short_hidden, dtype, scope)
                batched = calibrate(batch_hidden, dtype, scope, mask=batch_mask)
                unmasked = calibrate(batch_hidden, dtype, scope, mask=None)

                torch.testing.assert_close(batched.fa_k.input_scale, solo.fa_k.input_scale)
                torch.testing.assert_close(batched.fa_q.input_scale, solo.fa_q.input_scale)
                torch.testing.assert_close(batched.indexer.fa_k.input_scale, solo.indexer.fa_k.input_scale)
                torch.testing.assert_close(batched.indexer.fa_q.input_scale, solo.indexer.fa_q.input_scale)
                self.assertFalse(torch.allclose(unmasked.fa_k.input_scale, solo.fa_k.input_scale, rtol=1e-2, atol=0))
                self.assertFalse(torch.allclose(unmasked.fa_q.input_scale, solo.fa_q.input_scale, rtol=1e-2, atol=0))

                batched_out = batched(batch_hidden, attention_mask=batch_mask)
                torch.testing.assert_close(batched_out[0, :4], solo(short_hidden)[0], rtol=1e-5, atol=1e-6)
                self.assertEqual(batched_out[0, 4:].count_nonzero().item(), 0)

                ext_topk = torch.tensor([0, 1, 4, 5]).expand(2, 6, 4)
                solo_topk = torch.tensor([0, 1, -1, -1]).expand(1, 4, 4)
                ext_out = batched(batch_hidden, prev_topk_indices=ext_topk, attention_mask=batch_mask)
                torch.testing.assert_close(
                    ext_out[0, :4], solo(short_hidden, prev_topk_indices=solo_topk)[0], rtol=1e-5, atol=1e-6
                )
                self.assertEqual(ext_out[0, 4:].count_nonzero().item(), 0)

                empty_mask = torch.zeros(1, 4, dtype=torch.long)
                self.assertEqual(batched(short_hidden, attention_mask=empty_mask).count_nonzero().item(), 0)

    @torch.no_grad()
    def test_forward_shouldQuantizeOnlySelfAttn_when_staticHif8TargetsSelfAttn(self):
        model = nn.Module()
        model.self_attn = _make_dsa()
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)
        reference = model.self_attn(hidden)

        request = BatchProcessRequest(name="", module=model, datas=[])
        cfg = FA3QuantProcessorConfig(
            qconfig={
                "dtype": "hif8",
                "scope": "per_tensor",
                "symmetric": True,
                "method": "static",
                "ext": {"static_scale": 8},
            },
            include=["*self_attn"],
        )
        processor = FA3QuantProcessor(model, cfg, _make_fa3_adapter())
        self.assertTrue(processor.is_data_free())
        processor.preprocess(request)
        processor.postprocess(request)

        torch.testing.assert_close(model.self_attn.fa_q.input_scale, torch.tensor([8.0]))
        torch.testing.assert_close(model.self_attn.fa_k.input_scale, torch.tensor([8.0]))
        self.assertFalse(hasattr(model.self_attn.indexer, "fa_q"))
        self.assertFalse(hasattr(model.self_attn.indexer, "fa_k"))

        quantized = model.self_attn(hidden)
        self.assertTrue(bool(torch.isfinite(quantized).all()))
        self.assertFalse(torch.allclose(quantized, reference, atol=1e-4))

    def test_forward_shouldRaise_when_attentionMaskShapeMismatches(self):
        attn = _make_dsa()
        hidden = torch.randn(1, 4, _TinyAttentionConfig.hidden_size)

        with self.assertRaises(ValueError):
            attn(hidden, attention_mask=torch.ones(1, 3))


if __name__ == "__main__":
    unittest.main()
