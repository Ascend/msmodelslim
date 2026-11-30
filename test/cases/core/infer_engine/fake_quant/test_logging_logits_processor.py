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

msmodelslim/core/infer_engine/fake_quant/logging_logits_processor.py 的单元测试。
"""

import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from msmodelslim.core.infer_engine.fake_quant.logging_logits_processor import (
    LoggingLogitsProcessor,
    _multi_card_tag,
)


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


class _FakeTokenizer:
    def __init__(self, decode=None, convert=None, backend_config=None):
        self._decode = decode
        self._convert = convert
        self.backend_tokenizer = (
            SimpleNamespace(to_str=lambda: json.dumps(backend_config)) if backend_config is not None else None
        )

    def decode(self, ids, **kwargs):
        if self._decode is not None:
            return self._decode(ids)
        return "".join(str(i) for i in ids)

    def convert_ids_to_tokens(self, ids):
        if self._convert is not None:
            return self._convert(ids)
        return [str(i) for i in ids]


def _metaspace_tokenizer(decode=None, convert=None):
    config = {"pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}}
    return _FakeTokenizer(decode=decode, convert=convert, backend_config=config)


def _sample_content():
    return {
        "token": "The",
        "logprob": -0.8312,
        "bytes": [84, 104, 101],
        "token_id": 760,
        "logit": 17.25,
        "prob": 0.4355,
        "top_logprobs": [
            {
                "token": "The",
                "logprob": -0.8312,
                "bytes": [84, 104, 101],
                "token_id": 760,
                "logit": 17.25,
                "prob": 0.4355,
            },
            {
                "token": "用户",
                "logprob": -1.3312,
                "bytes": [231, 148, 168, 230, 136, 183],
                "token_id": 97237,
                "logit": 16.75,
                "prob": 0.2642,
            },
        ],
    }


class TestLoggingLogitsProcessor:
    """对应 LoggingLogitsProcessor。"""

    # ---- 解码 ----

    def test_returns_placeholder_when_no_tokenizer(self):
        assert LoggingLogitsProcessor(0)._render_token(42)[0] == "token_id:42"

    def test_restores_leading_spaces_when_metaspace_present(self):
        tok = _metaspace_tokenizer(decode=lambda ids: "Hello", convert=lambda ids: ["▁Hello"])

        assert LoggingLogitsProcessor(0, tok)._render_token(7)[0] == " Hello"

    def test_keeps_decoded_text_when_no_space_marker(self):
        tok = _FakeTokenizer(decode=lambda ids: "Hello")

        assert LoggingLogitsProcessor(0, tok)._render_token(7)[0] == "Hello"

    def test_detects_metaspace_when_nested_in_sequence(self):
        config = {
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [{"type": "Metaspace"}],
            }
        }
        tok = _FakeTokenizer(
            decode=lambda ids: "Hello",
            convert=lambda ids: ["▁Hello"],
            backend_config=config,
        )

        assert LoggingLogitsProcessor(0, tok)._render_token(7)[0] == " Hello"

    def test_keeps_space_marker_none_when_backend_without_metaspace(self):
        tok = _FakeTokenizer(
            decode=lambda ids: "Hello",
            backend_config={"pre_tokenizer": {"type": "ByteLevel"}},
        )

        assert LoggingLogitsProcessor(0, tok)._space_marker is None
        assert LoggingLogitsProcessor(0, tok)._render_token(7)[0] == "Hello"

    def test_reports_token_id_when_entry_unavailable(self):
        processor = LoggingLogitsProcessor(0, SimpleNamespace(decode=lambda ids: "�"))

        assert processor._render_token(5)[0] == "token_id:5"

    def test_reports_vocabulary_entry_when_decode_fails(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["<0xE4>"])

        assert LoggingLogitsProcessor(0, tok)._render_token(5)[0] == "<0xE4>"

    def test_reports_bytes_when_byte_level_token(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["ä¸"])

        assert LoggingLogitsProcessor(0, tok)._render_token(5)[0] == "<0xE4><0xB8>"

    def test_reports_vocabulary_entry_when_bytes_unknown(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["用户"])

        assert LoggingLogitsProcessor(0, tok)._render_token(5)[0] == "用户"

    def test_reports_token_id_when_empty_decode_without_entry(self):
        tok = _FakeTokenizer(decode=lambda ids: "", convert=lambda ids: [None])

        assert LoggingLogitsProcessor(0, tok)._render_token(5)[0] == "token_id:5"

    def test_keeps_token_when_genuinely_empty(self):
        tok = _FakeTokenizer(decode=lambda ids: "", convert=lambda ids: [""])

        assert LoggingLogitsProcessor(0, tok)._render_token(5)[0] == ""

    def test_decodes_byte_token_when_order_changes(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["<0xE4>"])
        processor = LoggingLogitsProcessor(0, tok)

        assert processor._render_token(9)[0] == "<0xE4>"
        assert processor._render_token(5)[0] == "<0xE4>"

    def test_passes_cleanup_option_when_decoding(self):
        received = {}

        class _Recorder:
            def decode(self, ids, **kwargs):
                received.update(kwargs)
                return "A"

        LoggingLogitsProcessor(0, _Recorder())._render_token(5)

        assert received == {"clean_up_tokenization_spaces": False}

    def test_drops_cleanup_option_when_decode_rejects_it(self):
        class _StrictTokenizer:
            def __init__(self):
                self.calls = 0

            def decode(self, ids):
                self.calls += 1
                return "A"

        tok = _StrictTokenizer()
        processor = LoggingLogitsProcessor(0, tok)

        assert processor._render_token(5)[0] == "A"
        assert not processor._decode_kwargs
        assert processor._render_token(6)[0] == "A"
        assert tok.calls == 2  # the rejected call never enters decode; later calls stay plain

    # ---- 单候选组装 ----

    def test_build_entry_returns_vllm_core_fields_when_built(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, 2.0, -1.0)

        assert entry == {
            "token": "B",
            "logprob": -1.0,
            "bytes": [66],
            "token_id": 1,
            "logit": 2.0,
            "prob": pytest.approx(math.exp(-1.0), rel=1e-4),
        }
        assert list(entry) == ["token", "logprob", "bytes", "token_id", "logit", "prob"]

    def test_build_entry_rounds_when_precision_exceeds_four_decimals(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, 1.234567, -0.123456)

        assert entry["logit"] == 1.2346
        assert entry["logprob"] == -0.1235

    def test_build_entry_keeps_large_negative_logprob_when_finite(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, -2e4, -2e4)

        assert entry["logprob"] == -20000.0
        assert entry["prob"] == 0.0

    def test_build_entry_marks_positive_inf_when_logit_overflows(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, float("inf"), float("nan"))

        assert entry["logit"] == "inf"
        assert entry["logprob"] == "nan"
        assert entry["prob"] is None

    def test_build_entry_marks_nan_when_logit_is_nan(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, float("nan"), float("nan"))

        assert entry["logit"] == "nan"
        assert entry["logprob"] == "nan"
        assert entry["prob"] is None

    def test_build_entry_keeps_finite_logit_when_logprob_is_neg_inf(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "B"))

        entry = processor._build_entry(1, 1.0, float("-inf"))

        assert entry["logit"] == 1.0
        assert entry["logprob"] == "-inf"
        assert entry["prob"] is None

    def test_build_entry_encodes_utf8_bytes_when_text_multibyte(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer(decode=lambda ids: "用户"))

        assert processor._build_entry(1, 1.0, -1.0)["bytes"] == [
            231,
            148,
            168,
            230,
            136,
            183,
        ]

    def test_build_entry_pairs_text_with_bytes_when_byte_fallback(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["<0xE4>"])

        entry = LoggingLogitsProcessor(0, tok)._build_entry(5, 1.0, -1.0)

        assert entry["token"] == "<0xE4>"
        assert entry["bytes"] == [228]

    def test_build_entry_pairs_text_with_bytes_when_byte_level(self):
        tok = _FakeTokenizer(decode=lambda ids: "�", convert=lambda ids: ["ä¸"])

        entry = LoggingLogitsProcessor(0, tok)._build_entry(5, 1.0, -1.0)

        assert entry["token"] == "<0xE4><0xB8>"
        assert entry["bytes"] == [228, 184]

    def test_build_entry_reports_token_id_when_out_of_vocab(self):
        tok = _FakeTokenizer(decode=lambda ids: "", convert=lambda ids: [None])

        entry = LoggingLogitsProcessor(0, tok)._build_entry(100, 1.0, -1.0)

        assert entry["token"] == "token_id:100"
        assert entry["bytes"] == list("token_id:100".encode("utf-8"))

    def test_build_entry_keeps_empty_token_when_truly_empty(self):
        tok = _FakeTokenizer(decode=lambda ids: "", convert=lambda ids: [""])

        entry = LoggingLogitsProcessor(0, tok)._build_entry(5, 1.0, -1.0)

        assert entry["token"] == ""
        assert entry["bytes"] == []

    # ---- 单步 content ----

    def test_build_content_returns_chosen_token_with_topk_when_built(self):
        decoder = _FakeTokenizer(decode=lambda ids: {0: "A", 1: "B", 2: "C"}[ids[0]])
        processor = LoggingLogitsProcessor(0, decoder)

        content = processor._build_content(torch.tensor([0.0, 2.0, 1.0]))

        assert content["token"] == "B"
        assert content["token_id"] == 1
        assert content["bytes"] == [66]
        top = content["top_logprobs"]
        assert [entry["token_id"] for entry in top] == [1, 2, 0]
        assert [entry["token"] for entry in top] == ["B", "C", "A"]
        assert top[0] == {key: content[key] for key in ("token", "token_id", "logit", "logprob", "prob", "bytes")}
        assert sum(math.exp(entry["logprob"]) for entry in top) == pytest.approx(1.0, rel=1e-3)

    def test_build_content_truncates_to_vocab_when_topk_exceeds(self):
        content = LoggingLogitsProcessor(0)._build_content(torch.tensor([1.0, 0.0]))

        assert len(content["top_logprobs"]) == 2

    def test_build_content_uses_token_id_placeholder_when_no_tokenizer(self):
        content = LoggingLogitsProcessor(0)._build_content(torch.tensor([1.0, 0.0]))

        assert content["token"] == "token_id:0"
        assert content["bytes"] == list("token_id:0".encode("utf-8"))

    # ---- 信封渲染 ----

    def test_render_envelope_keeps_candidate_on_one_line_when_rendered(self):
        content = _sample_content()

        text = LoggingLogitsProcessor(0)._render_envelope(content)

        assert json.loads(text) == {"logprobs": {"content": [content]}}
        assert '"bytes": [84, 104, 101]' in text
        candidate_lines = [line for line in text.splitlines() if '"token_id": 97237' in line]
        assert len(candidate_lines) == 1
        assert candidate_lines[0].lstrip().startswith("{")
        assert candidate_lines[0].rstrip().endswith("}")

    def test_render_envelope_loads_as_json_when_single_candidate(self):
        content = {
            "token": "A",
            "logprob": 0.0,
            "bytes": [65],
            "token_id": 1,
            "logit": 1.0,
            "prob": 1.0,
            "top_logprobs": [
                {
                    "token": "A",
                    "logprob": 0.0,
                    "bytes": [65],
                    "token_id": 1,
                    "logit": 1.0,
                    "prob": 1.0,
                },
            ],
        }

        text = LoggingLogitsProcessor(0)._render_envelope(content)

        assert json.loads(text)["logprobs"]["content"][0] == content

    # ---- 逐步打印 ----

    def test_returns_scores_unchanged_and_advances_step_when_called(self):
        scores = torch.zeros(1, 8)
        scores[0, 3] = 5.0
        processor = LoggingLogitsProcessor(sample_idx=2, tokenizer=_FakeTokenizer())
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            first = processor(None, scores)
            second = processor(None, scores)

        assert first is scores
        assert second is scores
        calls = mock_log.return_value.debug.call_args_list
        assert calls[0].args[0] == "Fake-quant logits sample[%d] step[%d]%s:%s"
        assert calls[0].args[1:3] == (3, 0)
        assert calls[0].args[3] == ""  # single-card: no rank/device suffix
        assert calls[0].args[4].startswith("\n{")
        assert calls[1].args[1:3] == (3, 1)
        envelope = json.loads(calls[0].args[4])
        payload = envelope["logprobs"]["content"][0]
        assert payload["token_id"] == 3
        assert len(payload["top_logprobs"]) == 5

    def test_raises_when_scores_batch_is_not_one(self):
        processor = LoggingLogitsProcessor(0, _FakeTokenizer())

        with pytest.raises(AssertionError, match="got batch=2"):
            processor(None, torch.zeros(2, 4))

    def test_logs_parseable_json_when_all_logits_are_neg_inf(self):
        scores = torch.full((1, 4), float("-inf"))
        processor = LoggingLogitsProcessor(sample_idx=0, tokenizer=_FakeTokenizer())
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            processor(None, scores)

        envelope = json.loads(
            mock_log.return_value.debug.call_args.args[4],
            parse_constant=_reject_json_constant,
        )
        payload = envelope["logprobs"]["content"][0]
        assert payload["logprob"] == "nan"
        assert payload["logit"] == "-inf"
        assert payload["prob"] is None

    def test_logs_token_id_placeholder_when_no_tokenizer(self):
        processor = LoggingLogitsProcessor(sample_idx=0)
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            processor(None, torch.tensor([[0.0, 1.0]]))

        payload = json.loads(mock_log.return_value.debug.call_args.args[4])["logprobs"]["content"][0]
        assert payload["token"] == "token_id:1"

    # ---- EOS 静默 ----

    def test_stops_logging_when_selected_token_is_eos(self):
        scores = torch.zeros(1, 8)
        scores[0, 3] = 5.0
        processor = LoggingLogitsProcessor(sample_idx=0, tokenizer=_FakeTokenizer(), eos_token_ids={3})
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            first = processor(None, scores)
            second = processor(None, scores)
            third = processor(None, scores)

        assert first is scores  # 解码照常：始终原样返回
        assert second is scores
        assert third is scores
        mock_log.return_value.debug.assert_called_once()
        payload = json.loads(mock_log.return_value.debug.call_args.args[4])["logprobs"]["content"][0]
        assert payload["token_id"] == 3  # 选中 EOS 的那一步本身仍打印

    def test_keeps_logging_when_selected_token_not_eos(self):
        scores = torch.zeros(1, 8)
        scores[0, 3] = 5.0
        processor = LoggingLogitsProcessor(sample_idx=0, tokenizer=_FakeTokenizer(), eos_token_ids={7})
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            processor(None, scores)
            processor(None, scores)

        assert mock_log.return_value.debug.call_count == 2

    def test_keeps_logging_when_eos_ids_absent_or_empty(self):
        scores = torch.zeros(1, 8)
        scores[0, 3] = 5.0
        for eos_ids in (None, set()):
            processor = LoggingLogitsProcessor(sample_idx=0, tokenizer=_FakeTokenizer(), eos_token_ids=eos_ids)
            with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
                processor(None, scores)
                processor(None, scores)

            assert mock_log.return_value.debug.call_count == 2


class TestMultiCardTag:
    """对应 _multi_card_tag：多卡给 logits 前缀补 (rank=,device=)，单卡保持原样。"""

    def test_returns_rank_and_device_when_multi_card(self):
        with (
            patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.dist") as mock_dist,
            patch(
                "msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.torch.npu", create=True
            ) as mock_npu,
        ):
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 2
            mock_dist.get_rank.return_value = 1
            mock_npu.current_device.return_value = 7

            assert _multi_card_tag() == "(rank=1,device=7)"

    def test_returns_empty_when_not_initialized(self):
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.dist") as mock_dist:
            mock_dist.is_initialized.return_value = False

            assert _multi_card_tag() == ""

    def test_returns_empty_when_single_rank(self):
        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.dist") as mock_dist:
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 1

            assert _multi_card_tag() == ""

    def test_returns_empty_when_npu_device_unavailable(self):
        with (
            patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.dist") as mock_dist,
            patch(
                "msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.torch.npu", create=True
            ) as mock_npu,
        ):
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 2
            mock_npu.current_device.side_effect = AttributeError("no torch.npu")

            assert _multi_card_tag() == ""

    def test_prefix_carries_tag_when_multi_card(self):
        with (
            patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.dist") as mock_dist,
            patch(
                "msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.torch.npu", create=True
            ) as mock_npu,
        ):
            mock_dist.is_initialized.return_value = True
            mock_dist.get_world_size.return_value = 2
            mock_dist.get_rank.return_value = 1
            mock_npu.current_device.return_value = 7
            processor = LoggingLogitsProcessor(sample_idx=2, tokenizer=_FakeTokenizer())

        with patch("msmodelslim.core.infer_engine.fake_quant.logging_logits_processor.get_logger") as mock_log:
            processor(None, torch.zeros(1, 4))

        assert mock_log.return_value.debug.call_args.args[1:4] == (3, 0, "(rank=1,device=7)")
