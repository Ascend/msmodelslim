#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from msmodelslim.app.train.qat.loss.chunked_ce import (
    ChunkedCrossEntropyLoss,
    LossOnlyOutput,
    capture_backbone_hidden,
    chunked_shifted_cross_entropy,
    count_shifted_ce_tokens,
)
from msmodelslim.utils.exception import SchemaValidateError


class _Backbone(nn.Module):
    def __init__(self, vocab_size=11, hidden_size=6):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids):
        return self.embed(input_ids)


class _CausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Backbone()
        self.lm_head = nn.Linear(6, 11, bias=False)

    def forward(self, input_ids):
        hidden = self.model.norm(self.model(input_ids))
        return self.lm_head(hidden)


def test_count_shifted_ce_tokens_counts_labels_after_first_token_when_2d():
    labels = torch.tensor([[1, 2, -100, 4], [5, 6, 7, -100]])

    assert count_shifted_ce_tokens(labels) == 4


def test_count_shifted_ce_tokens_returns_zero_when_input_empty_or_non_tensor():
    assert count_shifted_ce_tokens(torch.empty(0, dtype=torch.long)) == 0
    assert count_shifted_ce_tokens([[1, 2, 3]]) == 0


def test_chunked_shifted_cross_entropy_matches_full_mean_when_chunked():
    torch.manual_seed(7)
    lm_head = nn.Linear(6, 11, bias=False)
    hidden = torch.randn(2, 5, 6)
    labels = torch.randint(0, 11, (2, 5))
    labels[0, 0] = -100

    got = chunked_shifted_cross_entropy(lm_head, hidden, labels, chunk_size=2)
    logits = lm_head(hidden)
    expected = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 11).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )

    assert torch.allclose(got, expected, atol=1e-5)


def test_chunked_shifted_cross_entropy_normalizes_by_num_items_when_scalar():
    torch.manual_seed(3)
    lm_head = nn.Linear(4, 7)
    hidden = torch.randn(1, 4, 4)
    labels = torch.tensor([[1, 2, 3, 4]])

    got = chunked_shifted_cross_entropy(lm_head, hidden, labels, num_items_in_batch=2, chunk_size=1)
    logits = lm_head(hidden)
    summed = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 7).float(),
        labels[:, 1:].reshape(-1),
        reduction="sum",
    )

    assert torch.allclose(got, summed / 2.0, atol=1e-5)


def test_chunked_shifted_cross_entropy_normalizes_by_num_items_when_tensor():
    torch.manual_seed(4)
    lm_head = nn.Linear(4, 7, bias=False)
    hidden = torch.randn(1, 3, 4)
    labels = torch.tensor([[1, 2, 3]])

    got = chunked_shifted_cross_entropy(
        lm_head,
        hidden,
        labels,
        num_items_in_batch=torch.tensor(2.0),
        chunk_size=2,
    )
    logits = lm_head(hidden)
    mean = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 7).float(),
        labels[:, 1:].reshape(-1),
        reduction="mean",
    )

    assert torch.allclose(got, mean, atol=1e-5)


def test_chunked_shifted_cross_entropy_rejects_non_positive_chunk_size_when_called():
    with pytest.raises(SchemaValidateError, match="ce_chunk_size must be >= 1"):
        chunked_shifted_cross_entropy(nn.Linear(2, 2), torch.randn(1, 2, 2), torch.ones(1, 2), chunk_size=0)


def test_chunked_shifted_cross_entropy_rejects_hidden_with_wrong_rank_when_called():
    with pytest.raises(SchemaValidateError, match="expects hidden"):
        chunked_shifted_cross_entropy(nn.Linear(2, 2), torch.randn(2, 2), torch.ones(1, 2))


def test_chunked_shifted_cross_entropy_rejects_label_shape_mismatch_when_called():
    with pytest.raises(SchemaValidateError, match="does not match hidden"):
        chunked_shifted_cross_entropy(nn.Linear(2, 2), torch.randn(1, 3, 2), torch.ones(2, 3))


def test_LossOnlyOutput_exposes_loss_and_none_logits_when_indexed():
    loss = torch.tensor(1.5)
    output = LossOnlyOutput(loss)

    assert output.loss is loss
    assert output.logits is None
    assert output[0] is loss
    assert output[1] is None
    assert len(output) == 2
    assert output.to_tuple() == (loss, None)


def test_capture_backbone_hidden_captures_final_norm_and_restores_lm_head():
    model = _CausalLM()
    original_forward = model.lm_head.forward

    with capture_backbone_hidden(model, model.lm_head) as captured:
        model(torch.tensor([[1, 2, 3]]))

    assert captured["hidden"].shape == (1, 3, 6)
    assert model.lm_head.forward == original_forward


def test_capture_backbone_hidden_captures_hidden_passed_to_lm_head_when_norm_absent():
    class _NoNormLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(11, 6)
            self.lm_head = nn.Linear(6, 11, bias=False)

        def forward(self, input_ids):
            return self.lm_head(self.embed(input_ids))

    model = _NoNormLM()
    original_forward = model.lm_head.forward

    with capture_backbone_hidden(model, model.lm_head) as captured:
        model(torch.tensor([[1, 2, 3]]))

    assert captured["hidden"].shape == (1, 3, 6)
    assert model.lm_head.forward == original_forward


def test_ChunkedCrossEntropyLoss_rejects_non_positive_chunk_size_when_created():
    with pytest.raises(SchemaValidateError, match="ce_chunk_size must be >= 1"):
        ChunkedCrossEntropyLoss(0)


def test_ChunkedCrossEntropyLoss_returns_none_when_labels_absent():
    result = ChunkedCrossEntropyLoss()(_CausalLM(), {"input_ids": torch.ones(1, 2)}, unwrap=lambda m: m)

    assert result is None


def test_ChunkedCrossEntropyLoss_returns_none_when_model_has_no_lm_head():
    class _NoHead(nn.Module):
        def forward(self, input_ids):
            return input_ids

    inputs = {"input_ids": torch.ones(1, 2, dtype=torch.long), "labels": torch.ones(1, 2, dtype=torch.long)}

    result = ChunkedCrossEntropyLoss()(_NoHead(), inputs, unwrap=lambda m: m)

    assert result is None


def test_ChunkedCrossEntropyLoss_returns_none_when_hidden_not_captured():
    class _UnusedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(6, 11, bias=False)

        def forward(self, input_ids):
            return input_ids

    inputs = {"input_ids": torch.ones(1, 2, dtype=torch.long), "labels": torch.ones(1, 2, dtype=torch.long)}

    result = ChunkedCrossEntropyLoss()(_UnusedHead(), inputs, unwrap=lambda m: m)

    assert result is None


def test_ChunkedCrossEntropyLoss_returns_scalar_loss_and_loss_only_output_when_model_supported():
    model = _CausalLM()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
        "labels": torch.tensor([[1, 2, 3, 4, 5]]),
    }

    loss, outputs = ChunkedCrossEntropyLoss(chunk_size=2)(model, inputs, unwrap=lambda module: module)

    assert loss.ndim == 0
    assert outputs.loss is loss
    assert outputs.logits is None
