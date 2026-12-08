#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import torch

from msmodelslim.core.train.dataset.train_data_collator import TrainDataCollator


def test_TrainDataCollator_pads_inputs_mask_and_labels_when_lengths_differ():
    collator = TrainDataCollator(pad_token_id=0)

    batch = collator(
        [
            {"input_ids": [5, 6], "attention_mask": [1, 1], "labels": [-100, 6]},
            {"input_ids": [7], "attention_mask": [1], "labels": [7]},
        ]
    )

    assert batch["input_ids"].tolist() == [[5, 6], [7, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert batch["labels"].tolist() == [[-100, 6], [7, -100]]


def test_TrainDataCollator_returns_empty_batch_when_features_empty():
    batch = TrainDataCollator()([])

    assert batch["input_ids"].shape == (0, 0)
    assert batch["attention_mask"].shape == (0, 0)
    assert batch["labels"].shape == (0, 0)
    assert all(tensor.dtype == torch.long for tensor in batch.values())


def test_TrainDataCollator_uses_tokenizer_pad_id_when_present():
    collator = TrainDataCollator(SimpleNamespace(pad_token_id=9))

    assert collator.pad_token_id == 9


def test_TrainDataCollator_prefers_explicit_pad_id_when_both_present():
    collator = TrainDataCollator(SimpleNamespace(pad_token_id=9), pad_token_id=4)

    assert collator.pad_token_id == 4


def test_TrainDataCollator_falls_back_to_zero_when_tokenizer_pad_is_bool_or_missing():
    assert TrainDataCollator(SimpleNamespace(pad_token_id=True)).pad_token_id == 0
    assert TrainDataCollator(SimpleNamespace()).pad_token_id == 0
    assert TrainDataCollator(None).pad_token_id == 0


def test_TrainDataCollator_accepts_tensor_features_when_padding():
    collator = TrainDataCollator(pad_token_id=0, label_pad_token_id=-1)

    batch = collator(
        [
            {
                "input_ids": torch.tensor([1, 2]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([1, 2]),
            }
        ]
    )

    assert batch["input_ids"].tolist() == [[1, 2]]
    assert batch["labels"].tolist() == [[1, 2]]


def test_TrainDataCollator_keeps_single_feature_unpadded_when_called():
    batch = TrainDataCollator(pad_token_id=8)(
        [{"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]}]
    )

    assert batch["input_ids"].tolist() == [[1, 2, 3]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1]]
    assert batch["labels"].tolist() == [[1, 2, 3]]
