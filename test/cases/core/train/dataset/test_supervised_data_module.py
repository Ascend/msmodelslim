#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from types import SimpleNamespace

import pytest

from msmodelslim.core.train.dataset.supervised_data_module import SupervisedDataModule
from msmodelslim.core.train.dataset.train_data_collator import TrainDataCollator


def test_SupervisedDataModule_from_datasets_builds_collator_when_tokenizer_given():
    module = SupervisedDataModule.from_datasets(
        train_dataset="train", eval_dataset="eval", tokenizer=SimpleNamespace(pad_token_id=7)
    )

    assert module.train_dataset == "train"
    assert module.eval_dataset == "eval"
    assert isinstance(module.data_collator, TrainDataCollator)
    assert module.data_collator.pad_token_id == 7


def test_SupervisedDataModule_from_datasets_keeps_eval_none_when_absent():
    module = SupervisedDataModule.from_datasets("train", None)

    assert module.eval_dataset is None
    assert module.data_collator.pad_token_id == 0


def test_SupervisedDataModule_from_builder_uses_builder_output_and_tokenizer():
    builder = SimpleNamespace(build=lambda: ("train", "eval"))
    tokenizer = SimpleNamespace(pad_token_id=5)

    module = SupervisedDataModule.from_builder(builder, tokenizer=tokenizer)

    assert (module.train_dataset, module.eval_dataset) == ("train", "eval")
    assert module.data_collator.pad_token_id == 5


def test_SupervisedDataModule_is_frozen_when_constructed():
    module = SupervisedDataModule("train", None, TrainDataCollator())

    with pytest.raises(Exception):
        module.train_dataset = "other"
