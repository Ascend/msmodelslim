#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=abstract-class-instantiated

import pytest
from torch import nn

from msmodelslim.core.train.protocol import ITrainModelLoader
from msmodelslim.utils.exception import UnsupportedError


def test_ITrainModelLoader_cannot_instantiate_when_abstract():
    with pytest.raises(TypeError):
        ITrainModelLoader()


def test_ITrainModelLoader_load_tokenizer_returns_implementation_value_when_overridden():
    class _Loader(ITrainModelLoader):
        def load_tokenizer_for_train(self, model_max_length):
            return f"tokenizer-{model_max_length}"

        def load_model_for_train(self):
            return nn.Linear(1, 1)

    assert _Loader().load_tokenizer_for_train(128) == "tokenizer-128"


def test_ITrainModelLoader_load_tokenizer_raises_unsupported_when_super_called():
    class _Loader(ITrainModelLoader):
        def load_tokenizer_for_train(self, model_max_length):  # pylint: disable=useless-parent-delegation
            return super().load_tokenizer_for_train(model_max_length)

        def load_model_for_train(self):
            return nn.Linear(1, 1)

    with pytest.raises(UnsupportedError, match="does not support load_tokenizer_for_train"):
        _Loader().load_tokenizer_for_train(16)


def test_ITrainModelLoader_load_model_raises_unsupported_when_super_called():
    class _Loader(ITrainModelLoader):
        def load_tokenizer_for_train(self, model_max_length):
            return "tok"

        def load_model_for_train(self):  # pylint: disable=useless-parent-delegation
            return super().load_model_for_train()

    with pytest.raises(UnsupportedError, match="does not support load_model_for_train"):
        _Loader().load_model_for_train()
