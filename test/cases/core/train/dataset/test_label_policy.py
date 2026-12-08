#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# pylint: disable=abstract-class-instantiated

import pytest

from msmodelslim.core.train.dataset.label_policy import LabelPolicy


def test_LabelPolicy_rejects_instantiation_when_build_labels_not_implemented():
    with pytest.raises(TypeError):
        LabelPolicy()


def test_LabelPolicy_subclass_builds_labels_when_implemented():
    class _Policy(LabelPolicy):
        def build_labels(self, row, text, input_ids, offset_mapping=None, assistant_mask=None):
            return list(input_ids)

    policy = _Policy()

    assert policy.build_labels({}, "abc", [1, 2, 3]) == [1, 2, 3]


def test_LabelPolicy_subclass_may_return_none_when_row_unsupervised():
    class _Policy(LabelPolicy):
        def build_labels(self, row, text, input_ids, offset_mapping=None, assistant_mask=None):
            return None

    assert _Policy().build_labels({}, "", [1]) is None
