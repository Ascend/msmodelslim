#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import torch
from torch import nn

from msmodelslim.app.train.qat.optimizer import (
    QParamGroupBuilder,
    RelativeAlphaAdamW,
    is_registered,
    lookup,
    matches_qparam,
    resolve,
)


def test_qat_optimizer_package_registers_log_space_when_imported():
    assert lookup("log_space") is RelativeAlphaAdamW
    assert is_registered("log_space")


def test_qat_optimizer_package_exports_builder_and_matcher_when_imported():
    assert QParamGroupBuilder is not None
    assert matches_qparam("x.weight_clip_val", ["weight_clip_val"])


def test_qat_optimizer_package_resolves_registered_optimizer_when_imported():
    cfg = type("Cfg", (), {"type": "log_space", "alpha_min_ratio": 0.5, "alpha_max_ratio": 2.0})()
    param = nn.Parameter(torch.ones(1))

    optimizer = resolve(cfg)([{"params": [param], "qat_group": "qparam"}], lr=1e-4)

    assert isinstance(optimizer, RelativeAlphaAdamW)
