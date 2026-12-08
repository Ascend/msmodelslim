#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import msmodelslim.app.train.qat.loss as loss_pkg
from msmodelslim.app.train.qat.loss import (
    ChunkedCrossEntropyLoss,
    lookup,
    registered_types,
    require,
)
from msmodelslim.app.train.qat.loss import chunked_ce as chunked_ce_impl


def test_qat_loss_package_registers_chunked_ce_when_imported():
    assert lookup("chunked_ce") is ChunkedCrossEntropyLoss
    assert registered_types()["chunked_ce"] is ChunkedCrossEntropyLoss
    assert require("chunked_ce") is ChunkedCrossEntropyLoss


def test_qat_loss_package_exports_helpers_when_imported():
    assert loss_pkg.LossOnlyOutput is chunked_ce_impl.LossOnlyOutput
    assert loss_pkg.capture_backbone_hidden is chunked_ce_impl.capture_backbone_hidden
    assert loss_pkg.chunked_shifted_cross_entropy is chunked_ce_impl.chunked_shifted_cross_entropy
    assert loss_pkg.count_shifted_ce_tokens is chunked_ce_impl.count_shifted_ce_tokens
