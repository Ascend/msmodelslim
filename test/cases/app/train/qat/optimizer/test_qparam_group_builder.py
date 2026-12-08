#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import pytest
import torch
from torch import nn

from msmodelslim.app.train.qat.optimizer.qparam_group_builder import QParamGroupBuilder, matches_qparam
from msmodelslim.utils.exception import SchemaValidateError


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.proj.register_parameter("weight_clip_val", nn.Parameter(torch.ones(4)))


def _group_by_tag(groups, tag):
    return [group for group in groups if group.get("qat_group") == tag]


def test_matches_qparam_accepts_exact_and_dotted_suffix_when_name_matches():
    assert matches_qparam("weight_clip_val", ["weight_clip_val"])
    assert matches_qparam("layer.proj.weight_clip_val", ["weight_clip_val"])


def test_matches_qparam_rejects_name_when_only_substring_matches():
    assert not matches_qparam("layer.proj.weight", ["weight_clip_val"])
    assert not matches_qparam("weight_clip_val_extra", ["weight_clip_val"])


def test_QParamGroupBuilder_matches_uses_configured_qparam_names_when_called():
    builder = QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=2.0)

    assert builder.matches("block.weight_clip_val")
    assert not builder.matches("block.weight")


def test_QParamGroupBuilder_builds_qparam_decay_and_no_decay_groups_when_trainable():
    model = _TinyModel()
    groups = QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=10.0).build(
        model,
        base_lr=0.01,
        weight_decay=0.1,
    )

    qparam_group = _group_by_tag(groups, "qparam")[0]
    decay_group = next(group for group in groups if group["weight_decay"] == 0.1)
    no_decay_group = next(group for group in groups if group["qat_group"] == "weight" and group["weight_decay"] == 0.0)
    assert qparam_group["lr"] == pytest.approx(0.1)
    assert qparam_group["weight_decay"] == 0.0
    assert any(param is model.proj.weight_clip_val for param in qparam_group["params"])
    assert any(param is model.proj.weight for param in decay_group["params"])
    assert any(param is model.proj.bias for param in no_decay_group["params"])
    assert any(param is model.norm.weight for param in no_decay_group["params"])


def test_QParamGroupBuilder_uses_explicit_decay_names_when_provided():
    model = _TinyModel()
    groups = QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=1.0).build(
        model,
        base_lr=0.01,
        weight_decay=0.2,
        decay_names=["proj.bias"],
    )

    decay_group = next(group for group in groups if group["weight_decay"] == 0.2)
    assert decay_group["params"] == [model.proj.bias]


def test_QParamGroupBuilder_applies_custom_lr_group_before_decay_when_pattern_matches():
    model = _TinyModel()
    groups = QParamGroupBuilder(
        ["weight_clip_val"],
        qparam_lr_scale=1.0,
        lr_groups=[(["proj.weight"], {"lr": 0.5, "weight_decay": 0.3})],
    ).build(model, base_lr=0.01, weight_decay=0.1)

    custom = next(group for group in groups if group.get("lr_group") == "proj.weight")
    assert any(param is model.proj.weight for param in custom["params"])
    assert custom["lr"] == 0.5
    assert custom["weight_decay"] == 0.3
    assert not any(group["weight_decay"] == 0.1 for group in groups)


def test_QParamGroupBuilder_merges_multiple_patterns_into_one_custom_group():
    model = _TinyModel()
    groups = QParamGroupBuilder(
        ["weight_clip_val"],
        qparam_lr_scale=1.0,
        lr_groups=[(["proj.weight", "proj.bias"], {"lr": 0.2, "weight_decay": 0.0})],
    ).build(model, base_lr=0.01, weight_decay=0.1)

    custom = next(group for group in groups if group.get("lr_group") == "proj.weight|proj.bias")
    assert any(param is model.proj.weight for param in custom["params"])
    assert any(param is model.proj.bias for param in custom["params"])
    assert custom["lr"] == pytest.approx(0.2)
    assert custom["weight_decay"] == 0.0


def test_QParamGroupBuilder_uses_defaults_for_custom_group_when_values_omit_keys():
    model = _TinyModel()
    groups = QParamGroupBuilder(
        ["weight_clip_val"],
        qparam_lr_scale=1.0,
        lr_groups=[(["proj.bias"], {})],
    ).build(model, base_lr=0.01, weight_decay=0.1)

    custom = next(group for group in groups if group.get("lr_group") == "proj.bias")
    assert custom["lr"] == pytest.approx(0.01)
    assert custom["weight_decay"] == 0.0


def test_QParamGroupBuilder_skips_custom_lr_group_when_no_param_matches():
    model = _TinyModel()
    groups = QParamGroupBuilder(
        ["weight_clip_val"],
        qparam_lr_scale=1.0,
        lr_groups=[(["no.such.param"], {"lr": 0.5})],
    ).build(model, base_lr=0.01, weight_decay=0.1)

    assert not any("lr_group" in group for group in groups)


def test_QParamGroupBuilder_skips_frozen_parameters_when_building():
    model = _TinyModel()
    model.proj.weight.requires_grad = False

    groups = QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=1.0).build(
        model,
        base_lr=0.01,
        weight_decay=0.1,
    )

    all_params = [param for group in groups for param in group["params"]]
    assert all(param is not model.proj.weight for param in all_params)


def test_QParamGroupBuilder_raises_when_no_trainable_parameter_exists():
    model = nn.Linear(2, 2)
    for param in model.parameters():
        param.requires_grad = False

    with pytest.raises(SchemaValidateError, match="found no trainable parameters"):
        QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=1.0).build(
            model,
            base_lr=0.01,
            weight_decay=0.1,
        )


def test_QParamGroupBuilder_keeps_weight_groups_when_no_qparam_matches():
    model = nn.Linear(2, 2)

    groups = QParamGroupBuilder(["weight_clip_val"], qparam_lr_scale=1.0).build(
        model,
        base_lr=0.01,
        weight_decay=0.1,
    )

    assert _group_by_tag(groups, "qparam") == []
    assert any(group["params"] for group in groups)
