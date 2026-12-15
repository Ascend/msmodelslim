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

msmodelslim/core/quantization_format/ascendV1_format/format.py 的单元测试。
"""

import io
import json
import os
import shutil
import tempfile
from unittest.mock import patch

import pytest
import torch
from torch import nn

from msmodelslim.core.quantization_algorithm.oscar.interface import OscarInterface
from msmodelslim.core.quantization_algorithm.quant.fa3.interface import FA3QuantAdapterInterface
from msmodelslim.core.quantization_format.ascendV1_format.format import (
    ASCENDV1_DESC_JSON_NAME,
    FLOAT_LABEL,
    AscendV1Format,
)
from msmodelslim.core.quantization_schema.quarot import OnlineRotationWrapper
from msmodelslim.utils.exception import SchemaValidateError


class _FA3Adapter(FA3QuantAdapterInterface):
    def inject_fa3_placeholders(self, root_name, root_module, should_inject):
        return None


_FORMAT_TMP_DIRS = []


@pytest.fixture(autouse=True)
def _cleanup_format_tmp_dirs():
    yield
    for tmp_dir in _FORMAT_TMP_DIRS:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    _FORMAT_TMP_DIRS.clear()


def _make_format(description, store, adapter=None):
    """Build AscendV1Format through its public constructor, patching only the store factory."""
    model_path = tempfile.mkdtemp(prefix="ascendv1_fmt_").replace(os.sep, "/")
    _FORMAT_TMP_DIRS.append(model_path)
    with io.open(os.path.join(model_path, ASCENDV1_DESC_JSON_NAME), "w", encoding="utf-8") as f:
        json.dump(description, f)

    with patch(
        "msmodelslim.core.quantization_format.ascendV1_format.tensor_store.AscendV1TensorStore",
        return_value=store,
    ):
        fmt = AscendV1Format(model_path, device="cpu")
    fmt.bind_adapter(adapter)
    return fmt


# ============================== OSCAR rotation loading ==============================
class _OscarStore:
    def __init__(self, tensors):
        self.tensors = tensors

    def has(self, key):
        return key in self.tensors

    def get(self, key):
        return self.tensors[key]


def _oscar_rot(size: int = 4, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64))[0].to(torch.float32)


def _oscar_loader(tensors: dict) -> AscendV1Format:
    from msmodelslim.core.quantization_algorithm.oscar.common.types import (
        OscarApplication,
        OscarInfo,
        OscarRotation,
    )

    loader = object.__new__(AscendV1Format)
    loader.description = {key: FLOAT_LABEL for key in tensors}
    loader.store = _OscarStore(tensors)
    loader.device = torch.device("cpu")
    loader._adapter = nn.Module()
    attention_name = next(iter(tensors)).rsplit(".", 1)[0]
    refs = {name: nn.Identity() for name in ("q_rot", "k_rot", "v_rot", "o_rot")}
    loader._oscar_plans = {
        attention_name: OscarInfo(
            rotations=(
                OscarRotation(
                    required_modules=(refs["q_rot"],),
                    custom_compute=lambda q, composition: q,
                    applications=tuple(
                        OscarApplication(name, target_module=refs[name], module_path=f"{attention_name}.{name}")
                        for name in refs
                    ),
                ),
            ),
        )
    }
    return loader


def _oscar_model() -> nn.Module:
    model = nn.Module()
    decoder = nn.Module()
    attention = nn.Module()
    attention.add_module("v_proj", nn.Linear(4, 4, bias=False))
    decoder.add_module("attn", attention)
    model.add_module("decoder", decoder)
    return model


def test_install_oscar_modules_builds_online_rotation_wrappers():
    rotation = _oscar_rot()
    loader = _oscar_loader(
        {
            "decoder.attn.q_rot": rotation.T,
            "decoder.attn.k_rot": rotation.T,
            "decoder.attn.v_rot": rotation.T,
            "decoder.attn.o_rot": rotation,
        }
    )
    model = _oscar_model()
    loader._install_oscar_modules(model)
    attention = model.get_submodule("decoder.attn")
    for name in ("q_rot", "k_rot", "v_rot", "o_rot"):
        assert isinstance(attention.get_submodule(name), OnlineRotationWrapper)
    assert not getattr(attention, "_forward_hooks", {})


def test_install_oscar_modules_skips_absent_plan_targets():
    loader = _oscar_loader({"decoder.attn.v_rot": _oscar_rot().T})
    model = _oscar_model()
    loader._install_oscar_modules(model)
    attention = model.get_submodule("decoder.attn")
    assert isinstance(attention.v_rot, OnlineRotationWrapper)
    assert not hasattr(attention, "q_rot")


def test_install_oscar_modules_uses_plan_module_path_not_fixed_suffix():
    from msmodelslim.core.quantization_algorithm.oscar.common.types import (
        OscarApplication,
        OscarInfo,
        OscarRotation,
    )

    rotation = _oscar_rot()
    q_rotate_mount = nn.Identity()
    loader = _oscar_loader({"decoder.attn.q_rotate": rotation.T})
    loader._oscar_plans = {
        "decoder.attn": OscarInfo(
            rotations=(
                OscarRotation(
                    required_modules=(nn.Identity(),),
                    custom_compute=lambda q, composition: q,
                    applications=(
                        OscarApplication(
                            "q",
                            target_module=q_rotate_mount,
                            module_path="decoder.attn.q_rotate",
                        ),
                    ),
                ),
            ),
        )
    }
    model = _oscar_model()
    loader._install_oscar_modules(model)
    attention = model.get_submodule("decoder.attn")
    assert isinstance(attention.q_rotate, OnlineRotationWrapper)
    assert not hasattr(attention, "q_rot")


class _OscarAdapter(_FA3Adapter, OscarInterface):
    def __init__(self, plans=None):
        self.calls = []
        self.plans = plans or {}

    def get_oscar_info(self, model, prefix=""):
        self.calls.append("get_oscar_info")
        return self.plans

    def inject_oscar_placeholders(self, root_name, root_module, should_inject):
        self.calls.append("inject_oscar_placeholders")


def test_apply_oscar_ir_skips_export_without_rotation_tensors():
    """A Qwen3.5 C8 / FA3 / linear-only export must not be forced onto the OSCAR path."""
    adapter = _OscarAdapter()
    fmt = _make_format({"decoder.attn.v_proj.weight": FLOAT_LABEL}, store=_OscarStore({}), adapter=adapter)
    model = _oscar_model()

    fmt._apply_oscar_ir(model)

    assert not adapter.calls
    assert not hasattr(model.get_submodule("decoder.attn"), "q_rot")
    assert fmt._oscar_plans == {}


def test_apply_oscar_ir_runs_when_export_carries_rotation_tensors():
    adapter = _OscarAdapter()
    fmt = _make_format({"decoder.attn.q_rot": FLOAT_LABEL}, store=_OscarStore({}), adapter=adapter)
    model = _oscar_model()

    fmt._apply_oscar_ir(model)

    assert adapter.calls == ["get_oscar_info", "inject_oscar_placeholders"]


def _oscar_plan(application):
    from msmodelslim.core.quantization_algorithm.oscar.common.types import OscarInfo, OscarRotation

    return {
        "decoder.attn": OscarInfo(
            rotations=(
                OscarRotation(
                    required_modules=(nn.Identity(),),
                    custom_compute=lambda q, composition: q,
                    applications=(application,),
                ),
            ),
        )
    }


def test_apply_oscar_ir_rejects_module_path_pointing_at_another_module():
    """A module_path that resolves to a different module would install the wrapper elsewhere."""
    from msmodelslim.core.quantization_algorithm.oscar.common.types import OscarApplication

    plans = _oscar_plan(OscarApplication("q", nn.Identity(), module_path="decoder.attn.v_proj"))
    fmt = _make_format({"decoder.attn.q_rot": FLOAT_LABEL}, store=_OscarStore({}), adapter=_OscarAdapter(plans))

    with pytest.raises(SchemaValidateError, match="not the module the adapter mounted"):
        fmt._apply_oscar_ir(_oscar_model())


def test_apply_oscar_ir_reports_planned_rotations_absent_from_the_export(caplog):
    """A folded rotation is skipped, but the skip must be visible in the log."""
    from msmodelslim.core.quantization_algorithm.oscar.common.types import OscarApplication

    plans = _oscar_plan(OscarApplication("q", nn.Identity(), module_path="decoder.attn.missing_rot"))
    fmt = _make_format({"decoder.attn.q_rot": FLOAT_LABEL}, store=_OscarStore({}), adapter=_OscarAdapter(plans))

    with caplog.at_level("INFO"):
        fmt._apply_oscar_ir(_oscar_model())

    assert "not in the export" in caplog.text
