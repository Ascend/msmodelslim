"""OSCAR plan/observer/executor tests."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from msmodelslim.core.quantization_algorithm.oscar.attention.processor import AttentionOscarProcessor
from msmodelslim.core.quantization_algorithm.oscar.common.observer import ActivationObserver
from msmodelslim.core.quantization_algorithm.oscar.interface import OscarInterface
from msmodelslim.core.quantization_algorithm.oscar.common.types import (
    OscarApplication,
    OscarInfo,
    OscarRotation,
)
from msmodelslim.core.quantization_algorithm.oscar.processor import OscarProcessor, OscarProcessorConfig
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


def _rot(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(8, 8, generator=generator, dtype=torch.float64))[0].to(torch.float32)


def _model():
    attention = nn.Module()
    attention.q_proj = nn.Linear(8, 8, bias=False)
    attention.k_proj = nn.Linear(8, 8, bias=False)
    attention.v_proj = nn.Linear(8, 8, bias=False)
    for target in ("q_rot", "k_rot", "v_rot", "o_rot"):
        attention.add_module(target, nn.Identity())
    layer = nn.Module()
    layer.add_module("attn", attention)
    model = nn.Module()
    model.add_module("layer", layer)
    return model, attention


def _config(attention, full_name="layer.attn"):
    return OscarInfo(
        rotations=(
            OscarRotation(
                required_modules=(attention.q_rot,),
                custom_compute=lambda q, composition: _rot(),
                applications=(
                    OscarApplication("q", attention.q_rot, module_path="layer.attn.q_rot"),
                    OscarApplication("k", attention.k_rot, module_path="layer.attn.k_rot"),
                ),
            ),
            OscarRotation(
                required_modules=(attention.q_rot, attention.k_rot, attention.v_rot),
                custom_compute=lambda q, k, v, composition: _rot(seed=1),
                applications=(
                    OscarApplication("v", attention.v_rot, module_path="layer.attn.v_rot"),
                    OscarApplication("o", attention.o_rot, transpose=True, module_path="layer.attn.o_rot"),
                ),
            ),
        ),
    )


class _Adapter(OscarInterface):
    def inject_oscar_placeholders(self, root_name, root_module, should_inject):
        return None

    def get_oscar_info(self, model, prefix=""):
        return {"layer.attn": _config(model.get_submodule("attn"))}

    def prepare_fold(self, model, layer_name, rotations, config):
        return None


def test_plan_validates_rotation_and_targets():
    with pytest.raises(ValueError, match="no required modules"):
        OscarRotation(required_modules=(), custom_compute=lambda q, composition: q, applications=())
    with pytest.raises(ValueError, match="no applications"):
        OscarRotation(required_modules=(nn.Identity(),), custom_compute=lambda q, composition: q, applications=())


def test_application_requires_module_path_when_installed_online():
    """An application that is installed at runtime must name its export path."""
    with pytest.raises(SchemaValidateError, match="module_path"):
        OscarApplication("q", nn.Identity())


def test_application_accepts_folded_target_without_module_path():
    """A folded application only needs the module it is baked into."""
    application = OscarApplication("v", nn.Identity(), fold_target=nn.Linear(4, 4))
    assert application.module_path == ""


def test_observer_collects_named_activations_with_budget():
    observer = ActivationObserver({"q", "k"}, max_tokens=6)
    observer(q=torch.randn(2, 2, 4, 8), k=torch.randn(2, 2, 4, 8))
    observed = observer.finish()
    assert observed["q"].shape[0] == 6
    assert observed["k"].shape[0] == 6


def test_processor_computes_and_installs_plan_targets():
    model, attention = _model()
    adapter = _Adapter()
    processor = OscarProcessor(model, OscarProcessorConfig(), adapter)
    request = SimpleNamespace(name="layer", module=model.get_submodule("layer"))

    processor.preprocess(request)
    assert isinstance(attention.q_rot, nn.Identity)
    for name in ("q_rot", "k_rot", "v_rot"):
        attention.get_submodule(name)(torch.randn(1, 2, 4, 8))
    processor.postprocess(request)

    from msmodelslim.core.quantization_schema.quarot import OnlineRotationWrapper

    for name in ("q_rot", "k_rot", "v_rot", "o_rot"):
        assert isinstance(attention.get_submodule(name), OnlineRotationWrapper)


def test_processor_filters_include_exclude():
    model, _attention = _model()
    adapter = _Adapter()
    processor = OscarProcessor(model, OscarProcessorConfig(include=["other.*"]), adapter)
    request = SimpleNamespace(name="layer", module=model.get_submodule("layer"))
    processor.preprocess(request)
    assert next(iter(processor.handlers.values()))._configs == {}


def test_post_run_rejects_zero_fitted():
    processor = AttentionOscarProcessor(nn.Module(), _Adapter(), ConfigSet(["*"]), ConfigSet([]))
    processor._seen = 1
    with pytest.raises(UnsupportedError, match="fitted 0 rotations"):
        processor.post_run()


def test_processor_folds_with_probes():
    model, attention = _model()
    before = attention.v_proj.weight.detach().clone()
    adapter = _Adapter()
    adapter.get_oscar_info = lambda model, prefix="": {
        "layer.attn": OscarInfo(
            rotations=(
                OscarRotation(
                    required_modules=(attention.v_rot,),
                    custom_compute=lambda v, composition: _rot(),
                    applications=(OscarApplication("v", target_module=attention.v_rot, fold_target=attention.v_proj),),
                ),
            ),
        )
    }
    processor = OscarProcessor(model, OscarProcessorConfig(), adapter)
    request = SimpleNamespace(name="layer", module=model.get_submodule("layer"))
    processor.preprocess(request)
    for name in ("q_rot", "k_rot", "v_rot"):
        attention.get_submodule(name)(torch.randn(1, 2, 4, 8))
    processor.postprocess(request)
    assert not torch.allclose(before, attention.v_proj.weight)
