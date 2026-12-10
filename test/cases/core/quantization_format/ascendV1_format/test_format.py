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
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from msmodelslim.core import quantization_schema as qir
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.quant.fa3.processor import FA3QuantProcessor, FA3QuantProcessorConfig
from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1 import AscendV1Config, AscendV1Saver
from msmodelslim.core.quantization_format.ascendV1_format.decoder import _parse_fa_quant_type
from msmodelslim.core.quantization_format.ascendV1_format.format import (
    ASCENDV1_DESC_JSON_NAME,
    ASCENDV1_SAFETENSORS_NAME,
    AscendV1Format,
)
from msmodelslim.core.quantization_format.ascendV1_format.tensor_store import AscendV1TensorStore
from msmodelslim.core.quantization_schema.api import fake_quantize
from msmodelslim.core.quantization_schema.attention import FakeQuantCacheINT8PerChannel
from msmodelslim.core.quantization_algorithm.quant.fa3.processor import FA3QuantPlaceHolder
from msmodelslim.core.quantization_schema.const import (
    fp4_e2m1_per_block_sym,
    fp8_e4m3_per_head_sym,
    fp8_e4m3_per_token_sym,
    hif8_per_head_sym,
    hif8_per_tensor_sym,
    hif4_per_block_sym,
    int8_per_channel_sym,
    int8_per_group_sym,
    int8_per_head_sym,
    int8_per_token_sym,
)
from msmodelslim.core.quantization_schema.activation import INT8FakeQuantActivationPerHead
from msmodelslim.core.quantization_schema.qal import QDType, QParam, QStorage
from msmodelslim.core.quantization_schema.w8a8_dynamic import (
    W8A8DynamicPerChannelFakeQuantLinear,
    W8A8DynamicPerGroupFakeQuantLinear,
)
from msmodelslim.core.quantization_schema.w8a8_mx_dynamic import W8A8MXDynamicPerBlockFakeQuantLinear
from msmodelslim.core.quantization_schema.w8a8_static import W8A8StaticFakeQuantLinear
from msmodelslim.model.base import BaseModelAdapter
from msmodelslim.core.quantization_algorithm.quant.fa3.interface import FA3QuantAdapterInterface
from msmodelslim.model import IModel
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError


class _FA3Adapter(FA3QuantAdapterInterface):
    def inject_fa3_placeholders(self, root_name, root_module, should_inject):
        return None


class _TwoLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)
        self.head = nn.Linear(3, 2)


class _Layers(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_TwoLinear(), _TwoLinear()])


class _Attn(nn.Module):
    def __init__(self, dim=4):
        super().__init__()
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.fa_q = nn.Identity()
        self.fa_k = nn.Identity()
        self.fa_v = nn.Identity()


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attn()


class _Blocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block()])


class _DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3, 2)


def _f32_bits(value):
    return torch.tensor([value]).view(torch.int32).to(torch.int64)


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


def _fill_w8a8(store, prefix, weight_shape=(2, 3), deq=2.0, input_scale=1.0):
    store.put_shape(f"{prefix}.weight", weight_shape)
    store.put_shape(f"{prefix}.input_scale", (1,))
    store.put_shape(f"{prefix}.input_offset", (1,))
    store.put_shape(f"{prefix}.deq_scale", (weight_shape[0],))
    store.put(
        f"{prefix}.weight", torch.arange(weight_shape[0] * weight_shape[1], dtype=torch.int8).reshape(weight_shape)
    )
    store.put(f"{prefix}.input_scale", torch.tensor([input_scale]))
    store.put(f"{prefix}.input_offset", torch.tensor([0.0]))
    bits = _f32_bits(deq)
    store.put(f"{prefix}.deq_scale", bits.repeat(weight_shape[0]))
    return store


def _make_dynamic_linear(group_size):
    activation = QParam(int8_per_token_sym)
    weights = QStorage(QDType.INT8, torch.ones((2, 64), dtype=torch.int8))
    if group_size == 0:
        scales = QParam(int8_per_channel_sym, {"scale": torch.ones(2)})
        return W8A8DynamicPerChannelFakeQuantLinear(activation, scales, weights, None)
    scale = torch.arange(1, 2 * (64 // group_size) + 1, dtype=torch.float32).reshape(2, -1)
    scales = QParam(int8_per_group_sym, {"group_size": group_size, "scale": scale, "offset": torch.zeros_like(scale)})
    return W8A8DynamicPerGroupFakeQuantLinear(activation, scales, weights, None)


class TestAscendV1FormatInit:
    """对应 AscendV1Format 构造与 _load_description。"""

    def test_init_raises_when_description_missing(self, tmp_path):
        with pytest.raises(SchemaValidateError):
            AscendV1Format(str(tmp_path))

    def test_init_raises_when_description_not_object(self, tmp_path):
        (tmp_path / ASCENDV1_DESC_JSON_NAME).write_text(json.dumps([1, 2]), encoding="utf-8")

        with pytest.raises(SchemaValidateError):
            AscendV1Format(str(tmp_path))

    def test_init_reads_description_and_store_when_export_valid(self, tmp_path):
        save_file({"w": torch.zeros(2)}, str(tmp_path / ASCENDV1_SAFETENSORS_NAME))
        (tmp_path / ASCENDV1_DESC_JSON_NAME).write_text(json.dumps({"version": "1", "group_size": 0}), encoding="utf-8")

        fmt = AscendV1Format(str(tmp_path), device="cpu")

        assert fmt.model_path == str(tmp_path)
        assert fmt.description["version"] == "1"
        assert fmt.group_size == 0


class TestApplyLinearIrAndHydrate:
    """对应 apply_ir/hydrate 的 Linear + FLOAT 主流程。"""

    @pytest.mark.parametrize("bad_size", [None, -1, 32.0, True, "32", "FLOAT"])
    def test_load_rejects_invalid_group_size_on_described_linear(self, fake_store_cls, bad_size):
        with pytest.raises(SchemaValidateError, match="non-negative integer group size"):
            _make_format({"fc.weight": "W8A8_DYNAMIC", "fc.group_size": bad_size}, fake_store_cls())

    @pytest.mark.parametrize("with_tensor", [False, True])
    def test_missing_group_size_rejected_for_dynamic_layer_in_mixed_export(self, fake_store_cls, with_tensor):
        description = {
            "fc.weight": "W8A8_DYNAMIC",
            "other.weight": "W8A8_DYNAMIC",
            "other.group_size": 32,
            "group_size": 0,
        }
        store = fake_store_cls()
        grouped_linear = _make_dynamic_linear(64)
        store.put("fc.weight", grouped_linear.weight)
        store.put("fc.weight_scale", grouped_linear.weight_scale)
        if with_tensor:
            description["fc.group_size"] = "FLOAT"
            store.put("fc.group_size", torch.tensor([7.0]))

        model = nn.ModuleDict({"fc": nn.Linear(64, 2, bias=False)})
        fmt = _make_format(description, store)
        error = r"Missing 'fc\.group_size' for a Linear in a mixed group size export"
        with pytest.raises(SchemaValidateError, match=error):
            fmt.apply_ir(model)

        # A prepared IR shell can also be hydrated directly.
        model.fc = grouped_linear
        with pytest.raises(SchemaValidateError, match=error):
            fmt.hydrate(model)

    @pytest.mark.parametrize("groupsize_tensor", ["absent", "present", "missing"])
    def test_legacy_group_size_fallback(self, tmp_path, groupsize_tensor):
        tensors = {"fc.weight": torch.ones((2, 64), dtype=torch.int8), "fc.weight_scale": torch.ones((2, 1))}
        description = {"fc.weight": "W8A8_DYNAMIC", "group_size": 64, "unused.group_size": None}
        description["metadata"] = {"weight_group_sizes": {"fc": 32}}
        if groupsize_tensor != "absent":
            description["fc.group_size"] = "FLOAT"
        if groupsize_tensor == "present":
            tensors["fc.group_size"] = torch.tensor([7.0])
        save_file(tensors, str(tmp_path / ASCENDV1_SAFETENSORS_NAME))
        (tmp_path / ASCENDV1_DESC_JSON_NAME).write_text(json.dumps(description), encoding="utf-8")
        model = nn.ModuleDict({"fc": nn.Linear(64, 2, bias=False)})
        if groupsize_tensor == "missing":
            with pytest.raises(SchemaValidateError, match=r"Missing tensor 'fc\.group_size' in safetensors"):
                AscendV1Format(str(tmp_path))
            return
        fmt = AscendV1Format(str(tmp_path))
        fmt.apply_ir(model)
        fmt.hydrate(model)
        assert model.fc.group_size == 64
        torch.testing.assert_close(model.fc.weight, tensors["fc.weight"])
        if groupsize_tensor == "present":
            float_model = nn.ModuleDict({"fc": nn.Module()})
            float_model.fc.register_buffer("group_size", torch.zeros(1))
            fmt.hydrate(float_model)
            torch.testing.assert_close(float_model.fc.group_size, tensors["fc.group_size"])

    @pytest.mark.parametrize("fields", [{}, {"other.group_size": 32}])
    def test_apply_ir_replaces_only_described_linear(self, fake_store_cls, fields):
        store = _fill_w8a8(fake_store_cls(), "fc")
        fmt = _make_format({"fc.weight": "W8A8", **fields}, store)
        model = _TwoLinear()

        fmt.apply_ir(model)

        assert isinstance(model.fc, W8A8StaticFakeQuantLinear)
        assert isinstance(model.head, nn.Linear)  # 未描述，保持不变
        assert model.fc.weight.device.type == "meta"

    @pytest.mark.parametrize("size", [0, 64])
    def test_uniform_group_size_roundtrip_uses_only_header(self, tmp_path, size):
        source = nn.ModuleDict({"fc": _make_dynamic_linear(size)})
        config = AscendV1Config(save_directory=str(tmp_path), part_file_size=0)
        AscendV1Saver(source, config, Mock(spec=IModel, model_path=str(tmp_path))).post_run()

        fmt = AscendV1Format(str(tmp_path))
        assert fmt.group_size == size
        assert not any(key.endswith(".group_size") for key in fmt.description)
        model = nn.ModuleDict({"fc": nn.Linear(64, 2, bias=False)})
        fmt.apply_ir(model)
        fmt.hydrate(model)
        assert isinstance(model.fc, type(source.fc))
        if size:
            assert model.fc.group_size == size
        torch.testing.assert_close(model.fc.weight, source.fc.weight)

    @pytest.mark.parametrize("layout", ["current", "missing_fixed_size", "previous_field"])
    def test_module_group_sizes_roundtrip_each_grouped_layer(self, tmp_path, layout):
        source = nn.ModuleDict()
        source.mx = W8A8MXDynamicPerBlockFakeQuantLinear.from_deploy_state_dict(
            {
                "weight": torch.ones((2, 64), dtype=torch.float8_e4m3fn),
                "weight_scale": torch.zeros((2, 2, 1)),
                "weight_offset": torch.zeros((2, 2, 1)),
            }
        )
        source.vision = nn.ModuleDict({"proj": _make_dynamic_linear(32)})
        source.expert = nn.ModuleDict({"proj": _make_dynamic_linear(64)})
        source.per_channel = _make_dynamic_linear(0)
        adapter = Mock(spec=IModel, model_path=str(tmp_path))
        config = AscendV1Config(save_directory=str(tmp_path), part_file_size=0)
        AscendV1Saver(source, config, adapter).post_run()

        path = tmp_path / ASCENDV1_DESC_JSON_NAME
        description = json.loads(path.read_text(encoding="utf-8"))
        expected = {"mx": 32, "vision.proj": 32, "expert.proj": 64, "per_channel": 0}
        flat_fields = {key: value for key, value in description.items() if key.endswith(".group_size")}
        expected_fields = {f"{name}.group_size": size for name, size in expected.items()}
        assert flat_fields == expected_fields
        keys = list(description)
        assert keys.index("expert.proj.group_size") == keys.index("expert.proj.weight_offset") + 1
        assert keys.index("vision.proj.group_size") == keys.index("vision.proj.weight_offset") + 1
        if layout == "missing_fixed_size":
            del description["mx.group_size"]
        elif layout == "previous_field":
            for name in expected:
                description[f"{name}.groupsize"] = description.pop(f"{name}.group_size")
        if layout != "current":
            path.write_text(json.dumps(description), encoding="utf-8")

        fmt = AscendV1Format(str(tmp_path))
        assert fmt.group_size == 64
        model = nn.ModuleDict({name: nn.Linear(64, 2, bias=False) for name in ("mx", "per_channel")})
        for branch in ("vision", "expert"):
            model[branch] = nn.ModuleDict({"proj": nn.Linear(64, 2, bias=False)})
        fmt.apply_ir(model)
        fmt.hydrate(model)
        assert model.mx.group_size == 32
        assert isinstance(model.per_channel, W8A8DynamicPerChannelFakeQuantLinear)
        x = torch.arange(64, dtype=torch.float32).unsqueeze(0)
        for branch in ("vision", "expert"):
            assert model[branch].proj.group_size == source[branch].proj.group_size
            torch.testing.assert_close(model[branch].proj(x), source[branch].proj(x), rtol=0, atol=0)

    def test_apply_ir_skips_float_and_unlisted(self, fake_store_cls):
        store = _fill_w8a8(fake_store_cls(), "fc")
        fmt = _make_format({"fc.weight": "FLOAT"}, store)
        model = _TwoLinear()

        fmt.apply_ir(model)

        assert isinstance(model.fc, nn.Linear)
        assert isinstance(model.head, nn.Linear)

    def test_hydrate_loads_w8a8_and_float_weights_when_full_scope(self, fake_store_cls):
        store = _fill_w8a8(fake_store_cls(), "fc", deq=2.0)
        store.put_shape("head.weight", (2, 3))
        store.put("head.weight", torch.full((2, 3), 5.0))
        fmt = _make_format({"fc.weight": "W8A8", "head.weight": "FLOAT"}, store)
        model = _TwoLinear()
        fmt.apply_ir(model)

        fmt.hydrate(model)

        assert isinstance(model.fc, W8A8StaticFakeQuantLinear)
        assert model.fc.weight.device.type == "cpu"
        assert torch.equal(model.fc.weight.data, torch.arange(6, dtype=torch.int8).reshape(2, 3))
        assert model.fc.weight_scale.tolist() == [2.0, 2.0]  # deq 2.0 / input_scale 1.0
        assert model.fc.bias is None
        assert torch.equal(model.head.weight.data, torch.full((2, 3), 5.0))

    def test_hydrate_respects_prefix_scope(self, fake_store_cls):
        store = fake_store_cls()
        for i in (0, 1):
            _fill_w8a8(store, f"layers.{i}.fc", deq=2.0)
        fmt = _make_format(
            {f"layers.{i}.fc.weight": "W8A8" for i in (0, 1)},
            store,
        )
        model = _Layers()
        fmt.apply_ir(model)
        fmt.hydrate(model, prefix="layers.0")

        assert model.layers[0].fc.weight.device.type == "cpu"
        assert model.layers[1].fc.weight.device.type == "meta"

    def test_hydrate_skips_prefixes_when_given(self, fake_store_cls):
        store = fake_store_cls()
        for i in (0, 1):
            _fill_w8a8(store, f"layers.{i}.fc", deq=2.0)
        fmt = _make_format(
            {f"layers.{i}.fc.weight": "W8A8" for i in (0, 1)},
            store,
        )
        model = _Layers()
        fmt.apply_ir(model)
        fmt.hydrate(model, skip_prefixes={"layers.1"})

        assert model.layers[0].fc.weight.device.type == "cpu"
        assert model.layers[1].fc.weight.device.type == "meta"

    def test_hydrate_raises_when_float_weight_missing_in_store(self, fake_store_cls):
        fmt = _make_format({"fc.weight": "FLOAT"}, fake_store_cls())
        model = _TwoLinear()

        with pytest.raises(SchemaValidateError):
            fmt.hydrate(model)

    def test_copy_float_keys_raises_when_shape_mismatch(self, fake_store_cls):
        store = fake_store_cls()
        store.put("head.weight", torch.zeros(2, 9))
        fmt = _make_format({"head.weight": "FLOAT"}, store)
        model = _TwoLinear()

        with pytest.raises(SchemaValidateError):
            fmt._copy_float_keys(model, ["head.weight"])

    def test_materialize_runtime_tensors_empty_meta_leaf_when_full_scope(self, fake_store_cls):
        fmt = _make_format({}, fake_store_cls())
        leaf = nn.Module()
        leaf.register_buffer("x", torch.empty(2, device="meta"))

        fmt._materialize_runtime_tensors(leaf)

        assert leaf.x.device.type == "cpu"


class TestFa3AndKvCacheFlow:
    """对应 FA3 / KV-cache 的 apply_ir + hydrate 主流程。"""

    @staticmethod
    def _attn_store(fake_store_cls):
        store = fake_store_cls()
        for branch in ("fa_q", "fa_k", "fa_v"):
            store.put_shape(f"layers.0.attn.{branch}.scale", (4, 1))
            store.put(f"layers.0.attn.{branch}.scale", torch.ones(4))
        for proj in ("k_proj", "v_proj"):
            store.put_shape(f"layers.0.attn.{proj}.kv_cache_scale", (2, 1))
            store.put_shape(f"layers.0.attn.{proj}.kv_cache_offset", (2, 1))
            store.put(f"layers.0.attn.{proj}.kv_cache_scale", torch.ones(2, 1) * 3.0)
            store.put(f"layers.0.attn.{proj}.kv_cache_offset", torch.ones(2, 1) * -1.0)
        return store

    @staticmethod
    def _fa3_description():
        return {
            "layers.0.attn.quant_type": "INT8",
            "layers.0.attn.fa_q.scale": "FAQuant",
            "layers.0.attn.fa_k.scale": "FAQuant",
            "layers.0.attn.fa_v.scale": "FAQuant",
            "kv_cache_type": "C8",
        }

    @pytest.mark.parametrize("branches", ["k", "v", "kv"])
    def test_c8_export_reloads_only_selected_branches_when_layer_descriptor_is_present(self, tmp_path, branches):
        """场景：导出的 INT8 C8 产物带有一个或两个分支的逐层描述。
        预期：仅恢复存在的分支，并保持给定 scale 下的量化结果。
        """
        source_model = _Blocks()
        source_attn = source_model.layers[0].attn
        scales = {"k": 2.0, "v": 3.0}
        for branch in branches:
            cache_params = QParam(
                int8_per_channel_sym, ext={"scale": torch.tensor([scales[branch]]), "offset": torch.zeros(1)}
            )
            name = {"k": "key_states_quantizer", "v": "value_states_quantizer"}[branch]
            source_attn.add_module(name, FakeQuantCacheINT8PerChannel(cache_params))
        model_path, output = tmp_path / "source", tmp_path / "export"
        model_path.mkdir()
        output.mkdir()
        saver = AscendV1Saver(
            source_model,
            AscendV1Config(save_directory=str(output), part_file_size=0),
            BaseModelAdapter("C8Toy", model_path),
        )
        saver.postprocess(BatchProcessRequest(name="", module=source_model))
        saver.post_run()

        fmt = AscendV1Format(str(output))
        assert fmt.description["layers.0.attn.quant_type"] == f"{branches.upper()}_INT8_PER_CHANNEL"
        fmt.bind_adapter(_FA3Adapter())
        restored = _Blocks()
        fmt.apply_ir(restored)
        fmt.hydrate(restored)
        attn = restored.layers[0].attn
        x = torch.tensor([[[[1.25, -3.25]]]])
        for branch in "kv":
            ir = getattr(attn, f"fa_{branch}")
            if branch in branches:
                assert isinstance(ir, FakeQuantCacheINT8PerChannel)
                torch.testing.assert_close(ir(x), (x / scales[branch]).round() * scales[branch])
            else:
                assert isinstance(ir, nn.Identity)
        assert isinstance(attn.fa_q, nn.Identity)

    def test_saver_rejects_conflicting_descriptors_when_fa3_and_kv_share_layer(self, tmp_path):
        """场景：同一注意力层同时产生 FA3 和 KV Cache 描述。
        预期：保存器拒绝导出冲突描述。
        """
        model = _Blocks()
        attn = model.layers[0].attn
        attn.fa_q = qir.AutoFakeQuantActivation.create(QParam(int8_per_token_sym))
        attn.key_states_quantizer = FakeQuantCacheINT8PerChannel(
            QParam(int8_per_channel_sym, ext={"scale": torch.ones(1), "offset": torch.zeros(1)})
        )
        source, output = tmp_path / "source", tmp_path / "export"
        source.mkdir()
        output.mkdir()
        saver = AscendV1Saver(
            model,
            AscendV1Config(save_directory=str(output), part_file_size=0),
            BaseModelAdapter("AttentionToy", source),
        )
        saver.postprocess(BatchProcessRequest(name="", module=model))
        with pytest.raises(SchemaValidateError, match="same layer.*layers.0.attn"):
            saver.post_run()
        assert not (output / ASCENDV1_DESC_JSON_NAME).exists()

    def test_apply_ir_inserts_activation_and_kv_cache_modules(self, fake_store_cls):
        fmt = _make_format(self._fa3_description(), self._attn_store(fake_store_cls), _FA3Adapter())
        model = _Blocks()

        fmt.apply_ir(model)

        attn = model.layers[0].attn
        assert isinstance(attn.fa_q, INT8FakeQuantActivationPerHead)
        assert isinstance(attn.fa_k, FakeQuantCacheINT8PerChannel)
        assert isinstance(attn.fa_v, FakeQuantCacheINT8PerChannel)

    def test_hydrate_binds_activation_and_kv_cache_params(self, fake_store_cls):
        fmt = _make_format(self._fa3_description(), self._attn_store(fake_store_cls), _FA3Adapter())
        model = _Blocks()
        fmt.apply_ir(model)

        fmt.hydrate(model)

        attn = model.layers[0].attn
        assert attn.fa_q.input_scale.device.type == "cpu"
        assert attn.fa_q.input_scale.tolist() == [1.0] * 4
        assert attn.fa_k.kv_cache_scale.device.type == "cpu"
        assert attn.fa_k.kv_cache_scale.tolist() == [[3.0], [3.0]]
        assert attn.fa_k.kv_cache_offset.tolist() == [[-1.0], [-1.0]]

    def test_apply_ir_raises_when_fa_targets_without_fa3_adapter(self, fake_store_cls):
        fmt = _make_format(self._fa3_description(), self._attn_store(fake_store_cls), None)
        with pytest.raises(UnsupportedError):
            fmt.apply_ir(_Blocks())

    def test_apply_kv_cache_raises_when_c8_without_fa3_adapter(self, fake_store_cls):
        fmt = _make_format({"kv_cache_type": "C8"}, fake_store_cls(), None)
        with pytest.raises(UnsupportedError):
            fmt.apply_ir(_Blocks())

    def test_apply_kv_cache_noop_when_type_not_c8(self, fake_store_cls):
        fmt = _make_format({"kv_cache_type": "F8"}, fake_store_cls(), _FA3Adapter())
        model = _Blocks()

        fmt.apply_ir(model)

        assert isinstance(model.layers[0].attn.fa_k, nn.Identity)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "kv_scheme, descriptor",
        [(fp4_e2m1_per_block_sym, "FP4_E2M1_PER_BLOCK_DYNAMIC"), (hif4_per_block_sym, "HIF4_DYNAMIC")],
    )
    def test_c4a8_exports_static_q_scale_when_kv_uses_dynamic_blocks(self, tmp_path, dtype, kv_scheme, descriptor):
        """场景：对 Q 做静态 FP8 校准，K/V 使用 FP4 或 HiF4 动态分块。
        预期：校准和伪量化数值正确，导出包含 Q 的 scale 与 offset。
        """
        model = _Blocks()
        attn = model.layers[0].attn
        for branch in ("fa_q", "fa_k", "fa_v"):
            attn.set_submodule(branch, FA3QuantPlaceHolder())
        q = dict(dtype="fp8_e4m3", scope="per_tensor", symmetric=True, method="minmax")
        kv = dict(dtype=kv_scheme.dtype, scope="per_block", symmetric=True, method="minmax")
        config = FA3QuantProcessorConfig(details={"fa_q": q, "fa_k": kv, "fa_v": kv})
        adapter = _FA3Adapter()
        processor = FA3QuantProcessor(model, config, adapter)
        request = BatchProcessRequest(name="layers.0.attn", module=attn)
        assert not processor.is_data_free()
        processor.preprocess(request)
        attn.fa_q(torch.tensor([112.0, -448.0], dtype=dtype).reshape(1, 2, 1, 1))
        attn.fa_q(torch.tensor([224.0, 336.0], dtype=dtype).reshape(1, 2, 1, 1))
        assert isinstance(attn.fa_k, FA3QuantPlaceHolder)
        assert isinstance(attn.fa_v, FA3QuantPlaceHolder)
        processor.postprocess(request)
        torch.testing.assert_close(attn.fa_q.input_scale, torch.ones(1, dtype=attn.fa_q.input_scale.dtype))

        q_input = torch.zeros(1, 1, 1, 35, dtype=dtype)
        q_input[..., :2] = torch.tensor([512.0, -512.0], dtype=dtype)
        k_input = torch.zeros(1, 1, 2, 35, dtype=dtype)
        indices = [0, 1, 32, 33]
        token_multiplier = k_input.new_tensor([1.0, 2.0]).reshape(1, 1, 2, 1)
        k_input[..., indices] = k_input.new_tensor([1.5, -6.0, 0.25, 3.0]) * token_multiplier
        v_input = -k_input

        if kv_scheme == fp4_e2m1_per_block_sym:
            block_size = 32
            block_maxima = [6.0, 3.0]
            scale_key = "scale"
            block_scales = [1.0, 0.5]
            # E2M1 codes (1.5, -6, 0.5, 6) at the two block scales.
            dequantized = [1.5, -6.0, 0.25, 3.0]
        else:
            block_size = 64
            block_maxima = [6.0]
            scale_key = "weight_scale_factor"
            block_scales = [0.875]
            # The shared scale is 0.875. The local shifts give effective scales of 3.5 and 1.75.
            # HiF4 codes (0.5, -1.75, 0.25, 1.75) give the expected dequantized values.
            dequantized = [1.75, -6.125, 0.4375, 3.0625]

        q_out = attn.fa_q(q_input)
        with patch(f"{type(attn.fa_k).__module__}.fake_quantize", wraps=fake_quantize) as quantize:
            k_out, v_out = attn.fa_k(k_input), attn.fa_v(v_input)
        assert quantize.call_count == 2
        for module, call in zip((attn.fa_k, attn.fa_v), quantize.call_args_list):
            assert module.block_size == block_size
            _, maxima = module.x_minmax_block_observer.get_min_max()
            scale = call.args[1].ext[scale_key]
            # One row per token. A head dimension of 35 spans two FP4 blocks or one HiF4 block.
            assert scale.shape == maxima.shape
            torch.testing.assert_close(
                maxima.reshape(2, -1), maxima.new_tensor([block_maxima, [2 * m for m in block_maxima]])
            )
            torch.testing.assert_close(
                scale.reshape(2, -1), scale.new_tensor([block_scales, [2 * s for s in block_scales]])
            )

        expected_k = torch.zeros_like(k_input)
        expected_k[..., indices] = expected_k.new_tensor(dequantized) * token_multiplier
        torch.testing.assert_close(q_out, q_input.clamp(-448, 448))
        torch.testing.assert_close(k_out, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(v_out, -expected_k, rtol=0, atol=0)
        attn_out = scaled_dot_product_attention(q_out, k_out, v_out)
        assert attn_out.dtype == dtype

        source = tmp_path / "source"
        source.mkdir()
        output = tmp_path / "export"
        output.mkdir()
        save_adapter = BaseModelAdapter("FA3C4A8Toy", source)
        saver = AscendV1Saver(model, AscendV1Config(save_directory=str(output), part_file_size=0), save_adapter)
        saver.postprocess(BatchProcessRequest(name="", module=model))
        saver.post_run()

        store = AscendV1TensorStore(str(output))
        with (output / ASCENDV1_DESC_JSON_NAME).open(encoding="utf-8") as stream:
            description = json.load(stream)
        prefix = "layers.0.attn"
        assert description["fa_quant_type"] == "FAQuant"
        assert store.has(f"{prefix}.fa_q.scale")
        assert description[f"{prefix}.quant_type"] == f"Q_FP8_PER_TENSOR_KV_{descriptor}"
        assert description[f"{prefix}.fa_q.scale"] == "FAQuant"
        assert store.get_shape(f"{prefix}.fa_q.scale") == (1,)
        offset_key = f"{prefix}.fa_q.offset"
        assert description[offset_key] == "FAQuant"
        torch.testing.assert_close(store.get(offset_key), torch.zeros(1))
        for branch in ("fa_k", "fa_v"):
            assert not store.has(f"{prefix}.{branch}.scale")
            assert not store.has(f"{prefix}.{branch}.offset")


class TestHelpers:
    """对应 layer_quant_type / decoder_prefixes / hydrate 内部判定。"""

    def test_layer_quant_type_returns_float_without_label_check(self, fake_store_cls):
        fmt = _make_format({"fc.weight": "FLOAT"}, fake_store_cls())

        assert fmt.layer_quant_type("fc") == "FLOAT"

    def test_layer_quant_type_raises_when_key_absent(self, fake_store_cls):
        fmt = _make_format({}, fake_store_cls())

        with pytest.raises(SchemaValidateError):
            fmt.layer_quant_type("fc")

    def test_layer_quant_type_raises_when_label_unsupported(self, fake_store_cls):
        fmt = _make_format({"fc.weight": "W4A8"}, fake_store_cls())

        with pytest.raises(UnsupportedError):
            fmt.layer_quant_type("fc")

    def test_decoder_prefixes_returns_decoder_layer_names(self, fake_store_cls):
        fmt = _make_format({}, fake_store_cls())
        model = nn.Module()
        model.decoder_layer = _DecoderLayer()
        model.other = nn.Linear(3, 2)

        assert fmt.decoder_prefixes(model) == {"decoder_layer"}

    def test_hydrate_skips_activation_with_unknown_scheme(self, fake_store_cls):
        fmt = _make_format({}, fake_store_cls())
        model = nn.Module()
        module = INT8FakeQuantActivationPerHead(
            QParam(scheme=int8_per_head_sym, ext={"scale": torch.empty(4, device="meta")})
        )
        module.x_q_scheme = int8_per_channel_sym  # 不属于 _FA3_SCHEMES
        model.quantizer = module

        assert fmt.hydrate(model) is None  # hydrate 无返回值；关键是跳过不抛错


class TestUnsupportedLinearLabel:
    """AscendV1Format 对未注册 linear label 应 fail-closed。"""

    def test_apply_ir_raises_when_export_contains_unsupported_linear_label(self, tmp_path):
        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 3)

        tensors = {
            "proj.weight": torch.tensor([[-2, 1, 0, 3], [4, -1, 2, 0], [1, 1, 1, 1]], dtype=torch.int8),
            "proj.weight_scale": torch.tensor([[0.1], [0.2], [0.3]], dtype=torch.float32),
            "proj.weight_offset": torch.zeros(3, 1, dtype=torch.float32),
        }
        save_file(tensors, str(tmp_path / ASCENDV1_SAFETENSORS_NAME))
        description = {
            "proj.weight": "W4A16",
            "proj.weight_scale": "W4A16",
            "proj.weight_offset": "W4A16",
        }
        (tmp_path / ASCENDV1_DESC_JSON_NAME).write_text(json.dumps(description), encoding="utf-8")
        fmt = AscendV1Format(str(tmp_path))

        with pytest.raises(UnsupportedError, match="W4A16"):
            fmt.apply_ir(_Model())


class _HiF8ToyModel(nn.Module):
    def __init__(self, activation=None):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.attn = nn.Module()
        self.attn.fa_q = activation if activation is not None else nn.Identity()
        self.attn.fa_k = nn.Identity()

    def forward(self, values):
        return self.attn.fa_q(self.linear(values))


def _save_hif8_toy(model, output_path, source_path):
    output_path.mkdir()
    saver = AscendV1Saver(
        model,
        AscendV1Config(save_directory=str(output_path), part_file_size=0),
        BaseModelAdapter("FA3HiF8Toy", source_path),
    )
    saver.postprocess(BatchProcessRequest(name="", module=model))
    saver.post_run()
    return json.loads((output_path / ASCENDV1_DESC_JSON_NAME).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "scheme,scales,dynamic_k",
    [
        (hif8_per_tensor_sym, [8.0], False),
        (hif8_per_tensor_sym, [15.0], False),
        (hif8_per_tensor_sym, [32768.0], False),
        (hif8_per_head_sym, [8.0, 8.0], False),
        (hif8_per_head_sym, [15.0, 15.0], False),
        (hif8_per_head_sym, [32768.0, 32768.0], False),
        (hif8_per_head_sym, [1.0, 16.0], False),
        (hif8_per_head_sym, [15.0], False),
        (hif8_per_tensor_sym, [15.0], True),
        (hif8_per_head_sym, [15.0], True),
    ],
)
def test_hif8_export_roundtrip_preserves_scales_and_numerics_when_static(tmp_path, scheme, scales, dynamic_k):
    original = tmp_path / "original"
    original.mkdir()
    (original / "config.json").write_text('{"model_type":"FA3HiF8Toy"}', encoding="utf-8")
    activation = qir.AutoFakeQuantActivation.create(QParam(scheme, ext={"scale": torch.tensor(scales)}))
    source = _HiF8ToyModel(activation)
    if dynamic_k:
        source.attn.fa_k = qir.AutoFakeQuantActivation.create(QParam(int8_per_token_sym))
    with torch.no_grad():
        source.linear.weight.copy_(torch.eye(2))
        source.linear.bias.zero_()
    heads = len(scales) if scheme == hif8_per_head_sym else 2
    values = torch.tensor([25.0, 26.0]).reshape(1, 1, 1, 2).expand(2, heads, 3, 2)
    expected = source(values)
    export = tmp_path / ("mixed" if dynamic_k else "export")
    description = _save_hif8_toy(source, export, original)
    expected_type = "Q_HIF8_PER_TENSOR" if scheme == hif8_per_tensor_sym else "Q_HIF8"
    if dynamic_k:
        expected_type += "_K_INT8_DYNAMIC"
    assert description["attn.quant_type"] == expected_type
    assert description["fa_quant_type"] == "FAKQuant"
    assert description["attn.fa_q.scale"] == "FAQuant"
    # HiF8 为对称量化，zero-point 恒为 0，不保存 offset
    assert "attn.fa_q.offset" not in description
    assert not any(key.startswith("fa3.") for key in description.get("optional", {}))
    scale_shape = (1,) if scheme == hif8_per_tensor_sym else (heads, 1)
    with safe_open(str(export / ASCENDV1_SAFETENSORS_NAME), framework="pt", device="cpu") as tensors:
        assert "attn.fa_q.offset" not in tensors.keys()
        scale = tensors.get_tensor("attn.fa_q.scale")
        assert scale.dtype == torch.float32
        assert tuple(scale.shape) == scale_shape
        torch.testing.assert_close(scale.reshape(-1), torch.tensor(scales))
    restored = _HiF8ToyModel()
    loader = AscendV1Format(str(export))
    loader.bind_adapter(_FA3Adapter())
    loader.apply_ir(restored)
    assert restored.attn.fa_q.input_scale.is_meta
    loader.hydrate(restored)
    torch.testing.assert_close(restored(values), expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.attn.fa_q.input_scale, source.attn.fa_q.input_scale, rtol=0, atol=0)
    if dynamic_k:
        mixed_values = torch.tensor([[[[25.0, 26.0]]]])
        torch.testing.assert_close(restored.attn.fa_q(mixed_values), source.attn.fa_q(mixed_values), rtol=0, atol=0)
        torch.testing.assert_close(restored.attn.fa_k(mixed_values), source.attn.fa_k(mixed_values), rtol=0, atol=0)
        assert restored.attn.fa_k.x_q_scheme == int8_per_token_sym
    loader.apply_ir(restored)
    loader.hydrate(restored)
    torch.testing.assert_close(restored(values), expected, rtol=0, atol=0)
    resaved = _save_hif8_toy(restored, tmp_path / "resaved", original)
    assert resaved == description


@pytest.mark.parametrize(
    "quant_type,expected",
    [
        ("INT8", {branch: int8_per_head_sym for branch in "QKV"}),
        ("FP8", {branch: fp8_e4m3_per_head_sym for branch in "QKV"}),
        ("INT8_DYNAMIC", {branch: int8_per_token_sym for branch in "QKV"}),
        ("FP8_DYNAMIC", {branch: fp8_e4m3_per_token_sym for branch in "QKV"}),
        ("HIF8", {branch: hif8_per_head_sym for branch in "QKV"}),
        ("HIF8_PER_TENSOR", {branch: hif8_per_tensor_sym for branch in "QKV"}),
        ("Q_HIF8_PER_TENSOR_K_INT8_DYNAMIC", {"Q": hif8_per_tensor_sym, "K": int8_per_token_sym}),
        ("Q_HIF8_K_HIF8_PER_TENSOR", {"Q": hif8_per_head_sym, "K": hif8_per_tensor_sym}),
    ],
)
def test_fa3_descriptor_preserves_scope_and_static_semantics_when_format_varies(quant_type, expected):
    assert _parse_fa_quant_type(quant_type) == expected


@pytest.mark.parametrize("quant_type", ["Q_HIF8_PER_CHANNEL", "Q_HIF8_PER_TOKEN", "Q_HIF8_DYNAMIC"])
def test_fa3_descriptor_rejects_unregistered_scheme_when_scope_or_dynamic_suffix_is_present(quant_type):
    with pytest.raises(SchemaValidateError, match="Unsupported FA3 quant_type"):
        _parse_fa_quant_type(quant_type)
