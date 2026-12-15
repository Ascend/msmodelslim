#!/usr/bin/env python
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

Distributed AscendV1 full E2E tests for merge correctness.
"""

# pylint: disable=redefined-outer-name

import contextlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock, MagicMock

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1 import WEIGHT_GROUP_SIZES_KEY
from msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed import (
    DistributedAscendV1Config,
    DistributedAscendV1Saver,
)
from msmodelslim.core.quantization_schema.qal import QDType, QScope
from msmodelslim.utils.exception import SchemaValidateError


def _copy_file_stub(src_path, dest_path):
    shutil.copy(src_path, dest_path)


class _Adapter:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)


class _Bf16Adapter(_Adapter):
    def get_global_model_torch_dtype(self):
        return torch.bfloat16


METHODS = [
    "on_w8a8_static",
    "on_w8a16_static_per_channel",
    "on_w8a16_static_per_group",
    "on_w8a8_dynamic_per_channel",
    "on_w8a8_pd_mix",
    "on_w8a8_dynamic_per_group",
    "on_wfp8afp8_dynamic_per_channel",
    "on_w8a8_mx_dynamic_per_block",
    "on_w4a8_dynamic",
    "on_w4a4_dynamic_per_channel",
    "on_w4a4_dynamic_per_group",
    "on_w4a4_mx_dynamic_per_block",
    "on_w4a8_mx_dynamic_per_block",
    "on_float_linear",
    "on_float_module",
    "on_dynamic_cache",
    "on_w16a16s",
    "on_int8_activation_per_head",
    "on_fp8_activation_per_head",
    "on_activation_per_token",
    "on_online_rotation_wrapper",
    "on_rotation_wrapper",
    "on_kronecker_rotation_wrapper",
    "on_quarot_extra_info_wrapper",
    "on_flat_clip_wrapper",
    "on_non_fusion_smooth_quant_wrapper",
]


def _build_case(method_name: str):
    mock_model = MagicMock()
    if method_name in {"on_w8a8_static", "on_w8a8_pd_mix"}:
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(
                weight=torch.randint(-8, 7, (4, 4), dtype=torch.int8),
                input_scale=torch.tensor([0.5], dtype=torch.float32),
                input_offset=torch.tensor([0.0], dtype=torch.float32),
                weight_scale=torch.ones(4, dtype=torch.float32) * 0.1,
                bias=torch.zeros(4, dtype=torch.float32),
            ),
            "model.layers.0.self_attn.q_proj.weight",
            "W8A8" if method_name == "on_w8a8_static" else "W8A8_MIX",
            0,
            True,
        )
    elif method_name in {"on_w8a16_static_per_channel", "on_w8a16_static_per_group"}:
        mod = SimpleNamespace(
            weight=torch.randint(-8, 7, (4, 4), dtype=torch.int8),
            weight_scale=torch.ones(4, dtype=torch.float32),
            weight_offset=torch.zeros(4, dtype=torch.float32),
            bias=torch.zeros(4, dtype=torch.float32),
        )
        if method_name.endswith("group"):
            mod.group_size = 64
        return (
            "model.layers.0.self_attn.q_proj",
            mod,
            "model.layers.0.self_attn.q_proj.weight",
            "W8A16",
            64 if method_name.endswith("group") else 0,
            True,
        )
    elif method_name in {"on_w8a8_dynamic_per_channel", "on_w8a8_dynamic_per_group"}:
        mod = SimpleNamespace(
            weight=torch.randint(-8, 7, (4, 4), dtype=torch.int8),
            weight_scale=torch.ones(4, dtype=torch.float32),
            bias=torch.zeros(4, dtype=torch.float32),
        )
        if method_name.endswith("group"):
            mod.group_size = 128
        return (
            "model.layers.0.self_attn.q_proj",
            mod,
            "model.layers.0.self_attn.q_proj.weight",
            "W8A8_DYNAMIC",
            128 if method_name.endswith("group") else 0,
            True,
        )
    elif method_name == "on_wfp8afp8_dynamic_per_channel":
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(weight=torch.randn(4, 4), weight_scale=torch.ones(4), bias=torch.zeros(4)),
            "model.layers.0.self_attn.q_proj.weight",
            "WFP8AFP8_DYNAMIC",
            0,
            True,
        )
    elif method_name in {
        "on_w8a8_mx_dynamic_per_block",
        "on_w4a4_mx_dynamic_per_block",
        "on_w4a8_mx_dynamic_per_block",
    }:
        val = {
            "on_w8a8_mx_dynamic_per_block": "W8A8_MXFP8",
            "on_w4a4_mx_dynamic_per_block": "W4A4_MXFP4",
            "on_w4a8_mx_dynamic_per_block": "W4A8_MXFP",
        }[method_name]
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(
                weight=torch.randn(4, 4),
                weight_scale=torch.zeros((4, 1), dtype=torch.int32),
                w_axes=1,
                group_size=32,
                bias=torch.zeros(4),
            ),
            "model.layers.0.self_attn.q_proj.weight",
            val,
            32,
            True,
        )
    elif method_name == "on_w4a8_dynamic":
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(
                weight=torch.randint(-8, 7, (4, 4), dtype=torch.int8), weight_scale=torch.ones(4), bias=torch.zeros(4)
            ),
            "model.layers.0.self_attn.q_proj.weight",
            "W4A8_DYNAMIC",
            0,
            True,
        )
    elif method_name in {"on_w4a4_dynamic_per_channel", "on_w4a4_dynamic_per_group"}:
        mod = SimpleNamespace(
            weight=torch.randint(-8, 7, (4, 4), dtype=torch.int8),
            weight_scale=torch.ones(4),
            weight_offset=torch.zeros(4),
            bias=torch.zeros(4),
        )
        if method_name.endswith("group"):
            mod.group_size = 32
        return (
            "model.layers.0.self_attn.q_proj",
            mod,
            "model.layers.0.self_attn.q_proj.weight",
            "W4A4_DYNAMIC",
            32 if method_name.endswith("group") else 0,
            True,
        )
    elif method_name == "on_float_linear":
        return (
            "model.layers.0.self_attn.q_proj",
            nn.Linear(4, 3, bias=True),
            "model.layers.0.self_attn.q_proj.weight",
            "FLOAT",
            0,
            True,
        )
    elif method_name == "on_float_module":
        mod = nn.Module()
        mod.register_parameter("weight", nn.Parameter(torch.ones(2, 2)))
        return "model.layers.0.self_attn.q_proj", mod, "model.layers.0.self_attn.q_proj.weight", "FLOAT", 0, True
    elif method_name == "on_dynamic_cache":
        return (
            "model.layers.0.self_attn.key_states",
            SimpleNamespace(x_q_scheme=SimpleNamespace(dtype=QDType.MXFP8, scope=QScope.PER_TOKEN)),
            "model.layers.0.self_attn.quant_type",
            "K_MXFP8_PER_TOKEN",
            0,
            False,
        )
    elif method_name == "on_dynamic_cache_int8_per_channel":
        return (
            "model.layers.0.self_attn.key_states",
            SimpleNamespace(kv_cache_scale=torch.ones(2), kv_cache_offset=torch.zeros(2)),
            "model.layers.0.self_attn.k_proj.kv_cache_scale",
            "C8",
            0,
            True,
        )

    elif method_name == "on_w16a16s":
        mock_named_params = MagicMock(return_value=[("m.w16.weight", torch.ones(2, 2))])
        return (
            "m.w16",
            MagicMock(named_parameters=mock_named_params),
            "m.w16.weight",
            "W16A16S",
            0,
            True,
        )
    elif method_name == "on_int8_activation_per_head":
        return (
            "model.layers.0.self_attn.q_proj",
            Mock(
                input_scale=torch.ones(2, dtype=torch.float32),
                x_q_scheme=Mock(dtype=QDType.INT8, scope=QScope.PER_HEAD),
            ),
            "model.layers.0.self_attn.q_proj.scale",
            "FAQuant",
            0,
            True,
        )
    elif method_name == "on_fp8_activation_per_head":
        return (
            "model.layers.0.self_attn.q_proj",
            Mock(
                input_scale=torch.ones(2, dtype=torch.float32),
                x_q_scheme=Mock(dtype=QDType.FP8_E4M3, scope=QScope.PER_HEAD),
            ),
            "model.layers.0.self_attn.q_proj.scale",
            "FAQuant",
            0,
            True,
        )
    elif method_name == "on_activation_per_token":
        return (
            "model.layers.0.self_attn.fa3_q",
            Mock(x_q_scheme=Mock(dtype=QDType.FP8_E4M3, scope=QScope.PER_TOKEN)),
            "model.layers.0.self_attn.quant_type",
            "Q_FP8_DYNAMIC",
            0,
            False,
        )
    elif method_name == "on_online_rotation_wrapper":
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(rotation_info=SimpleNamespace(rotation_matrix=torch.eye(4))),
            "model.layers.0.self_attn.q_proj",
            "FLOAT",
            0,
            True,
        )
    elif method_name == "on_rotation_wrapper":
        mock_rot_info = MagicMock()
        mock_rot_info.heads_rotation = torch.eye(2)
        mock_rot_info.get_quarot_save_info.return_value = {"heads_rotation": {"layers": []}}
        mock_model.rotation_info = mock_rot_info
        return (
            "model.layers.0.self_attn",
            mock_model,
            "model.layers.0.self_attn.heads_rotation",
            None,
            0,
            True,
        )
    elif method_name == "on_kronecker_rotation_wrapper":
        mock_rot_info = MagicMock()
        mock_rot_info.kronecker_rotation_m = torch.eye(2)
        mock_rot_info.kronecker_rotation_n = torch.eye(2)
        mock_rot_info.get_quarot_save_info.return_value = {"kronecker_rotation": {"layers": []}}
        mock_model.rotation_info = mock_rot_info
        return (
            "model.layers.0.self_attn",
            mock_model,
            "model.layers.0.self_attn.kronecker_rotation_m",
            None,
            0,
            True,
        )
    elif method_name == "on_quarot_extra_info_wrapper":
        return (
            "model",
            SimpleNamespace(rotation_info=SimpleNamespace(global_rotation=torch.eye(2))),
            "optional",
            None,
            0,
            False,
        )
    elif method_name == "on_flat_clip_wrapper":
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(
                wrapped_module=SimpleNamespace(), save_trans={"left_trans": torch.ones(2, 2)}, clip_factor=torch.ones(1)
            ),
            "model.layers.0.self_attn.q_proj.left_trans",
            "W8A8_FLATQUANT_DYNAMIC",
            0,
            True,
        )
    elif method_name == "on_non_fusion_smooth_quant_wrapper":
        return (
            "model.layers.0.self_attn.q_proj",
            SimpleNamespace(wrapped_module=SimpleNamespace(), scales=torch.ones(4)),
            "model.layers.0.self_attn.q_proj.div.mul_scale",
            "FLOAT",
            0,
            True,
        )
    raise AssertionError(method_name)


def _seed_rank1_artifacts(save_dir: Path) -> str:
    rank1_dir = save_dir / "rank_1"
    rank1_dir.mkdir(parents=True, exist_ok=True)
    src_file = "quant_model_weights-00001-of-00001.safetensors"
    (rank1_dir / src_file).write_bytes(b"r1")
    (rank1_dir / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 20}, "weight_map": {"rank1.extra.weight": src_file}}),
        encoding="utf-8",
    )
    (rank1_dir / "quant_model_description.json").write_text(
        json.dumps({"rank1.extra.weight": "FLOAT", "group_size": 0}),
        encoding="utf-8",
    )
    return "rank1.extra.weight"


def copy_adapter(src_path, dest_path):
    return shutil.copy(src=src_path, dst=dest_path)


def mock_process_module(prefix, module, saver_instance):
    return saver_instance.write_tensor(f"{prefix}.weight", "W8A8_DYNAMIC", torch.ones(2, 2))


@contextlib.contextmanager
def _write_rank_exports(save_dir, exports):
    """Write the rank shards and descriptions used by the merge tests."""
    config = DistributedAscendV1Config(save_directory=str(save_dir), part_file_size=1)
    adapter = _Bf16Adapter(str(save_dir))

    def gather_counts(counts, local_count):
        counts[:] = [local_count] * len(exports)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=len(exports)),
        patch("torch.distributed.get_rank") as get_rank,
        patch("torch.distributed.barrier"),
        patch("torch.distributed.all_gather_object", side_effect=gather_counts),
    ):
        savers = []
        for rank, (tensors, description) in enumerate(exports):
            get_rank.return_value = rank
            saver = DistributedAscendV1Saver(nn.Module(), config, adapter)
            savers.append(saver)
            for name, label, tensor in tensors:
                saver.write_tensor(name, label, tensor)
            saver.json_writer.value_map.update(description)
            saver.json_writer.close()
            saver.safetensors_writer.close()
        get_rank.return_value = 0
        yield savers[0]


class TestDistributedAscendV1ExportFormat:
    @pytest.mark.parametrize(
        "values,size_vals,error",
        [
            (("FLOAT", 32), (32, 32), None),
            (("FLOAT", 32), (32, 64), "already used by a tensor"),
            ((32, "FLOAT"), (32, 64), "already used by a tensor"),
            ((32, 32, 32), (32, 64, 0), None),
            ((0, 64), (32, 64), "Conflicting rank weight group size"),
            ((32, "FLOAT", 64), (32, 64, 0), "Conflicting rank weight group size"),
            (({"proj": -1}, 32), (32, 64), "Invalid rank weight group size"),
            (([], 32), (32, 64), "Invalid rank weight group size"),
        ],
    )
    def test_merge_groupsize_tensor_across_ranks(self, tmp_path, values, size_vals, error):
        exports = []
        for rank, (value, size) in enumerate(zip(values, size_vals)):
            name = f"layers.{rank}.proj"
            tensors = [(f"{name}.weight", "W8A8_DYNAMIC", torch.ones(1, 64, dtype=torch.int8))]
            description = {"group_size": size, WEIGHT_GROUP_SIZES_KEY: {name: size}}
            if isinstance(value, int):
                tensors.append(("proj.weight", "W8A8_DYNAMIC", torch.ones(1)))
                description[WEIGHT_GROUP_SIZES_KEY]["proj"] = value
            else:
                tensors.append(("proj.group_size", "FLOAT", torch.ones(1)))
                if isinstance(value, dict):
                    description[WEIGHT_GROUP_SIZES_KEY].update(value)
                elif isinstance(value, list):
                    description[WEIGHT_GROUP_SIZES_KEY] = value
            exports.append((tensors, description))

        with _write_rank_exports(tmp_path, exports) as saver:
            if error:
                with pytest.raises(SchemaValidateError, match=error):
                    saver.merge_ranks()
                assert not (tmp_path / "quant_model_description.json").exists()
                return
            saver.merge_ranks()

        description = json.loads((tmp_path / "quant_model_description.json").read_text(encoding="utf-8"))
        index = json.loads((tmp_path / "quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))
        if len(set(size_vals)) > 1:
            expected_fields = {f"layers.{idx}.proj.group_size": size for idx, size in enumerate(size_vals)}
            expected_fields["proj.group_size"] = 32
            assert "proj.group_size" not in index["weight_map"]
        else:
            expected_fields = {"proj.group_size": "FLOAT"}
            shard = tmp_path / index["weight_map"]["proj.group_size"]
            torch.testing.assert_close(load_file(shard)["proj.group_size"], torch.ones(1))
        assert WEIGHT_GROUP_SIZES_KEY not in description
        assert description["group_size"] == size_vals[-1]
        assert {key: value for key, value in description.items() if key.endswith(".group_size")} == expected_fields
        group_keys = {key for key, size in expected_fields.items() if isinstance(size, int)}
        keys = list(description)
        assert [key for key in keys if key not in group_keys] == sorted(set(keys) - group_keys)
        for key in group_keys:
            weight_key = key.removesuffix(".group_size") + ".weight"
            assert keys[keys.index(weight_key) + 1] == key

    @pytest.mark.parametrize(
        "second_layer,error",
        [("proj", "Conflicting rank weight group size: proj"), ("other", "already used by a tensor")],
    )
    def test_failed_description_merge_preserves_previous_distributed_export(self, tmp_path, second_layer, error):
        def make_exports(sizes, value, second_layer="proj"):
            return [
                (
                    [
                        (f"{layer}.weight", "W8A8_DYNAMIC", torch.full((1, 64), value, dtype=torch.int8)),
                        (f"extra{value}.{rank}", "FLOAT", torch.ones(1)),
                    ],
                    {WEIGHT_GROUP_SIZES_KEY: {layer: size}, "group_size": size},
                )
                for rank, (layer, size) in enumerate(zip(("proj", second_layer), sizes))
            ]

        with _write_rank_exports(tmp_path, make_exports((64, 64), 11)) as saver:
            saver.merge_ranks()
        previous = {path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
        assert tmp_path / "quant_model_description.json" in previous
        assert tmp_path / "quant_model_weights.safetensors.index.json" in previous
        exports = make_exports((32, 64), 33, second_layer)
        if second_layer != "proj":
            tensors, _ = exports[1]
            tensors.append(("proj.group_size", "FLOAT", torch.ones(1)))
        with _write_rank_exports(tmp_path, exports) as saver:
            pending = {path: path.read_bytes() for path in tmp_path.glob("rank_*/*.safetensors")}
            assert len(pending) == 2
            with pytest.raises(SchemaValidateError, match=error) as exc:
                saver.merge_ranks()
            if second_layer == "proj":
                assert "rank_1/quant_model_description.json" in exc.value.action

        assert {path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()} == previous
        assert {path: path.read_bytes() for path in tmp_path.glob("rank_*/*.safetensors")} == pending

    @patch(
        "msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed.dist.get_world_size",
        return_value=2,
    )
    @patch(
        "msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed.dist.get_rank", return_value=0
    )
    @patch(
        "msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed.dist.is_initialized",
        return_value=True,
    )
    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.get_rank", return_value=0)
    @patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.dist.is_initialized", return_value=True)
    @pytest.mark.parametrize("method_name", METHODS)
    def test_distributed_merge_should_generate_expected_artifacts_when_each_on_method_exported(
        self, _ai_ascend, _ar_ascend, _di_dist, _dr_dist, _dw_dist, tmp_path, method_name
    ):
        model_src = tmp_path / "src_model"
        model_src.mkdir()
        (model_src / "config.json").write_text(
            json.dumps({"model_type": "llama", "quantization_config": {"bits": 8}}), encoding="utf-8"
        )
        (model_src / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (model_src / "modeling_dummy.py").write_text("DUMMY = True\n", encoding="utf-8")

        save_dir = tmp_path / f"dist_{method_name}"
        save_dir.mkdir()
        saver = DistributedAscendV1Saver(
            nn.Linear(4, 4),
            DistributedAscendV1Config(save_directory=str(save_dir), part_file_size=1),
            _Bf16Adapter(str(model_src)),
        )
        prefix, module, expected_key, expected_value, expected_group_size, expect_in_index = _build_case(method_name)

        with contextlib.ExitStack() as stack:
            if method_name in {"on_flat_clip_wrapper", "on_non_fusion_smooth_quant_wrapper"}:
                from functools import partial

                stack.enter_context(
                    patch.object(
                        saver,
                        "_process_module",
                        MagicMock(side_effect=partial(mock_process_module, saver_instance=saver)),
                    )
                )
            getattr(saver, method_name)(prefix, module)
        rank1_extra_key = _seed_rank1_artifacts(save_dir)
        with (
            patch(
                "msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1.safe_copy_file",
                side_effect=copy_adapter,
            ),
            patch(
                "msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed.dist.all_gather_object"
            ) as m_gather,
            patch("msmodelslim.core.quantization_format.ascendV1_format.save.ascendv1_distributed.dist.barrier"),
        ):

            def _gather_all(out, obj):
                for i in range(len(out)):
                    out[i] = obj

            m_gather.side_effect = _gather_all
            saver.post_run()

        desc_path = save_dir / "quant_model_description.json"
        index_path = save_dir / "quant_model_weights.safetensors.index.json"
        assert desc_path.exists()
        assert index_path.exists()
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        index_data = json.loads(index_path.read_text(encoding="utf-8"))

        assert "metadata" in index_data and "weight_map" in index_data
        assert (save_dir / "tokenizer_config.json").exists()
        assert (save_dir / "modeling_dummy.py").exists()
        copied_config = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
        assert "quantization_config" not in copied_config
        assert desc.get("group_size") == expected_group_size
        assert not any(key.endswith(".group_size") for key in desc)

        if method_name in ["on_int8_activation_per_head", "on_fp8_activation_per_head", "on_fp8_activation_per_head"]:
            assert desc.get("fa_quant_type") == "FAKQuant"

        if expected_key == "optional":
            assert "optional" in desc
        elif expected_key.endswith("heads_rotation") or expected_key.endswith("kronecker_rotation_m"):
            assert expected_key in index_data["weight_map"]
        else:
            assert expected_key in desc
            if expected_value is not None:
                assert desc[expected_key] == expected_value

        if expect_in_index:
            assert expected_key in index_data["weight_map"]
        assert rank1_extra_key in index_data["weight_map"]
        assert index_data["metadata"]["total_size"] >= 20

        assert not (save_dir / "rank_0").exists()
        assert not (save_dir / "rank_1").exists()
