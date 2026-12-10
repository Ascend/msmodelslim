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

direct_save：merge 合同与写后释放引用。
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from safetensors.torch import load_file, save_file
from torch import nn
import torch

from msmodelslim.core.convert.types import TensorRef
from msmodelslim.core.quant_service.modelslim_convert.impl.direct_save import (
    collect_saver_meta,
    finalize_saver,
    main_staging_dir,
    merge_hf_staged_output,
    merge_staged_output,
    worker_staging_dir,
    write_result,
)
from msmodelslim.core.quant_service.modelslim_v1.save.ascendv1 import (
    AscendV1Config,
    AscendV1Saver,
    WEIGHT_GROUP_SIZES_KEY,
)
from msmodelslim.core.quantization_format.compressed_tensors_format.compressed_tensors import (
    CompressedTensorsQuantFormat,
)
from msmodelslim.core.quantization_schema import (
    PackedW4A8MXDynamicPerBlockFakeQuantLinear,
    W8A8DynamicPerGroupFakeQuantLinear,
    W8A8MXDynamicPerBlockFakeQuantLinear,
    int8_per_group_sym,
    int8_per_token_sym,
)
from msmodelslim.core.quantization_schema.qal import QDType, QParam, QStorage
from msmodelslim.core.devkit.save import QuantSaveProcessor
from msmodelslim.model import IModel
from msmodelslim.utils.exception import SchemaValidateError, UnexpectedError


def _write_shard(dirpath, tensors):
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    fname = "quant_model_weights-00001-of-00001.safetensors"
    save_file(tensors, str(dirpath / fname))
    return fname, list(tensors.keys())


class TestMergeStagedOutput:
    @pytest.mark.parametrize("worker_type, worker_size", [("W8A8_MXFP8", 32), ("W8A8_DYNAMIC", 64)])
    def test_merge_preserves_module_groupsizes_without_tensor_entries(self, tmp_path, worker_type, worker_size):
        out = tmp_path / "out"
        save_path = str(out)
        worker = worker_staging_dir(save_path, 0)
        adapter = MagicMock(spec=IModel, model_path=str(tmp_path))
        dynamic = W8A8DynamicPerGroupFakeQuantLinear(
            QParam(int8_per_token_sym),
            QParam(int8_per_group_sym, {"group_size": 64, "scale": torch.ones(2, 1), "offset": torch.zeros(2, 1)}),
            QStorage(QDType.INT8, torch.ones((2, 64), dtype=torch.int8)),
            None,
        )
        worker_module = dynamic
        if worker_type == "W8A8_MXFP8":
            params = {
                "weight": torch.ones((2, 64), dtype=torch.float8_e4m3fn),
                "weight_scale": torch.zeros((2, 2, 1)),
                "weight_offset": torch.zeros((2, 2, 1)),
            }
            worker_module = W8A8MXDynamicPerBlockFakeQuantLinear.from_deploy_state_dict(params)
        worker_saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(out / worker)), adapter)
        write_result(worker_saver, "a", worker_module)
        worker_weights, worker_desc = finalize_saver(worker_saver)

        main_config = AscendV1Config(save_directory=str(out / main_staging_dir(save_path)))
        main_saver = AscendV1Saver(nn.Module(), main_config, adapter)
        write_result(main_saver, "b", dynamic)
        main_saver.post_run()
        local_file = out / main_staging_dir(save_path) / "quant_model_description.json"
        local_description = json.loads(local_file.read_text(encoding="utf-8"))
        assert local_description["group_size"] == 64 and WEIGHT_GROUP_SIZES_KEY not in local_description
        main_meta = collect_saver_meta(main_saver)
        assert main_meta[1][WEIGHT_GROUP_SIZES_KEY] == {"b": 64}
        merge_staged_output(save_path, str(tmp_path), [(worker, worker_weights, worker_desc)], main_meta)
        description = json.loads((out / "quant_model_description.json").read_text(encoding="utf-8"))
        assert description["a.weight"] == worker_type
        assert WEIGHT_GROUP_SIZES_KEY not in description
        assert description["b.weight"] == "W8A8_DYNAMIC"
        assert description["group_size"] == worker_size
        expected = {"a.group_size": 32, "b.group_size": 64} if worker_size == 32 else {}
        assert {key: value for key, value in description.items() if key.endswith(".group_size")} == expected
        if expected:
            assert [key for key in description if key.startswith(("a.", "b."))] == [
                "a.weight",
                "a.weight_scale",
                "a.group_size",
                "b.weight",
                "b.weight_scale",
                "b.weight_offset",
                "b.group_size",
            ]
        index = json.loads((out / "quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))
        assert set(index["weight_map"]) == worker_weights.keys() | {"b.weight", "b.weight_scale", "b.weight_offset"}

    @pytest.mark.parametrize(
        "leaves",
        [
            ("scale", "weight"),
            ("group_size", "weight_packed", "weight_scale"),
        ],
    )
    def test_split_packed_mxfp_keeps_module_groupsize(self, tmp_path, leaves):
        out = tmp_path / "out"
        save_path = str(out)
        subdir = worker_staging_dir(save_path, 0)
        saver = AscendV1Saver(nn.Module(), AscendV1Config(save_directory=str(out / subdir)), MagicMock())

        tensor = torch.tensor([1, 2], dtype=torch.uint8)
        for leaf in leaves:
            name = f"layer.proj.{leaf}"
            ref = TensorRef(leaf, name, "s0", "uint8", tuple(tensor.shape))
            module = PackedW4A8MXDynamicPerBlockFakeQuantLinear(full_name=name, tensor_bindings={leaf: ref})
            module._register_logical(leaf, tensor)
            write_result(saver, name, module)

        weight_map, staged_description = finalize_saver(saver)
        merge_staged_output(save_path, str(tmp_path), [(subdir, weight_map, staged_description)], None)

        description = json.loads((out / "quant_model_description.json").read_text(encoding="utf-8"))
        expected = "W4A8_MXFP" if "group_size" in leaves else None
        assert staged_description.get("layer.proj.group_size") == expected
        assert description.get("layer.proj.group_size") == expected
        assert description["group_size"] == saver.group_size == 32
        assert staged_description[WEIGHT_GROUP_SIZES_KEY] == {"layer.proj": 32}
        index = json.loads((out / "quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))
        assert set(index["weight_map"]) == {f"layer.proj.{leaf}" for leaf in leaves}
        if "group_size" in leaves:
            key = "layer.proj.group_size"
            torch.testing.assert_close(load_file(out / index["weight_map"][key])[key], tensor)

    @pytest.mark.parametrize(
        "values,message",
        [
            (("FLOAT", 32), "already used by a tensor"),
            ((32, "FLOAT"), "already used by a tensor"),
            ((32, "FLOAT", 64), "Conflicting staged weight group size"),
        ],
    )
    def test_merge_rejects_groupsize_conflicts_across_stages(self, tmp_path, values, message):
        out = tmp_path / "out"
        stages = []
        for rank, value in enumerate(values):
            subdir = worker_staging_dir(str(out), rank)
            key = "proj.group_size" if value == "FLOAT" else "proj.weight"
            tensors = {key: torch.ones(1)}
            if value == "FLOAT":
                tensors["other.weight"] = torch.ones(1)
                labels = {
                    key: "FLOAT",
                    "other.weight": "W8A8_DYNAMIC",
                    WEIGHT_GROUP_SIZES_KEY: {"other": 64, "unused": -1},
                }
            else:
                labels = {key: "W8A8_DYNAMIC", WEIGHT_GROUP_SIZES_KEY: {"proj": value}}
            filename, keys = _write_shard(out / subdir, tensors)
            stages.append((subdir, dict.fromkeys(keys, filename), labels))

        with pytest.raises(SchemaValidateError, match=message) as error:
            merge_staged_output(str(out), str(tmp_path), stages, None)
        if 32 in values and 64 in values:
            assert stages[-1][0] in str(error.value)
            assert "rerun conversion" in error.value.action
        assert not (out / "quant_model_description.json").exists()
        for subdir, weight_map, _ in stages:
            assert all((out / subdir / filename).is_file() for filename in weight_map.values())

    @pytest.mark.parametrize(
        "sizes, message",
        [
            ({"linear": True}, "Invalid staged weight group size"),
            ({"linear": -1}, "Invalid staged weight group size"),
            ({"linear": "32"}, "Invalid staged weight group size"),
            ({"linear": None}, "Invalid staged weight group size"),
            ([], "expected a mapping"),
        ],
    )
    def test_merge_rejects_invalid_module_groupsizes(self, tmp_path, sizes, message):
        out = tmp_path / "out"
        save_path = str(out)
        subdir = worker_staging_dir(save_path, 0)
        filename, keys = _write_shard(out / subdir, {"linear.weight": torch.ones(2, 2)})
        labels = {"linear.weight": "W8A8_DYNAMIC", WEIGHT_GROUP_SIZES_KEY: sizes}
        staged = [(subdir, dict.fromkeys(keys, filename), labels)]
        with pytest.raises(SchemaValidateError, match=message) as error:
            merge_staged_output(save_path, str(tmp_path), staged, None)
        assert subdir in str(error.value)
        assert "rerun conversion" in error.value.action

    def test_merge_renames_shards_and_cleans_staging(self, tmp_path):
        save_path = str(tmp_path / "out")
        worker0 = Path(save_path) / worker_staging_dir(save_path, 0)
        main_dir = Path(save_path) / main_staging_dir(save_path)
        f0, k0 = _write_shard(worker0, {"a.weight": torch.randn(2, 2)})
        fm, km = _write_shard(main_dir, {"embed.weight": torch.randn(2, 2)})

        merge_staged_output(
            save_path,
            str(tmp_path),
            [(worker_staging_dir(save_path, 0), {k0[0]: f0}, {k0[0]: "W8A8_MXFP8"})],
            ({km[0]: fm}, {km[0]: "FLOAT"}),
        )

        out = Path(save_path)
        shards = sorted(p.name for p in out.glob("quant_model_weights-*.safetensors"))
        assert len(shards) == 2
        with open(out / "quant_model_weights.safetensors.index.json", encoding="utf-8") as f:
            index = json.load(f)
        assert set(index["weight_map"].keys()) == {k0[0], km[0]}
        with open(out / "quant_model_description.json", encoding="utf-8") as f:
            desc = json.load(f)
        assert desc[k0[0]] == "W8A8_MXFP8"
        assert desc["model_quant_type"] == "W8A8_MXFP8"
        assert desc["group_size"] == 32
        assert not worker0.exists() and not main_dir.exists()

    def test_merge_infers_header_from_tensor_types(self, tmp_path):
        """文件级类型由张量描述推断，不写死 W8A8_MXFP8。"""
        save_path = str(tmp_path / "out")
        main_dir = Path(save_path) / main_staging_dir(save_path)
        fm, km = _write_shard(main_dir, {"embed.weight": torch.randn(2, 2)})

        merge_staged_output(
            save_path,
            str(tmp_path),
            [],
            ({km[0]: fm}, {km[0]: "FLOAT"}),
        )

        with open(Path(save_path) / "quant_model_description.json", encoding="utf-8") as f:
            desc = json.load(f)
        assert desc["model_quant_type"] == "Unknown"
        assert desc["group_size"] == 0


def _hf_saver(writer, format_mock=None):
    if format_mock is None:
        format_mock = MagicMock(spec=CompressedTensorsQuantFormat)
    format_mock.written_safetensors_writer.return_value = writer
    config = SimpleNamespace(format=MagicMock(), save_directory="")
    adapter = SimpleNamespace(model_path="")
    with patch("msmodelslim.core.devkit.save.QuantFormatFactory.create", return_value=format_mock):
        return QuantSaveProcessor(nn.Module(), config, adapter)


class TestCollectSaverMeta:
    def test_collect_reads_closed_writer_when_live_writer_none(self):
        """QuantSaveProcessor.finalize_export 会把 live writer 置空。"""
        closed = MagicMock()
        closed.saved_keys_map = {"model.norm.weight": "model-00001-of-00001.safetensors"}

        weight_map, desc_map = collect_saver_meta(_hf_saver(closed))

        assert weight_map == {"model.norm.weight": "model-00001-of-00001.safetensors"}
        assert not desc_map

    def test_collect_raise_when_writer_missing(self):
        with pytest.raises(UnexpectedError, match="no safetensors writer"):
            collect_saver_meta(_hf_saver(None))


class TestMergeHfStagedOutput:
    def test_merge_includes_main_passthrough_tensors(self, tmp_path):
        save_path = str(tmp_path / "out")
        worker0 = Path(save_path) / worker_staging_dir(save_path, 0)
        main_dir = Path(save_path) / main_staging_dir(save_path)
        f0, k0 = _write_shard(worker0, {"experts.0.weight": torch.randn(2, 2)})
        fm, km = _write_shard(main_dir, {"model.norm.weight": torch.ones(2)})
        (main_dir / "config.json").write_text('{"model_type": "kimi"}', encoding="utf-8")

        merge_hf_staged_output(
            save_path,
            str(tmp_path),
            [(worker_staging_dir(save_path, 0), {k0[0]: f0}, {})],
            ({km[0]: fm}, {}),
        )

        out = Path(save_path)
        with open(out / "model.safetensors.index.json", encoding="utf-8") as f:
            index = json.load(f)
        assert set(index["weight_map"].keys()) == {k0[0], km[0]}
        assert (out / "config.json").is_file()
        assert not worker0.exists() and not main_dir.exists()

    def test_merge_reads_staging_index_when_main_meta_empty(self, tmp_path):
        """post_run 置空 writer 后 collect 得到空 map 时，仍从 staging index 找回。"""
        save_path = str(tmp_path / "out")
        worker0 = Path(save_path) / worker_staging_dir(save_path, 0)
        main_dir = Path(save_path) / main_staging_dir(save_path)
        f0, k0 = _write_shard(worker0, {"experts.0.weight": torch.randn(2, 2)})
        fm, km = _write_shard(main_dir, {"model.norm.weight": torch.ones(2)})
        (main_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 8}, "weight_map": {km[0]: fm}}),
            encoding="utf-8",
        )

        merge_hf_staged_output(
            save_path,
            str(tmp_path),
            [(worker_staging_dir(save_path, 0), {k0[0]: f0}, {})],
            ({}, {}),
        )

        with open(Path(save_path) / "model.safetensors.index.json", encoding="utf-8") as f:
            index = json.load(f)
        assert set(index["weight_map"].keys()) == {k0[0], km[0]}

    def test_merge_hf_total_size_sums_staging_index_metadata(self, tmp_path):
        """直写 HF 的 index.total_size 应与非直写路径一样累加张量字节，而不是文件体积。"""
        save_path = str(tmp_path / "out")
        worker0 = Path(save_path) / worker_staging_dir(save_path, 0)
        main_dir = Path(save_path) / main_staging_dir(save_path)
        f0, k0 = _write_shard(worker0, {"experts.0.weight": torch.randn(2, 2)})
        fm, km = _write_shard(main_dir, {"model.norm.weight": torch.ones(2)})
        (worker0 / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 16}, "weight_map": {k0[0]: f0}}),
            encoding="utf-8",
        )
        (main_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 8}, "weight_map": {km[0]: fm}}),
            encoding="utf-8",
        )

        merge_hf_staged_output(
            save_path,
            str(tmp_path),
            [(worker_staging_dir(save_path, 0), {k0[0]: f0}, {})],
            ({km[0]: fm}, {}),
        )

        with open(Path(save_path) / "model.safetensors.index.json", encoding="utf-8") as f:
            index = json.load(f)
        assert index["metadata"]["total_size"] == 24
        assert set(index["weight_map"].keys()) == {k0[0], km[0]}


class TestWriteResult:
    def test_write_result_clears_processed_modules(self):
        saver = MagicMock()
        saver.processed_modules = {"held"}
        write_result(saver, "layers.0.q_proj", nn.Module())
        assert saver.processed_modules == set()
        saver.postprocess.assert_called_once()

    def test_write_result_release_format_refs_when_hf_saver(self):
        format_mock = MagicMock(spec=CompressedTensorsQuantFormat)
        saver = _hf_saver(MagicMock(), format_mock=format_mock)
        saver.processed_modules = set()
        write_result(saver, "layers.0.q_proj", nn.Module())
        format_mock.release_module_refs.assert_called_once()
