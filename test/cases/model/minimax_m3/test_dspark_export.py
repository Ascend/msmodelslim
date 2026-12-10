#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Regression tests for MiniMax-M3.1 DSpark float sidecar export."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.model.minimax_m3.dspark_export import export_dspark


WEIGHT_KEY = "language_model.model.dspark.fc.weight"
SCALE_KEY = WEIGHT_KEY + "_scale_inv"
SHARD_NAME = "model-00001-of-00001.safetensors"


def _write_source_dspark(model_dir: Path) -> Path:
    dspark_dir = model_dir / "dspark"
    dspark_dir.mkdir(parents=True)
    save_file({WEIGHT_KEY: torch.arange(8, dtype=torch.float32).reshape(2, 4)}, str(dspark_dir / SHARD_NAME))
    (dspark_dir / "config.json").write_text(
        json.dumps(
            {
                "torch_dtype": "float8_e4m3fn",
                "quantization_config": {
                    "quant_method": "mxfp8",
                    "weight_block_size": [1, 32],
                },
                "text_config": {
                    "hidden_size": 4,
                    "dspark_target_layer_ids": [3, 7],
                    "dtype": "float8_e4m3fn",
                    "quantization_config": {
                        "quant_method": "mxfp8",
                        "config_groups": {"group_0": {}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (dspark_dir / "tokenizer_config.json").write_text('{"model_max_length": 4096}', encoding="utf-8")
    (dspark_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1},
                "weight_map": {
                    WEIGHT_KEY: SHARD_NAME,
                    SCALE_KEY: SHARD_NAME,
                },
            }
        ),
        encoding="utf-8",
    )
    return dspark_dir


def _assert_float_config(config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["torch_dtype"] == "bfloat16"
    assert config["text_config"]["dtype"] == "bfloat16"
    assert "quantization_config" not in config
    assert "quantization_config" not in config["text_config"]
    assert "quant_method" not in json.dumps(config)
    assert config["text_config"]["dspark_target_layer_ids"] == [3, 7]


def _assert_output_index(dspark_dir: Path) -> None:
    index = json.loads((dspark_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert index["weight_map"] == {WEIGHT_KEY: SHARD_NAME}
    assert SCALE_KEY not in json.dumps(index)
    assert index["metadata"]["total_size"] > 0


def test_export_dspark_uses_same_float_config_contract(tmp_path):
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "save"
    _write_source_dspark(model_dir)

    export_dspark(str(model_dir), str(save_dir))

    dspark_dir = save_dir / "dspark"
    _assert_float_config(dspark_dir / "config.json")
    _assert_output_index(dspark_dir)
    assert (dspark_dir / "tokenizer_config.json").is_file()
    with safe_open(str(dspark_dir / SHARD_NAME), framework="pt", device="cpu") as handle:
        assert handle.get_tensor(WEIGHT_KEY).dtype == torch.bfloat16


def test_export_dspark_keeps_fc_unrotated_even_with_global_rotation(tmp_path):
    """QuaRot only rotates the backbone; the DSpark draft must stay in its original basis."""
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "save"
    _write_source_dspark(model_dir)

    # A non-identity rotation in the saved description must be ignored.
    rotation = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    save_dir.mkdir()
    save_file({"global_rotation": rotation}, str(save_dir / "global_rotation.safetensors"))
    (save_dir / "quant_model_description.json").write_text(
        json.dumps({"optional": {"quarot": {"rotation_map": {"global_rotation": "global_rotation.safetensors"}}}}),
        encoding="utf-8",
    )

    with safe_open(str(model_dir / "dspark" / SHARD_NAME), framework="pt", device="cpu") as handle:
        expected = handle.get_tensor(WEIGHT_KEY).to(torch.bfloat16)

    export_dspark(str(model_dir), str(save_dir))

    with safe_open(str(save_dir / "dspark" / SHARD_NAME), framework="pt", device="cpu") as handle:
        actual = handle.get_tensor(WEIGHT_KEY)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_export_dspark_dequantizes_mxfp8_shard(tmp_path):
    """A5 直接拷贝原始 MXFP8 dspark 时，导出阶段应在线反量化为 bf16。"""
    model_dir = tmp_path / "model"
    save_dir = tmp_path / "save"
    dspark_dir = model_dir / "dspark"
    dspark_dir.mkdir(parents=True)

    weight_f8 = (torch.arange(32, dtype=torch.float32) / 8).reshape(4, 8).repeat(1, 4).to(torch.float8_e4m3fn)
    scale = torch.full((4, 1), 127, dtype=torch.uint8)  # E8M0 exponent 0 -> scale 1
    save_file({WEIGHT_KEY: weight_f8, SCALE_KEY: scale}, str(dspark_dir / SHARD_NAME))
    (dspark_dir / "config.json").write_text(
        json.dumps(
            {
                "torch_dtype": "float8_e4m3fn",
                "text_config": {"hidden_size": 4, "dspark_target_layer_ids": list(range(8))},
            }
        ),
        encoding="utf-8",
    )
    (dspark_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {WEIGHT_KEY: SHARD_NAME, SCALE_KEY: SHARD_NAME}}),
        encoding="utf-8",
    )

    export_dspark(str(model_dir), str(save_dir))

    with safe_open(str(save_dir / "dspark" / SHARD_NAME), framework="pt", device="cpu") as handle:
        assert set(handle.keys()) == {WEIGHT_KEY}
        actual = handle.get_tensor(WEIGHT_KEY)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, weight_f8.to(torch.float32).to(torch.bfloat16))
