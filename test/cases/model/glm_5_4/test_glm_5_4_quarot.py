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
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from cases.model.glm_5_4.test_glm_5_4_loop import tiny_config, tiny_skeleton_weights
from msmodelslim.model.glm_5_4 import checkpoint
from msmodelslim.model.glm_5_4.model import (
    DecoderLayer,
    Transformer,
    VisionModel,
    VisionPatchEmbed,
    _attach_mtp_layer,
    inject_vision_embeds,
    language_mrope_positions,
)
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter
from msmodelslim.model.glm_5_4.quarot import get_ln_fuse_map, get_rotate_map
from msmodelslim.utils.exception import InvalidModelError


class TestQuaRotSchedule(unittest.TestCase):
    def test_shared_layers_stay_out_of_pre_run(self):
        config = tiny_config()
        pre_run, rot_pairs, _ = get_rotate_map(config, block_size=-1)
        self.assertEqual(pre_run.left_rot, {})
        self.assertEqual(
            set(pre_run.right_rot),
            {
                "model.language_model.embed_tokens",
                "model.language_model.loop_damp_gates.0",
                "model.language_model.loop_damp_gates.1",
                "lm_head",
            },
        )
        shared = "model.language_model.layers.1.self_attn.q_a_proj"
        self.assertIn(shared, rot_pairs["rot"].right_rot)
        self.assertNotIn(shared, pre_run.right_rot)
        fused = get_ln_fuse_map(config)
        self.assertIn("model.language_model.layers.1.input_layernorm", fused)
        self.assertNotIn("model.layers.78.eh_proj", " ".join(fused))

    def test_mtp_eh_proj_uses_both_rotation_sides(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        _, rot_pairs, rot = get_rotate_map(config, block_size=-1)
        prefix = "model.language_model.layers.4"
        self.assertTrue(torch.equal(rot_pairs["rot"].left_rot[f"{prefix}.eh_proj"], rot))
        self.assertTrue(torch.allclose(rot_pairs["rot"].right_rot[f"{prefix}.eh_proj"], torch.block_diag(rot, rot)))
        self.assertIn(f"{prefix}.embed_tokens", rot_pairs["rot"].right_rot)
        self.assertIn(f"{prefix}.shared_head.head", rot_pairs["rot"].right_rot)
        fused = get_ln_fuse_map(config)
        self.assertEqual(fused[(f"{prefix}.enorm", f"{prefix}.hnorm")], [f"{prefix}.eh_proj"])
        self.assertEqual(fused[f"{prefix}.shared_head.norm"], [f"{prefix}.shared_head.head"])

    def test_save_postprocess_exports_final_norm_rotation(self):
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter._hidden_rot = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
        norm_weight = torch.tensor([0.5, 1.0, 1.5], dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original"
            output = root / "output"
            original.mkdir()
            output.mkdir()
            adapter.model_path = original
            save_file({"model.language_model.norm.weight": norm_weight}, str(original / "model.safetensors"))
            (original / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.language_model.norm.weight": "model.safetensors"}}),
                encoding="utf-8",
            )
            (output / "quant_model_description.json").write_text(json.dumps({"version": "1.0.0"}), encoding="utf-8")
            (output / "quant_model_weights.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"existing.weight": "existing.safetensors"}}), encoding="utf-8"
            )

            adapter.ascendv1_save_postprocess(torch.nn.Module(), str(output))

            exported = load_file(str(output / "rot.safetensors"))["rot.weight"]
            expected = ((adapter._hidden_rot.T * norm_weight.float()) @ adapter._hidden_rot).bfloat16()
            torch.testing.assert_close(exported, expected)
            description = json.loads((output / "quant_model_description.json").read_text(encoding="utf-8"))
            self.assertTrue(description["is_rot_used"])
            self.assertEqual(description["version"], "1.0.0")
            index = json.loads((output / "quant_model_weights.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(index["weight_map"]["rot.weight"], "rot.safetensors")
            self.assertEqual(index["weight_map"]["existing.weight"], "existing.safetensors")

    def test_save_postprocess_without_rotation_is_a_noop(self):
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        with tempfile.TemporaryDirectory() as tmp:
            adapter.ascendv1_save_postprocess(torch.nn.Module(), tmp)
            self.assertFalse((Path(tmp) / "rot.safetensors").exists())

    @staticmethod
    def _vision_config(text_config):
        return SimpleNamespace(
            depth=1,
            hidden_size=32,
            num_heads=4,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            intermediate_size=32,
            out_hidden_size=text_config.hidden_size,
            projection_intermediate_size=32,
            rms_norm_eps=1e-6,
            attention_bias=True,
            swiglu_limit=None,
            rope_parameters={"rope_theta": 10000.0},
        )

    @torch.no_grad()
    def test_visual_output_rotates_once_before_calibration(self):
        from msmodelslim.core.quantization_algorithm.quarot.offline_quarot.quarot import (
            QuaRotProcessor,
            QuaRotProcessorConfig,
        )
        from msmodelslim.core.quantization_schema.quarot import QuaRotExtraInfoHookIR

        config = tiny_config()
        config.image_token_id = 7
        config.vision_config = self._vision_config(config)
        model = Transformer(config).float().eval()
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        processor = QuaRotProcessor(model, QuaRotProcessorConfig(export_extra_info=True), adapter)
        ids = torch.tensor([[1, 7, 2]])
        pixels = torch.randn(4, 3, 2, 2, 2, dtype=torch.float32)
        grid = torch.tensor([[1, 2, 2]])
        original = inject_vision_embeds(model, ids, None, pixels, grid)

        with patch.object(adapter, "_has_visual_module", return_value=True):
            processor.pre_run()
        hooks = model.model.language_model.embed_tokens._forward_pre_hooks.values()
        (hook,) = (item for item in hooks if isinstance(item, QuaRotExtraInfoHookIR))
        expected = original @ hook.rotation_info.global_rotation.to(original)
        torch.testing.assert_close(inject_vision_embeds(model, ids, None, pixels, grid), expected)
        processor.post_run()
        torch.testing.assert_close(inject_vision_embeds(model, ids, None, pixels, grid), expected)

    def test_vision_features_replace_image_placeholders(self):
        text_config = tiny_config()
        vision_config = self._vision_config(text_config)
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = SimpleNamespace(
            text_config=text_config,
            vision_config=vision_config,
            image_token_id=7,
            video_start_token_id=8,
            video_end_token_id=9,
        )
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        with tempfile.TemporaryDirectory() as tmp:
            adapter.model_path = Path(tmp)
            weights = VisionModel(vision_config).state_dict(prefix="model.visual.")
            weights.update(tiny_skeleton_weights())
            save_file(weights, str(adapter.model_path / "model.safetensors"))
            (adapter.model_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")}), encoding="utf-8"
            )
            with (
                patch.object(checkpoint, "has_visual_weights") as scan,
                patch.object(adapter, "_read_visual_state") as read,
            ):
                model = adapter.init_model()
                adapter.get_rotate_map(block_size=-1)
                scan.assert_not_called()
                read.assert_not_called()
        self.assertEqual(model.config.image_token_id, 7)
        self.assertEqual(model.config.video_start_token_id, 8)
        self.assertEqual(model.config.video_end_token_id, 9)
        self.assertFalse(hasattr(text_config, "image_token_id"))
        token_ids = torch.tensor([[1, 7, 2]])
        embeds = model.model.language_model.embed_tokens(token_ids)
        pixels = torch.randn(4, 3, 2, 2, 2)
        mixed = inject_vision_embeds(model, token_ids, embeds.clone(), pixels, torch.tensor([[1, 2, 2]]))
        self.assertTrue(torch.allclose(mixed[0, 0], embeds[0, 0]))
        self.assertFalse(torch.allclose(mixed[0, 1], embeds[0, 1]))

    def test_vision_rejects_incomplete_weight_map(self):
        vision_config = self._vision_config(tiny_config())
        weights = VisionModel(vision_config).state_dict(prefix="model.visual.")
        missing_key = "model.visual.merger.down_proj.weight"
        with tempfile.TemporaryDirectory() as tmp:
            save_file(weights, str(Path(tmp) / "model.safetensors"))
            weight_map = dict.fromkeys(weights, "model.safetensors")
            del weight_map[missing_key]
            for index in (weight_map, {}):
                with self.subTest(empty=not index):
                    adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
                    adapter.config = SimpleNamespace(vision_config=vision_config)
                    adapter.model_path = Path(tmp)
                    (adapter.model_path / "model.safetensors.index.json").write_text(
                        json.dumps({"weight_map": index}), encoding="utf-8"
                    )
                    with self.assertRaises(InvalidModelError) as error:
                        adapter._attach_visual_module(Transformer(tiny_config()))
                    self.assertIn(missing_key, str(error.exception))

    def test_flat_pixels_match_the_patch_layout(self):
        config = tiny_config()
        config.vision_config = SimpleNamespace(
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            hidden_size=8,
        )
        embed = VisionPatchEmbed(config.vision_config).eval()
        flat = torch.randn(4, 3 * 2 * 2 * 2)
        packed = flat.view(4, 3, 2, 2, 2)
        self.assertTrue(torch.allclose(embed(flat), embed(packed)))

    def test_image_tokens_get_distinct_mrope_axes(self):
        positions = language_mrope_positions(
            torch.tensor([[1, 7, 7, 2]]),
            torch.tensor([[0, 1, 1, 0]]),
            spatial_merge_size=2,
            image_grid_thw=torch.tensor([[1, 2, 4]]),
        )
        expected = torch.tensor([[[0, 1, 1, 3]], [[0, 1, 1, 3]], [[0, 1, 2, 3]]])
        self.assertTrue(torch.equal(positions, expected))

        config = tiny_config()
        config.vision_config = self._vision_config(config)
        model = Transformer(config).eval()
        captured = {}

        def remember_positions(_module, args):
            captured["position_ids"] = args[1].detach().clone()

        handle = model.model.language_model.rotary_emb.register_forward_pre_hook(remember_positions)
        try:
            model(
                input_ids=torch.tensor([[1, 7, 7, 2]]),
                image_grid_thw=torch.tensor([[1, 2, 4]]),
                mm_token_type_ids=torch.tensor([[0, 1, 1, 0]]),
            )
        finally:
            handle.remove()
        self.assertTrue(torch.equal(captured["position_ids"], expected))
        with self.assertRaises(ValueError):
            model(input_ids=torch.tensor([[1, 7, 7, 2]]), image_grid_thw=torch.tensor([[1, 2, 4]]))

    @patch("msmodelslim.model.glm_5_4.model_adapter.auto_convert_module_fp8_to_bf16")
    def test_mtp_always_loads_embedding_and_head_from_the_main_checkpoint(self, _convert):
        config = tiny_config()
        config.include_nextn_quant = True
        config.num_nextn_predict_layers = 1
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        prefix = f"model.language_model.layers.{config.num_hidden_layers}"
        mtp_weights = _attach_mtp_layer(config, config.num_hidden_layers).bfloat16().state_dict(prefix=f"{prefix}.")
        mtp_weights.pop(f"{prefix}.embed_tokens.weight")
        mtp_weights.pop(f"{prefix}.shared_head.head.weight")
        shape = (config.vocab_size, config.hidden_size)
        main_embed = torch.full(shape, 1.0, dtype=torch.bfloat16)
        main_head = torch.full_like(main_embed, 2.0)
        mtp_embed = torch.full_like(main_embed, 3.0)
        mtp_head = torch.full_like(main_embed, 4.0)
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())

        for has_embed, has_head in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(has_embed=has_embed, has_head=has_head), tempfile.TemporaryDirectory() as tmp:
                adapter.model_path = Path(tmp)
                weights = tiny_skeleton_weights()
                weights["model.language_model.embed_tokens.weight"] = main_embed
                weights["lm_head.weight"] = main_head
                weights.update(mtp_weights)
                if has_embed:
                    weights[f"{prefix}.embed_tokens.weight"] = mtp_embed
                if has_head:
                    weights[f"{prefix}.shared_head.head.weight"] = mtp_head
                shard = "model.safetensors"
                save_file(weights, str(adapter.model_path / shard))
                with patch.object(adapter, "get_weight_map", return_value=dict.fromkeys(weights, shard)):
                    model = adapter.init_model()
                    self.assertEqual(len(model.model.language_model.layers), 1)
                    with torch.no_grad():
                        model.model.language_model.embed_tokens.weight.zero_()
                        model.lm_head.weight.zero_()
                    block = adapter.load_decoder_if_not_exist(model, prefix, config.num_hidden_layers)
                torch.testing.assert_close(block.embed_tokens.weight, main_embed)
                torch.testing.assert_close(block.shared_head.head.weight, main_head)

    def test_preview_rotation_keeps_the_per_layer_commands(self):
        config = tiny_config()
        layer = DecoderLayer(config, 1)
        before = layer.self_attn.q_a_proj.weight.detach().clone()
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        with tempfile.TemporaryDirectory() as tmp:
            adapter.model_path = Path(tmp)
            adapter.get_ln_fuse_map()
            adapter.get_rotate_map(block_size=-1)
            fuse_keys = set(adapter._cached_ln_fuse)
            adapter._apply_preview_quarot(layer, 1)
            self.assertFalse(torch.equal(before, layer.self_attn.q_a_proj.weight.detach()))
            self.assertEqual(fuse_keys, set(adapter._cached_ln_fuse))
            self.assertIn(
                "model.language_model.layers.1.self_attn.q_a_proj",
                adapter._cached_rotate_pairs["rot"].right_rot,
            )
