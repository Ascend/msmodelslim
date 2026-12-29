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

import importlib.util
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# This image has huggingface-hub 2.x, which transformers 5.14 refuses to import.
# Preload the version helper and skip that one check before the package init runs.
if "transformers" not in sys.modules:
    _versions_path = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    _versions_path = _versions_path / "site-packages" / "transformers" / "utils" / "versions.py"
    if _versions_path.is_file() and "transformers.utils.versions" not in sys.modules:
        _spec = importlib.util.spec_from_file_location("transformers.utils.versions", _versions_path)
        _versions = importlib.util.module_from_spec(_spec)
        sys.modules["transformers.utils.versions"] = _versions
        _spec.loader.exec_module(_versions)
        _versions.require_version_core = lambda requirement: None

import torch  # pylint: disable=wrong-import-position

from msmodelslim.model.interface_hub import ModelInfoInterface
from msmodelslim.model.glm_5_4.loop import build_attention_masks, loop_bounds, replay_cycles
from msmodelslim.model.glm_5_4.model import (
    DampGate,
    DecoderLayer,
    Transformer,
    _attach_mtp_layer,
    has_indexer,
)
from msmodelslim.model.glm_5_4.model_adapter import GLM54ModelAdapter, iter_checkpoint_keys
import msmodelslim.model.glm_5_4.model_adapter as model_adapter_module
from msmodelslim.model.glm_5_4.quarot import get_rotate_map
from msmodelslim.utils.exception import InvalidModelError


def tiny_config():
    layers = 4
    return SimpleNamespace(
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        kv_lora_rank=32,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        intermediate_size=32,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-6,
        vocab_size=32,
        pad_token_id=0,
        num_hidden_layers=layers,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=1,
        loop_swa_window=2,
        rope_theta=10000.0,
        attention_bias=False,
        rope_parameters={"rope_theta": 10000.0, "mrope_section": [4, 2, 2]},
        layer_types=["indexed_attention"] * layers,
        indexer_types=["full"] * layers,
        mlp_layer_types=["sparse"] * layers,
    )


def tiny_skeleton_weights():
    config = tiny_config()
    config.num_hidden_layers = 1
    return Transformer(config).bfloat16().state_dict()


class TestCheckpointKeys(unittest.TestCase):
    def test_damp_and_indexer_aliases(self):
        damp = iter_checkpoint_keys("model.language_model.loop_damp_gates.1.weight")
        self.assertIn("loop_region_gate_1_1.weight", damp)
        self.assertIn("model.language_model.loop_region_gate_1_1.weight", damp)
        indexer = iter_checkpoint_keys("model.language_model.layers.3.self_attn.indexer.weights_proj.weight")
        self.assertIn(
            "model.language_model.layers.3.self_attn.indexer.indexers_proj.weight",
            indexer,
        )
        self.assertIn("model.language_model.layers.3.self_attn.indexers_proj.weight", indexer)

    def test_region_sum_must_match_physical_depth(self):
        config = tiny_config()
        config.loop_coda_layers = 2
        with self.assertRaises(InvalidModelError):
            loop_bounds(config)


class TestMtpIndexer(unittest.TestCase):
    """The MTP layer sits past ``indexer_types`` but still owns a full indexer."""

    def test_mtp_layer_past_physical_stack_has_indexer(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        self.assertEqual(len(config.indexer_types), config.num_hidden_layers)
        self.assertTrue(has_indexer(config, config.num_hidden_layers))

    def test_layers_outside_nextn_window_stay_without_indexer(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        self.assertFalse(has_indexer(config, config.num_hidden_layers + 1))

    def test_shared_marker_does_not_extend_to_mtp(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        config.indexer_types = ["s"] * config.num_hidden_layers
        self.assertFalse(has_indexer(config, 0))
        self.assertTrue(has_indexer(config, config.num_hidden_layers))

    def test_attach_mtp_layer_builds_indexer(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        layer = _attach_mtp_layer(config, config.num_hidden_layers)
        self.assertIsNotNone(layer.self_attn.indexer)
        params = set(dict(layer.named_parameters()))
        for name in ("self_attn.indexer.wk.weight", "self_attn.indexer.weights_proj.weight"):
            self.assertIn(name, params)

    def test_mtp_indexer_is_quarot_target(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        _, rot_pairs, _ = get_rotate_map(config, block_size=-1)
        prefix = f"model.language_model.layers.{config.num_hidden_layers}"
        self.assertIn(f"{prefix}.self_attn.indexer.wk", rot_pairs["rot"].right_rot)
        self.assertIn(f"{prefix}.self_attn.indexer.weights_proj", rot_pairs["rot"].right_rot)

    def test_dropped_checkpoint_keys_warns_only_when_module_is_missing(self):
        config = tiny_config()
        config.num_nextn_predict_layers = 1
        layer = _attach_mtp_layer(config, config.num_hidden_layers)
        prefix = f"model.language_model.layers.{config.num_hidden_layers}"
        weight_map = {
            f"{prefix}.self_attn.indexer.wk.weight": "shard.safetensors",
            f"{prefix}.self_attn.o_proj.weight": "shard.safetensors",
        }
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.get_weight_map = lambda: weight_map

        with patch.object(model_adapter_module, "get_logger") as logger:
            adapter._warn_dropped_checkpoint_keys(layer, prefix)
            logger.return_value.warning.assert_not_called()

        layer.self_attn.indexer = None
        with patch.object(model_adapter_module, "get_logger") as logger:
            adapter._warn_dropped_checkpoint_keys(layer, prefix)
            logger.return_value.warning.assert_called_once()


class TestCalibrationFixes(unittest.TestCase):
    def test_padding_removes_pad_keys_from_both_masks(self):
        hidden = torch.zeros(1, 4, 8)
        padding = torch.tensor([[1, 1, 1, 0]])
        causal, window = build_attention_masks(hidden, window=4, padding_mask=padding)
        pad = torch.finfo(hidden.dtype).min
        self.assertTrue(torch.equal(causal[:, :, :, 3], torch.full_like(causal[:, :, :, 3], pad)))
        self.assertTrue(torch.equal(window[:, :, :, 3], torch.full_like(window[:, :, :, 3], pad)))
        self.assertEqual(causal[0, 0, 2, 2].item(), 0.0)
        self.assertEqual(window[0, 0, 2, 2].item(), 0.0)

    def test_damp_preview_copy_is_not_rotated_again(self):
        config = tiny_config()
        gate = DampGate(config)
        with torch.no_grad():
            gate.weight.fill_(0.25)
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter._hidden_rot = (
            torch.arange(config.hidden_size, dtype=torch.float32).unsqueeze(0).expand(config.hidden_size, -1)
        )
        clone = adapter._clone_damp_gate(gate)
        self.assertTrue(torch.equal(clone.weight, gate.weight))
        self.assertTrue(torch.equal(clone.bias, gate.bias))


class TestLoopReplay(unittest.TestCase):
    def test_replay_runs_both_cycles_from_saved_records(self):
        torch.manual_seed(0)
        config = tiny_config()
        model = Transformer(config)
        layer = model.model.language_model.layers[1]
        hidden = torch.randn(1, 4, config.hidden_size)
        position_ids = torch.arange(4).unsqueeze(0)
        position_embeddings = model.model.language_model.rotary_emb(hidden, position_ids)

        attention_mask, window_mask = build_attention_masks(hidden, config.loop_swa_window)
        kwargs = {
            "attention_mask": attention_mask,
            "position_embeddings": position_embeddings,
            "loop_window_mask": window_mask,
            "prev_topk_indices": None,
            "loop_prefix_key_values": None,
        }
        cycle0, topk, kv = layer(hidden, **kwargs)
        cycle1, _, _ = layer(
            hidden,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            loop_window_mask=window_mask,
            prev_topk_indices=topk,
            loop_prefix_key_values=kv,
        )
        self.assertFalse(torch.allclose(cycle0, cycle1))

        replayed = replay_cycles(
            layer,
            [
                {"hidden": hidden, "kwargs": kwargs},
                {
                    "hidden": hidden + 0.5,
                    "kwargs": {
                        **kwargs,
                        "prev_topk_indices": topk,
                        "loop_prefix_key_values": kv,
                    },
                },
            ],
        )
        single = layer(hidden, **kwargs)
        self.assertEqual(len(single), 3)
        self.assertEqual(len(replayed), 2)
        self.assertTrue(torch.allclose(replayed[0], cycle0))
        self.assertFalse(torch.allclose(replayed[1], cycle0))

    @patch("msmodelslim.model.glm_5_4.model_adapter.auto_convert_module_fp8_to_bf16")
    def test_forward_schedule_yields_each_physical_layer_once(self, _convert):
        torch.manual_seed(0)
        config = tiny_config()
        model = Transformer(config)
        bank = {}
        for idx, layer in enumerate(model.model.language_model.layers):
            prefix = f"model.language_model.layers.{idx}"
            bank[prefix] = {name: value.detach().clone() for name, value in layer.named_parameters()}

        with tempfile.TemporaryDirectory() as tmp:
            adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
            adapter.model_type = "GLM-5.4"
            adapter.model_path = Path(tmp)
            adapter.trust_remote_code = False
            adapter.config = config

            def get_state_dict(module, prefix=""):
                del module
                saved = bank.get(prefix, {})
                return {name: value.clone() for name, value in saved.items()}

            adapter.get_state_dict = get_state_dict
            generator = adapter.generate_model_forward(model, torch.randint(0, config.vocab_size, (1, 4)))
            names = []
            previous_shared = None
            request = next(generator)
            while request is not None:
                names.append(request.name)
                replay = request.kwargs.get("_loop_replay")
                output = request.module(*request.args, **request.kwargs)
                if replay is not None:
                    self.assertEqual(len(replay), config.loop_cycles)
                    self.assertIsNone(replay[0]["kwargs"]["loop_prefix_key_values"])
                    self.assertIsNotNone(replay[1]["kwargs"]["loop_prefix_key_values"])
                    sent = (output[0] + 1, output[1] + 10)
                    if previous_shared is not None:
                        self.assertTrue(torch.allclose(replay[0]["hidden"], (previous_shared[0] - 1).cpu()))
                        self.assertFalse(torch.allclose(replay[0]["hidden"], previous_shared[0].cpu()))
                        self.assertFalse(torch.allclose(replay[1]["hidden"], previous_shared[1].cpu()))
                    previous_shared = sent
                    try:
                        request = generator.send(sent)
                    except StopIteration:
                        request = None
                else:
                    if request.name.endswith(".3"):
                        self.assertTrue(torch.allclose(request.args[0].detach().cpu(), adapter._loop_coda_hidden))
                        if previous_shared is not None:
                            self.assertFalse(torch.allclose(request.args[0].detach().cpu(), previous_shared[0].cpu()))
                        else:
                            self.fail("Expected a shared-layer replay before the coda layer")
                    try:
                        request = generator.send(output)
                    except StopIteration:
                        request = None

        self.assertEqual(
            names,
            [
                "model.language_model.layers.0",
                model_adapter_module._PREVIEW_BARRIER_NAME,
                "model.language_model.layers.1",
                "model.language_model.layers.2",
                "model.language_model.layers.3",
            ],
        )
        self.assertEqual(adapter.get_model_pedigree(), "glm_5_4")
        subgraphs = " ".join(
            target for item in adapter.get_adapter_config_for_subgraph() for target in item.mapping.targets
        )
        self.assertIn("model.language_model.layers.0.self_attn.o_proj", subgraphs)
        self.assertNotIn("layers.78", subgraphs)


class TestCalibrationForward(unittest.TestCase):
    def test_adapter_implements_model_info_interface(self):
        self.assertTrue(issubclass(GLM54ModelAdapter, ModelInfoInterface))

    def test_calibration_forward_still_stops_at_layer_zero(self):
        skeleton = Transformer(tiny_config())
        seen = []
        for layer in skeleton.model.language_model.layers:
            layer.register_forward_pre_hook(
                lambda module, args, kwargs, layer_idx=layer.layer_idx: seen.append(layer_idx),
                with_kwargs=True,
            )
        skeleton(torch.randint(0, 32, (1, 4)))
        self.assertEqual(seen, [0])

    def test_preview_shared_single_sample_matches_original_region(self):
        """Per-layer replay records must carry the real layer input for each cycle."""
        torch.manual_seed(0)
        config = tiny_config()
        model = Transformer(config)
        layer1 = model.model.language_model.layers[1]
        hidden = torch.randn(1, 4, config.hidden_size)
        position_ids = torch.arange(4).unsqueeze(0)
        position_embeddings = model.model.language_model.rotary_emb(hidden, position_ids)
        attention_mask, window_mask = build_attention_masks(hidden, config.loop_swa_window)

        def run_layer(layer_idx, hidden, kwargs):
            return layer1(hidden, **kwargs)

        cycle_inputs = {}

        def blend_cycle(cycle, cycle_input, cycle_output):
            cycle_inputs[cycle] = cycle_input.detach().clone()
            return cycle_output

        from msmodelslim.model.glm_5_4.loop import preview_shared_region

        records, coda, topk = preview_shared_region(
            config, hidden, attention_mask, window_mask, position_embeddings, None, run_layer, blend_cycle
        )
        self.assertEqual(len(records[1]), config.loop_cycles)
        self.assertIsNone(records[1][0]["kwargs"]["loop_prefix_key_values"])
        self.assertIsNotNone(records[1][1]["kwargs"]["loop_prefix_key_values"])
        # Cycle-0 first record input is the prelude hidden.
        self.assertTrue(torch.allclose(records[1][0]["hidden"], hidden.detach().cpu()))
        # Cycle-1 first record input must be the cycle-0 blend input, not a stale copy.
        self.assertTrue(torch.allclose(records[1][1]["hidden"], cycle_inputs[1].cpu()))

    def test_save_preprocess_restores_loop_region_gate_names(self):
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        # Module-level prefix is what the saver passes (named_modules), no suffix.
        prefix, module = adapter.ascendv1_save_module_preprocess(
            "model.language_model.loop_damp_gates.0", object(), None
        )
        self.assertEqual(prefix, "loop_region_gate_1_0")
        # Parameter-level prefixes still work for direct calls.
        prefix, module = adapter.ascendv1_save_module_preprocess(
            "model.language_model.loop_damp_gates.0.weight", object(), None
        )
        self.assertEqual(prefix, "loop_region_gate_1_0.weight")
        prefix, _ = adapter.ascendv1_save_module_preprocess(
            "model.language_model.loop_damp_gates.1.bias", object(), None
        )
        self.assertEqual(prefix, "loop_region_gate_1_1.bias")
        # Non-gate keys pass through unchanged.
        prefix, _ = adapter.ascendv1_save_module_preprocess(
            "model.language_model.layers.3.self_attn.o_proj.weight", object(), None
        )
        self.assertEqual(prefix, "model.language_model.layers.3.self_attn.o_proj.weight")

    def test_preview_shared_batches_across_samples_without_runner_support(self):
        """Multiple generators sharing one adapter must batch the sweep via a barrier.

        Each sample yields the no-op barrier request first; once every sample has
        registered, the shared layers are loaded once per cycle and each sample
        resumes with its own slice, so no runner hook is needed.
        """
        torch.manual_seed(0)
        config = tiny_config()
        model = Transformer(config)
        sample_count = 3
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        adapter._model_path = Path("")
        adapter._preview_pending = []
        adapter._preview_results = None
        adapter._preview_consumed = 0

        inputs = []
        for _ in range(sample_count):
            hidden = torch.randn(1, 4, config.hidden_size)
            position_ids = torch.arange(4).unsqueeze(0)
            position_embeddings = model.model.language_model.rotary_emb(hidden, position_ids)
            attention_mask, window_mask = build_attention_masks(hidden, config.loop_swa_window)
            inputs.append((hidden, attention_mask, window_mask, position_embeddings))

        loaded = []
        original_load = model_adapter_module.GLM54ModelAdapter.load_decoder_if_not_exist

        def counting_load(self_, model_, name, idx):
            loaded.append(idx)
            return original_load(self_, model_, name, idx)

        checkpoint = dict(model.named_modules())
        adapter.get_state_dict = lambda module, prefix: checkpoint[prefix].state_dict()
        with patch.object(GLM54ModelAdapter, "load_decoder_if_not_exist", counting_load):
            generators = [
                adapter._preview_shared(model, hidden, mask, window, pos, None) for hidden, mask, window, pos in inputs
            ]
            # First lockstep round: every sample stops at the no-op barrier.
            barriers = [next(gen) for gen in generators]
            self.assertEqual({req.name for req in barriers}, {model_adapter_module._PREVIEW_BARRIER_NAME})
            self.assertFalse(loaded, "layers must not load before every sample registers")
            # Second round: each sample resumes and should get its own slice.
            # ``_preview_shared`` is a generator whose return value arrives as
            # StopIteration.value.
            results = []
            for gen in generators:
                try:
                    gen.send(None)
                    raise AssertionError("expected _preview_shared to return via StopIteration")
                except StopIteration as stop:
                    results.append(stop.value)

        start = int(config.loop_prelude_layers)
        end = start + int(config.loop_layers)
        # Loaded once per (cycle, layer), never per sample.
        self.assertEqual(loaded, list(range(start, end)) * int(config.loop_cycles))
        self.assertEqual(len(results), sample_count)
        for sample_idx, (records, coda_hidden, _) in enumerate(results):
            self.assertEqual(len(records[start]), int(config.loop_cycles))
            self.assertTrue(torch.allclose(records[start][0]["hidden"], inputs[sample_idx][0].cpu()))
            self.assertEqual(tuple(coda_hidden.shape), tuple(inputs[sample_idx][0].shape))
        # The barrier state is cleared once every sample consumed its slice.
        self.assertEqual(adapter._preview_pending, [])
        self.assertIsNone(adapter._preview_results)


class TestMtpCalibrationOrder(unittest.TestCase):
    def test_mtp_token_shift_matches_next_token_alignment(self):
        # Explicit expectations keep the reference independent of the helper.
        cases = (
            ([[11, 22, 33], [0, 11, 22]], [[22, 33, 0], [11, 22, 0]]),
            ([[11, 0, 22], [11, 22, 0]], [[11, 22, 0], [11, 22, 0]]),
            ([[11], [0]], [[0], [0]]),
        )
        for inputs, expected in cases:
            with self.subTest(inputs=inputs):
                ids = torch.tensor(inputs, dtype=torch.long)
                original = ids.clone()
                shifted = model_adapter_module._remove_zero_and_shift(ids)
                torch.testing.assert_close(shifted, torch.tensor(expected, dtype=ids.dtype))
                torch.testing.assert_close(ids, original)

    @torch.no_grad()
    def test_mtp_inputs_and_logits_match_reference_with_rotation_and_smooth(self):
        from msmodelslim.core.base.protocol import BatchProcessRequest
        from msmodelslim.core.quantization_algorithm.quarot.offline_quarot.quarot import (
            QuaRotProcessor,
            QuaRotProcessorConfig,
        )
        from msmodelslim.core.quantization_algorithm.anti_outlier.flex_smooth.processor import (
            FlexSmoothQuantProcessor,
            FlexSmoothQuantProcessorConfig,
        )
        from msmodelslim.model.glm_5_4.model import RMSNorm

        for use_rotation in (False, True):
            with self.subTest(rotation=use_rotation):
                torch.manual_seed(42)
                config = tiny_config()
                config.include_nextn_quant = True
                config.num_nextn_predict_layers = 1
                config.layer_types.append("indexed_attention")
                config.indexer_types.append("full")
                reference = Transformer(config).float().eval()
                # Unit norm weights would hide an omitted or repeated fusion.
                for module in reference.modules():
                    if isinstance(module, RMSNorm):
                        module.weight.uniform_(0.7, 1.3)
                model = copy.deepcopy(reference)
                adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
                adapter.config = config
                idx = config.num_hidden_layers
                block = model.model.language_model.layers[idx]
                ref_block = reference.model.language_model.layers[idx]
                q = torch.eye(config.hidden_size)
                quarot = None
                if use_rotation:
                    quarot = QuaRotProcessor(
                        model,
                        QuaRotProcessorConfig(online=False, block_size=-1, export_extra_info=False),
                        adapter,
                    )
                    with patch.object(adapter, "_has_visual_module", return_value=False):
                        quarot.pre_run()
                    q = adapter._hidden_rot.float()

                generators, ref_inputs, ref_logits = [], [], []
                for _ in range(3):
                    hidden = torch.randn(1, 8, config.hidden_size)
                    ids = torch.randint(1, config.vocab_size, (1, 8))
                    mask, window = build_attention_masks(hidden, config.loop_swa_window)
                    pos = reference.model.language_model.rotary_emb(hidden, torch.arange(8).unsqueeze(0))
                    original_logits = reference.lm_head(reference.model.language_model.norm(hidden))
                    rotated_logits = model.lm_head(model.model.language_model.norm(hidden @ q))
                    torch.testing.assert_close(rotated_logits, original_logits, atol=2e-6, rtol=2e-5)
                    self.assertTrue(
                        torch.equal(
                            rotated_logits[:, -1].argmax(-1),
                            original_logits[:, -1].argmax(-1),
                        )
                    )
                    # No zero tokens: independently align h[t] with embedding(token[t+1]).
                    next_ids = torch.cat((ids[:, 1:], original_logits[:, -1:].argmax(-1)), dim=1)
                    mtp_input = ref_block.eh_proj(
                        torch.cat(
                            (
                                ref_block.enorm(ref_block.embed_tokens(next_ids)),
                                ref_block.hnorm(hidden),
                            ),
                            dim=-1,
                        )
                    )
                    out, _, _ = ref_block(
                        mtp_input,
                        attention_mask=mask,
                        loop_window_mask=window,
                        position_embeddings=pos,
                    )
                    ref_inputs.append(mtp_input @ q)
                    ref_logits.append(ref_block.shared_head.head(ref_block.shared_head.norm(out)))
                    generators.append(
                        adapter._yield_mtp(
                            model,
                            idx,
                            hidden @ q,
                            {"input_ids": ids},
                            mask,
                            window,
                            pos,
                            None,
                        )
                    )

                with patch.object(adapter, "_mtp_hidden", wraps=adapter._mtp_hidden) as prepare:
                    requests = [next(generator) for generator in generators]
                    self.assertEqual(prepare.call_count, 0, "request creation must not project MTP inputs")
                    batch = BatchProcessRequest(
                        requests[0].name,
                        block,
                        [(r.args, r.kwargs) for r in requests],
                    )
                    if quarot is not None:
                        quarot.preprocess(batch)
                    actual_inputs = []
                    hook = block.input_layernorm.register_forward_pre_hook(
                        lambda _module, args, captured=actual_inputs: captured.append(args[0].detach().clone())
                    )
                    smooth = FlexSmoothQuantProcessor(
                        model,
                        FlexSmoothQuantProcessorConfig(
                            alpha=0.5,
                            beta=0.5,
                            enable_subgraph_type=["norm-linear"],
                        ),
                        adapter,
                    )
                    try:
                        smooth.preprocess(batch)
                        smooth.process(batch)
                        smooth.postprocess(batch)
                        self.assertEqual(prepare.call_count, 3)
                        for actual, expected in zip(actual_inputs, ref_inputs):
                            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                        # Subsequent processors must recompute inputs with the current weights.
                        smooth.process(batch)
                        self.assertEqual(prepare.call_count, 6)
                        for output, expected in zip(batch.outputs, ref_logits):
                            logits = block.shared_head.head(block.shared_head.norm(output[0]))
                            torch.testing.assert_close(logits, expected, atol=3e-6, rtol=3e-5)
                    finally:
                        hook.remove()
                        for generator in generators:
                            generator.close()
                    self.assertNotIn("forward", block.__dict__)

                head_before = model.lm_head.weight.detach().clone()
                mtp_before = {name: weight.clone() for name, weight in block.state_dict().items()}
                if quarot is not None:
                    quarot.post_run()
                # No main-head or MTP transformations may remain for post_run.
                torch.testing.assert_close(model.lm_head.weight, head_before, atol=0, rtol=0)
                for name, weight in block.state_dict().items():
                    torch.testing.assert_close(weight, mtp_before[name], atol=0, rtol=0)

    @torch.no_grad()
    def test_mtp_recomputes_projection_and_restores_forward_on_completion(self):
        from msmodelslim.core.base.protocol import BatchProcessRequest
        from msmodelslim.core.quantization_algorithm.quant.linear import LinearProcessorConfig, LinearQuantProcessor

        config = tiny_config()
        config.include_nextn_quant = True
        config.num_nextn_predict_layers = 1
        config.layer_types.append("indexed_attention")
        config.indexer_types.append("full")
        model = Transformer(config).eval()
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        block = model.model.language_model.layers[config.num_hidden_layers]
        hidden = torch.randn(1, 4, config.hidden_size)
        ids = torch.tensor([[1, 2, 3, 0]])
        mask, window = build_attention_masks(hidden, config.loop_swa_window)
        pos = model.model.language_model.rotary_emb(hidden, torch.arange(4).unsqueeze(0))
        gen = adapter._yield_mtp(
            model,
            config.num_hidden_layers,
            hidden,
            {"input_ids": ids},
            mask,
            window,
            pos,
            None,
        )
        request = next(gen)
        first = block(*request.args, **request.kwargs)
        block.eh_proj.weight.mul_(1.5)
        second = block(*request.args, **request.kwargs)
        projected = adapter._mtp_hidden(model, block, hidden, {"input_ids": ids})
        self.assertEqual(projected.shape, hidden.shape)
        expected = DecoderLayer.forward(
            block,
            projected,
            attention_mask=mask,
            loop_window_mask=window,
            position_embeddings=pos,
        )
        self.assertFalse(torch.allclose(first[0], second[0]))
        torch.testing.assert_close(second[0], expected[0])
        quant = LinearQuantProcessor(
            model,
            LinearProcessorConfig(
                qconfig={
                    "act": {"dtype": "int8", "scope": "per_token", "symmetric": True, "method": "minmax"},
                    "weight": {"dtype": "int8", "scope": "per_channel", "symmetric": True, "method": "minmax"},
                },
                include=["*.eh_proj"],
            ),
            adapter,
        )
        batch = BatchProcessRequest(request.name, block, [(request.args, request.kwargs)])
        quant.preprocess(batch)
        quant.process(batch)
        quant.postprocess(batch)
        quantized = block(*request.args, **request.kwargs)
        self.assertTrue(torch.isfinite(quantized[0]).all())
        self.assertNotIsInstance(block.eh_proj, torch.nn.Linear)
        with self.assertRaises(StopIteration) as stop:
            gen.send(quantized)
        torch.testing.assert_close(stop.exception.value[0], quantized[0])
        self.assertNotIn("forward", block.__dict__)

    @torch.no_grad()
    @patch("msmodelslim.model.glm_5_4.model_adapter.auto_convert_module_fp8_to_bf16")
    def test_full_generator_defers_mtp_input_until_processor_forward(self, _convert):
        from msmodelslim.core.base.protocol import BatchProcessRequest
        from msmodelslim.core.quantization_algorithm.quarot.offline_quarot.quarot import (
            QuaRotProcessor,
            QuaRotProcessorConfig,
        )

        config = tiny_config()
        config.include_nextn_quant = True
        config.num_nextn_predict_layers = 1
        config.indexer_types.append("full")
        model = Transformer(config).eval()
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        adapter._model_path = Path("")
        bank = {
            f"model.language_model.layers.{idx}": copy.deepcopy(layer.state_dict())
            for idx, layer in enumerate(model.model.language_model.layers)
        }
        quarot = QuaRotProcessor(
            model,
            QuaRotProcessorConfig(online=False, block_size=-1, export_extra_info=False),
            adapter,
        )
        with (
            patch.object(adapter, "_has_visual_module", return_value=False),
            patch.object(
                adapter,
                "_mtp_layer_ids",
                return_value=[config.num_hidden_layers],
            ),
            patch.object(adapter, "get_state_dict", side_effect=lambda module, prefix="": copy.deepcopy(bank[prefix])),
            patch.object(adapter, "_mtp_hidden", wraps=adapter._mtp_hidden) as prepare,
        ):
            quarot.pre_run()
            generator = adapter.generate_model_forward(model, {"input_ids": torch.tensor([[1, 2, 3, 4]])})
            feedback = None
            mtp_seen = False
            while True:
                try:
                    request = generator.send(feedback)
                except StopIteration:
                    break
                self.assertEqual(prepare.call_count, 0)
                quarot.preprocess(BatchProcessRequest(request.name, request.module))
                feedback = request.module(*request.args, **request.kwargs)
                if request.name == f"model.language_model.layers.{config.num_hidden_layers}":
                    mtp_seen = True
                    self.assertEqual(prepare.call_count, 1)
            self.assertTrue(mtp_seen)
            self.assertNotIn("forward", model.model.language_model.layers[-1].__dict__)


class TestPreviewDevice(unittest.TestCase):
    def test_cpu_cache_uses_active_rank_npu(self):
        cpu = torch.device("cpu")
        selected = object()
        npu = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True, current_device=lambda: 3)
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch, "device", return_value=selected) as device,
        ):
            self.assertIs(GLM54ModelAdapter._preview_execution_device(cpu), selected)
            device.assert_called_once_with("npu:3")

        for available, initialized in ((False, False), (True, False)):
            npu = SimpleNamespace(
                is_available=lambda value=available: value, is_initialized=lambda value=initialized: value
            )
            with self.subTest(available=available, initialized=initialized), patch.object(torch, "npu", npu):
                self.assertEqual(GLM54ModelAdapter._preview_execution_device(cpu), cpu)
        accelerator = torch.device("cuda:2")
        self.assertEqual(GLM54ModelAdapter._preview_execution_device(accelerator), accelerator)

    @torch.no_grad()
    def test_both_preview_paths_use_execution_device_and_preserve_two_cycles(self):
        for count in (1, 3):
            with self.subTest(samples=count):
                self._check_preview_paths(count)

    def _check_preview_paths(self, count):
        from msmodelslim.model.glm_5_4.loop import damp_blend, preview_shared_region

        # cpu:0 is distinct from a CPU tensor's device (cpu), but executable on
        # this CPU-only host. NPU rank selection is tested separately above.
        execution_device = torch.device("cpu:0")
        torch.manual_seed(0)
        config = tiny_config()
        model = Transformer(config)
        layers = model.model.language_model.layers
        gates = model.model.language_model.loop_damp_gates
        adapter = GLM54ModelAdapter.__new__(GLM54ModelAdapter)
        adapter.config = config
        inputs, expected = [], []
        for _ in range(count):
            hidden = torch.randn(1, 4, config.hidden_size)
            mask, window = build_attention_masks(hidden, config.loop_swa_window)
            pos = model.model.language_model.rotary_emb(hidden, torch.arange(4).unsqueeze(0))
            inputs.append((hidden, mask, window, pos, None))
            expected.append(
                preview_shared_region(
                    config,
                    *inputs[-1],
                    run_layer=lambda idx, h, kw: layers[idx](h, **kw),
                    blend_cycle=lambda cycle, x, y: damp_blend(gates[cycle], x, y),
                )
            )

        def load_layer(model_, idx, device):
            self.assertIs(model_, model)
            self.assertEqual(device, execution_device)
            return layers[idx].to(device)

        with (
            patch.object(adapter, "_preview_execution_device", return_value=execution_device),
            patch.object(adapter, "_load_preview_layer", side_effect=load_layer) as load,
            patch.object(adapter, "_release_preview_layer") as release,
            patch.object(adapter, "_apply_preview_quarot"),
            patch.object(model_adapter_module, "damp_blend", wraps=damp_blend) as blend,
        ):
            generators = [adapter._preview_shared(model, *sample) for sample in inputs]
            for generator in generators:
                next(generator)
            actual = []
            for generator in generators:
                with self.assertRaises(StopIteration) as stop:
                    generator.send(None)
                actual.append(stop.exception.value)
        self.assertEqual([call.args[1] for call in load.call_args_list], [1, 2, 1, 2])
        self.assertEqual(release.call_count, 4)
        self.assertEqual(blend.call_count, count * config.loop_cycles)
        for result, reference in zip(actual, expected):
            records, hidden, topk = result
            ref_records, ref_hidden, ref_topk = reference
            torch.testing.assert_close(hidden, ref_hidden)
            torch.testing.assert_close(topk, ref_topk)
            self.assertEqual(hidden.device.type, "cpu")
            for idx, cycles in records.items():
                self.assertEqual(len(cycles), 2)
                for cycle, record in enumerate(cycles):
                    torch.testing.assert_close(record["hidden"], ref_records[idx][cycle]["hidden"])
                    self.assertEqual(record["hidden"].device.type, "cpu")
                self.assertIsNone(cycles[0]["kwargs"]["loop_prefix_key_values"])
                for kv in cycles[1]["kwargs"]["loop_prefix_key_values"]:
                    self.assertEqual(kv.device.type, "cpu")

    def test_decoder_moves_cpu_inputs_and_nested_kwargs_to_weight_device(self):
        # Meta exercises cross-device routing without requiring NPU hardware.
        config = tiny_config()
        config.mlp_layer_types = ["dense"] * config.num_hidden_layers
        layer = DecoderLayer(config, 0).to("meta")
        hidden = torch.randn(1, 4, config.hidden_size)
        mask, window = build_attention_masks(hidden, config.loop_swa_window)
        topk = torch.zeros(1, 4, 1, dtype=torch.long)
        kv = (torch.randn(1, 4, 2), torch.randn(1, 4, 2))

        def attention(h, **kwargs):
            self.assertEqual(h.device.type, "meta")
            for name in ("attention_mask", "loop_window_mask", "prev_topk_indices"):
                self.assertEqual(kwargs[name].device.type, "meta")
            for name in ("position_embeddings", "loop_prefix_key_values"):
                for tensor in kwargs[name]:
                    self.assertEqual(tensor.device.type, "meta")
            self.assertEqual(kwargs["prev_topk_indices"].dtype, torch.long)
            return h, kwargs["prev_topk_indices"], kwargs["loop_prefix_key_values"]

        with patch.object(layer.self_attn, "forward", side_effect=attention):
            out, _, _ = layer(
                hidden,
                attention_mask=mask,
                loop_window_mask=window,
                position_embeddings=kv,
                prev_topk_indices=topk,
                loop_prefix_key_values=kv,
            )
        self.assertEqual(out.device.type, "meta")


if __name__ == "__main__":
    unittest.main()
