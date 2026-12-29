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

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from msmodelslim.utils.exception import InvalidModelError


def loop_bounds(config) -> Tuple[int, int, int, int, int]:
    """Return prelude, shared length, cycles, coda, sliding-window size.

    Physical depth is prelude + shared + coda. Effective depth walks the shared
    block ``loop_cycles`` times.
    """
    required = ("loop_prelude_layers", "loop_layers", "loop_cycles", "loop_coda_layers")
    missing = [name for name in required if getattr(config, name, None) is None]
    if missing:
        raise InvalidModelError(
            f"GLM-5.4 config is missing loop fields: {missing}",
            action="Set loop_prelude_layers, loop_layers, loop_cycles and loop_coda_layers on the text config.",
        )
    prelude = int(config.loop_prelude_layers)
    shared = int(config.loop_layers)
    cycles = int(config.loop_cycles)
    coda = int(config.loop_coda_layers)
    window = int(getattr(config, "loop_swa_window", 128))
    physical = int(config.num_hidden_layers)
    if prelude < 0 or shared < 0 or coda < 0 or cycles < 1 or window < 1:
        raise InvalidModelError(
            f"Invalid GLM-5.4 loop bounds prelude={prelude} shared={shared} cycles={cycles} coda={coda} window={window}",
            action="Check the text config loop_* fields.",
        )
    if prelude + shared + coda != physical:
        raise InvalidModelError(
            f"loop regions {prelude}+{shared}+{coda} != num_hidden_layers {physical}",
            action="The physical layer count must equal prelude + shared + coda. MTP layers are not part of this sum.",
        )
    return prelude, shared, cycles, coda, window


def build_attention_masks(
    hidden: torch.Tensor,
    window: int,
    padding_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal mask and causal sliding-window mask, both additive, shape [B, 1, S, S].

    ``padding_mask`` is the 1D or 2D tokenizer mask (1 or True keeps a key). Pad keys are
    removed from both masks. A mask that is already rank 3 or higher is left unused.
    """
    seq_len = hidden.shape[1]
    positions = torch.arange(seq_len, device=hidden.device)
    causal = positions.view(1, -1) <= positions.view(-1, 1)
    sliding = causal & ((positions.view(-1, 1) - positions.view(1, -1)) < window)
    batch = hidden.shape[0]
    key_keep = _padding_key_keep(padding_mask, batch, seq_len, hidden.device)
    if key_keep is None:
        causal = causal.view(1, 1, seq_len, seq_len)
        sliding = sliding.view(1, 1, seq_len, seq_len)
        if batch != 1:
            causal = causal.expand(batch, -1, -1, -1)
            sliding = sliding.expand(batch, -1, -1, -1)
    else:
        causal = causal.view(1, 1, seq_len, seq_len) & key_keep
        sliding = sliding.view(1, 1, seq_len, seq_len) & key_keep
    min_value = torch.finfo(hidden.dtype).min
    causal_mask = torch.zeros(causal.shape[0], 1, seq_len, seq_len, dtype=hidden.dtype, device=hidden.device)
    window_mask = torch.zeros_like(causal_mask)
    return causal_mask.masked_fill(~causal, min_value), window_mask.masked_fill(~sliding, min_value)


def _padding_key_keep(padding_mask: Optional[torch.Tensor], batch: int, seq_len: int, device: torch.device):
    if padding_mask is None or padding_mask.ndim > 2 or padding_mask.shape[-1] != seq_len:
        return None
    valid = padding_mask.to(device=device)
    if valid.ndim == 1:
        valid = valid.unsqueeze(0)
    if valid.dtype != torch.bool:
        valid = valid != 0
    if valid.shape[0] == 1 and batch > 1:
        valid = valid.expand(batch, -1)
    if valid.shape[0] != batch:
        return None
    return valid.view(batch, 1, 1, seq_len)


def damp_blend(gate: nn.Linear, cycle_input: torch.Tensor, cycle_output: torch.Tensor) -> torch.Tensor:
    """h = x + sigmoid(gate(rms(x))) * (y - x). Gate is applied to the cycle input, not the output."""
    gate_input = F.rms_norm(cycle_input.float(), (cycle_input.shape[-1],))
    weight = gate.weight.float()
    bias = None if gate.bias is None else gate.bias.float()
    beta = torch.sigmoid(F.linear(gate_input, weight, bias))
    return cycle_input + beta.to(dtype=cycle_output.dtype) * (cycle_output - cycle_input)


def _to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().to("cpu")
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _preview_records_for_cycle(
    cycle: int,
    shared_kwargs: Dict[str, Any],
    hidden: torch.Tensor,
    current_topk: Optional[torch.Tensor],
    first_topk: List[Any],
    first_kv: List[Any],
    layer_idx: int,
    offset: int,
) -> Tuple[Dict[str, Any], Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """Build the replay record and the on-device kwargs for one (sample, cycle, layer).

    Cycle 0 stores Top-K and compressed KV; later cycles reuse them. The record
    kwargs are CPU copies; the returned ``prev_dev`` / ``prefix_dev`` stay on the
    hidden device so ``run_layer`` can forward them directly.
    """
    prev = current_topk if cycle == 0 else first_topk[offset]
    prefix = None if cycle == 0 else first_kv[offset]
    prev_dev = None if prev is None else prev.to(device=hidden.device)
    prefix_dev = None if prefix is None else tuple(item.to(device=hidden.device) for item in prefix)
    record = {
        "hidden": hidden.detach().to("cpu"),
        "kwargs": {
            **shared_kwargs,
            "prev_topk_indices": None if prev_dev is None else prev_dev.detach().to("cpu"),
            "loop_prefix_key_values": None if prefix_dev is None else _to_cpu(prefix_dev),
        },
    }
    layer_kwargs = {
        "attention_mask": shared_kwargs["attention_mask"].to(device=hidden.device, dtype=hidden.dtype),
        "loop_window_mask": shared_kwargs["loop_window_mask"].to(device=hidden.device, dtype=hidden.dtype),
        "position_embeddings": tuple(
            item.to(device=hidden.device, dtype=hidden.dtype) for item in shared_kwargs["position_embeddings"]
        ),
        "prev_topk_indices": prev_dev,
        "loop_prefix_key_values": prefix_dev,
    }
    return record, prev_dev, prefix_dev, layer_kwargs


def preview_shared_region(
    config,
    hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    window_mask: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    initial_topk: Optional[torch.Tensor],
    run_layer: Callable,
    blend_cycle: Callable,
) -> Tuple[Dict[int, list], torch.Tensor, Optional[torch.Tensor]]:
    """Float preview of the shared block.

    Each physical layer is invoked ``loop_cycles`` times. Cycle 0 stores Top-K and
    compressed KV. Later cycles reuse that Top-K and prefix KV and apply the
    sliding window to the current bank. Returns per-layer replay records, the
    hidden state that feeds the coda, and the cycle-0 Top-K chain tail.

    Hidden states and replay records are cached on CPU. ``run_layer`` must move
    inputs to the layer's execution device (as DecoderLayer.forward does), and
    ``blend_cycle`` must likewise move its inputs to the gate's execution device.
    """
    prelude, shared, cycles, _, _ = loop_bounds(config)
    start = prelude
    end = prelude + shared
    records: Dict[int, list] = {idx: [] for idx in range(start, end)}
    shared_kwargs = {
        "attention_mask": _to_cpu(attention_mask),
        "loop_window_mask": _to_cpu(window_mask),
        "position_embeddings": _to_cpu(position_embeddings),
    }
    first_topk = []
    first_kv = []
    hidden_states = _to_cpu(hidden)
    topk_running = _to_cpu(initial_topk)
    for cycle in range(cycles):
        cycle_input = hidden_states
        for offset, layer_idx in enumerate(range(start, end)):
            record, prev_dev, prefix_dev, layer_kwargs = _preview_records_for_cycle(
                cycle, shared_kwargs, hidden_states, topk_running, first_topk, first_kv, layer_idx, offset
            )
            records[layer_idx].append(record)
            hidden_states, current_topk, key_values = run_layer(layer_idx, hidden_states, layer_kwargs)
            hidden_states = _to_cpu(hidden_states)
            if cycle == 0:
                topk_running = _to_cpu(current_topk)
                first_topk.append(topk_running)
                first_kv.append(_to_cpu(key_values))
            del current_topk, key_values
        hidden_states = _to_cpu(blend_cycle(cycle, cycle_input, hidden_states))
    coda_topk = None if topk_running is None else topk_running.detach().to("cpu")
    return records, hidden_states, coda_topk


def preview_shared_samples(
    config,
    samples: List[Dict[str, Any]],
    load_layer: Callable[[int], Any],
    release_layer: Callable[[int], None],
    rotate_layer: Callable[[Any, int], None],
    blend_cycle: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor],
) -> List[Tuple[Dict[int, list], torch.Tensor, Optional[torch.Tensor]]]:
    """Layer-major preview of the shared block across several calibration samples.

    Structure is cycle-major, layer-major: within one cycle each shared layer is
    loaded once (``load_layer``), rotated once (``rotate_layer``), swept over every
    sample, then released (``release_layer``). Previously a sample-at-a-time sweep
    reloaded the layer ``samples * cycles`` times; here it is ``cycles`` times.

    ``samples`` is a list of dicts with ``hidden``, ``attention_mask``,
    ``window_mask``, ``position_embeddings`` and ``initial_topk``. The damp blend
    runs after the whole cycle against the cycle-start hidden, matching
    ``preview_shared_region`` semantics, so results are identical to the
    sample-at-a-time path.

    Cache hidden states, Top-K and KV on CPU between forwards. DecoderLayer moves
    each sample's inputs to its weight device; keeping the caches on CPU bounds
    accelerator memory independently of the number of calibration samples.
    """
    prelude, shared, cycles, _, _ = loop_bounds(config)
    start = prelude
    end = prelude + shared
    count = len(samples)
    all_records: List[Dict[int, list]] = [{idx: [] for idx in range(start, end)} for _ in range(count)]
    shared_kwargs = [
        {
            "attention_mask": _to_cpu(sample["attention_mask"]),
            "loop_window_mask": _to_cpu(sample["window_mask"]),
            "position_embeddings": _to_cpu(sample["position_embeddings"]),
        }
        for sample in samples
    ]
    first_topk: List[List[Any]] = [[] for _ in range(count)]
    first_kv: List[List[Any]] = [[] for _ in range(count)]
    hidden_states = [_to_cpu(sample["hidden"]) for sample in samples]
    topk_running = [_to_cpu(sample.get("initial_topk")) for sample in samples]
    for cycle in range(cycles):
        cycle_inputs = list(hidden_states)
        for layer_idx in range(start, end):
            layer = load_layer(layer_idx)
            try:
                rotate_layer(layer, layer_idx)
                for sample_idx in range(count):
                    record, _, _, layer_kwargs = _preview_records_for_cycle(
                        cycle,
                        shared_kwargs[sample_idx],
                        hidden_states[sample_idx],
                        topk_running[sample_idx],
                        first_topk[sample_idx],
                        first_kv[sample_idx],
                        layer_idx,
                        layer_idx - start,
                    )
                    all_records[sample_idx][layer_idx].append(record)
                    out, current_topk, key_values = layer(hidden_states[sample_idx], **layer_kwargs)
                    hidden_states[sample_idx] = _to_cpu(out)
                    if cycle == 0:
                        topk_running[sample_idx] = _to_cpu(current_topk)
                        first_topk[sample_idx].append(topk_running[sample_idx])
                        first_kv[sample_idx].append(_to_cpu(key_values))
                    del out, current_topk, key_values
            finally:
                release_layer(layer_idx)
        for sample_idx, cycle_input in enumerate(cycle_inputs):
            hidden_states[sample_idx] = _to_cpu(blend_cycle(cycle, cycle_input, hidden_states[sample_idx]))
    return [
        (
            all_records[sample_idx],
            hidden_states[sample_idx],
            None if topk_running[sample_idx] is None else topk_running[sample_idx].detach().to("cpu"),
        )
        for sample_idx in range(count)
    ]


def replay_cycles(layer, records) -> Tuple[torch.Tensor, ...]:
    """Run each saved cycle once. The layer forward itself stays a single pass."""
    outputs = []
    for item in records:
        hidden_out, _, _ = type(layer).forward(layer, item["hidden"], **item["kwargs"])
        outputs.append(hidden_out)
    return tuple(outputs)
