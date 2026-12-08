#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger

try:
    from transformers import TrainerCallback
except ImportError as _exc:  # pragma: no cover - environment guard
    raise UnsupportedError(
        "transformers is required for msmodelslim QAT training",
        action="Please install transformers (and accelerate) before running msmodelslim qat.",
    ) from _exc

_FQ_DISABLED_W_BITS = 16


def _iter_fake_quant_modules(model: nn.Module) -> Iterator[Tuple[str, nn.Module]]:
    """Yield injected fake-quant shells (duck-typed)."""
    for name, module in model.named_modules():
        if isinstance(getattr(module, "w_bits", None), int) and hasattr(module, "weight_clip_val"):
            yield name, module


class FakeQuantScheduleCallback(TrainerCallback):
    """Enable fake quant only after ``fake_quant_after_n_steps`` optimizer steps."""

    def __init__(self, fake_quant_after_n_steps: Optional[int] = None):
        if fake_quant_after_n_steps is not None and int(fake_quant_after_n_steps) < 0:
            raise SchemaValidateError(
                f"fake_quant_after_n_steps must be >= 0, got {fake_quant_after_n_steps}",
                action="Please pass a non-negative step count (or None to disable).",
            )
        self.fake_quant_after_n_steps: Optional[int] = (
            int(fake_quant_after_n_steps) if fake_quant_after_n_steps else None
        )
        self._orig_w_bits: Dict[int, int] = {}
        self._fake_quant_disabled = False

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any):
        model = kwargs.get("model")
        if model is None:
            return control

        fq_modules = list(_iter_fake_quant_modules(model))
        if state.is_world_process_zero:
            bits = sorted({module.w_bits for _, module in fq_modules})
            get_logger().info(
                "FakeQuantScheduleCallback: %d fake-quant modules active (w_bits=%s), fake_quant_after_n_steps=%s",
                len(fq_modules),
                bits,
                self.fake_quant_after_n_steps,
            )
        if not fq_modules and state.is_world_process_zero:
            get_logger().warning(
                "FakeQuantScheduleCallback: no fake-quant module found on the model; was algorithm inject skipped?"
            )

        if self.fake_quant_after_n_steps and state.global_step < self.fake_quant_after_n_steps:
            self._disable_fake_quant(fq_modules, state)
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any):
        if not self._fake_quant_disabled:
            return control
        if state.global_step >= (self.fake_quant_after_n_steps or 0):
            model = kwargs.get("model")
            if model is not None:
                self._enable_fake_quant(model, state)
        return control

    def _disable_fake_quant(self, fq_modules: List[Tuple[str, nn.Module]], state: Any) -> None:
        self._orig_w_bits.clear()
        toggled = 0
        for _, module in fq_modules:
            if module.w_bits < _FQ_DISABLED_W_BITS:
                self._orig_w_bits[id(module)] = module.w_bits
                module.w_bits = _FQ_DISABLED_W_BITS
                toggled += 1
        self._fake_quant_disabled = toggled > 0
        if state.is_world_process_zero:
            get_logger().info(
                "FakeQuantScheduleCallback: fake quant disabled on %d modules until global_step >= %s.",
                toggled,
                self.fake_quant_after_n_steps,
            )

    def _enable_fake_quant(self, model: nn.Module, state: Any) -> None:
        restored = 0
        for _, module in _iter_fake_quant_modules(model):
            orig = self._orig_w_bits.get(id(module))
            if orig is not None:
                module.w_bits = orig
                restored += 1
        self._orig_w_bits.clear()
        self._fake_quant_disabled = False
        if state.is_world_process_zero:
            get_logger().info(
                "FakeQuantScheduleCallback: fake quant enabled on %d modules at global_step=%s.",
                restored,
                state.global_step,
            )


class WeightClipClampCallback(TrainerCallback):
    """Clamp learnable weight clip values after each optimizer step."""

    def __init__(self, min_value: float = 1e-5):
        self.min_value = float(min_value)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
        del args, state
        model = kwargs.get("model")
        if model is None:
            return control
        with torch.no_grad():
            for _, module in _iter_fake_quant_modules(model):
                alpha = getattr(module, "weight_clip_val", None)
                if isinstance(alpha, torch.Tensor):
                    alpha.clamp_(min=self.min_value)
        return control


__all__ = ["FakeQuantScheduleCallback", "QATEarlyStoppingCallback", "WeightClipClampCallback"]


class QATEarlyStoppingCallback(TrainerCallback):
    """按 eval_loss 做早停：连续 patience 次无改善即停止训练。

    Args:
        patience: 允许的无改善 eval 次数，<=0 表示关闭。
        threshold: 判定"改善"所需的最小下降幅度（绝对值）。
    """

    def __init__(self, patience: int, threshold: float = 0.0) -> None:
        self.patience = max(0, int(patience))
        self.threshold = float(threshold)
        self.best = None
        self.bad = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.patience <= 0 or not metrics:
            return control
        cur = metrics.get("eval_loss")
        if cur is None:
            return control
        if self.best is None or cur < self.best - self.threshold:
            self.best = cur
            self.bad = 0
            get_logger().info(
                "QATEarlyStopping: eval_loss=%.6f at step=%s is the new best.",
                cur,
                state.global_step,
            )
        else:
            self.bad += 1
            get_logger().info(
                "QATEarlyStopping: eval_loss=%.6f at step=%s did not improve (best=%.6f, %d/%d).",
                cur,
                state.global_step,
                self.best,
                self.bad,
                self.patience,
            )
            if self.bad >= self.patience:
                get_logger().warning(
                    "QATEarlyStopping: stopping at step=%s after %d evaluations without improvement.",
                    state.global_step,
                    self.bad,
                )
                control.should_training_stop = True
        return control
