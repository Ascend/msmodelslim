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

import inspect
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch
from torch import nn
from torch.utils.data import Dataset

from msmodelslim.core.train.trainer_parts import TrainerParts
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger

try:
    from transformers import Trainer, TrainingArguments
except ImportError as _exc:  # pragma: no cover - environment guard
    raise UnsupportedError(
        "transformers is required for msmodelslim training",
        action="Please install transformers (and accelerate) before running msmodelslim train.",
    ) from _exc


_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_TRAINER_STATE_FILE = "trainer_state.json"
_QAT_FSDP2_UNIQUE_META_PTRS_ENV = "QAT_FSDP2_UNIQUE_META_PTRS"
_QAT_FSDP2_UNIQUE_META_PTRS_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_FSDP2_META_DATA_PTR_BASE = 1 << 60


def _assign_unique_meta_data_ptrs(model: nn.Module) -> int:
    """Give every meta parameter a stable, non-zero mapping identity.

    Accelerate's FSDP2 preparation maps the optimizer's pre-shard parameters to
    the new DTensor parameters by ``data_ptr()``. Meta tensors all report zero,
    so a model containing only meta parameters collapses that mapping to the
    last parameter. A synthetic pointer keeps the mapping unique without
    allocating parameter storage.
    """
    next_token = _FSDP2_META_DATA_PTR_BASE
    assigned = 0
    for param in model.parameters():
        if param.device.type != "meta" or "data_ptr" in getattr(param, "__dict__", {}):
            continue
        token = next_token
        next_token += 1
        param.data_ptr = lambda token=token: token
        assigned += 1
    return assigned


def _fsdp2_unique_meta_ptrs_enabled() -> bool:
    """Compatibility switch for the FSDP2 meta data_ptr workaround."""
    value = os.environ.get(_QAT_FSDP2_UNIQUE_META_PTRS_ENV, "").strip().lower()
    return value not in _QAT_FSDP2_UNIQUE_META_PTRS_FALSE_VALUES


def _checkpoint_eval_loss(checkpoint_dir: Path) -> Optional[float]:
    """Return the latest ``eval_loss`` recorded in a checkpoint's trainer state."""
    state_path = checkpoint_dir / _TRAINER_STATE_FILE
    if not state_path.is_file():
        return None
    try:
        with open(state_path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError):
        get_logger().warning("CoreHFTrainer: failed to read trainer state at %s", state_path)
        return None
    if not isinstance(state, dict):
        return None
    for entry in reversed(state.get("log_history") or []):
        if not isinstance(entry, dict) or "eval_loss" not in entry:
            continue
        try:
            return float(entry["eval_loss"])
        except (TypeError, ValueError):
            continue
    return None


def _retain_best_eval_checkpoints(output_dir: str, save_total_limit: Optional[int]) -> List[Path]:
    """Keep the latest checkpoint and the checkpoint with the lowest eval_loss."""
    if save_total_limit is None or save_total_limit <= 0:
        return []

    root = Path(output_dir)
    if not root.is_dir():
        return []
    checkpoints = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.match(child.name)
        if match is not None:
            checkpoints.append((int(match.group(1)), child))
    checkpoints.sort(key=lambda item: item[0])
    if len(checkpoints) <= save_total_limit:
        return []

    scored = [(step, path, _checkpoint_eval_loss(path)) for step, path in checkpoints]
    with_eval = [(step, path, loss) for step, path, loss in scored if loss is not None]
    protected = {checkpoints[-1][1]}
    if with_eval:
        best = min(with_eval, key=lambda item: (item[2], -item[0]))[1]
        protected.add(best)

    keep_count = max(save_total_limit, len(protected))
    remaining = len(checkpoints)
    deleted: List[Path] = []
    for _step, checkpoint in checkpoints:
        if remaining <= keep_count:
            break
        if checkpoint in protected:
            continue
        shutil.rmtree(checkpoint, ignore_errors=True)
        deleted.append(checkpoint)
        remaining -= 1
    if deleted:
        get_logger().info(
            "CoreTrainer checkpoint retention: kept=%s protected=%s latest=%s deleted=%s",
            keep_count,
            sorted(path.name for path in protected),
            checkpoints[-1][1].name,
            [path.name for path in deleted],
        )
    return deleted


class _CoreHFTrainer(Trainer):
    """Thin ``transformers.Trainer`` adapter for ``TrainerParts``."""

    def __init__(
        self,
        *,
        parts: TrainerParts,
        model: nn.Module,
        args: TrainingArguments,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset],
        tokenizer: Any = None,
        checkpoint_keep_limit: Optional[int] = None,
    ) -> None:
        self.parts = parts
        self._checkpoint_keep_limit = checkpoint_keep_limit
        kwargs: Dict[str, Any] = {
            "model": model,
            "args": args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "data_collator": parts.data_collator,
            "callbacks": list(parts.callbacks),
        }
        if tokenizer is not None:
            init_params = inspect.signature(Trainer.__init__).parameters
            if "processing_class" in init_params:
                kwargs["processing_class"] = tokenizer
            else:
                kwargs["tokenizer"] = tokenizer
        super().__init__(**kwargs)
        if getattr(self, "optimizer", None) is None:
            self.optimizer = None

    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """Use the injected generation metric instead of teacher-forced CE when configured."""
        del ignore_keys
        if self.parts.eval_fn is None:
            return super().evaluate(
                eval_dataset=eval_dataset,
                ignore_keys=None,
                metric_key_prefix=metric_key_prefix,
            )
        if isinstance(eval_dataset, dict):
            raise SchemaValidateError(
                "Injected eval_fn does not support a dict of eval datasets",
                action="Pass a single eval dataset when TrainerParts.eval_fn is enabled.",
            )
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise SchemaValidateError(
                "TrainerParts.eval_fn is enabled but no eval dataset is configured",
                action="Set dataset.eval_path or ratio_eval_samples.",
            )

        self._memory_tracker.start()
        started = time.monotonic()
        raw_metrics = self.parts.eval_fn(
            self,
            dataset,
            metric_key_prefix=metric_key_prefix,
        )
        if not isinstance(raw_metrics, Mapping):
            raise SchemaValidateError(
                "TrainerParts.eval_fn must return a mapping of metric names to values",
                action="Return e.g. {'loss': 0.1, 'accuracy': 90.0}.",
            )
        metrics = {
            f"{metric_key_prefix}_{key}": float(value)
            for key, value in raw_metrics.items()
            if isinstance(value, (int, float))
        }
        loss_key = f"{metric_key_prefix}_loss"
        if loss_key not in metrics:
            raise SchemaValidateError(
                "TrainerParts.eval_fn must return a 'loss' metric",
                action="The checkpoint selector and early stopping consume eval_loss.",
            )
        elapsed = time.monotonic() - started
        metrics[f"{metric_key_prefix}_runtime"] = elapsed
        sample_count = raw_metrics.get("samples")
        if isinstance(sample_count, (int, float)) and elapsed > 0 and sample_count > 0:
            metrics[f"{metric_key_prefix}_samples_per_second"] = float(sample_count) / elapsed
        metrics["epoch"] = self.state.epoch

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(  # pylint: disable=attribute-defined-outside-init
            self.args,
            self.state,
            self.control,
            metrics,
        )
        self._memory_tracker.stop_and_update_metrics(metrics)
        return metrics

    def _resolve_optimizer_cls_and_kwargs(self, opt_model: Any) -> tuple[Any, Dict[str, Any]]:
        getter = Trainer.get_optimizer_cls_and_kwargs
        try:
            return getter(self.args, opt_model)
        except TypeError:
            return getter(self.args)

    def _is_fsdp2_enabled(self) -> bool:
        accelerator = getattr(self, "accelerator", None)
        fsdp_plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
        return int(getattr(fsdp_plugin, "fsdp_version", 0) or 0) == 2

    @staticmethod
    def _validate_optimizer_param_groups_unique(optimizer: Any) -> None:
        """Fail fast if accelerator.prepare() collapsed distinct parameters."""
        for group_index, group in enumerate(optimizer.param_groups):
            params = list(group.get("params") or ())
            unique_count = len({id(param) for param in params})
            details = (
                f"group={group_index} params={len(params)} unique={unique_count} "
                f"qat_group={group.get('qat_group')} lr={group.get('lr')}"
            )
            if unique_count != len(params):
                get_logger().error("QAT optimizer parameter group collapsed: %s", details)
                raise SchemaValidateError(
                    f"Optimizer parameter group contains duplicate parameter objects after prepare: {details}",
                    action=(
                        "Please keep QAT_FSDP2_UNIQUE_META_PTRS enabled for FSDP2 and verify that "
                        "accelerate did not collapse meta parameters by data_ptr()."
                    ),
                )
            dtypes = sorted({str(param.dtype) for param in params})
            devices = sorted({str(param.device) for param in params})
            get_logger().info(
                "QAT optimizer group validated: %s dtypes=%s devices=%s",
                details,
                dtypes,
                devices,
            )

    def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
        prepared = super()._prepare_for_training(  # pylint: disable=no-member,too-many-function-args
            max_steps, train_dataloader, resume_from_checkpoint
        )
        optimizer = getattr(self, "optimizer", None)
        if optimizer is not None:
            self._validate_optimizer_param_groups_unique(optimizer)
        return prepared

    def create_optimizer(self, model: Optional[nn.Module] = None):
        optimizer = getattr(self, "optimizer", None)
        if optimizer is not None:
            return optimizer

        opt_model = self.model_wrapped if self.model_wrapped is not None else self.model
        if self._is_fsdp2_enabled():
            if _fsdp2_unique_meta_ptrs_enabled():
                assigned = _assign_unique_meta_data_ptrs(opt_model)
                get_logger().info(
                    "FSDP2 meta parameter mapping: assigned=%d unique synthetic data_ptrs",
                    assigned,
                )
            else:
                get_logger().warning(
                    "FSDP2 meta parameter mapping workaround disabled by %s; "
                    "optimizer parameters may collapse by data_ptr().",
                    _QAT_FSDP2_UNIQUE_META_PTRS_ENV,
                )
        if not self.parts.optimizer_groups:
            return super().create_optimizer(model)  # pylint: disable=too-many-function-args
        optimizer_cls, optimizer_kwargs = self._resolve_optimizer_cls_and_kwargs(opt_model)
        base_lr = float(optimizer_kwargs.pop("lr", self.args.learning_rate))
        resolved_cls = self.parts.optimizer_cls or optimizer_cls
        self.optimizer = resolved_cls(list(self.parts.optimizer_groups), lr=base_lr, **optimizer_kwargs)
        get_logger().info(
            "CoreTrainer optimizer created: %s groups=%d base_lr=%.3e",
            resolved_cls.__name__,
            len(self.parts.optimizer_groups),
            base_lr,
        )
        return self.optimizer

    def _save_checkpoint(self, model: nn.Module, trial: Any) -> None:
        # Let CoreTrainer own rotation so the lowest-eval-loss checkpoint is never
        # removed before we have inspected every checkpoint's trainer state.
        save_total_limit = getattr(self.args, "save_total_limit", None)
        self.args.save_total_limit = None
        try:
            super()._save_checkpoint(model, trial)
        finally:
            self.args.save_total_limit = save_total_limit
        if getattr(self.args, "should_save", False):
            keep_limit = self._checkpoint_keep_limit if self._checkpoint_keep_limit is not None else save_total_limit
            _retain_best_eval_checkpoints(self._get_output_dir(trial=trial), keep_limit)

    def _unwrap_training_model(self, model: Any) -> Any:
        accelerator = getattr(self, "accelerator", None)
        if accelerator is None:
            return model
        try:
            return accelerator.unwrap_model(model, keep_torch_compile=False)
        except TypeError:
            return accelerator.unwrap_model(model)

    def _call_injected_loss(
        self,
        model: Any,
        inputs: Dict[str, Any],
        num_items_in_batch: Optional[Any],
    ) -> Any:
        loss_fn = self.parts.loss_fn
        if loss_fn is None:
            return None
        kwargs: Dict[str, Any] = {}
        try:
            params = inspect.signature(loss_fn).parameters.values()
        except (TypeError, ValueError):
            params = ()
        accepts_kwargs = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params)
        names = {param.name for param in params}
        if accepts_kwargs or "unwrap" in names:
            kwargs["unwrap"] = self._unwrap_training_model
        if accepts_kwargs or "num_items_in_batch" in names:
            kwargs["num_items_in_batch"] = num_items_in_batch
        return loss_fn(model, inputs, **kwargs)

    def _call_super_compute_loss(
        self,
        model: Any,
        inputs: Dict[str, Any],
        return_outputs: bool,
        num_items_in_batch: Optional[Any],
        extra_kwargs: Dict[str, Any],
    ):
        params = inspect.signature(Trainer.compute_loss).parameters
        kwargs = dict(extra_kwargs)
        if "num_items_in_batch" in params:
            kwargs["num_items_in_batch"] = num_items_in_batch
        return Trainer.compute_loss(self, model, inputs, return_outputs=return_outputs, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.get("labels")
        if labels is not None:
            result = self._call_injected_loss(model, inputs, num_items_in_batch)
            if result is not None:
                if isinstance(result, tuple) and len(result) == 2:
                    loss, outputs = result
                else:
                    loss, outputs = result, None
                # ``_get_num_items_in_batch`` returns the token count summed over
                # all data-parallel ranks. The injected loss normalizes each
                # rank's local token sum by that global count, so the missing
                # compensation has to be applied here just like
                # ``Trainer.compute_loss`` does. Returning early skips that
                # scaling and silently shrinks gradients by world_size.
                if num_items_in_batch is not None and getattr(self.args, "average_tokens_across_devices", False):
                    scale = self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu
                    loss = loss * scale
                return (loss, outputs) if return_outputs else loss
        return self._call_super_compute_loss(model, inputs, return_outputs, num_items_in_batch, kwargs)

    def prediction_step(
        self,
        model: Any,
        inputs: Dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **kwargs: Any,
    ):
        del prediction_loss_only, ignore_keys, kwargs
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss_ctx = getattr(self, "compute_loss_context_manager", None)
            if callable(loss_ctx):
                with loss_ctx():  # pylint: disable=not-callable
                    loss = self.compute_loss(model, inputs, return_outputs=False)
            else:
                loss = self.compute_loss(model, inputs, return_outputs=False)
            if loss is not None:
                loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        payload = dict(logs or {})
        if self.parts.log_metrics is not None:
            extra = self.parts.log_metrics(self, payload)
            if isinstance(extra, Mapping):
                payload.update(extra)
        params = inspect.signature(Trainer.log).parameters
        if "start_time" in params:
            return Trainer.log(self, payload, start_time=start_time)
        return Trainer.log(self, payload)

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if self.parts.checkpoint_save is None:
            super().save_model(output_dir=output_dir, _internal_call=_internal_call)
            return
        if output_dir is None:
            output_dir = self.args.output_dir
        self.parts.checkpoint_save(
            model=self.model,
            accelerator=self.accelerator,
            args=self.args,
            output_dir=output_dir,
            is_fsdp_enabled=bool(getattr(self, "is_fsdp_enabled", False)),
        )
        if getattr(self.args, "push_to_hub", False) and not _internal_call:
            self.push_to_hub(commit_message="Model save", revision=getattr(self.args, "hub_revision", None))


__all__ = ["_CoreHFTrainer"]
