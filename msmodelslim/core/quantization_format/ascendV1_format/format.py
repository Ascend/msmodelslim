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

AscendV1Format: the concrete IFormatLoader for AscendV1 exports.
"""

import os
import re
from typing import Any, Dict, List, Optional, Set

import torch
from torch import nn

from msmodelslim.core.quantization_schema.attention import FakeQuantCacheINT8PerChannel
from msmodelslim.core.quantization_algorithm.oscar.interface import OscarInterface
from msmodelslim.core.quantization_algorithm.oscar.common.types import OscarInfo
from msmodelslim.core.quantization_schema.quarot import OnlineRotationInfo, OnlineRotationWrapper, RotationType
from msmodelslim.core.quantization_schema.auto import (
    AutoFakeQuantActivation,
    AutoFakeQuantLinear,
)
from msmodelslim.core.quantization_algorithm.quant.fa3.interface import FA3QuantAdapterInterface
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import json_safe_load
from msmodelslim.utils.security.path import get_valid_read_path

from .decoder import (
    AscendV1FormatDecoder,
    discover_fa3_targets,
    fallback_submodule_names,
    branch_from_submodule,
    fa3_scheme_from_module,
)
from .decoders.base import LinearIrDecoder
from ..common.ir_builder import IrBuilder, try_get_builder_for_module
from ..interface import IFormatLoader


ASCENDV1_DESC_JSON_NAME = "quant_model_description.json"
ASCENDV1_SAFETENSORS_NAME = "quant_model_weights.safetensors"

FLOAT_LABEL = "FLOAT"

# OSCAR stores its fitted rotations as FLOAT tensors next to each attention module.
OSCAR_TENSOR_SUFFIXES = (".q_rot", ".k_rot", ".v_rot", ".o_rot")

META_KEYS = {
    "model_quant_type",
    "version",
    "group_size",
    "kv_quant_type",
    "kv_cache_type",
    "fa_quant_type",
    "reduce_quant_type",
    "metadata",
    "optional",
}

_LINEAR_TYPES = (nn.Linear, nn.modules.linear.NonDynamicallyQuantizableLinear)

_DECODER_LAYER_SUFFIX = "DecoderLayer"


def _is_meta_module(module: nn.Module) -> bool:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if tensor.device.type == "meta":
            return True
    return False


def _materialize_module_cpu(module: nn.Module) -> None:
    if _is_meta_module(module):
        module.to_empty(device="cpu", recurse=False)


@logger_setter(prefix="msmodelslim.core.quantization_format.ascend_v1")
class AscendV1Format(IFormatLoader):
    """AscendV1 format loader: IR structure from description, hydrate values separately.

    Mediates between ``AscendV1FormatDecoder`` (reads safetensors, inverse mapping, plain-tensor
    ``QuantParamSet``) and ``IrBuilder`` (shell transform, param binding). ``apply_ir`` walks the
    full tree once; ``hydrate`` is scoped by ``prefix`` / ``skip_prefixes``.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = get_valid_read_path(model_path, is_dir=True)
        self.device = torch.device(device)
        self.description = self._load_description()

        from .tensor_store import AscendV1TensorStore

        self.store = AscendV1TensorStore(self.model_path)
        self.group_size = int(self.description.get("group_size", 0) or 0)
        self._weight_group_sizes = self._load_weight_group_sizes()
        self._decoder = AscendV1FormatDecoder(self.store)
        self._adapter: Optional[object] = None
        self._oscar_plans: Dict[str, OscarInfo] = {}

    # ---- IFormatLoader ----

    def bind_adapter(self, adapter: object) -> None:
        self._adapter = adapter

    def _load_weight_group_sizes(self) -> Dict[str, int]:
        """Decode per-layer sizes once, keeping top-level tensor labels intact."""
        sizes = {}
        for key, value in self.description.items():
            if not key.endswith((".group_size", ".groupsize")):
                continue
            name, _, field = key.rpartition(".")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                if field == "group_size":
                    sizes[name] = value
                else:
                    sizes.setdefault(name, value)  # Read artifacts exported before the field was renamed.
            elif field == "group_size" and self.description.get(f"{name}.weight") not in (None, FLOAT_LABEL):
                if isinstance(value, str):
                    if self.store.has(key):
                        continue  # The tensor owns this key.
                    raise SchemaValidateError(
                        f"Missing tensor {key!r} in safetensors for description value {value!r}",
                        action="Check the tensor reference or provide a non-negative integer group size.",
                    )
                sizes[name] = value
        for name, size in sizes.items():
            if not name or not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise SchemaValidateError(
                    f"Expected a module name and a non-negative integer group size, got {name!r}: {size!r}"
                )
        return sizes

    def _weight_group_size(self, name: str, decoder: LinearIrDecoder) -> int:
        if self._weight_group_sizes and decoder.uses_weight_group_size and name not in self._weight_group_sizes:
            raise SchemaValidateError(f"Missing '{name}.group_size' for a Linear in a mixed group size export")
        return self._weight_group_sizes.get(name, self.group_size)

    def apply_ir(self, model: nn.Module) -> None:
        """Apply FakeQuant IR to every described Linear / FA3 / KV-cache / OSCAR in the full tree.

        Construction order: FA3 quant IRs first, then the adapter patches the
        attention forward for OSCAR; the OSCAR IRs themselves are rebuilt during
        hydrate because their matrices come from the exported FLOAT tensors.
        """
        self._apply_linear_ir(model)
        self._apply_fa3_ir(model)
        self._apply_kv_cache_ir(model)
        self._apply_oscar_ir(model)

    def hydrate(self, model: nn.Module, prefix: Optional[str] = None, skip_prefixes: Optional[Set[str]] = None) -> None:
        """Load FakeQuant / FLOAT weights for modules in scope."""
        hydrated = 0
        for name, module in list(model.named_modules()):
            if not self._in_scope(name, prefix, skip_prefixes):
                continue
            hydrated += self._hydrate_named_module(name, module)

        # FLOAT keys
        state = model.state_dict()
        float_keys = [
            key
            for key, desc in self.description.items()
            if key not in META_KEYS
            and desc == FLOAT_LABEL
            and key in state
            and self._in_scope(key, prefix, skip_prefixes)
        ]
        hydrated += len(self._copy_float_keys(model, float_keys))
        self._install_oscar_modules(model, prefix=prefix, skip_prefixes=skip_prefixes)
        self._materialize_runtime_tensors(model, prefix=prefix, skip_prefixes=skip_prefixes)
        if prefix:
            get_logger().debug("Hydrated AscendV1 prefix=%s, touches=%d", prefix, hydrated)
        else:
            get_logger().info(
                "Hydrated AscendV1 tensors (scope=%s): %d modules/keys touched",
                "skip" if skip_prefixes else "full",
                hydrated,
            )

    # ---- IR application ----

    def _apply_linear_ir(self, model: nn.Module) -> None:
        replaced = 0
        for name, module in list(model.named_modules()):
            if not isinstance(module, _LINEAR_TYPES):
                continue
            if isinstance(module, AutoFakeQuantLinear):
                continue
            weight_key = f"{name}.weight"
            if weight_key not in self.description:
                continue
            quant_type = self.layer_quant_type(name)
            if quant_type == FLOAT_LABEL:
                continue
            decoder = self._decoder.linear(quant_type)
            group_size = self._weight_group_size(name, decoder)
            ir_type = decoder.ir_type(group_size)
            spec = decoder.structure(name, group_size)
            builder = IrBuilder.create(ir_type)
            result = builder.transform_shell(model, name, module, structure=spec)
            if result.mode.value != "skip":
                replaced += 1
        get_logger().info("Applied AscendV1 IR structure: replaced %d Linear", replaced)

    def _apply_fa3_ir(self, model: nn.Module) -> None:
        # Group FA3 targets by attn_prefix so we can iterate over the model
        # (not the description) and naturally skip layers that exist in the
        # export but not in the inference shell (e.g. MTP layer).
        targets_by_attn: Dict[str, List[Any]] = {}
        for target in discover_fa3_targets(self.description):
            targets_by_attn.setdefault(target.attn_prefix, []).append(target)
        if not targets_by_attn:
            return

        # FA3 requires the adapter to wrap attention forward (inject_fa3_placeholders);
        # without it the inserted IR modules would be dead code. Fail loudly.
        if not isinstance(self._adapter, FA3QuantAdapterInterface):
            raise UnsupportedError(
                f"Export description contains {sum(len(v) for v in targets_by_attn.values())} "
                f"FA3 target(s) but adapter {type(self._adapter).__name__} does not implement "
                f"FA3QuantAdapterInterface",
                action="Please use a model adapter that supports FA3 activation quantization.",
            )

        # Inject FA3 placeholders (creates modules + wraps attention forward).
        self._inject_fa3_placeholders(model)

        # Iterate over MODEL modules (not description targets) so that layers
        # present in the export but absent from the inference shell (e.g. MTP)
        # are simply never matched.
        inserted = 0
        for name, _module in model.named_modules():
            targets = targets_by_attn.get(name)
            if not targets:
                continue
            for target in targets:
                module_name = self._resolve_fa3_module_name(model, target)
                if module_name is None:
                    continue
                source = model.get_submodule(module_name)
                if isinstance(source, AutoFakeQuantActivation):
                    continue
                decoder = self._decoder.fa3(target.scheme)
                ir_type = decoder.ir_type(target.scheme)
                spec = decoder.structure(module_name, self.group_size, scheme=target.scheme)
                builder = IrBuilder.create(ir_type)
                builder.transform_shell(model, module_name, source, structure=spec)
                inserted += 1
        if inserted:
            get_logger().info("Applied AscendV1 IR structure: inserted %d FA3 IR modules", inserted)

    def _inject_fa3_placeholders(self, model: nn.Module) -> None:
        adapter = self._adapter
        try:
            adapter.inject_fa3_placeholders("", model, lambda _name: True)
        except Exception as exc:  # pylint: disable=broad-except
            get_logger().warning("inject_fa3_placeholders failed: %s", exc)

    def _apply_kv_cache_ir(self, model: nn.Module) -> None:
        """Apply FakeQuantCacheINT8PerChannel IR to every attention layer that has C8 KV-cache tensors.

        Reuses ``inject_fa3_placeholders`` (same as FA3) to wrap attention forward and
        create ``fa_k`` / ``fa_v`` placeholders, then replaces those placeholders with
        real ``FakeQuantCacheINT8PerChannel`` modules via ``KvCacheIrBuilder.transform_shell``.
        """
        kv_cache_type = self.description.get("kv_cache_type")
        if kv_cache_type != "C8":
            return
        if not isinstance(self._adapter, FA3QuantAdapterInterface):
            raise UnsupportedError(
                f"Export description has kv_cache_type='C8' but adapter "
                f"{type(self._adapter).__name__} does not implement FA3QuantAdapterInterface",
                action="Please use a model adapter that supports KV cache quantization.",
            )
        # Ensure attention forward is wrapped (idempotent).
        self._inject_fa3_placeholders(model)

        # Auto-discover attention layers (same logic as DynamicCacheQuantProcessor).
        attention_layers: Dict[int, str] = {}
        for name, module in model.named_modules():
            class_name = module.__class__.__name__.lower()
            if "attention" in class_name or "attn" in class_name:
                numbers = re.findall(r"\.(\d+)\.", name)
                if numbers:
                    layer_idx = int(numbers[0])
                    attention_layers[layer_idx] = name

        decoder = self._decoder.kv_cache("C8")
        builder = IrBuilder.create(FakeQuantCacheINT8PerChannel)
        inserted = 0
        for _layer_idx, attn_name in attention_layers.items():
            for branch in ("k", "v"):
                prefix = f"{attn_name}.{branch}_proj"
                if not self.store.has(f"{prefix}.kv_cache_scale"):
                    continue
                name = f"{attn_name}.fa_{branch}"
                source = model.get_submodule(name)
                if isinstance(source, FakeQuantCacheINT8PerChannel):
                    continue
                spec = decoder.structure(prefix, self.group_size)
                builder.transform_shell(model, name, source, structure=spec)
                inserted += 1
        if inserted:
            get_logger().info("Applied AscendV1 IR structure: inserted %d KV-cache IR modules", inserted)

    def _apply_oscar_ir(self, model: nn.Module) -> None:
        """Inject the shared attention wrapper and remember plans for hydrate.

        Gated on the export carrying rotation tensors. The adapter implements
        ``OscarInterface`` for a whole model family, so the capability alone would run
        this for every Qwen3.5 export (C8 / FA3 / linear-only): it would add identity
        mount points and force the OSCAR attention forward on checkpoints that never
        carried rotations. The other IRs decide the same way — by what the export
        actually contains.
        """
        if not isinstance(self._adapter, OscarInterface):
            return
        if not self._description_has_oscar_tensors():
            return
        plans = self._adapter.get_oscar_info(model)
        self._adapter.inject_oscar_placeholders("", model, lambda _name: True)
        self._check_oscar_targets(model, plans)
        present = [
            (attention_name, application)
            for attention_name, plan in plans.items()
            for rotation in plan.rotations
            for application in rotation.applications
            if application.fold_target is None and application.module_path in self.description
        ]
        missing = sorted(
            {
                application.module_path
                for plan in plans.values()
                for rotation in plan.rotations
                for application in rotation.applications
                if application.fold_target is None and application.module_path not in self.description
            }
        )
        if missing:
            get_logger().info(
                "OSCAR: %d planned rotation(s) are not in the export (folded into weights or absent): %s",
                len(missing),
                missing,
            )
        if not present:
            self._oscar_plans = {}
            return
        self._oscar_plans = plans
        layers = sorted({attention_name for attention_name, _binding in present})
        get_logger().info("Applied AscendV1 IR structure: prepared %d OSCAR attention layers", len(layers))

    def _description_has_oscar_tensors(self) -> bool:
        """Return whether the export carries at least one OSCAR rotation tensor."""
        return any(
            isinstance(name, str) and name.endswith(OSCAR_TENSOR_SUFFIXES) and label == FLOAT_LABEL
            for name, label in self.description.items()
            if name not in META_KEYS
        )

    @staticmethod
    def _check_oscar_targets(model: nn.Module, plans: Dict[str, OscarInfo]) -> None:
        """Fail fast when a plan names a different module than the one it mounted."""
        for plan in plans.values():
            for rotation in plan.rotations:
                for application in rotation.applications:
                    if application.fold_target is not None:
                        continue
                    try:
                        mounted = model.get_submodule(application.module_path)
                    except AttributeError:
                        continue
                    if mounted is not application.target_module:
                        raise SchemaValidateError(
                            f"OSCAR target '{application.module_path}' is not the module the adapter mounted",
                            action="Make OscarApplication.module_path the full path of target_module.",
                        )

    @staticmethod
    def _install_online_rotation(model: nn.Module, target: str, matrix: torch.Tensor) -> None:
        """Install one exported rotation at its full module path."""
        parent_name, _, child_name = target.rpartition(".")
        if not parent_name:
            raise SchemaValidateError(
                f"OSCAR online target must be a full module path, got {target!r}",
                action="Use a path like model.layers.0.self_attn.q_rot",
            )
        parent = model.get_submodule(parent_name)
        if hasattr(parent, child_name):
            delattr(parent, child_name)
        info = OnlineRotationInfo(
            rotation_matrix=matrix,
            rotation_type=RotationType.REPLACE,
            layer_name=child_name,
        )
        parent.add_module(child_name, OnlineRotationWrapper(nn.Identity(), child_name, info))

    def _install_oscar_modules(
        self, model: nn.Module, prefix: Optional[str] = None, skip_prefixes: Optional[Set[str]] = None
    ) -> None:
        """Rebuild OSCAR OnlineRotationWrapper children from the adapter plan and exported tensors."""
        if not self._oscar_plans:
            return
        installed = 0
        for attention_name, plan in sorted(self._oscar_plans.items()):
            if prefix is not None and not self._in_scope(attention_name, prefix, skip_prefixes):
                continue
            try:
                model.get_submodule(attention_name)
            except AttributeError:
                get_logger().warning("Skip OSCAR layer %s: absent from the inference shell", attention_name)
                continue
            for rotation in plan.rotations:
                for application in rotation.applications:
                    if application.fold_target is not None:
                        continue
                    key = application.module_path
                    if key not in self.description:
                        continue
                    raw = self.store.get(key).to(dtype=torch.float32, device=self.device)
                    self._install_online_rotation(model, key, raw)
                    installed += 1
        if installed:
            get_logger().info("Hydrated %d OSCAR rotation modules", installed)

    def _resolve_fa3_module_name(self, model: nn.Module, target) -> Optional[str]:
        if target.module_name:
            return target.module_name
        parent = model.get_submodule(target.attn_prefix)
        for child_name, _child in parent.named_children():
            if branch_from_submodule(child_name) == target.branch:
                return f"{target.attn_prefix}.{child_name}"
        fallbacks = fallback_submodule_names(target.branch)
        if not fallbacks:
            return None
        return f"{target.attn_prefix}.{fallbacks[0]}"

    # ---- Hydrate ----

    def _hydrate_named_module(self, name: str, module: nn.Module) -> int:
        if isinstance(module, FakeQuantCacheINT8PerChannel):
            # Map module name back to safetensors key prefix.
            # fa_k / key_states_quantizer -> {parent}.k_proj
            # fa_v / value_states_quantizer -> {parent}.v_proj
            parent_name, quantizer_name = name.rsplit(".", 1)
            if quantizer_name == "fa_k" or "key_states" in quantizer_name:
                sf_prefix = f"{parent_name}.k_proj"
            elif quantizer_name == "fa_v" or "value_states" in quantizer_name:
                sf_prefix = f"{parent_name}.v_proj"
            else:
                return 0
            decoder = self._decoder.kv_cache("C8")
            param_set = decoder.params(sf_prefix, self.device, self.group_size)
            builder = try_get_builder_for_module(module)
            if builder is None:
                raise SchemaValidateError(
                    f"No IrBuilder for {type(module).__name__} at '{name}'",
                    action="Please apply_ir before hydrate.",
                )
            builder.bind_from_param_set(module, param_set)
            return 1
        if isinstance(module, AutoFakeQuantActivation):
            scheme = fa3_scheme_from_module(module)
            if scheme is None:
                return 0
            decoder = self._decoder.fa3(scheme)
            param_set = decoder.params(name, self.device, self.group_size, scheme=scheme)
            builder = try_get_builder_for_module(module)
            if builder is None:
                raise SchemaValidateError(
                    f"No IrBuilder for {type(module).__name__} at '{name}'",
                    action="Please apply_ir before hydrate.",
                )
            builder.bind_from_param_set(module, param_set)
            return 1
        if f"{name}.weight" not in self.description:
            return 0
        if isinstance(module, AutoFakeQuantLinear):
            label = self.layer_quant_type(name)
            decoder = self._decoder.linear(label)
            param_set = decoder.params(name, self.device, self._weight_group_size(name, decoder))
            builder = try_get_builder_for_module(module)
            if builder is None:
                raise SchemaValidateError(
                    f"No IrBuilder for {type(module).__name__} at '{name}'",
                    action="Please apply_ir before hydrate.",
                )
            builder.bind_from_param_set(module, param_set)
            return 1
        if isinstance(module, _LINEAR_TYPES) and self.layer_quant_type(name) == FLOAT_LABEL:
            self._hydrate_float_linear(name, module)
            return 1
        return 0

    def _hydrate_float_linear(self, name: str, module: nn.Module) -> None:
        weight_key = f"{name}.weight"
        if not self.store.has(weight_key):
            raise SchemaValidateError(
                f"Missing FLOAT weight '{weight_key}'",
                action="Please ensure AscendV1 export contains FLOAT Linear weights.",
            )
        _materialize_module_cpu(module)
        with torch.no_grad():
            weight = self.store.get(weight_key).to(dtype=module.weight.dtype, device="cpu")
            module.weight.copy_(weight)
            bias_key = f"{name}.bias"
            if module.bias is not None and self.store.has(bias_key):
                bias = self.store.get(bias_key).to(dtype=module.bias.dtype, device="cpu")
                module.bias.copy_(bias)

    def _copy_float_keys(self, model: nn.Module, float_keys: List[str]) -> Set[str]:
        loaded: Set[str] = set()
        modules = dict(model.named_modules())
        state = model.state_dict()
        with torch.no_grad():
            for key in float_keys:
                if not self.store.has(key):
                    continue
                parent_name = key.rsplit(".", 1)[0] if "." in key else ""
                parent = modules.get(parent_name)
                if isinstance(parent, (AutoFakeQuantLinear, AutoFakeQuantActivation)):
                    continue
                if parent is not None and _is_meta_module(parent):
                    _materialize_module_cpu(parent)
                    modules = dict(model.named_modules())
                    state = model.state_dict()
                if key not in state:
                    continue
                target = state[key]
                if target.device.type == "meta":
                    if parent is not None:
                        _materialize_module_cpu(parent)
                    modules = dict(model.named_modules())
                    state = model.state_dict()
                    target = state[key]
                tensor = self.store.get(key).to(dtype=target.dtype, device="cpu")
                if tuple(tensor.shape) != tuple(target.shape):
                    raise SchemaValidateError(
                        f"Shape mismatch for FLOAT tensor '{key}': "
                        f"file={tuple(tensor.shape)}, model={tuple(target.shape)}",
                        action="Please ensure model config matches the AscendV1 export.",
                    )
                target.copy_(tensor)
                loaded.add(key)
        return loaded

    def _materialize_runtime_tensors(
        self,
        model: nn.Module,
        *,
        prefix: Optional[str] = None,
        skip_prefixes: Optional[Set[str]] = None,
    ) -> None:
        for name, module in model.named_modules():
            if not self._in_scope(name, prefix, skip_prefixes):
                continue
            if _is_meta_module(module) and not list(module.children()):
                _materialize_module_cpu(module)
                get_logger().debug("Materialized remaining meta tensors for %s", name or type(module).__name__)

    # ---- Helpers ----

    def _load_description(self) -> Dict:
        desc_path = os.path.join(self.model_path, ASCENDV1_DESC_JSON_NAME)
        if not os.path.isfile(desc_path):
            raise SchemaValidateError(
                f"Missing {ASCENDV1_DESC_JSON_NAME} under {self.model_path}",
                action="Please provide a valid AscendV1 export directory.",
            )
        description = json_safe_load(desc_path, check_user_stat=False)
        if not isinstance(description, dict):
            raise SchemaValidateError(
                f"{ASCENDV1_DESC_JSON_NAME} must be a JSON object",
                action="Please check AscendV1 export integrity.",
            )
        return description

    def layer_quant_type(self, module_name: str) -> str:
        key = f"{module_name}.weight"
        if key not in self.description:
            raise SchemaValidateError(
                f"'{key}' not found in {ASCENDV1_DESC_JSON_NAME}",
                action="Description must cover every Linear weight in the model.",
            )
        quant_type = self.description[key]
        if quant_type == FLOAT_LABEL:
            return quant_type
        if not self._decoder.has_linear_label(quant_type):
            raise UnsupportedError(
                f"Unsupported layer quant type {quant_type!r} for '{key}'",
                action=f"Supported layer types: {', '.join(sorted(self._decoder._linear.keys()))} and {FLOAT_LABEL}.",
            )
        return quant_type

    def decoder_prefixes(self, model: nn.Module) -> Set[str]:
        """Return the set of decoder-layer module names (for shared/layer scoping)."""
        return {
            name for name, module in model.named_modules() if module.__class__.__name__.endswith(_DECODER_LAYER_SUFFIX)
        }

    @staticmethod
    def _in_scope(name: str, prefix: Optional[str], skip_prefixes: Optional[Set[str]]) -> bool:
        if prefix is not None:
            return name == prefix or name.startswith(prefix + ".")
        if skip_prefixes is not None:
            for sp in skip_prefixes:
                if name == sp or name.startswith(sp + "."):
                    return False
        return True
