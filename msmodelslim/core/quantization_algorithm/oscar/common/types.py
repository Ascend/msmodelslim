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

import math
from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Optional, Tuple

import torch

from msmodelslim.core.quantization_algorithm.quarot.common.hadamard import walsh_matrix
from msmodelslim.core.quantization_algorithm.quarot.common.quarot_utils import is_power_of_two
from msmodelslim.utils.exception import SchemaValidateError

RotationCompute = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class OscarApplication:
    """One place a fitted rotation matrix is applied.

    ``module_path`` is the full module path of ``target_module`` in the checkpoint, for
    example ``model.layers.0.self_attn.q_rot``. Loaders use it to find the exported
    ``FLOAT`` tensor, so adapters must set it for every application installed online.
    A folded application only needs ``fold_target``. The saver writes the rotation
    under this path, so it is also the key in the export description.
    """

    activation_name: str
    target_module: torch.nn.Module
    transpose: bool = False
    fold_target: Optional[torch.nn.Module] = None
    fold_side: Literal["left", "right"] = "right"
    module_path: str = ""

    def __post_init__(self) -> None:
        if self.fold_target is None and not self.module_path:
            raise SchemaValidateError(
                f"OSCAR application '{self.activation_name}' has no module_path",
                action=(
                    "Set module_path to the full module path used in the export, "
                    "for example 'model.layers.0.self_attn.q_rot'."
                ),
            )


@dataclass(frozen=True)
class OscarRotation:
    """One fitted rotation: observation points, matrix builder and applications."""

    required_modules: Tuple[torch.nn.Module, ...]
    applications: Tuple[OscarApplication, ...]
    custom_compute: Optional[RotationCompute] = None
    composition: str = "r_h_pbr"

    def __post_init__(self) -> None:
        if not self.required_modules:
            raise ValueError("Rotation has no required modules")
        if not self.applications:
            raise ValueError("Rotation has no applications")

    def compute(self, observed: Mapping[torch.nn.Module, torch.Tensor]) -> torch.Tensor:
        values = [observed[module] for module in self.required_modules]
        if self.custom_compute is not None:
            return self.custom_compute(*values, composition=self.composition)
        if len(values) != 1:
            raise ValueError("default OSCAR compute expects one required module")
        return compute_rotation_from_activation(values[0], composition=self.composition)


@dataclass(frozen=True)
class OscarInfo:
    """Per-layer rotation plan returned by the model adapter."""

    rotations: Tuple[OscarRotation, ...]
    max_tokens: int = 45000

    def collect_modules(self) -> set[torch.nn.Module]:
        modules = set()
        for rotation in self.rotations:
            modules.update(rotation.required_modules)
        return modules


_DEFAULT_COMPOSITION = "r_h_pbr"


def _require_power_of_two(size: int) -> None:
    """Hadamard and bit-reversal permutations only exist for power-of-two sizes."""
    if not is_power_of_two(size):
        raise SchemaValidateError(
            f"OSCAR rotation factor needs a power-of-two size, got {size}",
            action="Please use a head_dim that is a power of two (e.g. 128), "
            "or disable the Hadamard factor via rotation_composition='plain'",
        )


def build_hadamard(size: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return a normalized Walsh-Hadamard matrix (``H H^T = I``), reusing QuaRot's ``walsh_matrix``.

    Computed in float64; the dtype contract lives in ``OnlineRotationInfo`` (quantization_schema/quarot.py).
    """
    _require_power_of_two(size)
    return walsh_matrix(size, dtype=dtype, device=torch.device("cpu")) / math.sqrt(size)


def bit_reversal_perm(size: int) -> torch.Tensor:
    """Return the bit-reversal index of every position (``perm[i]`` is bit-reversed ``i``).

    The result is a long index vector (not model data); it is used to index the
    permutation matrix and must stay integer.
    """
    _require_power_of_two(size)
    bits = int(math.log2(size))
    return torch.tensor([int(bin(index)[2:].zfill(bits)[::-1], 2) for index in range(size)], dtype=torch.long)


def make_br_perm_matrix(eigenvalues: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Build the column permutation ``P_br`` (descending eigenvalues + bit reversal).

    Positions ``i`` and ``j`` of the permuted basis land in different quantization blocks
    when their indices differ in the low bits, so high-variance directions are
    interleaved across blocks instead of being concentrated in one block.
    """
    dim = int(eigenvalues.shape[0])
    sorted_index = torch.argsort(eigenvalues.to(torch.float64), descending=True)
    bit_reversal = bit_reversal_perm(dim)
    perm = torch.zeros(dim, dtype=torch.long)
    for index in range(dim):
        perm[bit_reversal[index]] = sorted_index[index]
    return torch.eye(dim, dtype=dtype)[:, perm]


def compose_rotation(
    rotation: torch.Tensor,
    eigenvalues: torch.Tensor,
    composition: str = _DEFAULT_COMPOSITION,
) -> torch.Tensor:
    """Compose ``R = U · H · P_br``; computed in float64, cast to float32 by the IR."""
    dim = int(rotation.shape[0])
    needs_pbr = composition in ("pbr", "h_pbr", "r_h_pbr")
    pbr = make_br_perm_matrix(eigenvalues) if needs_pbr else None
    hadamard = build_hadamard(dim) if composition in ("r_h_pbr", "r_h", "h_pbr") else None
    if composition == "plain":
        return rotation.to(torch.float64)
    if composition == "pbr":
        return pbr
    if composition == "r_h":
        return rotation.to(torch.float64) @ hadamard
    if composition == "h_pbr":
        return hadamard @ pbr
    if composition == "r_h_pbr":
        return rotation.to(torch.float64) @ hadamard @ pbr
    raise SchemaValidateError(
        f"Unknown OSCAR rotation composition: {composition}",
        action="Please choose one of: r_h_pbr, r_h, plain, pbr, h_pbr",
    )


def eigdecomp(covariance: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eigen-decompose a symmetric covariance matrix (ascending eigenvalues)."""
    covariance = covariance.to(torch.float64)
    covariance = (covariance + covariance.transpose(0, 1)) / 2
    if not bool(torch.isfinite(covariance).all()):
        raise SchemaValidateError(
            "Covariance matrix contains NaN/Inf values, calibration data or attention states are invalid",
            action="Please check the calibration dataset and rerun the OSCAR calibration",
        )
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    return eigenvectors, eigenvalues


def accumulate_scatter(
    states: torch.Tensor,
    groups: int,
    scatter: Optional[torch.Tensor] = None,
    count: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Accumulate ``X_g^T X_g`` per group and the corresponding row count."""
    states = states.double()
    n_heads = states.shape[1]
    if groups < 1 or n_heads % groups != 0:
        raise SchemaValidateError(
            f"OSCAR heads {n_heads} must be divisible by groups {groups}",
            action="Please check attention head configuration.",
        )
    group = n_heads // groups
    head_dim = states.shape[-1]
    if scatter is None:
        scatter = torch.zeros(groups, head_dim, head_dim, dtype=torch.float64)
        count = torch.zeros(groups, dtype=torch.float64)
    for head in range(groups):
        grouped = states[:, head * group : (head + 1) * group, :].reshape(-1, head_dim)
        scatter[head] += grouped.T @ grouped
        count[head] += grouped.shape[0]
    return scatter, count


def covariance_from_scatter(scatter: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Average per-group covariances represented by ``scatter/count``."""
    covariance = torch.zeros(scatter.shape[-1], scatter.shape[-1], dtype=torch.float64)
    for head in range(scatter.shape[0]):
        covariance += scatter[head] / count[head].clamp(min=1e-12)
    covariance /= scatter.shape[0]
    return (covariance + covariance.transpose(0, 1)) / 2


def rotation_orthogonality_error(rotation: torch.Tensor) -> float:
    """Return ``max|R R^T - I|``: how far ``R`` is from orthogonal.

    ``~1e-8`` means orthogonal within float32 noise; ``>1e-3`` means the fitted or
    composed matrix is broken (eigh/composition bug, bad input), which would make
    attention scores and the V round-trip silently wrong.
    """
    matrix = rotation.to(torch.float64)
    gram = matrix @ matrix.transpose(0, 1)
    return float((gram - torch.eye(matrix.shape[0], dtype=torch.float64)).abs().max())


def _checked_rotation(rotation: torch.Tensor, name: str, module_name: str) -> torch.Tensor:
    error = rotation_orthogonality_error(rotation)
    if error > 1e-3:
        raise SchemaValidateError(
            f"OSCAR {name} for {module_name} is not orthogonal: max|RR^T-I|={error:.3e}",
            action="Please report this issue with the calibration data",
        )
    return rotation


def compute_rotation_from_covariance(covariance: torch.Tensor, composition: str = _DEFAULT_COMPOSITION) -> torch.Tensor:
    """Fit one rotation from a covariance matrix using the shared math."""
    basis, values = eigdecomp(covariance)
    return _checked_rotation(compose_rotation(basis, values, composition).to(torch.float32), "R", "")


def compute_rotation_from_activation(
    activation: torch.Tensor,
    composition: str = _DEFAULT_COMPOSITION,
) -> torch.Tensor:
    """Fit one rotation from any activation tensor's feature covariance."""
    flat = activation.to(torch.float64).reshape(-1, activation.shape[-1])
    covariance = flat.T @ flat / max(flat.shape[0], 1)
    return compute_rotation_from_covariance(covariance, composition)
