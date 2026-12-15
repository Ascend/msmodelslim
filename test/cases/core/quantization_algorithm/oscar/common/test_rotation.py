#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""OSCAR rotation math, IR and legacy-equivalence tests."""

import pytest
import torch

from msmodelslim.core.quantization_algorithm.oscar.attention.qkv_rotation import (
    attention_weighted_value_covariance,
)
from msmodelslim.core.quantization_algorithm.oscar.common.types import (
    build_hadamard,
    compose_rotation,
    eigdecomp,
    make_br_perm_matrix,
    rotation_orthogonality_error,
)
from msmodelslim.core.quantization_schema.quarot import OnlineRotationInfo, OnlineRotationWrapper, RotationType
from msmodelslim.utils.exception import SchemaValidateError


def _rot(size: int = 8, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64))[0].to(torch.float32)


def _data(tokens: int = 64, q_heads: int = 4, kv_heads: int = 2, dim: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    return (
        torch.randn(tokens, q_heads, dim),
        torch.randn(tokens, kv_heads, dim),
        torch.randn(tokens, kv_heads, dim),
    )


def test_hadamard_and_plain_composition():
    hadamard = build_hadamard(128).to(torch.float32)
    assert float((hadamard @ hadamard.T - torch.eye(128)).abs().max()) < 1e-5
    with pytest.raises(SchemaValidateError, match="power-of-two"):
        build_hadamard(96)
    # head_dim=96 is not a power of two; plain composition must skip P_br/H.
    covariance = torch.randn(96, 96, dtype=torch.float64)
    rotation = compose_rotation(*eigdecomp(covariance @ covariance.T), "plain")
    assert rotation.shape == (96, 96) and rotation_orthogonality_error(rotation) < 1e-5


def test_bit_reversal_and_composed_rotation_are_orthogonal():
    eigenvalues = torch.arange(128, 0, -1, dtype=torch.float64)
    assert (
        float((make_br_perm_matrix(eigenvalues) @ make_br_perm_matrix(eigenvalues).T - torch.eye(128)).abs().max())
        < 1e-5
    )
    covariance = torch.randn(128, 128, dtype=torch.float64)
    rotation = compose_rotation(*eigdecomp(covariance @ covariance.T))
    assert rotation_orthogonality_error(rotation) < 1e-5


def test_online_rotation_wrapper_applies_both_oscar_directions():
    rotation = _rot()
    states = torch.randn(2, 3, 5, 8)

    # BaseOnlineRotation applies x @ M.T; storing M=R.T gives OSCAR q/k/v x @ R.
    forward = OnlineRotationWrapper(
        torch.nn.Identity(),
        "q_rot",
        OnlineRotationInfo(rotation.T, RotationType.REPLACE, "q_rot"),
    )
    assert torch.allclose(forward(states), states @ rotation, atol=1e-5)

    # Storing M=R gives OSCAR o x @ R.T.
    inverse = OnlineRotationWrapper(
        torch.nn.Identity(),
        "o_rot",
        OnlineRotationInfo(rotation, RotationType.REPLACE, "o_rot"),
    )
    assert torch.allclose(inverse(states), states @ rotation.T, atol=1e-5)


def test_attention_weighted_value_covariance_stays_finite_when_the_quadratic_form_is_negative():
    # Indefinite gram makes k^T C_Q k = -2; sqrt without clamp_min would produce NaN.
    gram = torch.tensor([[[1.0, 2.0], [2.0, 1.0]]], dtype=torch.float64)
    count = torch.tensor([1.0], dtype=torch.float64)
    key = torch.tensor([[[1.0, -1.0]]], dtype=torch.float64)
    value = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64)

    covariance = attention_weighted_value_covariance(gram, count, key, value)

    assert torch.isfinite(covariance).all()
