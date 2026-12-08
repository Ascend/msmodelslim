#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import math

import torch
from torch import nn

from msmodelslim.app.train.qat.optimizer.log_space import RelativeAlphaAdamW


def _optimizer(params, **kwargs):
    defaults = dict(lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    defaults.update(kwargs)
    return RelativeAlphaAdamW(params, **defaults)


def test_RelativeAlphaAdamW_updates_qparam_by_log_space_direction_when_grad_is_one():
    param = nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "qparam"}])
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert torch.allclose(param.detach(), torch.tensor([math.exp(-0.1), 2.0 * math.exp(-0.1)]), atol=1e-5)


def test_RelativeAlphaAdamW_keeps_qparam_when_grad_absent():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "qparam"}])

    optimizer.step()

    assert param.item() == 1.0


def test_RelativeAlphaAdamW_clamps_qparam_to_min_ratio_when_update_would_shrink_more():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer(
        [{"params": [param], "lr": 10.0, "qat_group": "qparam"}],
        alpha_min_ratio=0.5,
        alpha_max_ratio=2.0,
    )
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert param.item() == 0.5


def test_RelativeAlphaAdamW_clamps_qparam_to_constructor_alpha_ref_when_id_matches():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer(
        [{"params": [param], "lr": 10.0, "qat_group": "qparam"}],
        alpha_ref={id(param): torch.tensor([2.0])},
        alpha_min_ratio=0.75,
        alpha_max_ratio=2.0,
    )
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert param.item() == 1.5


def test_RelativeAlphaAdamW_keeps_qparam_dtype_when_updated():
    param = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "qparam"}])
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert param.dtype == torch.float64
    assert torch.allclose(param.detach(), torch.tensor([math.exp(-0.1)], dtype=torch.float64), atol=1e-6)


def test_RelativeAlphaAdamW_keeps_qparam_optimizer_state_in_float32_when_initialized():
    param = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "qparam"}])
    param.grad = torch.ones_like(param)

    optimizer.step()

    state = optimizer.state[param]
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32
    assert state["alpha_master"].dtype == torch.float32
    assert state["step"] == 1


def test_RelativeAlphaAdamW_updates_weight_group_with_stock_adamw_when_stepped():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "weight"}])
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert torch.allclose(param.detach(), torch.tensor([0.9]), atol=1e-6)
    assert "alpha_master" not in optimizer.state[param]


def test_RelativeAlphaAdamW_returns_closure_loss_when_closure_provided():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer([{"params": [param], "lr": 0.1, "qat_group": "qparam"}])

    def closure():
        param.grad = torch.ones_like(param)
        return torch.tensor(3.0)

    loss = optimizer.step(closure)

    assert loss.item() == 3.0
    assert param.item() < 1.0


def test_RelativeAlphaAdamW_keeps_first_state_when_step_called_twice():
    param = nn.Parameter(torch.tensor([1.0]))
    optimizer = _optimizer([{"params": [param], "lr": 0.05, "qat_group": "qparam"}])
    param.grad = torch.ones_like(param)
    optimizer.step()
    first_master = optimizer.state[param]["alpha_master"].clone()
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert optimizer.state[param]["step"] == 2
    assert optimizer.state[param]["alpha_master"] != first_master
