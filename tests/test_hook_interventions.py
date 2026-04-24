#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

from typing import Tuple
import types
import os

import numpy as np
import torch
import torch.nn as nn
import pytest

from intervention_utils.interventions import HookInterventions
from intervention_utils.layer_finders import get_layernorms
from toy_models import ToyLLM, ToyVLM

@pytest.fixture(params=[ToyLLM(hidden_size=4), ToyVLM(hidden_size=4)])
def model(request) -> nn.Module:
    return request.param


def make_dummy_scale_and_bias(hidden_size: int) -> Tuple[torch.tensor, torch.tensor]:
    """
    Create dummy scale and bias tensors for a given hidden size.

    Scale: [1.0, 2.0, ..., hidden_size] (float32)
    Bias:  [0.1, 0.2, ..., 0.1 * hidden_size] (float32)
    Args:
        hidden_size: hidden size of the layernorm
    """
    scale = torch.arange(1, hidden_size + 1, dtype=torch.float32)
    bias = torch.arange(1, hidden_size + 1, dtype=torch.float32) * 0.1
    return scale, bias


def test_intervention_strength_variation(model: nn.Module):
    """
    Verify that setting intervention strength `strength_test` produces the
    expected affine transformation of the base model output:

        module' = (1 + strength_test * scale) module  + strength_test * bias

    for a single layer with known scale and bias parameters.
    Args:
        model: model to be intervened
    """
    interventions = HookInterventions(model, layer_finder=get_layernorms)
    dummy_input = torch.randn(2, 3, model.hidden_size)  # (batch, seq, hidden)

    # get base output
    with torch.no_grad():
        base_out = model(dummy_input)

    # Set a known scale and bias
    known_scale, known_bias = make_dummy_scale_and_bias(model.hidden_size)
    interventions.scale[0].data = known_scale
    interventions.bias[0].data = known_bias

    for strength_test in [0.0, 0.5, 1.0]:
        # testing intervention strength
        interventions.set_strength(strength_test)  # set intervention strength
        with torch.no_grad():
            intervened_out = interventions.model(dummy_input)

        scale = 1.0 + strength_test * known_scale.view(1, 1, -1)
        bias = strength_test * known_bias.view(1, 1, -1)
        expected_output = base_out * scale + bias
        assert torch.allclose(intervened_out, expected_output, atol=1e-6)


def test_sparsify_removes_the_lower_strengths(model: nn.Module):
    """
    Verify that `sparsify(remaining_interventions=f)` keeps only the strongest
    fraction `f` of interventions (by |scale| + |bias|) for models with any
    hidden size.

    The expected pattern is computed using the same quantile logic as the
    implementation, but applied directly to the known dummy parameters.
    Args:
        model: model to be intervened
    """
    interventions = HookInterventions(model, layer_finder=get_layernorms)

    # Set a known scale and bias for that hidden size
    known_scale, known_bias = make_dummy_scale_and_bias(model.hidden_size)
    interventions.scale[0].data = known_scale.clone()
    interventions.bias[0].data = known_bias.clone()

    remaining = 0.25  # keep top 25%
    interventions.sparsify(remaining_interventions=remaining)

    # Compute expected sparsity pattern: |scale| + |bias|
    strengths = (known_scale.abs() + known_bias.abs()).reshape(-1)
    strengths_np = strengths.detach().cpu().numpy()
    threshold = np.quantile(strengths_np, 1 - remaining)
    mask = strengths > threshold

    expected_scale = known_scale.clone()
    expected_bias = known_bias.clone()
    expected_scale[~mask] = 0.0
    expected_bias[~mask] = 0.0

    assert torch.allclose(interventions.scale[0], expected_scale)
    assert torch.allclose(interventions.bias[0], expected_bias)


def test_remove_interventions_restores_base_output(model: nn.Module):
    """
    Verify that `remove_interventions` fully disables all hook-based adapters.
    Args:
        model: model to be intervened
    """
    interventions = HookInterventions(model, layer_finder=get_layernorms)

    dummy_input = torch.randn(2, 3, model.hidden_size)  # (batch, seq, hidden)
    with torch.no_grad():
        base_out = model(dummy_input)

    # Set a known scale and bias
    known_scale, known_bias = make_dummy_scale_and_bias(model.hidden_size)
    interventions.scale[0].data = known_scale
    interventions.bias[0].data = known_bias

    with torch.no_grad():
        modified = interventions.model(dummy_input)
    assert not torch.allclose(modified, base_out)

    interventions.remove_interventions()
    assert len(interventions.handles) == 0

    with torch.no_grad():
        after_removal = interventions.model(dummy_input)

    # After removal, wrapped should behave like plain model
    assert torch.allclose(after_removal, base_out, atol=1e-6)


def test_save_and_load_roundtrip(model: nn.Module) -> None:
    """
    Verify that saving and then loading interventions preserves the adapter
    parameters exactly, for a model with arbitrary hidden size.

    Args:
        model: model to be intervened
    """
    interventions = HookInterventions(model, layer_finder=get_layernorms)

    # Set deterministic dummy parameters
    known_scale, known_bias = make_dummy_scale_and_bias(model.hidden_size)
    interventions.scale[0].data = known_scale.clone()
    interventions.bias[0].data = known_bias.clone()

    orig_scale = interventions.scale[0].detach().clone()
    orig_bias = interventions.bias[0].detach().clone()

    path = "adapter.pt"
    interventions.save_interventions(str(path))

    # Reset parameters to zeros to ensure loading actually changes them
    interventions.remove_interventions()  # tested before

    interventions.load_interventions(str(path))

    assert torch.allclose(interventions.scale[0], orig_scale)
    assert torch.allclose(interventions.bias[0], orig_bias)

    # delete file if it is still there
    if os.path.exists(path):
        os.remove(path)
