"""
Tests for the C ~= 6ND compute-estimation functions.
"""

import pytest

from backprop.compute import (
    budget_from_hardware,
    forward_flops,
    optimal_allocation,
    optimal_model_size,
    relative_error,
    training_flops,
)


def test_training_flops_basic():
    """6ND with simple numbers."""
    assert training_flops(1, 1) == 6
    assert training_flops(10, 10) == 600


def test_forward_is_one_third_of_training():
    """Forward (2ND) should be exactly 1/3 of total training (6ND)."""
    n, d = 1e9, 1e12
    assert forward_flops(n, d) == pytest.approx(training_flops(n, d) / 3)


def test_llama3_sanity_check():
    """Llama 3 70B prediction should be within 15% of the reported ~7e24."""
    predicted = training_flops(70e9, 15e12)
    assert predicted == pytest.approx(6.3e24, rel=1e-3)
    assert relative_error(predicted, 7.0e24) < 0.15


def test_optimal_allocation_respects_ratio():
    """Compute-optimal allocation should hit the requested tokens/param ratio."""
    alloc = optimal_allocation(1e21, tokens_per_param=20)
    assert alloc["tokens_per_param"] == pytest.approx(20.0)
    # the recomputed 6ND should equal the original budget
    assert alloc["compute_check"] == pytest.approx(1e21, rel=1e-6)


def test_optimal_model_size_scales_as_sqrt():
    """Doubling... actually 4x-ing the budget should ~double the model size."""
    n1 = optimal_model_size(1e21)
    n2 = optimal_model_size(4e21)
    assert n2 / n1 == pytest.approx(2.0, rel=1e-6)


def test_budget_from_hardware():
    """32 H100s, 2 weeks, 50% util gives ~1.9e22 FLOPs."""
    budget = budget_from_hardware(
        num_gpus=32, flops_per_gpu=1e15, seconds=14 * 24 * 3600, utilization=0.5
    )
    assert budget == pytest.approx(1.93536e22, rel=1e-4)


def test_negative_inputs_raise():
    """Defensive: negative sizes should raise, not silently return garbage."""
    with pytest.raises(ValueError):
        training_flops(-1, 100)
    with pytest.raises(ValueError):
        optimal_model_size(-5)


def test_relative_error():
    """Relative error sanity."""
    assert relative_error(6.3e24, 7.0e24) == pytest.approx(0.1, abs=0.005)
    with pytest.raises(ValueError):
        relative_error(1.0, 0.0)
