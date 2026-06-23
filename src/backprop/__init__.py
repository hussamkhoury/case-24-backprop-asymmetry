"""
backprop — a minimal, tested library demonstrating the computational
asymmetry of backpropagation and the C ~= 6ND training-compute formula.

Part of an LLM systems engineering portfolio (Case #24).
"""

from backprop.compute import (
    budget_from_hardware,
    forward_flops,
    optimal_allocation,
    optimal_model_size,
    relative_error,
    training_flops,
)
from backprop.manual import (
    linear_backward,
    linear_forward,
    mse_loss_backward,
    two_layer_backward,
    two_layer_forward,
)
from backprop.profiling import measure_asymmetry, time_callable

__version__ = "0.1.0"

__all__ = [
    # manual gradients
    "linear_forward",
    "linear_backward",
    "mse_loss_backward",
    "two_layer_forward",
    "two_layer_backward",
    # compute formula
    "training_flops",
    "forward_flops",
    "optimal_model_size",
    "optimal_allocation",
    "budget_from_hardware",
    "relative_error",
    # profiling
    "time_callable",
    "measure_asymmetry",
]
