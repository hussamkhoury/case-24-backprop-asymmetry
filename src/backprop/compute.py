"""
Training-compute estimation via the ``C ~= 6ND`` rule.

The factor of 6 decomposes as:

    forward pass:   2 * N * D   FLOPs   (each parameter does one multiply-add)
    backward pass:  4 * N * D   FLOPs   (2x forward — two gradients per layer)
    -------------------------------------------------------------------
    total:          6 * N * D   FLOPs

This module turns that into reusable functions for budgeting real runs and for
solving the Chinchilla compute-optimal allocation problem.

References
----------
Kaplan et al. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361.
Hoffmann et al. (2022). Training Compute-Optimal LLMs. arXiv:2203.15556.
"""

from __future__ import annotations

# A multiply-and-add counts as 2 FLOPs; forward is 2ND, backward 4ND.
FORWARD_FLOPS_PER_PARAM_PER_TOKEN = 2
TRAINING_FLOPS_PER_PARAM_PER_TOKEN = 6

# Chinchilla compute-optimal ratio: ~20 training tokens per parameter.
CHINCHILLA_TOKENS_PER_PARAM = 20


def training_flops(num_params: float, num_tokens: float) -> float:
    """Total training FLOPs via ``C = 6 * N * D``.

    Parameters
    ----------
    num_params : float
        Number of model parameters (N).
    num_tokens : float
        Number of training tokens (D).

    Returns
    -------
    float
        Estimated total training FLOPs.

    Examples
    --------
    >>> f"{training_flops(70e9, 15e12):.2e}"
    '6.30e+24'
    """
    if num_params < 0 or num_tokens < 0:
        raise ValueError("num_params and num_tokens must be non-negative")
    return TRAINING_FLOPS_PER_PARAM_PER_TOKEN * num_params * num_tokens


def forward_flops(num_params: float, num_tokens: float) -> float:
    """Forward-pass-only FLOPs via ``2 * N * D`` (the common wrong estimate)."""
    if num_params < 0 or num_tokens < 0:
        raise ValueError("num_params and num_tokens must be non-negative")
    return FORWARD_FLOPS_PER_PARAM_PER_TOKEN * num_params * num_tokens


def optimal_model_size(
    compute_budget: float, tokens_per_param: float = CHINCHILLA_TOKENS_PER_PARAM
) -> float:
    """Chinchilla compute-optimal model size for a fixed compute budget.

    Solves ``C = 6 * N * (r * N) = 6r * N^2`` for ``N``, where ``r`` is the
    tokens-per-parameter ratio.

    Parameters
    ----------
    compute_budget : float
        Total available compute in FLOPs.
    tokens_per_param : float, default 20
        The compute-optimal tokens-per-parameter ratio (Chinchilla ~= 20).

    Returns
    -------
    float
        The compute-optimal number of parameters, N.
    """
    if compute_budget < 0:
        raise ValueError("compute_budget must be non-negative")
    if tokens_per_param <= 0:
        raise ValueError("tokens_per_param must be positive")
    return (compute_budget / (TRAINING_FLOPS_PER_PARAM_PER_TOKEN * tokens_per_param)) ** 0.5


def optimal_allocation(
    compute_budget: float, tokens_per_param: float = CHINCHILLA_TOKENS_PER_PARAM
) -> dict[str, float]:
    """Full compute-optimal (N, D) allocation for a fixed budget.

    Parameters
    ----------
    compute_budget : float
        Total available compute in FLOPs.
    tokens_per_param : float, default 20
        Compute-optimal tokens-per-parameter ratio.

    Returns
    -------
    dict
        Keys: ``num_params``, ``num_tokens``, ``tokens_per_param``,
        ``compute_check`` (recomputed 6ND, should equal the budget).
    """
    n = optimal_model_size(compute_budget, tokens_per_param)
    d = tokens_per_param * n
    return {
        "num_params": n,
        "num_tokens": d,
        "tokens_per_param": d / n,
        "compute_check": training_flops(n, d),
    }


def budget_from_hardware(
    num_gpus: int,
    flops_per_gpu: float,
    seconds: float,
    utilization: float = 0.5,
) -> float:
    """Compute budget available from a hardware configuration.

    Parameters
    ----------
    num_gpus : int
        Number of GPUs.
    flops_per_gpu : float
        Sustained FLOPS (per second) per GPU at the training precision.
    seconds : float
        Wall-clock training time in seconds.
    utilization : float, default 0.5
        Model FLOPs utilization (MFU). 0.4-0.5 is realistic for a well-tuned
        distributed run; 1.0 would be the unattainable theoretical peak.

    Returns
    -------
    float
        Total compute budget in FLOPs.
    """
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    return num_gpus * flops_per_gpu * utilization * seconds


def relative_error(predicted: float, actual: float) -> float:
    """Relative error ``|predicted - actual| / actual`` as a fraction.

    Examples
    --------
    >>> round(relative_error(6.3e24, 7.0e24), 2)
    0.1
    """
    if actual == 0:
        raise ValueError("actual must be non-zero")
    return abs(predicted - actual) / abs(actual)
