"""
Benchmarking utilities for measuring the forward/backward asymmetry.

Includes the correct GPU-aware timing pattern (a preview of Case #22): on CUDA
you must synchronize before stopping the timer because kernels launch
asynchronously. ``time_callable`` handles this automatically.
"""

from __future__ import annotations

import time
from typing import Callable

import torch


def time_callable(
    fn: Callable[[], object],
    iters: int = 20,
    warmup: int = 5,
    device: str | None = None,
) -> float:
    """Time a zero-argument callable, averaged over ``iters`` runs.

    Parameters
    ----------
    fn : callable
        The function to time. Should take no arguments.
    iters : int, default 20
        Number of timed iterations to average over.
    warmup : int, default 5
        Untimed warmup iterations (let caches / autotuning settle).
    device : str, optional
        If "cuda", calls ``torch.cuda.synchronize()`` before stopping the
        timer. If None, inferred from availability.

    Returns
    -------
    float
        Average wall-clock seconds per call.

    Notes
    -----
    On GPU, CUDA kernels are launched asynchronously: the CPU enqueues work and
    returns immediately. Timing without synchronizing measures only launch
    latency, not execution. This is THE classic benchmarking trap (Case #22).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def measure_asymmetry(
    size: int = 2048,
    iters: int = 20,
    device: str | None = None,
) -> dict[str, float]:
    """Measure the forward vs forward+backward time for a square matmul.

    Parameters
    ----------
    size : int, default 2048
        Side length of the square matrices.
    iters : int, default 20
        Timed iterations.
    device : str, optional
        Device to run on. Inferred if None.

    Returns
    -------
    dict
        Keys: ``forward_ms``, ``forward_backward_ms``, ``backward_ms``,
        ``ratio`` (backward / forward — theory predicts ~2).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    X = torch.randn(size, size, device=device, requires_grad=True)
    W = torch.randn(size, size, device=device, requires_grad=True)

    def forward_only() -> None:
        with torch.no_grad():
            _ = X @ W

    def forward_backward() -> None:
        Xc = X.detach().requires_grad_(True)
        Wc = W.detach().requires_grad_(True)
        (Xc @ Wc).sum().backward()

    fwd = time_callable(forward_only, iters=iters, device=device)
    fwb = time_callable(forward_backward, iters=iters, device=device)
    bwd = fwb - fwd

    return {
        "forward_ms": fwd * 1000,
        "forward_backward_ms": fwb * 1000,
        "backward_ms": bwd * 1000,
        "ratio": bwd / fwd if fwd > 0 else float("nan"),
    }
