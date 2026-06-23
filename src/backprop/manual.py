"""
Manual (hand-derived) gradient implementations for linear layers.

This module implements the gradients of a linear layer *from scratch*, exactly
as derived on paper, so they can be unit-tested against PyTorch autograd.

The whole point of Case #24 is that a linear layer ``H = X @ W`` has TWO
gradients in the backward pass:

    dL/dW = X.T @ dH      (the weight gradient — used by the optimizer)
    dL/dX = dH @ W.T      (the input gradient  — propagated to earlier layers)

One forward matmul becomes two backward matmuls. That 2x is the source of the
``C ~= 6ND`` training-compute formula.

References
----------
Rumelhart, Hinton & Williams (1986). Learning representations by
back-propagating errors. Nature 323, 533-536.
"""

from __future__ import annotations

import torch
from torch import Tensor


def linear_forward(X: Tensor, W: Tensor) -> Tensor:
    """Forward pass of a linear layer.

    Parameters
    ----------
    X : Tensor, shape (batch, d_in)
        Input activations.
    W : Tensor, shape (d_in, d_out)
        Weight matrix.

    Returns
    -------
    Tensor, shape (batch, d_out)
        The layer output ``H = X @ W``.
    """
    return X @ W


def linear_backward(X: Tensor, W: Tensor, dH: Tensor) -> tuple[Tensor, Tensor]:
    """Backward pass of a linear layer — both gradients.

    Given the upstream gradient ``dH = dL/dH`` flowing into this layer's
    output, compute the two gradients this layer is responsible for.

    Parameters
    ----------
    X : Tensor, shape (batch, d_in)
        The input activations that were fed forward.
    W : Tensor, shape (d_in, d_out)
        The weight matrix.
    dH : Tensor, shape (batch, d_out)
        Upstream gradient of the loss w.r.t. this layer's output.

    Returns
    -------
    dW : Tensor, shape (d_in, d_out)
        Weight gradient ``X.T @ dH``. Same shape as ``W``.
    dX : Tensor, shape (batch, d_in)
        Input gradient ``dH @ W.T``. Same shape as ``X``. This is the error
        signal passed back to the previous layer.

    Notes
    -----
    A gradient always has the same shape as the tensor it differentiates.
    ``dW`` matches ``W``; ``dX`` matches ``X``. If your shapes don't line up,
    you have a bug — this is a fast sanity check during development.
    """
    dW = X.t() @ dH          # matmul #1 — weight gradient
    dX = dH @ W.t()          # matmul #2 — input gradient (the error push-back)
    return dW, dX


def mse_loss_backward(H: Tensor, target: Tensor) -> Tensor:
    """Gradient of mean-squared-error loss w.r.t. predictions.

    For ``L = 0.5 * mean((H - target)**2)``, the gradient is
    ``dL/dH = (H - target) / N`` where ``N`` is the number of elements.

    Parameters
    ----------
    H : Tensor
        Predictions.
    target : Tensor
        Targets, same shape as ``H``.

    Returns
    -------
    Tensor
        The gradient ``dL/dH``, same shape as ``H``.
    """
    return (H - target) / H.numel()


def two_layer_forward(
    x: Tensor, w1: Tensor, w2: Tensor
) -> tuple[Tensor, Tensor]:
    """Forward pass of a 2-layer scalar/vector network: h1 = w1*x, h2 = w2*h1.

    Returns both intermediate activations because the backward pass needs them.

    Parameters
    ----------
    x : Tensor
        Input.
    w1, w2 : Tensor
        Layer weights.

    Returns
    -------
    h1 : Tensor
        First layer output.
    h2 : Tensor
        Second layer output (the prediction).
    """
    h1 = w1 * x
    h2 = w2 * h1
    return h1, h2


def two_layer_backward(
    x: Tensor, w1: Tensor, w2: Tensor, h1: Tensor, h2: Tensor, target: Tensor
) -> tuple[Tensor, Tensor]:
    """Backward pass of the 2-layer network, showing the error push-back.

    This makes the central idea of Case #24 explicit: to compute the weight
    gradient for layer 1, we must FIRST push the error signal back through
    layer 2 (that's the input gradient ``dL/dh1``).

    Parameters
    ----------
    x : Tensor
        Input.
    w1, w2 : Tensor
        Layer weights.
    h1, h2 : Tensor
        Activations from the forward pass.
    target : Tensor
        The training target.

    Returns
    -------
    dw1 : Tensor
        Weight gradient for layer 1.
    dw2 : Tensor
        Weight gradient for layer 2.
    """
    # Loss L = 0.5 * (h2 - target)^2
    delta = h2 - target          # dL/dh2 — error signal at the output

    dw2 = delta * h1             # weight grad, layer 2 = error * input-to-layer-2
    dh1 = delta * w2             # INPUT grad: push error back through layer 2
    dw1 = dh1 * x                # weight grad, layer 1 = pushed-back error * input

    return dw1, dw2
