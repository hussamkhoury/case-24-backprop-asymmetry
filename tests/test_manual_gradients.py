"""
Tests verifying that hand-derived gradients match PyTorch autograd.

This is the core claim of Case #24 made into an automated check: if our manual
math is right, every gradient we compute by hand must equal what autograd
produces. Run with ``pytest``.
"""

import torch

from backprop.manual import (
    linear_backward,
    linear_forward,
    mse_loss_backward,
    two_layer_backward,
    two_layer_forward,
)


def test_linear_forward_shape():
    """Forward pass produces the expected output shape."""
    X = torch.randn(4, 5)
    W = torch.randn(5, 3)
    H = linear_forward(X, W)
    assert H.shape == (4, 3)


def test_linear_gradients_match_autograd():
    """Both manual gradients (dW, dX) must equal autograd's gradients."""
    torch.manual_seed(0)
    X = torch.randn(4, 5, requires_grad=True)
    W = torch.randn(5, 3, requires_grad=True)

    # autograd reference
    H = linear_forward(X, W)
    L = H.sum()
    L.backward()

    # manual: for L = sum(H), dL/dH is all ones
    dH = torch.ones_like(H)
    dW, dX = linear_backward(X, W, dH)

    assert torch.allclose(W.grad, dW, atol=1e-6)
    assert torch.allclose(X.grad, dX, atol=1e-6)


def test_gradient_shapes_match_their_tensors():
    """A gradient must have the same shape as the tensor it differentiates."""
    X = torch.randn(8, 16)
    W = torch.randn(16, 4)
    H = linear_forward(X, W)
    dH = torch.ones_like(H)
    dW, dX = linear_backward(X, W, dH)
    assert dW.shape == W.shape
    assert dX.shape == X.shape


def test_linear_gradients_with_real_loss():
    """Manual gradients match autograd under a realistic MSE loss."""
    torch.manual_seed(1)
    X = torch.randn(6, 10, requires_grad=True)
    W = torch.randn(10, 3, requires_grad=True)
    target = torch.randn(6, 3)

    # autograd reference
    H = linear_forward(X, W)
    L = 0.5 * ((H - target) ** 2).mean()
    L.backward()

    # manual: chain mse_loss_backward into linear_backward
    H2 = linear_forward(X.detach(), W.detach())
    dH = mse_loss_backward(H2, target)
    dW, dX = linear_backward(X.detach(), W.detach(), dH)

    assert torch.allclose(W.grad, dW, atol=1e-6)
    assert torch.allclose(X.grad, dX, atol=1e-6)


def test_two_layer_gradients_match_autograd():
    """The 2-layer network's manual gradients must match autograd."""
    torch.manual_seed(2)
    x = torch.tensor(1.5)
    target = torch.tensor(5.0)
    w1 = torch.tensor(2.0, requires_grad=True)
    w2 = torch.tensor(3.0, requires_grad=True)

    # autograd reference
    h1, h2 = two_layer_forward(x, w1, w2)
    L = 0.5 * (h2 - target) ** 2
    L.backward()

    # manual
    h1d, h2d = two_layer_forward(x, w1.detach(), w2.detach())
    dw1, dw2 = two_layer_backward(x, w1.detach(), w2.detach(), h1d, h2d, target)

    assert torch.allclose(w1.grad, dw1, atol=1e-6)
    assert torch.allclose(w2.grad, dw2, atol=1e-6)


def test_two_layer_known_values():
    """Spot-check the 2-layer gradients against hand-computed numbers.

    With x=1.5, w1=2, w2=3, t=5:
      h1 = 3, h2 = 9, delta = 4
      dw2 = delta * h1 = 12
      dw1 = delta * w2 * x = 4 * 3 * 1.5 = 18
    """
    x = torch.tensor(1.5)
    target = torch.tensor(5.0)
    w1 = torch.tensor(2.0)
    w2 = torch.tensor(3.0)
    h1, h2 = two_layer_forward(x, w1, w2)
    dw1, dw2 = two_layer_backward(x, w1, w2, h1, h2, target)
    assert torch.isclose(dw2, torch.tensor(12.0))
    assert torch.isclose(dw1, torch.tensor(18.0))
