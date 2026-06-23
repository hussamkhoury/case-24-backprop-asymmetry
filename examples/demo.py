"""
Demo: the computational asymmetry of backpropagation, end to end.

Run with:  python -m examples.demo   (from the repo root, with src on the path)
or:        PYTHONPATH=src python examples/demo.py

Reproduces every headline result from Case #24:
  1. manual gradients match autograd (linear + 2-layer)
  2. one forward matmul vs two backward matmuls
  3. measured ~2x backward/forward asymmetry
  4. the 6ND formula + Llama 3 sanity check + scaling-laws allocation
"""

import torch

from backprop import (
    budget_from_hardware,
    linear_backward,
    linear_forward,
    measure_asymmetry,
    optimal_allocation,
    relative_error,
    training_flops,
    two_layer_backward,
    two_layer_forward,
)


def section(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main() -> None:
    torch.manual_seed(0)

    # ---- 1. linear layer: manual vs autograd ----
    section("1. Linear layer — manual gradients vs autograd")
    X = torch.randn(4, 5, requires_grad=True)
    W = torch.randn(5, 3, requires_grad=True)
    H = linear_forward(X, W)
    H.sum().backward()
    dW, dX = linear_backward(X, W, torch.ones_like(H))
    print(f"  dL/dW matches autograd: {torch.allclose(W.grad, dW)}")
    print(f"  dL/dX matches autograd: {torch.allclose(X.grad, dX)}")
    print(f"  dW shape {tuple(dW.shape)} == W shape {tuple(W.shape)}")
    print(f"  dX shape {tuple(dX.shape)} == X shape {tuple(X.shape)}")

    # ---- 2. two-layer: the error push-back ----
    section("2. Two-layer network — the error push-back")
    x = torch.tensor(1.5)
    t = torch.tensor(5.0)
    w1 = torch.tensor(2.0, requires_grad=True)
    w2 = torch.tensor(3.0, requires_grad=True)
    h1, h2 = two_layer_forward(x, w1, w2)
    (0.5 * (h2 - t) ** 2).backward()
    dw1, dw2 = two_layer_backward(x, w1.detach(), w2.detach(), h1, h2, t)
    print(f"  dL/dw2 = {dw2.item():.1f}  (autograd {w2.grad.item():.1f})")
    print(f"  dL/dw1 = {dw1.item():.1f}  (autograd {w1.grad.item():.1f})")
    print("  To get dw1 we first pushed the error back through layer 2.")

    # ---- 3. measured asymmetry ----
    section("3. Measured forward vs backward (the 2x)")
    result = measure_asymmetry(size=2048, iters=20)
    print(f"  forward:           {result['forward_ms']:.2f} ms")
    print(f"  forward+backward:  {result['forward_backward_ms']:.2f} ms")
    print(f"  backward/forward:  {result['ratio']:.2f}x  (theory ~2x)")

    # ---- 4. the 6ND formula ----
    section("4. C = 6ND — Llama 3 check + scaling-laws allocation")
    c_llama = training_flops(70e9, 15e12)
    print(f"  Llama 3 70B predicted: {c_llama:.2e} FLOPs")
    print(f"  vs reported ~7e24, error {relative_error(c_llama, 7e24)*100:.0f}%")
    budget = budget_from_hardware(32, 1e15, 14 * 24 * 3600, 0.5)
    alloc = optimal_allocation(budget)
    print(f"  32 H100s, 2 weeks -> budget {budget:.2e} FLOPs")
    print(f"  compute-optimal: {alloc['num_params']/1e9:.1f}B params, "
          f"{alloc['num_tokens']/1e9:.0f}B tokens")


if __name__ == "__main__":
    main()
