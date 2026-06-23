# Case #24 — The Computational Asymmetry of Backpropagation

Why the backward pass costs **2× the forward pass**, why training compute is
**`C ≈ 6ND`** (not `2ND`), and how to verify both from scratch in PyTorch.

Part of an LLM-systems engineering portfolio working through 25 interview cases.
This case is a **root** (no prerequisites) and unlocks Scaling Laws (#03),
Pre-LayerNorm (#04), and Mixed-Precision (#23).

![forward vs backward asymmetry](assets/asymmetry.png)

---

## The one-paragraph version

A linear layer's forward pass is one matmul (`H = X @ W`). Its backward pass is
**two** matmuls: the weight gradient `X.T @ dH` (for the optimizer) and the
input gradient `dH @ W.T` (to send the error signal to earlier layers). So the
backward pass is ~2× the forward, the full step is ~3×, and total training
compute is `C ≈ 6ND` for `N` parameters over `D` tokens. This matches Llama 3
70B's reported compute to within 10%.

---

## What's in here

```
case-24-backprop-asymmetry/
├── src/backprop/
│   ├── manual.py       # hand-derived gradients (linear + 2-layer)
│   ├── compute.py      # the 6ND formula + Chinchilla allocation
│   └── profiling.py    # GPU-aware benchmarking utilities
├── tests/              # pytest: manual gradients == autograd (14 tests)
├── examples/demo.py    # runnable end-to-end demonstration
├── notebooks/          # the exploratory notebook (read this first)
├── docs/
│   └── engineering-note.md   # the full write-up
└── assets/             # generated figures
```

## Quickstart

```bash
# install
pip install -r requirements.txt

# run the tests (proves manual gradients match autograd)
PYTHONPATH=src pytest tests/ -v

# run the end-to-end demo
PYTHONPATH=src python examples/demo.py
```

## Demo output

```
1. Linear layer — manual gradients vs autograd
   dL/dW matches autograd: True
   dL/dX matches autograd: True

2. Two-layer network — the error push-back
   dL/dw2 = 12.0  (autograd 12.0)
   dL/dw1 = 18.0  (autograd 18.0)

3. Measured forward vs backward (the 2x)
   backward/forward:  2.33x  (theory ~2x)

4. C = 6ND — Llama 3 check + scaling-laws allocation
   Llama 3 70B predicted: 6.30e+24 FLOPs, error 10%
   32 H100s, 2 weeks -> 12.7B params, 254B tokens
```

## Using the library

```python
from backprop import training_flops, optimal_allocation, measure_asymmetry

# budget a training run
training_flops(num_params=70e9, num_tokens=15e12)   # 6.3e24

# solve the compute-optimal allocation
optimal_allocation(compute_budget=1.94e22)
# {'num_params': 1.27e10, 'num_tokens': 2.54e11, 'tokens_per_param': 20.0, ...}

# measure the asymmetry on your own hardware
measure_asymmetry(size=2048)
# {'forward_ms': ..., 'backward_ms': ..., 'ratio': ~2.x}
```

## The math, briefly

For a linear layer `H = X @ W`:

| Quantity | Formula | Role |
|----------|---------|------|
| forward | `H = X @ W` | 1 matmul |
| weight gradient | `dL/dW = X.T @ dH` | update the weights |
| input gradient | `dL/dX = dH @ W.T` | propagate error backward |

One forward matmul → two backward matmuls → backward is 2× forward →
`C = 2ND (fwd) + 4ND (bwd) = 6ND`.

Full derivation and production discussion in
[`docs/engineering-note.md`](docs/engineering-note.md).

## Key references

- Rumelhart, Hinton & Williams (1986) — [the original backprop paper](https://www.nature.com/articles/323533a0)
- Kaplan et al. (2020) — [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- Hoffmann et al. (2022) — [Chinchilla](https://arxiv.org/abs/2203.15556) (Appendix F derives 6ND)

## License

MIT
