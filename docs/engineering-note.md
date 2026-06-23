# Engineering Note — The Computational Asymmetry of Backpropagation

> An ML-engineering write-up: the problem, the math, the implementation, the
> measurements, and the production relevance. Written to be read by someone
> deciding whether I understand training systems.

---

## 1. The problem

When budgeting a training run, a common estimate for total compute is:

```
C = 2 * num_params * num_tokens
```

The reasoning behind it: "the backward pass is roughly the reverse of the
forward pass, so it costs about the same; double the forward to account for
it." This estimate is **wrong by a factor of three**. The correct formula is:

```
C = 6 * num_params * num_tokens
```

Getting this wrong is not academic. If you provision compute against `2ND` when
the true cost is `6ND`, your run exhausts its budget at roughly one-third
completion — the training halts before the model is finished.

---

## 2. Why the backward pass costs 2x the forward, not 1x

The forward pass of a linear layer is a single matrix multiplication:

```
H = X @ W
```

The backward pass computes **two distinct gradients**, and this is the crux:

```
dL/dW = X.T @ dH      # weight gradient — used by the optimizer
dL/dX = dH @ W.T      # input gradient  — propagated to earlier layers
```

Each of these is a matrix multiplication of the same scale as the forward
matmul. So:

| Pass     | Matmuls per layer | Relative cost |
|----------|-------------------|---------------|
| Forward  | 1                 | 1x            |
| Backward | 2                 | 2x            |
| **Total**| **3**             | **3x**        |

The forward pass is `2ND` (each parameter does one multiply-add = 2 FLOPs over
`D` tokens). The backward pass is `4ND`. Total: `6ND`.

### Why the input gradient is not optional

A natural objection: *we never update the inputs, so why compute `dL/dX`?*

Because `dL/dX` at layer `l` is exactly the error signal (`dH`) that layer
`l-1` needs to compute *its* weight gradient. The chain rule for an earlier
weight runs through it:

```
dL/dw1 = dL/dh1 * dh1/dw1
         ^^^^^^^
         this IS the input gradient of the layer above
```

Skip the input gradient and the error signal never reaches earlier layers —
they receive no learning signal at all. The only place it can be skipped is the
very first layer, where there is nothing below to send the error to. PyTorch
performs exactly this optimization when an input has `requires_grad=False`.

---

## 3. Verification — manual gradients vs autograd

The claim "manual gradients equal autograd" is encoded as automated tests
(`tests/test_manual_gradients.py`). Every hand-derived gradient is checked
against PyTorch's `.backward()`:

- single linear layer, sum loss
- single linear layer, MSE loss
- two-layer network (the error push-back)
- known-value spot check: with `x=1.5, w1=2, w2=3, t=5`, the gradients are
  exactly `dw2=12` and `dw1=18`
- gradient shapes match the tensors they differentiate

All 14 tests pass.

---

## 4. Measurement — seeing the 2x on the clock

Counting matmuls is theory. `src/backprop/profiling.py` measures wall-clock
forward vs backward time across matrix sizes.

![asymmetry](../assets/asymmetry.png)

The measured ratio sits slightly above 2x and converges toward 2x as the
matrices grow. The excess over 2.0 is real-world overhead — gradient tensor
allocation, the loss reduction, Python dispatch — which is exactly *why* the
practical formula is the round number `6ND` rather than something more precise,
and why downstream estimates are quoted as accurate "to within ~10%."

> **Benchmarking caveat (Case #22 preview):** on a GPU, CUDA kernels launch
> asynchronously, so a naive `time.time()` measures only launch latency. The
> profiler calls `torch.cuda.synchronize()` before stopping the timer. On CPU
> (used here) execution is synchronous, so it isn't required — but the code
> handles both.

---

## 5. The payoff — the 6ND formula in practice

### Sanity check: Llama 3 70B

```
C = 6 * 70e9 * 15e12 = 6.3e24 FLOPs
```

Reported training compute is ~7e24 FLOPs. The back-of-envelope formula is
within **10%** — excellent for a one-line calculation.

### Solving the scaling-laws interview question (Case #03)

Given 32 H100s for two weeks at 50% utilization:

```
budget = 32 * 1e15 FLOPS * 0.5 * (14*24*3600 s) = 1.94e22 FLOPs
```

Combined with the Chinchilla compute-optimal ratio `D = 20N`:

```
compute-optimal model: ~12.7B parameters
compute-optimal data:  ~254B tokens
```

This is the quantitative answer to "larger model on less data, or smaller model
on more?" — neither guess; the math hands you the split.

---

## 6. What I'd say in an interview

> "The `2ND` estimate counts only the forward pass. The backward pass is about
> twice the forward, not equal to it, because every layer computes two gradients
> — the weight gradient `X.T @ dH` for the optimizer, and the input gradient
> `dH @ W.T` to propagate error to earlier layers. Each is a matmul the same
> size as the forward one, so one forward matmul becomes two backward matmuls.
> Total is `6ND`, which matches Llama 3's reported compute to within 10%. I
> verified the gradients against autograd and measured the 2x ratio directly."

---

## References

1. Rumelhart, Hinton & Williams (1986). *Learning representations by
   back-propagating errors.* Nature 323, 533-536.
2. Kaplan et al. (2020). *Scaling Laws for Neural Language Models.*
   [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
3. Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models.*
   [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) — Appendix F derives 6ND.
