# hm

A 2‑2‑1 ReLU neural network that learns XOR, written in C++17 with a hand‑rolled `Matrix` class (no libraries). Training uses batch gradient descent with momentum.

```
x (2) ──W1,b1──▶ ReLU ──▶ a1 (2) ──W2,b2──▶ ŷ (1)
```

## Build & run

```sh
make run     # builds ./main with clang++ -std=c++17 -O2 and runs it
make clean
```

Expected output:

```
Initial mean squared loss 0.28935
0, 0 -> ~0
0, 1 -> 1
1, 0 -> 1
1, 1 -> ~0
Final mean squared loss ~1.8e-24
```

## How it works

**Forward** ([main.cpp](main.cpp)) — `z1 = W1·x + b1`, `a1 = ReLU(z1)`, `z2 = W2·a1 + b2`. Every intermediate is stored in a `ForwardResult` so the backward pass can reuse it.

**Backward** — per-sample loss is `(ŷ − t)²`, so:

```
δ2 = 2 · error
δ1 = diag(z1 > 0) · W2ᵀ · δ2      # diag(...) is the ReLU derivative
∇W1 = δ1 · xᵀ    ∇b1 = δ1
∇W2 = δ2 · a1ᵀ   ∇b2 = δ2
```

**Momentum** — gradients from all four examples are summed, then one update per epoch:

```
v ← β·v − (lr / 4)·∇
θ ← θ + v
```

## Hyperparameters

Set at the top of `main()`:

| Name            | Value | Notes                                      |
|-----------------|-------|--------------------------------------------|
| `learning_rate` | 0.05  | step size, divided by the 4 examples       |
| `momentum`      | 0.9   | β in the update above                      |
| `epochs`        | 500   | full passes over the XOR truth table       |

Initial weights are hand-picked so each ReLU is active for at least one example. With a bad init or a large learning rate a hidden unit can "die" (always outputs 0, zero gradient) and loss stalls around 0.25–0.5.

## Files

| File         | Purpose                                                              |
|--------------|----------------------------------------------------------------------|
| `main.cpp`   | network, forward/backward pass, training loop                        |
| `Matrix.hpp` | header-only matrix: `+`, `−`, `×`, scalar `×`, transpose, row ops, LU, inverse |
| `Makefile`   | build rules                                                          |
