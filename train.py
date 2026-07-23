"""Train a from-scratch MLP on the two-moons dataset using only our autograd engine.

No PyTorch, no TensorFlow — every gradient comes from micrograd/engine.py. The
two-moons problem is not linearly separable, so solving it proves the network is
genuinely learning a non-linear decision boundary.
"""

from __future__ import annotations

import random

from sklearn.datasets import make_moons

from micrograd.engine import Value
from micrograd.nn import MLP


def main():
    random.seed(1)
    X_raw, y_raw = make_moons(n_samples=150, noise=0.1, random_state=42)
    X = [[float(a), float(b)] for a, b in X_raw]
    y = [1.0 if v == 1 else -1.0 for v in y_raw]      # labels in {-1, +1}

    model = MLP(2, [16, 16, 1])                        # 2 -> 16 -> 16 -> 1
    print(f"MLP with {len(model.parameters())} parameters\n")

    def evaluate():
        scores = [model([Value(x[0]), Value(x[1])]) for x in X]
        # max-margin (hinge) loss + small L2 regularisation
        margins = [(1 + -yi * si).relu() for yi, si in zip(y, scores)]
        data_loss = sum(margins) * (1.0 / len(margins))
        reg = 1e-4 * sum((p * p for p in model.parameters()))
        total = data_loss + reg
        acc = sum((yi > 0) == (si.data > 0) for yi, si in zip(y, scores)) / len(y)
        return total, acc

    for step in range(100):
        total, acc = evaluate()
        model.zero_grad()
        total.backward()
        lr = 1.0 - 0.9 * step / 100                    # simple learning-rate decay
        for p in model.parameters():
            p.data -= lr * p.grad
        if step % 10 == 0:
            print(f"step {step:3d}   loss {total.data:.4f}   accuracy {acc * 100:5.1f}%")

    _, acc = evaluate()
    print(f"\nfinal training accuracy: {acc * 100:.1f}%")


if __name__ == "__main__":
    main()
