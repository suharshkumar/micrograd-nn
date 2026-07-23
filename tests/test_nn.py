"""Tests for the neural-net layer: shapes, parameter counts, and that it learns."""

import random

from micrograd.engine import Value
from micrograd.nn import MLP


def _separable_dataset(n=60):
    random.seed(0)
    X, y = [], []
    for _ in range(n):
        a, b = random.uniform(-1, 1), random.uniform(-1, 1)
        X.append([a, b])
        y.append(1.0 if a + b > 0 else -1.0)      # linearly separable
    return X, y


def test_forward_returns_single_value():
    model = MLP(2, [4, 1])
    out = model([Value(0.5), Value(-0.2)])
    assert isinstance(out, Value)


def test_parameter_count():
    model = MLP(2, [3, 1])
    # layer(2->3): 3*(2w+1b)=9 ; layer(3->1): 1*(3w+1b)=4 ; total 13
    assert len(model.parameters()) == 13


def test_training_reduces_loss_and_learns():
    X, y = _separable_dataset()
    model = MLP(2, [8, 1])

    def evaluate():
        scores = [model([Value(x[0]), Value(x[1])]) for x in X]
        margins = [(1 + -yi * si).relu() for yi, si in zip(y, scores)]
        loss = sum(margins) * (1.0 / len(margins))
        acc = sum((yi > 0) == (si.data > 0) for yi, si in zip(y, scores)) / len(y)
        return loss, acc

    first_loss, _ = evaluate()
    for _ in range(60):
        loss, _ = evaluate()
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad

    last_loss, acc = evaluate()
    assert last_loss.data < first_loss.data      # training made progress
    assert acc > 0.9                             # and actually classifies well
