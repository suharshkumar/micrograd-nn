"""Correctness tests for the autograd engine — the gradient checks are the heart."""

import math
import random

from micrograd.engine import Value


def test_known_derivative():
    x = Value(3.0)
    y = x * x            # d/dx x^2 = 2x = 6 at x=3
    y.backward()
    assert abs(x.grad - 6.0) < 1e-9


def test_chain_rule():
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b + b ** 2   # dc/da = b = -3 ; dc/db = a + 2b = 2 + (-6) = -4
    c.backward()
    assert abs(a.grad - (-3.0)) < 1e-9
    assert abs(b.grad - (-4.0)) < 1e-9


def _grad_check(f, x0, tol=1e-4):
    """Compare analytic grad from autograd against a central finite difference."""
    x = Value(x0)
    y = f(x)
    y.backward()
    h = 1e-6
    num = (f(Value(x0 + h)).data - f(Value(x0 - h)).data) / (2 * h)
    assert abs(x.grad - num) < tol, f"analytic {x.grad} vs numeric {num}"


def test_gradient_check_tanh():
    _grad_check(lambda v: v.tanh(), 0.7)


def test_gradient_check_relu():
    _grad_check(lambda v: v.relu() * 3.0 + 1.0, 0.5)


def test_gradient_check_composite():
    # f(x) = tanh(x*2 + 1) * exp(x) + x**3 / (x + 5)
    def f(v):
        return (v * 2 + 1).tanh() * v.exp() + v ** 3 / (v + 5)
    for x0 in (-1.3, 0.2, 1.9):
        _grad_check(f, x0, tol=1e-3)


def test_division_and_power():
    x = Value(4.0)
    y = 1.0 / x          # dy/dx = -1/x^2 = -1/16
    y.backward()
    assert abs(x.grad - (-1.0 / 16.0)) < 1e-9


def test_gradient_accumulates_over_reuse():
    # x used twice: y = x + x -> dy/dx = 2
    x = Value(5.0)
    y = x + x
    y.backward()
    assert abs(x.grad - 2.0) < 1e-9
