# micrograd-nn — Autograd Engine & Neural Net from Scratch

A tiny **reverse-mode automatic-differentiation engine** and a neural-network
library built on top of it — **no PyTorch, no TensorFlow, no NumPy in the engine**.
It exists to show that backpropagation is not magic: it's the chain rule applied
over a computation graph, in ~90 lines.

## The idea

Every number is a `Value` that remembers how it was computed:

```python
from micrograd.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + b**2      # builds a graph as it evaluates
c.backward()          # reverse-mode autodiff
print(a.grad, b.grad) # -3.0  -4.0   (dc/da, dc/db)
```

`backward()` topologically sorts the graph and applies each operation's local
gradient in reverse — exactly what a deep-learning framework does under the hood.

## Building a network on it

Because every op flows through `Value`, a neural net gets gradients for free:

```python
from micrograd.nn import MLP
model = MLP(2, [16, 16, 1])   # 2 -> 16 -> 16 -> 1, tanh hidden, linear out
```

`train.py` trains this on the **two-moons** dataset (not linearly separable, so it
forces a real non-linear boundary), using only our engine for gradients:

```
MLP with 337 parameters
step   0   loss 0.3587   accuracy  84.0%
step  50   loss 0.0216   accuracy 100.0%
step  90   loss 0.0130   accuracy 100.0%
final training accuracy: 100.0%
```

## Correctness — gradient checking

The engine is validated the way autodiff always should be: **analytic gradients vs.
central finite differences**. From [`tests/test_engine.py`](tests/test_engine.py):

```python
# f(x) = tanh(2x + 1) * exp(x) + x^3 / (x + 5)
# autograd's x.grad matches (f(x+h) - f(x-h)) / 2h to 1e-3
```

Plus hand-checked derivatives (`d/dx x^2 = 2x`), chain rule, and gradient
accumulation when a value is reused.

## Run it

```bash
pip install -r requirements.txt   # only for the demo's dataset + pytest
python train.py                   # train the net on two-moons
pytest -q                         # 10 tests: gradient checks + training
```

## Layout

```
micrograd/engine.py   the Value autograd engine (zero dependencies)
micrograd/nn.py       Neuron / Layer / MLP built on Value
train.py              trains an MLP on two-moons using only our engine
tests/                gradient checks (engine) + learning test (nn)
```

## Why this matters

Anyone can call `loss.backward()` in PyTorch. Building the engine that *makes*
`backward()` work — the graph, the topological order, each op's local derivative —
is what shows you actually understand how neural networks learn.

## Roadmap

- [ ] Tensor-valued `Value` (vectorise with NumPy for speed)
- [ ] More ops: softmax, cross-entropy, batch norm
- [ ] An SGD/Adam optimiser class and a graph visualiser
