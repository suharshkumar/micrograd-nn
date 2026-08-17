# micrograd-nn: autograd engine and neural net from scratch

A small reverse-mode automatic differentiation engine, plus a neural network
library on top of it. No PyTorch, no TensorFlow, and no NumPy inside the engine
itself. The engine is about 90 lines, which is roughly the point: backprop is
the chain rule applied over a computation graph, and not much else.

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

`backward()` topologically sorts the graph, then applies each operation's local
gradient in reverse. That's what a real framework is doing underneath.

## Building a network on it

Since every operation goes through `Value`, a network gets its gradients for
free:

```python
from micrograd.nn import MLP
model = MLP(2, [16, 16, 1])   # 2 -> 16 -> 16 -> 1, tanh hidden, linear out
```

`train.py` trains that on two-moons, which isn't linearly separable so the model
has to learn a genuinely non-linear boundary. Gradients come only from this
engine:

```
MLP with 337 parameters
step   0   loss 0.3587   accuracy  84.0%
step  50   loss 0.0216   accuracy 100.0%
step  90   loss 0.0130   accuracy 100.0%
final training accuracy: 100.0%
```

## Gradient checking

The engine is checked the way autodiff always should be, analytic gradients
against central finite differences. From
[`tests/test_engine.py`](tests/test_engine.py):

```python
# f(x) = tanh(2x + 1) * exp(x) + x^3 / (x + 5)
# x.grad matches (f(x+h) - f(x-h)) / 2h to 1e-3
```

There are also hand-checked derivatives (d/dx x^2 = 2x), the chain rule, and
gradient accumulation when a value is used more than once. That last one is the
easiest to get wrong: if you assign instead of accumulate, anything reused in
the graph silently gets the wrong gradient.

## Run it

```bash
pip install -r requirements.txt   # only for the demo dataset and pytest
python train.py                   # train on two-moons
pytest -q                         # 10 tests
```

## Layout

```
micrograd/engine.py   the Value autograd engine (no dependencies)
micrograd/nn.py       Neuron / Layer / MLP built on Value
train.py              trains an MLP on two-moons
tests/                gradient checks (engine) + a learning test (nn)
```

## Roadmap

- [ ] Tensor-valued `Value`, vectorised with NumPy for speed
- [ ] More ops: softmax, cross-entropy, batch norm
- [ ] An SGD/Adam optimiser class, and a graph visualiser
