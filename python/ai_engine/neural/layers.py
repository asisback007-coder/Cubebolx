"""Dense and activation layers with explicit, single-use backward caches."""
from __future__ import annotations
import numpy as np
from ai_engine.math import ops
from .base import Module, positive_int


def initialized(shape: tuple[int, int], rng: np.random.Generator, dtype, kind="xavier") -> np.ndarray:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("An owned NumPy Generator is required")
    inputs, outputs = shape
    positive_int(inputs, "inputs"); positive_int(outputs, "outputs")
    if kind not in {"xavier", "he"}:
        raise ValueError("Unknown initialization")
    scale = np.sqrt(2 / (inputs + outputs if kind == "xavier" else inputs))
    return (rng.standard_normal(shape) * scale).astype(dtype)


class Dense(Module):
    def __init__(self, inputs: int, outputs: int, rng: np.random.Generator, *, dtype=np.float64, bias: bool = True, initializer: str = "xavier"):
        super().__init__(dtype)
        self.inputs = positive_int(inputs, "inputs")
        self.outputs = positive_int(outputs, "outputs")
        if type(bias) is not bool:
            raise TypeError("bias must be a boolean")
        self.weight = self.register_parameter("weight", initialized((inputs, outputs), rng, self.dtype, initializer))
        self.bias = self.register_parameter("bias", np.zeros(outputs, self.dtype)) if bias else None

    def _validate_input(self, x):
        super()._validate_input(x)
        if x.ndim != 2 or x.shape[1] != self.inputs:
            raise ValueError("Dense expects (batch, input_features)")

    def _forward(self, x, training):
        y = ops.matmul(x, self.weight._value)
        if self.bias is not None:
            y = ops.add(y, self.bias._value)
        return y, x.copy() if training else None

    def _backward(self, g):
        x = self._cache
        dx = ops.matmul(g, self.weight._value.T)
        dw = ops.matmul(x.T, g)
        db = ops.reduce_sum(g, axis=0) if self.bias is not None else None
        for value in [dx, dw, *([] if db is None else [db])]:
            if not np.isfinite(value).all():
                raise FloatingPointError("Dense derivative is not finite")
        self.weight.accumulate_grad(dw)
        if self.bias is not None:
            self.bias.accumulate_grad(db)
        return dx


class Activation(Module):
    def __init__(self, kind: str, dtype=np.float64):
        super().__init__(dtype)
        if kind not in {"relu", "sigmoid", "tanh"}:
            raise ValueError("Unknown activation")
        self.kind = kind

    def _forward(self, x, training):
        y = getattr(ops, self.kind)(x)
        cache = (x > 0) if self.kind == "relu" else y.copy()
        return y, cache if training else None

    def _backward(self, g):
        saved = self._cache
        factor = saved if self.kind == "relu" else saved * (1 - saved) if self.kind == "sigmoid" else 1 - saved ** 2
        return g * factor


class ReLU(Activation):
    def __init__(self, dtype=np.float64):
        super().__init__("relu", dtype)


class Sigmoid(Activation):
    def __init__(self, dtype=np.float64):
        super().__init__("sigmoid", dtype)


class Tanh(Activation):
    def __init__(self, dtype=np.float64):
        super().__init__("tanh", dtype)


class Sequential(Module):
    def __init__(self, layers: list[Module]):
        if not layers or not all(isinstance(x, Module) for x in layers):
            raise ValueError("A nonempty layer list is required")
        super().__init__(layers[0].dtype)
        for i, child in enumerate(layers):
            self.register_module(str(i), child)
        for a, b in zip(layers, layers[1:]):
            if isinstance(a, Dense) and isinstance(b, Dense) and a.outputs != b.inputs:
                raise ValueError("Adjacent Dense dimensions do not match")

    def _validate_input(self, x):
        next(iter(self._modules.values()))._validate_input(x)

    def _forward(self, x, training):
        for layer in self._modules.values():
            x = layer.forward(x, training=training)
        return x, None

    def _backward(self, gradient):
        for layer in reversed(tuple(self._modules.values())):
            gradient = layer.backward(gradient)
        return gradient
