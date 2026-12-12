"""Owned parameters and one-live-forward lifecycle. Not an autograd graph.

Public value/gradient access returns snapshots. Internal arrays are trusted private
state, not a security boundary. Modules are single-threaded and non-reentrant.
"""
from __future__ import annotations

import numpy as np
from ai_engine.math import ops


class StateError(RuntimeError):
    """A pending or failed computation prevents the requested operation."""


class Parameter:
    def __init__(self, value: np.ndarray):
        ops.require_finite(value, "parameter")
        if value.size == 0:
            raise ValueError("Parameters cannot be empty")
        self._value = ops.result(value, value.dtype)
        self._grad = np.zeros_like(self._value)
        self.version = 0
        self._locks = 0
        self._grad_valid = False

    @property
    def value(self) -> np.ndarray:
        return self._value.copy()

    @property
    def grad(self) -> np.ndarray:
        return self._grad.copy()

    def validate_value(self, value: np.ndarray) -> None:
        ops.require_finite(value, "parameter assignment")
        if value.dtype != self._value.dtype or value.shape != self._value.shape:
            raise ValueError("Parameter shape/dtype mismatch")
        if self._locks:
            raise StateError("Parameter is used by a pending forward")

    def assign(self, value: np.ndarray) -> None:
        self.validate_value(value)
        self._value[...] = value
        self.version += 1
        # A value change starts a new derivative point: stale contributions must
        # neither drive an update nor be added to a later backward. Callers that
        # need diagnostics retain a grad snapshot before assignment/step.
        self.zero_grad()

    def zero_grad(self) -> None:
        self._grad.fill(0)
        self._grad_valid = False

    def accumulate_grad(self, delta: np.ndarray) -> None:
        ops.require_finite(delta, "gradient contribution")
        if delta.shape != self._value.shape or delta.dtype != self._value.dtype:
            raise ValueError("Gradient shape/dtype mismatch")
        candidate = ops.add(self._grad, delta)
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Accumulated gradient is not finite")
        self._grad[...] = candidate
        self._grad_valid = True


def positive_int(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive Python integer")
    return value


class Module:
    def __init__(self, dtype=np.float64):
        ops.dtype_info(dtype)
        self.dtype = np.dtype(dtype)
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, Module] = {}
        self._state = "idle"
        self._cache = None
        self._locked: tuple[Parameter, ...] = ()
        self._versions: tuple[int, ...] = ()
        self._output_shape: tuple[int, ...] | None = None

    @property
    def state(self) -> str:
        return self._state

    def register_parameter(self, name: str, value: np.ndarray) -> Parameter:
        if not name or name in self._parameters or name in self._modules:
            raise ValueError("Parameter names must be unique")
        p = Parameter(value)
        if p._value.dtype != self.dtype:
            raise ValueError("Parameter dtype must match module")
        self._parameters[name] = p
        return p

    def register_module(self, name: str, module: Module) -> Module:
        if not name or name in self._parameters or name in self._modules:
            raise ValueError("Module names must be unique")
        if not isinstance(module, Module) or module.dtype != self.dtype or module is self:
            raise ValueError("Child module/type/dtype mismatch")
        old_nodes = {id(m) for m in self.modules()}
        if old_nodes.intersection(id(m) for m in module.modules()):
            raise ValueError("Shared/reused modules are not supported")
        self._modules[name] = module
        return module

    def modules(self):
        yield self
        for child in self._modules.values():
            yield from child.modules()

    def named_parameters(self):
        found = []
        for name, p in self._parameters.items():
            found.append((name, p))
        for name, child in self._modules.items():
            found.extend((f"{name}.{key}", p) for key, p in child.named_parameters())
        if len({id(p) for _, p in found}) != len(found):
            raise ValueError("Tied/shared parameters are not supported")
        return tuple(found)

    def zero_grad(self) -> None:
        if self._state == "failed":
            raise StateError("Use reset_state after failure")
        for _, p in self.named_parameters():
            p.zero_grad()

    def _release(self) -> None:
        for p in self._locked:
            p._locks -= 1
        self._locked = ()
        self._versions = ()
        self._cache = None
        self._output_shape = None

    def clear_cache(self) -> None:
        if self._state == "failed":
            raise StateError("Use reset_state after failure")
        for child in self._modules.values():
            child.clear_cache()
        self._release()
        self._state = "idle"

    def _fail(self) -> None:
        for child in self._modules.values():
            child._fail()
        self._release()
        self._state = "failed"
        for _, p in self.named_parameters():
            p._grad_valid = False

    def reset_state(self) -> None:
        for child in self._modules.values():
            child.reset_state()
        self._release()
        self._state = "idle"
        self.zero_grad()

    def _validate_input(self, x: np.ndarray) -> None:
        ops.require_finite(x)
        if x.dtype != self.dtype or x.ndim < 1 or x.size == 0:
            raise ValueError("Neural input must be nonempty with the model dtype")

    def forward(self, x: np.ndarray, *, training: bool = False) -> np.ndarray:
        if type(training) is not bool:
            raise TypeError("training must be a boolean")
        if self._state != "idle":
            raise StateError("Module must be idle before forward")
        self._validate_input(x)  # Preflight errors do not poison state.
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                y, cache = self._forward(x, training)
            y = ops.result(y, self.dtype, finite=True)
            if training:
                self._cache = cache
                self._locked = tuple(p for _, p in self.named_parameters())
                self._versions = tuple(p.version for p in self._locked)
                for p in self._locked:
                    p._locks += 1
                self._output_shape = y.shape
                self._state = "ready"
            return y
        except Exception:
            self._fail()
            raise

    def backward(self, gradient: np.ndarray) -> np.ndarray | None:
        if self._state != "ready":
            raise StateError("Backward needs exactly one successful training forward")
        ops.require_finite(gradient, "upstream gradient")
        if gradient.dtype != self.dtype or gradient.shape != self._output_shape:
            raise ValueError("Upstream gradient shape/dtype mismatch")
        try:
            if tuple(p.version for p in self._locked) != self._versions:
                raise StateError("Parameter version changed after forward")
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                dx = self._backward(gradient)
            if dx is not None:
                dx = ops.result(dx, self.dtype, finite=True)
            self._release()
            self._state = "idle"
            return dx
        except Exception:
            self._fail()
            raise

    def _forward(self, x, training):
        raise NotImplementedError

    def _backward(self, gradient):
        raise NotImplementedError
