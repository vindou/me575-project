"""External force models F_d(t, x) acting on the true plant only.

Every disturbance is a JAX pytree (a registered dataclass) called as

    force = disturbance(t, true_state, key)

`key` is a per-step JAX random key from the simulator's disturbance stream; deterministic
components ignore it. The numeric fields are array leaves, so a compiled simulation is
reused when only the values change, and a disturbance can be batched with jax.vmap (for
example an amplitude sweep). The simulator evaluates the force at the start of each plant
step and holds it for the step.

Controllers never receive these objects.

Compose components with Sum((a, b, ...)). `from_config` builds a Sum from the
`disturbance.components` list of a scenario file; `as_disturbance` also accepts a plain
function f(t, x).
"""
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


def _f(value):
    return jnp.asarray(value, dtype=float)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Constant:
    force: jax.Array                     # N

    def __call__(self, t, x, key):
        return self.force


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PiecewiseConstant:
    """Sum of segments, each `force[i]` for t_start[i] <= t < t_end[i]; zero elsewhere.
    A finite-duration pulse is one segment; an impulse-like force is one short segment
    of force = impulse / duration."""
    t_start: jax.Array                   # (n,) s
    t_end: jax.Array                     # (n,) s
    force: jax.Array                     # (n,) N

    def __call__(self, t, x, key):
        active = (self.t_start <= t) & (t < self.t_end)
        return jnp.sum(jnp.where(active, self.force, 0.0))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sinusoid:
    amplitude: jax.Array                 # N
    frequency_hz: jax.Array
    phase_rad: jax.Array

    def __call__(self, t, x, key):
        return self.amplitude * jnp.sin(2.0 * jnp.pi * self.frequency_hz * t + self.phase_rad)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GaussianNoise:
    """Independent zero-mean Gaussian force in each plant step (held for the step).
    The equivalent continuous white-noise intensity therefore depends on the plant step."""
    std: jax.Array                       # N

    def __call__(self, t, x, key):
        return self.std * jax.random.normal(key, dtype=self.std.dtype)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Function:
    """Adapter for a plain JAX function f(t, x) -> force. The function is static: a new
    function object compiles a new simulation."""
    f: Callable = field(metadata=dict(static=True))

    def __call__(self, t, x, key):
        return _f(self.f(t, x))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sum:
    components: tuple

    def __call__(self, t, x, key):
        total = jnp.zeros((), dtype=x.dtype)
        for i, component in enumerate(self.components):
            total = total + component(t, x, jax.random.fold_in(key, i))
        return total


def constant(force_N):
    return Constant(_f(force_N))


def piecewise(segments):
    """segments: iterable of (t_start_s, t_end_s, force_N)."""
    segments = [tuple(float(v) for v in s) for s in segments]
    for a, b, _ in segments:
        if not a < b:
            raise ValueError("each segment needs t_start_s < t_end_s")
    cols = np.array(segments, dtype=float).reshape(-1, 3)
    return PiecewiseConstant(_f(cols[:, 0]), _f(cols[:, 1]), _f(cols[:, 2]))


def pulse(t_start_s, duration_s, force_N):
    return piecewise([(t_start_s, t_start_s + duration_s, force_N)])


def sinusoid(amplitude_N, frequency_hz, phase_rad=0.0):
    return Sinusoid(_f(amplitude_N), _f(frequency_hz), _f(phase_rad))


def gaussian_noise(std_N):
    if not float(std_N) >= 0.0:
        raise ValueError("std_N must be nonnegative")
    return GaussianNoise(_f(std_N))


def none():
    return Constant(_f(0.0))


def as_disturbance(obj):
    """Accept a disturbance pytree, None (no force), a number, or a function f(t, x)."""
    if obj is None:
        return none()
    if isinstance(obj, (Constant, PiecewiseConstant, Sinusoid, GaussianNoise, Function, Sum)):
        return obj
    if callable(obj):
        return Function(obj)
    return constant(obj)


def _number(spec, key, where, default=None):
    if key not in spec:
        if default is None:
            raise ValueError(f"{where} needs {key}")
        return default
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{where}.{key} must be a finite number")
    return float(value)


def _check_keys(spec, allowed, where):
    extra = set(spec) - set(allowed) - {"type"}
    if extra:
        raise ValueError(f"{where} has unknown keys: {', '.join(sorted(extra))}")


def from_config(section):
    """Build the disturbance of a scenario from its `disturbance` section.

        disturbance:
          components:
            - {type: constant, force_N: -0.01}
            - {type: piecewise, segments: [{t_start_s: 200, t_end_s: 210, force_N: -0.02}]}
            - {type: sinusoid, amplitude_N: 0.002, frequency_hz: 0.05, phase_rad: 0.0}
            - {type: gaussian_noise, std_N: 0.001}

    A missing or empty section gives zero force.
    """
    if section is None:
        return none()
    if not isinstance(section, dict):
        raise ValueError("disturbance must be a mapping")
    _check_keys(section, ("components",), "disturbance")
    components = []
    for i, spec in enumerate(section.get("components") or []):
        where = f"disturbance.components.{i}"
        if not isinstance(spec, dict) or "type" not in spec:
            raise ValueError(f"{where} must be a mapping with a type")
        kind = spec["type"]
        if kind == "constant":
            _check_keys(spec, ("force_N",), where)
            components.append(constant(_number(spec, "force_N", where)))
        elif kind == "piecewise":
            _check_keys(spec, ("segments",), where)
            segments = []
            for j, seg in enumerate(spec.get("segments") or []):
                seg_where = f"{where}.segments.{j}"
                if not isinstance(seg, dict):
                    raise ValueError(f"{seg_where} must be a mapping")
                _check_keys(seg, ("t_start_s", "t_end_s", "force_N"), seg_where)
                a = _number(seg, "t_start_s", seg_where)
                b = _number(seg, "t_end_s", seg_where)
                if not a < b:
                    raise ValueError(f"{seg_where} needs t_start_s < t_end_s")
                segments.append((a, b, _number(seg, "force_N", seg_where)))
            if not segments:
                raise ValueError(f"{where} needs at least one segment")
            components.append(piecewise(segments))
        elif kind == "sinusoid":
            _check_keys(spec, ("amplitude_N", "frequency_hz", "phase_rad"), where)
            components.append(sinusoid(_number(spec, "amplitude_N", where),
                                       _number(spec, "frequency_hz", where),
                                       _number(spec, "phase_rad", where, 0.0)))
        elif kind == "gaussian_noise":
            _check_keys(spec, ("std_N",), where)
            std = _number(spec, "std_N", where)
            if std < 0.0:
                raise ValueError(f"{where}.std_N must be nonnegative")
            components.append(gaussian_noise(std))
        else:
            raise ValueError(f"{where}.type must be constant, piecewise, sinusoid or "
                             f"gaussian_noise; got {kind!r}")
    if not components:
        return none()
    return components[0] if len(components) == 1 else Sum(tuple(components))
