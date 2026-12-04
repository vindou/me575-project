"""External force models F_d(t, x) acting on the true plant only.

Every disturbance is a JAX pytree (a registered dataclass) called as

    force = disturbance(t, true_state, key)

`key` is the ROOT key of the simulator's disturbance stream. Deterministic components
ignore it; stochastic components derive the key of their current sample from it and from
time (noise.py), so a realization does not depend on the plant step or on the controller.
The numeric fields are array leaves, so a compiled simulation is reused when only values
change, and a disturbance can be batched with jax.vmap. The simulator evaluates the force
at the start of each plant step and holds it for the step.

Controllers never receive these objects.

Components (config `type`):

  constant         F = force_N
  step             F = force_N for t >= t_start_s                    (a lasting change)
  pulse            F = force_N for t_start_s <= t < t_start_s + duration_s
  piecewise        sum of segments {t_start_s, t_end_s, force_N}
  sinusoid         F = amplitude_N sin(2 pi frequency_hz t + phase_rad)
  multisine        F = sum_i amplitudes_N[i] sin(2 pi frequencies_hz[i] t + phases_rad[i])
  gaussian_noise   independent N(0, std_N^2) samples, one per interval_s, held in between
  correlated_noise stationary Gauss-Markov force with standard deviation std_N and
                   correlation time correlation_time_s, sampled every interval_s and held

The periodic and stochastic components accept `t_start_s` and `duration_s` (default: the
whole run), so a disturbance can act from the start of the maneuver or be introduced
during regulation. Time in the sinusoids is the simulation time t, not the time since
activation, so the phase convention does not depend on the activation time. The primary
periodic disturbance F_d0 + A sin(2 pi f t + phi) is a constant plus a sinusoid.

Stochastic components need an explicit `interval_s`. With interval_s equal to a multiple
of the plant step the force is the same sequence for any smaller plant step. A stochastic
force with a sampling interval shorter than the plant step is sub-sampled (the simulator
evaluates the force once per plant step).

Compose components with Sum((a, b, ...)); each component of a Sum gets its own
sub-stream. `from_config` builds a Sum from the `disturbance.components` list of a
scenario file; `as_disturbance` also accepts a plain function f(t, x).
"""
from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import noise


def _f(value):
    return jnp.asarray(value, dtype=float)


def _active(t, t_start, t_end):
    return (t_start <= t) & (t < t_end)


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
    A pulse is one segment; a step is one segment with t_end = infinity."""
    t_start: jax.Array                   # (n,) s
    t_end: jax.Array                     # (n,) s
    force: jax.Array                     # (n,) N

    def __call__(self, t, x, key):
        return jnp.sum(jnp.where(_active(t, self.t_start, self.t_end), self.force, 0.0))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sinusoid:
    """Sum of sinusoids (one or more), active for t_start <= t < t_end."""
    amplitude: jax.Array                 # (n,) N
    frequency_hz: jax.Array              # (n,)
    phase_rad: jax.Array                 # (n,)
    t_start: jax.Array                   # s
    t_end: jax.Array                     # s

    def __call__(self, t, x, key):
        value = jnp.sum(self.amplitude * jnp.sin(2.0 * jnp.pi * self.frequency_hz * t
                                                 + self.phase_rad))
        return jnp.where(_active(t, self.t_start, self.t_end), value, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GaussianNoise:
    """Independent zero-mean Gaussian force, one sample per `interval`, held in between."""
    std: jax.Array                       # N
    interval: jax.Array                  # s
    t_start: jax.Array
    t_end: jax.Array

    def __call__(self, t, x, key):
        sample = noise.white(key, noise.time_index(t, self.interval), dtype=self.std.dtype)
        return jnp.where(_active(t, self.t_start, self.t_end), self.std * sample, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CorrelatedNoise:
    """Stationary Gauss-Markov force: standard deviation `std`, autocorrelation
    exp(-|lag| / correlation_time) at lags that are multiples of `interval`."""
    std: jax.Array                       # N
    correlation_time: jax.Array          # s
    interval: jax.Array                  # s
    t_start: jax.Array
    t_end: jax.Array
    taps: int = field(metadata=dict(static=True), default=1)

    def __call__(self, t, x, key):
        rho = jnp.exp(-self.interval / self.correlation_time)
        sample = noise.correlated(key, noise.time_index(t, self.interval), rho, self.taps,
                                  dtype=self.std.dtype)
        return jnp.where(_active(t, self.t_start, self.t_end), self.std * sample, 0.0)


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


MODELS = (Constant, PiecewiseConstant, Sinusoid, GaussianNoise, CorrelatedNoise, Function, Sum)


def _window(t_start_s, duration_s):
    t_start = float(t_start_s)
    duration = math_inf if duration_s is None else float(duration_s)
    if not (np.isfinite(t_start) and duration > 0.0):
        raise ValueError("t_start_s must be finite and duration_s positive")
    return _f(t_start), _f(t_start + duration)


math_inf = float("inf")


def constant(force_N):
    return Constant(_f(force_N))


def piecewise(segments):
    """segments: iterable of (t_start_s, t_end_s, force_N); t_end_s may be infinite."""
    segments = [tuple(float(v) for v in s) for s in segments]
    for a, b, _ in segments:
        if not a < b:
            raise ValueError("each segment needs t_start_s < t_end_s")
    cols = np.array(segments, dtype=float).reshape(-1, 3)
    return PiecewiseConstant(_f(cols[:, 0]), _f(cols[:, 1]), _f(cols[:, 2]))


def step(t_start_s, force_N):
    """A lasting change of the force by force_N from t_start_s on."""
    return piecewise([(t_start_s, math_inf, force_N)])


def pulse(t_start_s, duration_s, force_N):
    return piecewise([(t_start_s, t_start_s + duration_s, force_N)])


def multisine(amplitudes_N, frequencies_hz, phases_rad=None, t_start_s=0.0, duration_s=None):
    amplitude = np.atleast_1d(np.asarray(amplitudes_N, dtype=float))
    frequency = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
    phase = np.zeros_like(amplitude) if phases_rad is None else \
        np.atleast_1d(np.asarray(phases_rad, dtype=float))
    if not (amplitude.shape == frequency.shape == phase.shape and amplitude.ndim == 1
            and amplitude.size >= 1):
        raise ValueError("amplitudes, frequencies and phases need the same length (>= 1)")
    if not (np.all(np.isfinite(amplitude)) and np.all(np.isfinite(phase))
            and np.all(np.isfinite(frequency)) and np.all(frequency >= 0.0)):
        raise ValueError("sinusoid parameters must be finite and frequencies nonnegative")
    return Sinusoid(_f(amplitude), _f(frequency), _f(phase), *_window(t_start_s, duration_s))


def sinusoid(amplitude_N, frequency_hz, phase_rad=0.0, t_start_s=0.0, duration_s=None):
    return multisine([amplitude_N], [frequency_hz], [phase_rad], t_start_s, duration_s)


def gaussian_noise(std_N, interval_s, t_start_s=0.0, duration_s=None):
    if not (float(std_N) >= 0.0 and np.isfinite(std_N)):
        raise ValueError("std_N must be finite and nonnegative")
    if not (float(interval_s) > 0.0 and np.isfinite(interval_s)):
        raise ValueError("interval_s must be finite and positive")
    return GaussianNoise(_f(std_N), _f(interval_s), *_window(t_start_s, duration_s))


def correlated_noise(std_N, correlation_time_s, interval_s, t_start_s=0.0, duration_s=None):
    if not (float(std_N) >= 0.0 and np.isfinite(std_N)):
        raise ValueError("std_N must be finite and nonnegative")
    taps = noise.taps_for(float(correlation_time_s), float(interval_s))
    return CorrelatedNoise(_f(std_N), _f(correlation_time_s), _f(interval_s),
                           *_window(t_start_s, duration_s), taps=taps)


def none():
    return Constant(_f(0.0))


def as_disturbance(obj):
    """Accept a disturbance pytree, None (no force), a number, or a function f(t, x)."""
    if obj is None:
        return none()
    if isinstance(obj, MODELS):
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


def _numbers(spec, key, where):
    values = spec.get(key)
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{where}.{key} must be a non-empty list of numbers")
    return [_number({key: v}, key, where) for v in values]


def _check_keys(spec, allowed, where):
    extra = set(spec) - set(allowed) - {"type"}
    if extra:
        raise ValueError(f"{where} has unknown keys: {', '.join(sorted(extra))}")


WINDOW_KEYS = ("t_start_s", "duration_s")
TYPES = ("constant", "step", "pulse", "piecewise", "sinusoid", "multisine", "gaussian_noise",
         "correlated_noise")


def _window_options(spec, where):
    duration = _number(spec, "duration_s", where) if "duration_s" in spec else None
    return dict(t_start_s=_number(spec, "t_start_s", where, 0.0), duration_s=duration)


def component_from_config(spec, where="disturbance component"):
    """One disturbance component from its mapping (see the module docstring)."""
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"{where} must be a mapping with a type")
    kind = spec["type"]
    try:
        if kind == "constant":
            _check_keys(spec, ("force_N",), where)
            return constant(_number(spec, "force_N", where))
        if kind == "step":
            _check_keys(spec, ("force_N", "t_start_s"), where)
            return step(_number(spec, "t_start_s", where), _number(spec, "force_N", where))
        if kind == "pulse":
            _check_keys(spec, ("force_N", "t_start_s", "duration_s"), where)
            duration = _number(spec, "duration_s", where)
            if duration <= 0.0:
                raise ValueError(f"{where}.duration_s must be positive")
            return pulse(_number(spec, "t_start_s", where), duration,
                         _number(spec, "force_N", where))
        if kind == "piecewise":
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
            return piecewise(segments)
        if kind == "sinusoid":
            _check_keys(spec, ("amplitude_N", "frequency_hz", "phase_rad") + WINDOW_KEYS, where)
            return sinusoid(_number(spec, "amplitude_N", where),
                            _number(spec, "frequency_hz", where),
                            _number(spec, "phase_rad", where, 0.0),
                            **_window_options(spec, where))
        if kind == "multisine":
            _check_keys(spec, ("amplitudes_N", "frequencies_hz", "phases_rad") + WINDOW_KEYS,
                        where)
            phases = _numbers(spec, "phases_rad", where) if "phases_rad" in spec else None
            return multisine(_numbers(spec, "amplitudes_N", where),
                             _numbers(spec, "frequencies_hz", where), phases,
                             **_window_options(spec, where))
        if kind == "gaussian_noise":
            _check_keys(spec, ("std_N", "interval_s") + WINDOW_KEYS, where)
            return gaussian_noise(_number(spec, "std_N", where),
                                  _number(spec, "interval_s", where),
                                  **_window_options(spec, where))
        if kind == "correlated_noise":
            _check_keys(spec, ("std_N", "correlation_time_s", "interval_s") + WINDOW_KEYS, where)
            return correlated_noise(_number(spec, "std_N", where),
                                    _number(spec, "correlation_time_s", where),
                                    _number(spec, "interval_s", where),
                                    **_window_options(spec, where))
    except ValueError as exc:
        text = str(exc)
        raise ValueError(text if text.startswith(where) else f"{where}: {text}") from None
    raise ValueError(f"{where}.type must be one of {', '.join(TYPES)}; got {kind!r}")


def from_config(section):
    """Build the disturbance of a scenario from its `disturbance` section.

        disturbance:
          components:
            - {type: constant, force_N: -0.01}
            - {type: sinusoid, amplitude_N: 0.002, frequency_hz: 0.05, phase_rad: 0.0}
            - {type: pulse, force_N: -0.02, t_start_s: 200.0, duration_s: 10.0}
            - {type: correlated_noise, std_N: 0.001, correlation_time_s: 5.0, interval_s: 0.5}

    A missing or empty section gives zero force.
    """
    if section is None:
        return none()
    if not isinstance(section, dict):
        raise ValueError("disturbance must be a mapping")
    _check_keys(section, ("components",), "disturbance")
    components = [component_from_config(spec, f"disturbance.components.{i}")
                  for i, spec in enumerate(section.get("components") or [])]
    if not components:
        return none()
    return components[0] if len(components) == 1 else Sum(tuple(components))
