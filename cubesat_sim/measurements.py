"""Measurement models: what the controller sees of the true state.

    p_hat = p + b_p + eta_p,        v_hat = v + b_v + eta_v

A measurement model is a JAX pytree with

    model.init_state                                   carried state (a pytree; may be ())
    y, next_state = model(t, true_state, state, key)   measured state [p, v]

The simulator calls it once at each controller update instant with the ROOT key of the
measurement random stream. The plant always propagates the true state, the controller
receives only y, and the metrics use the true state.

Noise is indexed by time (noise.py): the sample used at time t depends only on the
measurement seed and on t. Controllers running at different rates, different controller
types and different design families therefore receive the same perturbation at the same
instant of the same scenario.

Identity         y = x (default).
GaussianNoise    white noise, optionally correlated between position and velocity, plus
                 constant biases. One independent sample per measurement instant (instants
                 are resolved to noise.TIME_QUANTUM_S = 1 ms).
CorrelatedNoise  noise that is correlated in time: a stationary Gauss-Markov sequence with
                 correlation time `correlation_time`, defined on a grid of `interval`
                 seconds and held between grid points, plus constant biases.

Noise levels are absolute (m, m/s). A level may also be given as a percentage of a FIXED
characteristic scale that must be stated with it (position_scale_m, velocity_scale_m_s);
it is never relative to the instantaneous state.

A model with its own dynamics (a filter, a delayed sensor) is a new class with a carried
state; tests/test_sim.py has a first-order example.
"""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from . import noise


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Identity:
    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        return x, state


def _joint(w, std, correlation):
    """Scale two independent standard normals to [eta_p, eta_v] with the given standard
    deviations and correlation coefficient."""
    eta_p = w[0]
    eta_v = correlation * w[0] + jnp.sqrt(1.0 - correlation**2) * w[1]
    return std * jnp.stack([eta_p, eta_v])


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GaussianNoise:
    """y = x + bias + eta, eta ~ N(0, Sigma) independent at each measurement instant;
    Sigma has standard deviations `std` and correlation coefficient `correlation`."""
    std: jax.Array            # (2,) [m, m/s]
    bias: jax.Array           # (2,) [m, m/s]
    correlation: jax.Array    # between the position and the velocity noise, in [-1, 1]

    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        w = noise.white(key, noise.time_index(t, noise.TIME_QUANTUM_S), (2,), x.dtype)
        return x + self.bias + _joint(w, self.std, self.correlation), state


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CorrelatedNoise:
    """y = x + bias + eta(t), eta a stationary Gauss-Markov sequence with standard
    deviations `std` and autocorrelation exp(-|lag| / correlation_time), sampled every
    `interval` seconds and held in between."""
    std: jax.Array                # (2,)
    bias: jax.Array               # (2,)
    correlation: jax.Array        # between position and velocity noise
    correlation_time: jax.Array   # s
    interval: jax.Array           # s
    taps: int = field(metadata=dict(static=True), default=1)

    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        rho = jnp.exp(-self.interval / self.correlation_time)
        w = noise.correlated(key, noise.time_index(t, self.interval), rho, self.taps, (2,),
                             x.dtype)
        return x + self.bias + _joint(w, self.std, self.correlation), state


def identity():
    return Identity()


def gaussian_noise(position_std_m=0.0, velocity_std_m_s=0.0, position_bias_m=0.0,
                   velocity_bias_m_s=0.0, correlation=0.0, correlation_time_s=None,
                   interval_s=None):
    """White (default) or temporally correlated measurement noise with constant biases.

    correlation        : correlation coefficient between position and velocity noise.
    correlation_time_s : if given, the noise is correlated in time; interval_s (the grid
                         on which the sequence is defined) is then required.
    """
    values = np.array([position_std_m, velocity_std_m_s, position_bias_m, velocity_bias_m_s,
                       correlation], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("measurement noise parameters must be finite")
    if np.any(values[:2] < 0.0):
        raise ValueError("measurement noise standard deviations must be nonnegative")
    if abs(values[4]) > 1.0:
        raise ValueError("measurement noise correlation must be in [-1, 1]")
    std, bias, corr = jnp.asarray(values[:2]), jnp.asarray(values[2:4]), jnp.asarray(values[4])
    if correlation_time_s is None:
        if interval_s is not None:
            raise ValueError("interval_s applies only with correlation_time_s")
        return GaussianNoise(std, bias, corr)
    if interval_s is None:
        raise ValueError("correlated measurement noise needs interval_s")
    taps = noise.taps_for(float(correlation_time_s), float(interval_s))
    return CorrelatedNoise(std, bias, corr, jnp.asarray(float(correlation_time_s)),
                           jnp.asarray(float(interval_s)), taps=taps)


OPTIONS = ("position_std_m", "velocity_std_m_s", "position_bias_m", "velocity_bias_m_s",
           "correlation", "correlation_time_s", "interval_s")
PERCENT = {"position_std_percent": ("position_std_m", "position_scale_m"),
           "velocity_std_percent": ("velocity_std_m_s", "velocity_scale_m_s")}


def resolve_percent(options):
    """Replace percentage noise levels by absolute ones:
    position_std_m = position_std_percent / 100 * position_scale_m (same for velocity).
    The characteristic scale must be given explicitly next to the percentage."""
    options = dict(options)
    for percent, (absolute, scale) in PERCENT.items():
        if percent in options:
            if absolute in options:
                raise ValueError(f"give {percent} or {absolute}, not both")
            if scale not in options:
                raise ValueError(f"{percent} needs the characteristic scale {scale}")
            options[absolute] = float(options.pop(percent)) / 100.0 * float(options[scale])
    for _, scale in PERCENT.values():
        options.pop(scale, None)
    return options


def from_config(section):
    """Build the measurement model of a scenario from its `measurement` section.

        measurement: {type: identity}
        measurement: {type: gaussian_noise, position_std_m: 0.001, velocity_std_m_s: 0.0001,
                      position_bias_m: 0.0, velocity_bias_m_s: 0.0, correlation: 0.0}
        measurement: {type: gaussian_noise, position_std_percent: 0.5, position_scale_m: 1.0}
        measurement: {type: gaussian_noise, position_std_m: 0.001,
                      correlation_time_s: 5.0, interval_s: 0.5}

    A missing section gives the identity model.
    """
    if section is None:
        return identity()
    if not isinstance(section, dict):
        raise ValueError("measurement must be a mapping")
    kind = section.get("type", "identity")
    options = {k: v for k, v in section.items() if k != "type"}
    if kind == "identity":
        if options:
            raise ValueError(f"measurement (identity) has unknown keys: {', '.join(options)}")
        return identity()
    if kind == "gaussian_noise":
        allowed = set(OPTIONS) | set(PERCENT) | {s for _, s in PERCENT.values()}
        extra = set(options) - allowed
        if extra:
            raise ValueError(f"measurement has unknown keys: {', '.join(sorted(extra))}")
        try:
            options = resolve_percent(options)
            return gaussian_noise(**{k: float(v) for k, v in options.items()})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"measurement: {exc}") from None
    raise ValueError(f"measurement.type must be identity or gaussian_noise; got {kind!r}")
