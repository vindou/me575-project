"""Measurement models: what the controller sees of the true state.

A measurement model is a JAX pytree with

    model.init_state                                   carried state (a pytree; may be ())
    y, next_state = model(t, true_state, state, key)   measured state [p, v]

The simulator calls it once at each controller update instant with a per-update key from
the measurement random stream. The plant always propagates the true state, the controller
receives only y, and the metrics use the true state.

Timing: one measurement per controller update. A sensor with its own rate can be written
as a model whose carried state holds the last sample and its time, and which refreshes it
only when t passes the next sample time.

Identity is the default. GaussianNoise covers white position/velocity noise and constant
biases. Temporally correlated noise or a filter needs only a new class with a carried
state (tests/test_sim.py has a first-order example).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Identity:
    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        return x, state


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GaussianNoise:
    """y = x + bias + std * w, with w ~ N(0, I) independent at each controller update."""
    std: jax.Array        # (2,) [m, m/s]
    bias: jax.Array       # (2,) [m, m/s]

    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        return x + self.bias + self.std * jax.random.normal(key, (2,), dtype=x.dtype), state


def identity():
    return Identity()


def gaussian_noise(position_std_m=0.0, velocity_std_m_s=0.0, position_bias_m=0.0,
                   velocity_bias_m_s=0.0):
    values = np.array([position_std_m, velocity_std_m_s, position_bias_m, velocity_bias_m_s],
                      dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("measurement noise parameters must be finite")
    if np.any(values[:2] < 0.0):
        raise ValueError("measurement noise standard deviations must be nonnegative")
    return GaussianNoise(jnp.asarray(values[:2]), jnp.asarray(values[2:]))


def from_config(section):
    """Build the measurement model of a scenario from its `measurement` section.

        measurement: {type: identity}
        measurement: {type: gaussian_noise, position_std_m: 0.001, velocity_std_m_s: 0.0001,
                      position_bias_m: 0.0, velocity_bias_m_s: 0.0}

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
        allowed = ("position_std_m", "velocity_std_m_s", "position_bias_m", "velocity_bias_m_s")
        extra = set(options) - set(allowed)
        if extra:
            raise ValueError(f"measurement has unknown keys: {', '.join(sorted(extra))}")
        try:
            return gaussian_noise(**{k: float(v) for k, v in options.items()})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"measurement: {exc}") from None
    raise ValueError(f"measurement.type must be identity or gaussian_noise; got {kind!r}")
