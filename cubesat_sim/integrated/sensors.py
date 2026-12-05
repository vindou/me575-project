"""Measurement model of the integrated plant: what the controllers see.

    y, next_state = sensors(t, true_state, state, key)        y has the layout of the state

    r_hat = r + b_r + eta_r                    eta_r ~ N(0, sigma_r^2 I)
    v_hat = v + b_v + eta_v
    q_hat = q (x) dq(b_theta + eta_theta)      a small rotation in the body frame:
                                               dq(phi) = [sin(|phi|/2) phi/|phi|, cos(|phi|/2)]
    w_hat = w + b_w + eta_w                    gyro bias and noise
    h_hat = h + eta_h

The attitude noise is a rotation vector (rad), not noise on the quaternion components,
so q_hat is a unit quaternion by construction and the error has the same size for every
attitude. All noise is white: one independent sample per measurement instant, indexed by
time (noise.py), so every controller sees the same realization at the same instant.

Levels are given in engineering units:

    measurement:
      type: sensors
      position_std_m: 0.001
      velocity_std_m_s: 0.0001
      attitude_std_arcsec: 10.0          # per axis
      rate_std_deg_s: 0.001              # per axis
      wheel_momentum_std_Nms: 0.0
      position_bias_m: 0.0               # along the positioning axis
      velocity_bias_m_s: 0.0             # along the positioning axis
      attitude_bias_arcsec: [0, 0, 0]    # body frame
      rate_bias_deg_s: [0, 0, 0]         # body frame

The plant propagates the true state and the metrics use the true state.
"""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import noise
from .. import quaternion as quat
from .plant import H_, Q_, R_, V_, W_

ARCSEC = math.pi / (180.0 * 3600.0)
DEG = math.pi / 180.0


def small_rotation(phi):
    """Unit quaternion of the rotation vector phi (rad); exact, finite gradient at 0."""
    angle2 = phi @ phi
    safe = jnp.where(angle2 > 1e-24, angle2, 1.0)
    angle = jnp.sqrt(safe)
    scale = jnp.where(angle2 > 1e-24, jnp.sin(0.5 * angle) / angle, 0.5)
    return jnp.append(scale * phi, jnp.where(angle2 > 1e-24, jnp.cos(0.5 * angle), 1.0))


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
class Sensors:
    std: jax.Array        # (5,) [m, m/s, rad, rad/s, N m s]
    bias_r: jax.Array     # (3,) m, inertial
    bias_v: jax.Array     # (3,) m/s, inertial
    bias_theta: jax.Array  # (3,) rad, body
    bias_w: jax.Array     # (3,) rad/s, body

    @property
    def init_state(self):
        return ()

    def __call__(self, t, x, state, key):
        w = noise.white(key, noise.time_index(t, noise.TIME_QUANTUM_S), (17,), x.dtype)
        r = x[R_] + self.bias_r + self.std[0] * w[0:3]
        v = x[V_] + self.bias_v + self.std[1] * w[3:6]
        q = quat.quarternion_product(x[Q_], small_rotation(self.bias_theta
                                                             + self.std[2] * w[6:9]))
        rate = x[W_] + self.bias_w + self.std[3] * w[9:12]
        h = x[H_] + self.std[4] * w[12:16]
        return jnp.concatenate([r, v, quat.normalize(q), rate, h]), state


SCALARS = ("position_std_m", "velocity_std_m_s", "attitude_std_arcsec", "rate_std_deg_s",
           "wheel_momentum_std_Nms", "position_bias_m", "velocity_bias_m_s")
VECTORS = ("attitude_bias_arcsec", "rate_bias_deg_s")


def identity():
    return Identity()


def from_config(section, axis):
    """Build the measurement model from a scenario's `measurement` section. A missing
    section, or type identity, gives exact measurements."""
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
    if kind != "sensors":
        raise ValueError(f"measurement.type must be identity or sensors; got {kind!r}")
    extra = set(options) - set(SCALARS) - set(VECTORS)
    if extra:
        raise ValueError(f"measurement has unknown keys: {', '.join(sorted(extra))}")
    values = {}
    for name in SCALARS:
        value = options.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise ValueError(f"measurement.{name} must be a finite number")
        if name.endswith(("_std_m", "_std_m_s", "_std_arcsec", "_std_deg_s", "_std_Nms")) \
                and value < 0.0:
            raise ValueError(f"measurement.{name} must be nonnegative")
        values[name] = float(value)
    for name in VECTORS:
        vector = np.asarray(options.get(name, [0.0, 0.0, 0.0]), dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"measurement.{name} must be three finite numbers")
        values[name] = vector
    a = np.asarray(axis, dtype=float)
    std = [values["position_std_m"], values["velocity_std_m_s"],
           values["attitude_std_arcsec"] * ARCSEC, values["rate_std_deg_s"] * DEG,
           values["wheel_momentum_std_Nms"]]
    f = lambda v: jnp.asarray(v, dtype=float)
    return Sensors(f(std), f(values["position_bias_m"] * a), f(values["velocity_bias_m_s"] * a),
                   f(values["attitude_bias_arcsec"] * ARCSEC), f(values["rate_bias_deg_s"] * DEG))
