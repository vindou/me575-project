"""Prediction model and cost shared by the integrated MPC and MPPI.

A plan is a sequence of N actuator settings, each held for one controller update
interval T_c:

    P_k = [w_k (4), d_k]     w = wheel torque / u_max in [-1, 1],  d = duty cycle in [0, 1]
    u_k = [u_max w_k, F_max d_k]                                   (nominal limits)

Prediction model: the NOMINAL integrated plant (plant.rk4_step: nonlinear rigid body,
wheels, thrust along R(q) b_T, the plant's own actuator limits) with NO external force
or torque, integrated with `substeps` RK4 steps per interval. The controllers are not
told the external loads, so in the model zero thrust means coasting: the model cannot
predict the braking that the opposing force provides on the true plant, nor the wheel
momentum that an external torque builds up.

Cost of a plan from the measured state (all terms dimensionless):

    J = T_c * sum_{k=1}^{N-1} stage(x_k) + terminal(x_N) + T_c * sum_{k=0}^{N-1} input(P_k)

    stage(x) = q_attitude   * |e_R|^2 / attitude_scale^2          e_R = 2 vec(q_err)
             + q_rate       * |w|^2 / rate_scale^2
             + q_position   * ep^2          ep = (a.r - p_ref) / position_scale
             + q_velocity   * ev^2          ev = (a.v - v_ref) / velocity_scale
             + q_lateral    * |v_lat|^2 / velocity_scale^2        v_lat = v - (a.v) a
             + w_rate_limit * relu(|w|^2 / w_max^2 - 1)^2         soft slew-rate limit
             + w_momentum   * sum_i relu(|h_i| / h_warn - 1)^2    soft wheel-momentum limit
    terminal(x) = q_terminal_attitude |e_R|^2/.. + q_terminal_rate |w|^2/..
                + q_terminal_position ep^2 + q_terminal_velocity ev^2
                + q_lateral |v_lat|^2/..  + the two soft-limit terms
    input(P) = r_wheel * |w|^2 + r_thrust * d^2

|e_R|^2 = 4 |vec(q_err)|^2 = 4 sin^2(theta/2) is the same for q and -q.

Hard and soft limits. The wheel torque and thrust limits are hard: every plan is inside
them by construction, and the plant enforces them again. The slew-rate and
wheel-momentum terms are soft penalties: they discourage, and do not prevent, rates
above max_rate_deg_s and momenta above momentum_warning_frac * h_max. The wheel momentum
capacity itself is enforced only by the plant.

The lateral-velocity term is the only place where the controllers "see" that thrust
delivered off the positioning axis is lost: there is no lateral actuator, so lateral
velocity can only be avoided, not removed.
"""
import math

import jax
import jax.numpy as jnp

from ... import quaternion as quat
from ...controllers import base
from .. import plant as pl
from . import common

COST_DEFAULTS = dict(
    q_attitude=1.0, q_rate=1.0, q_position=1.0, q_velocity=1.0, q_lateral=0.0,
    q_terminal_attitude=10.0, q_terminal_rate=10.0, q_terminal_position=10.0,
    q_terminal_velocity=10.0, r_wheel=1e-3, r_thrust=1e-2,
    w_rate_limit=0.0, w_momentum=0.0,
    attitude_scale_deg=1.0, rate_scale_deg_s=0.1, position_scale_m=1.0,
    velocity_scale_m_s=0.05, max_rate_deg_s=0.5, momentum_warning_frac=0.8)
SCALES = ("attitude_scale_deg", "rate_scale_deg_s", "position_scale_m", "velocity_scale_m_s",
          "max_rate_deg_s", "momentum_warning_frac")


def cost_params(nominal, reference, Tc, settings):
    """Check the cost settings; returns (traced params dict, resolved settings dict)."""
    unknown = set(settings) - set(COST_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown cost settings: {', '.join(sorted(unknown))}")
    resolved = {**COST_DEFAULTS, **settings}
    for name in COST_DEFAULTS:
        check = base.check_positive if name in SCALES else base.check_nonnegative
        resolved[name] = check(name, resolved[name])
    if resolved["momentum_warning_frac"] > 1.0:
        raise ValueError("momentum_warning_frac must be at most 1.")
    params = common.model_params(nominal, reference, Tc)
    f = lambda v: jnp.asarray(v, dtype=float)
    params.update({name: f(value) for name, value in resolved.items() if name not in SCALES})
    params.update(attitude_scale=f(resolved["attitude_scale_deg"] * common.DEG),
                  rate_scale=f(resolved["rate_scale_deg_s"] * common.DEG),
                  position_scale=f(resolved["position_scale_m"]),
                  velocity_scale=f(resolved["velocity_scale_m_s"]),
                  w_max=f(resolved["max_rate_deg_s"] * common.DEG),
                  h_warn=f(resolved["momentum_warning_frac"]) * nominal.h_max)
    return params, resolved


def commands(params, P):
    """Plan (N, 5) of normalized settings -> commands (N, 5) in N m and N."""
    plant = params["plant"]
    return jnp.concatenate([plant.u_max * P[:, :4], plant.F_max * P[:, 4:]], axis=1)


def predict(params, x0, P, substeps):
    """Predicted states x_1 .. x_N, shape (N, 17), for the plan P, shape (N, 5)."""
    plant = params["plant"]
    h = params["Tc"] / substeps
    zero = jnp.zeros(3, dtype=x0.dtype)

    def interval(x, u):
        for _ in range(substeps):
            x = pl.rk4_step(x, u, zero, zero, h, plant)
        return x, x

    return jax.lax.scan(interval, x0, commands(params, P))[1]


def state_terms(params, X):
    """Per-state cost pieces: (attitude, rate, position, velocity, lateral, soft limits)."""
    axis, q_ref = params["axis"], params["q_ref"]

    def one(x):
        q_err = quat.quarternion_product(quat.conjugate(x[pl.Q_]), q_ref)
        w, v = x[pl.W_], x[pl.V_]
        v_ax = axis @ v
        v_lat = v - v_ax * axis
        soft = (params["w_rate_limit"] * jax.nn.relu(w @ w / params["w_max"] ** 2 - 1.0) ** 2
                + params["w_momentum"]
                * jnp.sum(jax.nn.relu(jnp.abs(x[pl.H_]) / params["h_warn"] - 1.0) ** 2))
        return (4.0 * (q_err[:3] @ q_err[:3]) / params["attitude_scale"] ** 2,
                (w @ w) / params["rate_scale"] ** 2,
                ((axis @ x[pl.R_] - params["x_ref"][0]) / params["position_scale"]) ** 2,
                ((v_ax - params["x_ref"][1]) / params["velocity_scale"]) ** 2,
                (v_lat @ v_lat) / params["velocity_scale"] ** 2, soft)

    return jax.vmap(one)(X)


def cost_terms(params, x0, P, substeps):
    """The parts of J: (stage, terminal, input)."""
    att, rate, pos, vel, lat, soft = state_terms(params, predict(params, x0, P, substeps))
    Tc = params["Tc"]
    stage = Tc * jnp.sum(params["q_attitude"] * att[:-1] + params["q_rate"] * rate[:-1]
                         + params["q_position"] * pos[:-1] + params["q_velocity"] * vel[:-1]
                         + params["q_lateral"] * lat[:-1] + soft[:-1])
    terminal = (params["q_terminal_attitude"] * att[-1] + params["q_terminal_rate"] * rate[-1]
                + params["q_terminal_position"] * pos[-1]
                + params["q_terminal_velocity"] * vel[-1]
                + params["q_lateral"] * lat[-1] + soft[-1])
    effort = Tc * (params["r_wheel"] * jnp.sum(P[:, :4] ** 2)
                   + params["r_thrust"] * jnp.sum(P[:, 4] ** 2))
    return stage, terminal, effort


def cost(params, x0, P, substeps):
    return sum(cost_terms(params, x0, P, substeps))


def shift_plan(P):
    """Warm start for the next update: drop the applied interval, repeat the last one."""
    return jnp.concatenate([P[1:], P[-1:]], axis=0)


def horizon_steps(horizon_s, Tc):
    """N = horizon_s / T_c, a whole number of at least 2."""
    horizon_s = base.check_positive("horizon_s", horizon_s)
    N = int(round(horizon_s / Tc))
    if N < 2 or abs(horizon_s / Tc - N) > 1e-9 * max(1.0, horizon_s / Tc):
        raise ValueError(f"horizon_s ({horizon_s} s) must be a whole multiple (at least 2) "
                         f"of update_interval_s ({Tc} s).")
    return N
