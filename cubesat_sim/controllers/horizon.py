"""Prediction model and cost shared by the receding-horizon controllers (mpc.py, mppi.py).

A plan is a sequence of duty cycles d_0 .. d_{N-1} in [0, 1], each held for one controller
update interval T_c; the force is u_k = F_max d_k (nominal F_max).

Prediction model: the nominal point mass with NO external force, integrated exactly over
each interval (zero-order hold):

    p_{k+1} = p_k + T_c v_k + T_c^2 u_k / (2 m),    v_{k+1} = v_k + T_c u_k / m

The model is deliberately disturbance-free: the controllers are not told the external
force. In this model zero thrust means coasting at constant speed, so the model cannot
predict the braking that a negative external force provides on the true plant.

Cost of a plan from the measured state x_0 (all terms dimensionless):

    J = T_c * sum_{k=1}^{N-1} [ q_p ep_k^2 + q_v ev_k^2 ]
      + T_c * sum_{k=0}^{N-1} [ r_u d_k^2 + r_du (d_k - d_{k-1})^2 ]
      + q_pf ep_N^2 + q_vf ev_N^2

    ep_k = (p_k - p_ref) / position_scale_m,   ev_k = (v_k - v_ref) / velocity_scale_m_s

d_{-1} is the duty cycle applied in the previous interval. The stage sums are multiplied
by T_c so they approximate time integrals and the weights keep their meaning when the
update interval changes. The input term is not centred on any hold thrust.
"""

import jax
import jax.numpy as jnp

from . import base
from ..thruster1d import zoh_step

COST_DEFAULTS = dict(q_position=1.0, q_velocity=1.0, r_control=0.01, r_control_rate=0.0,
                     q_terminal_position=10.0, q_terminal_velocity=10.0,
                     position_scale_m=1.0, velocity_scale_m_s=0.05)


def cost_params(nominal, reference, Tc, settings):
    """Check the cost settings; returns (traced params dict, resolved settings dict)."""
    unknown = set(settings) - set(COST_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown cost settings: {', '.join(sorted(unknown))}")
    resolved = {**COST_DEFAULTS, **settings}
    for name in ("position_scale_m", "velocity_scale_m_s"):
        resolved[name] = base.check_positive(name, resolved[name])
    for name in set(COST_DEFAULTS) - {"position_scale_m", "velocity_scale_m_s"}:
        resolved[name] = base.check_nonnegative(name, resolved[name])
    params = {name: jnp.asarray(value) for name, value in resolved.items()}
    params.update(mass=nominal.mass, F_max=nominal.F_max, Tc=jnp.asarray(Tc),
                  x_ref=reference.array)
    return params, resolved


def predict(params, x0, D):
    """Predicted states x_1 .. x_N, shape (N, 2), for the duty-cycle plan D, shape (N,)."""
    def interval(x, d):
        x = zoh_step(x, params["F_max"] * d, params["mass"], params["Tc"])
        return x, x

    return jax.lax.scan(interval, x0, D)[1]


def cost_terms(params, x0, D, d_prev):
    """The four parts of J: (stage state, input, input rate, terminal)."""
    X = predict(params, x0, D)
    ep = (X[:, 0] - params["x_ref"][0]) / params["position_scale_m"]
    ev = (X[:, 1] - params["x_ref"][1]) / params["velocity_scale_m_s"]
    Tc = params["Tc"]
    stage = Tc * jnp.sum(params["q_position"] * ep[:-1] ** 2
                         + params["q_velocity"] * ev[:-1] ** 2)
    effort = Tc * params["r_control"] * jnp.sum(D**2)
    dD = jnp.diff(D, prepend=d_prev)
    rate = Tc * params["r_control_rate"] * jnp.sum(dD**2)
    terminal = (params["q_terminal_position"] * ep[-1] ** 2
                + params["q_terminal_velocity"] * ev[-1] ** 2)
    return stage, effort, rate, terminal


def cost(params, x0, D, d_prev):
    return sum(cost_terms(params, x0, D, d_prev))


def shift_plan(P):
    """Warm start for the next update: drop the applied interval, repeat the last one."""
    return jnp.concatenate([P[1:], P[-1:]], axis=0)


def horizon_steps(horizon_s, Tc):
    """N = horizon_s / T_c, which must be a whole number of at least 2."""
    horizon_s = base.check_positive("horizon_s", horizon_s)
    N = int(round(horizon_s / Tc))
    if N < 2 or abs(horizon_s / Tc - N) > 1e-9 * max(1.0, horizon_s / Tc):
        raise ValueError(f"horizon_s ({horizon_s} s) must be a whole multiple (at least 2) "
                         f"of update_interval_s ({Tc} s).")
    return N
