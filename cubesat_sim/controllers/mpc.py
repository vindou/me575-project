"""Shooting MPC: optax L-BFGS over a rollout of the nominal model (horizon.py).

At every controller update the plan of N duty cycles is optimized from the measured
state, the first one is applied (the simulator holds it for T_c), and the plan shifted by
one interval warm-starts the next update.

Bounded parameterization. The decision variables z (one per interval) map to duty cycles

    d(z) = clip((1 + 2 eps) * (1 + tanh z) / 2 - eps, 0, 1),      u = F_max d

so every command is inside [0, F_max] without a constrained solver. eps = squash_margin.
With eps = 0 this is the plain sigmoid, which reaches d = 0 (coasting) only as
z -> -infinity, where the gradient vanishes. With eps > 0 the limits are reached exactly
at the finite value |z| = z_edge = atanh(1 / (1 + 2 eps)). Warm starts are clipped to
|z| <= z_limit < z_edge so that a saturated interval keeps a nonzero gradient and can
leave the limit at the next update.

Failures. If the optimized plan or its cost is not finite, the update discards it, keeps
the warm-start plan and reports status = 1. status = 2 marks an update whose final cost
is higher than its starting cost (the result is still used).

Per-update diagnostics: cost, cost_initial, grad_norm (max |dJ/dz| at the last gradient
evaluation), iterations, status and the duty-cycle plan. solve_trace() returns the cost
after each iteration and the predicted trajectory for one state, for analysis.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import scipy.optimize

from . import base
from . import horizon as hz

STATUS = {0: "ok", 1: "non-finite result; kept the warm-start plan",
          2: "final cost above starting cost"}


def duty(z, eps):
    return jnp.clip((1.0 + 2.0 * eps) * 0.5 * (1.0 + jnp.tanh(z)) - eps, 0.0, 1.0)


def duty_inverse(d, eps, z_limit):
    """z with duty(z) = d, limited to |z| <= z_limit."""
    arg = jnp.clip(2.0 * (d + eps) / (1.0 + 2.0 * eps) - 1.0, -1.0, 1.0)
    return jnp.clip(jnp.arctanh(arg), -z_limit, z_limit)


def lbfgs(params, x0, d_prev):
    """The cost f(Z) of a plan and one L-BFGS iteration on it.

    Returns (f, init, step): carry = init(Z); carry = step(carry). The carry is
    (Z, optimizer state, iteration count, max |gradient| at the previous Z).
    """
    def f(Z):
        return hz.cost(params, x0, duty(Z, params["squash_margin"]), d_prev)

    optimizer = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(f)

    def init(Z):
        return Z, optimizer.init(Z), jnp.zeros((), dtype=jnp.int32), jnp.asarray(jnp.inf)

    def step(carry):
        Z, opt_state, i, _ = carry
        value, grad = value_and_grad(Z, state=opt_state)
        updates, opt_state = optimizer.update(grad, opt_state, Z, value=value, grad=grad,
                                              value_fn=f)
        return optax.apply_updates(Z, updates), opt_state, i + 1, jnp.max(jnp.abs(grad))

    return f, init, step


def solve(params, Z, x0, d_prev, n_iter):
    """Up to n_iter L-BFGS iterations from Z. Returns (Z, grad_norm, iterations used)."""
    _, init, step = lbfgs(params, x0, d_prev)

    def keep_going(carry):
        _, _, i, grad_norm = carry
        return (i < n_iter) & (grad_norm > params["gradient_tolerance"])

    Z, _, iterations, grad_norm = jax.lax.while_loop(keep_going, step, init(Z))
    return Z, grad_norm, iterations


def update(spec, params, t, y, state):
    N, iterations, first_iterations = spec
    Z_warm, d_prev, k = state
    eps = params["squash_margin"]
    n_iter = jnp.where(k == 0, first_iterations, iterations)
    Z, grad_norm, used = solve(params, Z_warm, y, d_prev, n_iter)

    cost_initial = hz.cost(params, y, duty(Z_warm, eps), d_prev)
    cost = hz.cost(params, y, duty(Z, eps), d_prev)
    finite = jnp.isfinite(cost) & jnp.all(jnp.isfinite(Z))
    Z = jnp.where(finite, Z, Z_warm)
    status = jnp.where(finite, jnp.where(cost > cost_initial, 2, 0), 1).astype(jnp.int32)

    plan = duty(Z, eps)
    u_cmd = params["F_max"] * plan[0]
    Z_next = jnp.clip(hz.shift_plan(Z), -params["z_limit"], params["z_limit"])
    diag = {"cost": cost, "cost_initial": cost_initial, "grad_norm": grad_norm,
            "iterations": used, "status": status, "plan": plan}
    return u_cmd, (Z_next, plan[0], k + 1), diag


def build(nominal, reference, *, update_interval_s, horizon_s, iterations=10,
          first_iterations=50, squash_margin=0.1, z_clip=3.0, initial_duty=0.5,
          gradient_tolerance=0.0, seed=0, **cost_settings):
    """Build the MPC controller from the nominal model and the reference.

    update_interval_s  : replanning period T_c (the simulator holds the command).
    horizon_s          : prediction horizon; N = horizon_s / T_c intervals.
    iterations         : L-BFGS iteration budget of a warm-started update.
    first_iterations   : budget of the first (cold-started) update.
    squash_margin      : eps of the bounded parameterization (0 = plain sigmoid).
    z_clip             : warm-start limit on |z|, further limited to 0.98 z_edge.
    initial_duty       : duty cycle of the cold-start plan.
    gradient_tolerance : stop an update early when max |dJ/dz| is at or below this.
    cost settings      : see horizon.COST_DEFAULTS.
    """
    Tc = base.check_positive("update_interval_s", update_interval_s)
    N = hz.horizon_steps(horizon_s, Tc)
    iterations = base.check_count("iterations", iterations)
    first_iterations = base.check_count("first_iterations", first_iterations)
    eps = base.check_nonnegative("squash_margin", squash_margin)
    if eps > 0.5:
        raise ValueError("squash_margin must be at most 0.5.")
    z_limit = base.check_positive("z_clip", z_clip)
    if eps > 0.0:
        z_limit = min(z_limit, 0.98 * math.atanh(1.0 / (1.0 + 2.0 * eps)))
    d0 = base.check_nonnegative("initial_duty", initial_duty)
    if d0 > 1.0:
        raise ValueError("initial_duty must be at most 1.")
    tol = base.check_nonnegative("gradient_tolerance", gradient_tolerance)
    params, cost_resolved = hz.cost_params(nominal, reference, Tc, cost_settings)
    params.update(squash_margin=jnp.asarray(eps), z_limit=jnp.asarray(z_limit),
                  gradient_tolerance=jnp.asarray(tol))

    # Explicit dtypes: a weakly typed initial state would retrace compiled updates.
    Z0 = jnp.full((N,), duty_inverse(jnp.asarray(d0), eps, z_limit), dtype=float)
    init_state = (Z0, jnp.zeros((), dtype=float), jnp.zeros((), dtype=jnp.int32))
    design = {
        "solver": "optax.lbfgs over an exact zero-order-hold rollout of the nominal model",
        "parameterization": "d = clip((1 + 2 eps)(1 + tanh z)/2 - eps, 0, 1), u = F_max d",
        "prediction_model": "nominal mass and F_max, no external force",
        "update_interval_s": Tc, "horizon_s": N * Tc, "horizon_steps": N,
        "iterations": iterations, "first_iterations": first_iterations,
        "squash_margin": eps, "z_limit": z_limit, "initial_duty": d0,
        "gradient_tolerance": tol, **cost_resolved,
    }
    return base.Controller("mpc", update, (N, iterations, first_iterations), params,
                           init_state, Tc, design)


def solve_trace(controller, y, state=None, iterations=None):
    """Analysis helper: optimize from `state` (default: cold start) at measured state y.

    Returns the cost after 0, 1, ..., iterations L-BFGS iterations, the final duty-cycle
    plan and the predicted states x_1 .. x_N. Not used in the control loop.
    """
    Z, d_prev, _ = controller.init_state if state is None else state
    n = controller.spec[2] if iterations is None else int(iterations)
    params = controller.params
    y = jnp.asarray(y, dtype=float)
    f, init, step = lbfgs(params, y, d_prev)
    f, step = jax.jit(f), jax.jit(step)
    carry = init(Z)
    costs = [float(f(carry[0]))]
    for _ in range(n):
        carry = step(carry)
        costs.append(float(f(carry[0])))
    plan = duty(carry[0], params["squash_margin"])
    return {"cost": costs, "plan": plan, "predicted_states": hz.predict(params, y, plan)}


def reference_solution(controller, y, d_prev=0.0):
    """Analysis helper: the exact optimum of the MPC problem by an independent method.

    The predicted states are affine in the duty cycles and the cost is a sum of squares,
    so the problem is a box-constrained linear least-squares problem,
    min |A d - b|^2 subject to 0 <= d <= 1, solved here with scipy.optimize.lsq_linear.
    Returns (plan, cost). Used to check the L-BFGS solution; not used in the control loop.
    """
    p = {k: np.asarray(v, dtype=float) for k, v in controller.params.items()}
    N = controller.spec[0]
    Tc, gain = float(p["Tc"]), float(p["F_max"] / p["mass"])
    y = np.asarray(y, dtype=float)
    k = np.arange(1, N + 1)[:, None]            # predicted state index
    j = np.arange(N)[None, :]                   # interval index
    active = j < k
    Gv = np.where(active, Tc * gain, 0.0)                              # dv_k / dd_j
    Gp = np.where(active, gain * Tc**2 * (k - j - 0.5), 0.0)           # dp_k / dd_j
    ap = y[0] + y[1] * Tc * k[:, 0] - p["x_ref"][0]
    av = y[1] - p["x_ref"][1] + np.zeros(N)
    wp = np.sqrt(np.r_[np.full(N - 1, Tc * p["q_position"]), p["q_terminal_position"]]) \
        / p["position_scale_m"]
    wv = np.sqrt(np.r_[np.full(N - 1, Tc * p["q_velocity"]), p["q_terminal_velocity"]]) \
        / p["velocity_scale_m_s"]
    difference = np.eye(N) - np.eye(N, k=-1)    # d_k - d_{k-1}, with d_{-1} = d_prev
    d_prev_rhs = np.r_[float(d_prev), np.zeros(N - 1)]
    A = np.vstack([wp[:, None] * Gp, wv[:, None] * Gv,
                   np.sqrt(Tc * p["r_control"]) * np.eye(N),
                   np.sqrt(Tc * p["r_control_rate"]) * difference])
    b = np.r_[-wp * ap, -wv * av, np.zeros(N), np.sqrt(Tc * p["r_control_rate"]) * d_prev_rhs]
    solution = scipy.optimize.lsq_linear(A, b, bounds=(0.0, 1.0), tol=1e-14)
    return solution.x, 2.0 * solution.cost
