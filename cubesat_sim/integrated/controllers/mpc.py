"""Integrated nonlinear shooting MPC: optax L-BFGS over a rollout of the nominal
integrated model (horizon.py). One problem for all five actuators.

At every controller update the plan of N x 5 settings is optimized from the measured
state, the first interval is applied (the simulator holds it for T_c) and the plan
shifted by one interval warm-starts the next update.

Bounded parameterization (decision variables z, shape (N, 5)):

    wheel i :  w = tanh(s_w z)                                          in [-1, 1]
    thrust  :  d = clip((1 + 2 eps)(1 + tanh z)/2 - eps, 0, 1)          in [0, 1]

so every command is inside the nominal actuator limits without a constrained solver
(eps = squash_margin; the thrust mapping is that of the 1D MPC). Warm starts are clipped
to |tanh argument| <= z_clip so that a saturated setting keeps a usable gradient.

Wheel null space. Torque along the null vector of A (A n = 0) turns no body axis, so
the cost sees it only through the small effort term and an optimizer that stops after a
few iterations leaves some in the plan; applied at every update it accumulates as wheel
momentum (observed: about 1e-6 N m constant, 3e-4 N m s in 300 s). The plan is therefore
projected onto the range of A^T, w <- clip(P w), P = pinv(A) A, as in the MPPI.

Variable scaling. s_w = wheel_scale (default 0.005) is a diagonal preconditioner, not a
limit: the wheels can still reach +/- u_max. A wheel at full torque turns the body by
several radians within the horizon while full thrust moves it by about a metre, so with
s_w = 1 the cost is about 10^5 times more sensitive to a wheel variable than to the
thrust variable and L-BFGS, with a few iterations per update, never moves the thrust
(observed: the thrust stayed at zero while the position error grew). With s_w of order
(position sensitivity) / (attitude sensitivity) the two blocks have comparable curvature.

The measured quaternion is used as given (the attitude cost is the same for q and -q).

Failures: a non-finite plan or cost is discarded, the warm-start plan is kept and
status = 1 is reported; status = 2 marks an update whose final cost is above its starting
cost (the result is still used).

Per-update diagnostics: cost, cost_initial, grad_norm, iterations, status, and the three
parts of the final cost (stage, terminal, input).
"""
import math

import jax
import jax.numpy as jnp
import optax

from ...controllers import base
from ...controllers.mpc import duty, duty_inverse
from . import horizon as hz

STATUS = {0: "ok", 1: "non-finite result; kept the warm-start plan",
          2: "final cost above starting cost"}


def plan(Z, eps, wheel_scale, projector):
    """Decision variables (N, 5) -> normalized settings (N, 5). The wheel part is projected
    onto the range of A^T (no torque along the null vector of A) and clipped."""
    wheels = jnp.clip(jnp.tanh(wheel_scale * Z[:, :4]) @ projector, -1.0, 1.0)
    return jnp.concatenate([wheels, duty(Z[:, 4:], eps)], axis=1)


def lbfgs(params, x0, substeps):
    def f(Z):
        return hz.cost(params, x0, plan(Z, params["squash_margin"], params["wheel_scale"], params["projector"]), substeps)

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


def solve(params, Z, x0, n_iter, substeps):
    """Up to n_iter L-BFGS iterations from Z. Returns (Z, grad_norm, iterations used)."""
    _, init, step = lbfgs(params, x0, substeps)

    def keep_going(carry):
        _, _, i, grad_norm = carry
        return (i < n_iter) & (grad_norm > params["gradient_tolerance"])

    Z, _, iterations, grad_norm = jax.lax.while_loop(keep_going, step, init(Z))
    return Z, grad_norm, iterations


def update(spec, params, t, y, state):
    N, iterations, first_iterations, substeps = spec
    Z_warm, k = state
    eps, s_w = params["squash_margin"], params["wheel_scale"]
    n_iter = jnp.where(k == 0, first_iterations, iterations)
    Z, grad_norm, used = solve(params, Z_warm, y, n_iter, substeps)

    cost_initial = hz.cost(params, y, plan(Z_warm, eps, s_w, params["projector"]), substeps)
    stage, terminal, effort = hz.cost_terms(params, y, plan(Z, eps, s_w, params["projector"]), substeps)
    cost = stage + terminal + effort
    finite = jnp.isfinite(cost) & jnp.all(jnp.isfinite(Z))
    Z = jnp.where(finite, Z, Z_warm)
    status = jnp.where(finite, jnp.where(cost > cost_initial, 2, 0), 1).astype(jnp.int32)

    P = plan(Z, eps, s_w, params["projector"])
    u_cmd = hz.commands(params, P[:1])[0]
    Z_next = jnp.clip(hz.shift_plan(Z), -params["z_limit"], params["z_limit"])
    diag = {"cost": cost, "cost_initial": cost_initial, "grad_norm": grad_norm,
            "iterations": used, "status": status, "cost_stage": stage,
            "cost_terminal": terminal, "cost_input": effort}
    return u_cmd, (Z_next, k + 1), diag


def build(nominal, reference, *, update_interval_s, horizon_s, iterations=10,
          first_iterations=50, substeps=1, squash_margin=0.02, z_clip=3.0, wheel_scale=0.005,
          initial_duty=0.0,
          gradient_tolerance=0.0, seed=0, **cost_settings):
    """Build the integrated MPC from the nominal model and the reference.

    update_interval_s  : replanning period T_c.
    horizon_s          : prediction horizon; N = horizon_s / T_c intervals.
    iterations         : L-BFGS iteration budget of a warm-started update.
    first_iterations   : budget of the first (cold-started) update.
    substeps           : RK4 steps per interval in the prediction model.
    squash_margin      : eps of the thrust parameterization.
    z_clip             : warm-start limit on the tanh arguments.
    wheel_scale        : s_w, the scaling of the wheel decision variables.
    initial_duty       : duty cycle of the cold-start plan (wheel torques start at zero).
    cost settings      : see horizon.COST_DEFAULTS.
    """
    Tc = base.check_positive("update_interval_s", update_interval_s)
    N = hz.horizon_steps(horizon_s, Tc)
    iterations = base.check_count("iterations", iterations)
    first_iterations = base.check_count("first_iterations", first_iterations)
    substeps = base.check_count("substeps", substeps)
    eps = base.check_nonnegative("squash_margin", squash_margin)
    if eps > 0.5:
        raise ValueError("squash_margin must be at most 0.5.")
    z_limit = base.check_positive("z_clip", z_clip)
    z_duty_limit = min(z_limit, 0.98 * math.atanh(1.0 / (1.0 + 2.0 * eps))) if eps > 0 else z_limit
    d0 = base.check_nonnegative("initial_duty", initial_duty)
    if d0 > 1.0:
        raise ValueError("initial_duty must be at most 1.")
    tol = base.check_nonnegative("gradient_tolerance", gradient_tolerance)
    s_w = base.check_positive("wheel_scale", wheel_scale)
    params, cost_resolved = hz.cost_params(nominal, reference, Tc, cost_settings)
    limits = jnp.asarray([z_limit / s_w] * 4 + [z_duty_limit], dtype=float)
    params.update(squash_margin=jnp.asarray(eps, dtype=float), z_limit=limits,
                  wheel_scale=jnp.asarray(s_w, dtype=float),
                  gradient_tolerance=jnp.asarray(tol, dtype=float))

    z_d0 = duty_inverse(jnp.asarray(d0, dtype=float), eps, z_duty_limit)
    Z0 = jnp.zeros((N, 5), dtype=float).at[:, 4].set(z_d0)
    init_state = (Z0, jnp.zeros((), dtype=jnp.int32))
    design = {
        "solver": "optax.lbfgs over an RK4 rollout of the nominal integrated model",
        "parameterization": "wheels w = tanh(wheel_scale z); thrust d = clip((1 + 2 eps)(1 + tanh z)/2 "
                            "- eps, 0, 1)",
        "prediction_model": "nominal rigid body, wheels and thruster; no external force "
                            "or torque",
        "update_interval_s": Tc, "horizon_s": N * Tc, "horizon_steps": N,
        "decision_variables": N * 5, "iterations": iterations,
        "first_iterations": first_iterations, "substeps": substeps, "squash_margin": eps,
        "wheel_scale": s_w, "z_limit": z_limit, "initial_duty": d0, "gradient_tolerance": tol, **cost_resolved,
    }
    return base.Controller("mpc", update, (N, iterations, first_iterations, substeps), params,
                           init_state, Tc, design)
