"""Integrated annealed, median-normalized MPPI on the nominal integrated model
(horizon.py): the same plan, prediction model, cost and actuator limits as mpc.py,
optimized by sampling instead of gradients. One problem for all five actuators.

The plan V has shape (N, 5): wheel settings in [-1, 1] and the duty cycle in [0, 1].
One update runs `iterations` rounds of:

  1. Sample K plans V_j = clip(V + eps_j). Sample 0 is the unperturbed plan. eps_j is
     Gaussian, drawn at `noise_knots` points over the horizon and linearly interpolated,
     with separate standard deviations for the two kinds of actuator:
         wheels : sigma_wheel (fraction of u_max), projected onto the range of A^T, so
                  the noise changes the body torque A u and nothing else;
         thrust : sigma_thrust (fraction of F_max).
  2. Roll out every sample on the nominal model (jax.vmap) and compute its cost S_j.
  3. w_j = softmax(-(S_j - S_min) / (temperature * (S_median - S_min))),
     V <- sum_j w_j V_j; the wheel part is projected onto the range of A^T again and the
     plan is clipped to the actuator limits.

Both sigmas shrink geometrically by final_sigma_fraction over the rounds (annealing). The
first update uses `first_iterations` rounds.

Wheel null space. Torque along the null vector of A moves no body axis, so the cost sees
it only through the small effort term, yet clipping saturated samples creates some.
Without the projection in step 3 the warm start repeats it and the wheel momentum drifts
along the null direction until the wheels saturate.

Differences from canonical MPPI (Williams et al.), as in the 1D implementation:
(a) the cost spread is normalized by S_median - S_min, so `temperature` is dimensionless;
(b) several annealed rounds per update; (c) the weights use the trajectory cost only,
without the control-cost correction of the information-theoretic derivation; (d) samples
are clipped to the actuator range before the rollout. It is an annealed
importance-sampling optimizer in the MPPI family, not the path-integral control law.

The random key is part of the controller state and comes from the controller stream of
the seed. Per-update diagnostics: cost, cost_initial, ess, spread.
"""
import jax
import jax.numpy as jnp

from ...controllers import base
from ...controllers.mppi import interpolation_matrix, weights
from . import horizon as hz

LOW = jnp.asarray([-1.0, -1.0, -1.0, -1.0, 0.0])
HIGH = jnp.ones(5)


def project(params, V):
    """Remove the wheel null-space part of a plan and restore the actuator limits."""
    wheels = V[..., :4] @ params["projector"]
    return jnp.clip(jnp.concatenate([wheels, V[..., 4:]], axis=-1), LOW, HIGH)


def sample_plans(spec, params, V, key, scale):
    """K candidate plans, shape (K, N, 5); row 0 is V itself."""
    N, K, knots = spec[0], spec[1], spec[2]
    white = jax.random.normal(key, (K, knots, 5), dtype=V.dtype)
    sigma = scale * jnp.concatenate([jnp.full(4, params["sigma_wheel"]),
                                     params["sigma_thrust"][None]])
    eps = jnp.einsum("ij,kjc->kic", interpolation_matrix(N, knots), white) * sigma
    eps = jnp.concatenate([eps[..., :4] @ params["projector"], eps[..., 4:]], axis=-1)
    eps = eps.at[0].set(0.0)
    return jnp.clip(V + eps, LOW, HIGH)


def iteration(spec, params, V, x0, key, scale):
    substeps = spec[5]
    Vs = sample_plans(spec, params, V, key, scale)
    S = jax.vmap(lambda P: hz.cost(params, x0, P, substeps))(Vs)
    S = jnp.where(jnp.isfinite(S), S, jnp.inf)
    w, spread = weights(S, params["temperature"])
    V_new = project(params, jnp.tensordot(w, Vs, axes=1))
    return V_new, {"samples": Vs, "costs": S, "weights": w, "spread": spread,
                   "ess": 1.0 / jnp.sum(w**2)}


def sigma_scale(params, i, n_iter):
    ratio = params["final_sigma_fraction"] ** (1.0 / jnp.maximum(n_iter - 1, 1))
    return ratio**i


def update(spec, params, t, y, state):
    N, K, knots, iterations, first_iterations, substeps = spec
    V_warm, key, k = state
    n_iter = jnp.where(k == 0, first_iterations, iterations)

    def step(i, carry):
        V, key, _, _ = carry
        key, sub = jax.random.split(key)
        V, info = iteration(spec, params, V, y, sub, sigma_scale(params, i, n_iter))
        return V, key, info["ess"], info["spread"]

    zero = jnp.zeros((), dtype=V_warm.dtype)
    V, key, ess, spread = jax.lax.fori_loop(0, n_iter, step, (V_warm, key, zero, zero))
    V = jnp.where(jnp.all(jnp.isfinite(V)), V, V_warm)
    u_cmd = hz.commands(params, V[:1])[0]
    diag = {"cost": hz.cost(params, y, V, substeps),
            "cost_initial": hz.cost(params, y, V_warm, substeps), "ess": ess, "spread": spread}
    return u_cmd, (hz.shift_plan(V), key, k + 1), diag


def build(nominal, reference, *, update_interval_s, horizon_s, samples=256, noise_knots=None,
          iterations=8, first_iterations=40, substeps=1, sigma_wheel=0.1, sigma_thrust=0.2,
          final_sigma_fraction=0.05, temperature=0.05, initial_duty=0.0, seed=0,
          **cost_settings):
    """Build the integrated MPPI from the nominal model and the reference.

    samples              : sampled plans K per round, including the unperturbed plan.
    noise_knots          : noise points over the horizon (at most N); None = one per interval.
    iterations           : sampling rounds of a warm-started update.
    first_iterations     : rounds of the first (cold-started) update.
    sigma_wheel          : initial standard deviation of the wheel settings (fraction of u_max).
    sigma_thrust         : initial standard deviation of the duty cycle.
    final_sigma_fraction : both sigmas at the last round as a fraction of the initial ones.
    temperature          : weighting temperature relative to S_median - S_min.
    cost settings        : see horizon.COST_DEFAULTS.
    """
    Tc = base.check_positive("update_interval_s", update_interval_s)
    N = hz.horizon_steps(horizon_s, Tc)
    K = base.check_count("samples", samples)
    if K < 2:
        raise ValueError("samples must be at least 2.")
    knots = N if noise_knots is None else base.check_count("noise_knots", noise_knots)
    if knots > N:
        raise ValueError("noise_knots must be at most the number of horizon steps.")
    iterations = base.check_count("iterations", iterations)
    first_iterations = base.check_count("first_iterations", first_iterations)
    substeps = base.check_count("substeps", substeps)
    sigma_w = base.check_positive("sigma_wheel", sigma_wheel)
    sigma_F = base.check_positive("sigma_thrust", sigma_thrust)
    sigma_end = base.check_positive("final_sigma_fraction", final_sigma_fraction)
    if sigma_end > 1.0:
        raise ValueError("final_sigma_fraction must be at most 1.")
    temperature = base.check_positive("temperature", temperature)
    d0 = base.check_nonnegative("initial_duty", initial_duty)
    if d0 > 1.0:
        raise ValueError("initial_duty must be at most 1.")
    seed = base.check_seed(seed)
    params, cost_resolved = hz.cost_params(nominal, reference, Tc, cost_settings)
    f = lambda v: jnp.asarray(v, dtype=float)
    params.update(sigma_wheel=f(sigma_w), sigma_thrust=f(sigma_F),
                  final_sigma_fraction=f(sigma_end), temperature=f(temperature))

    def make_state(seed):
        V0 = jnp.zeros((N, 5), dtype=float).at[:, 4].set(d0)
        return (V0, base.stream_key(seed, "controller"), jnp.zeros((), dtype=jnp.int32))

    design = {
        "solver": "annealed MPPI, median-normalized temperature, clipped samples, wheel "
                  "noise and plan projected onto the range of A^T",
        "prediction_model": "nominal rigid body, wheels and thruster; no external force "
                            "or torque",
        "update_interval_s": Tc, "horizon_s": N * Tc, "horizon_steps": N, "samples": K,
        "noise_knots": knots, "iterations": iterations, "first_iterations": first_iterations,
        "substeps": substeps, "sigma_wheel": sigma_w, "sigma_thrust": sigma_F,
        "final_sigma_fraction": sigma_end, "temperature": temperature, "initial_duty": d0,
        "seed": seed, **cost_resolved,
    }
    return base.Controller("mppi", update, (N, K, knots, iterations, first_iterations, substeps),
                           params, make_state(seed), Tc, design, make_state=make_state,
                           seed=seed)
