"""Annealed, median-normalized MPPI on the nominal model (horizon.py).

A sampling-based (derivative-free) receding-horizon controller with the same plan,
prediction model, cost and actuator limits as mpc.py. The plan V = [d_0 .. d_{N-1}] holds
duty cycles in [0, 1]; u_k = F_max d_k. One update runs `iterations` rounds of:

  1. Sample K plans V_j = clip(V + eps_j, 0, 1). Sample 0 is the unperturbed plan
     (eps_0 = 0). eps_j is Gaussian, N(0, sigma_i^2), independent in each interval, or
     drawn at `noise_knots` points and linearly interpolated over the horizon.
  2. Roll out every sample on the nominal model (jax.vmap) and compute its cost S_j.
  3. w_j = softmax(-(S_j - S_min) / (temperature * (S_median - S_min))),
     V <- clip(sum_j w_j V_j, 0, 1).

sigma_i shrinks geometrically from noise_sigma to final_sigma_fraction * noise_sigma over
the rounds (annealing). The first update uses `first_iterations` rounds. The first duty
cycle of the final plan is applied and the shifted plan warm-starts the next update.

Differences from canonical MPPI (Williams et al.): (a) the cost spread is normalized by
S_median - S_min, so `temperature` is dimensionless and the weighting adapts to the cost
scale instead of using a fixed lambda; (b) several annealed rounds per update instead of
one; (c) the weights use the trajectory cost only, without the control-cost correction
term of the information-theoretic derivation; (d) samples are clipped to the actuator
range before the rollout and the weighted average is taken over the clipped samples.
This is therefore an annealed importance-sampling optimizer in the MPPI family, not the
path-integral control law with its optimality interpretation.

The random key is part of the controller state and comes from the controller stream of
the seed, so runs are reproducible and independent of the measurement and disturbance
streams.

Per-update diagnostics: cost of the final plan, cost_initial (warm-start plan), the
effective sample size 1 / sum w^2 and the normalization spread of the last round, and the
plan. sample_trace() returns the samples, costs, weights and predicted trajectories of
each round for one state; these are not stored during a simulation.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import base
from . import horizon as hz


def interpolation_matrix(N, knots):
    """Linear interpolation from `knots` noise points to N intervals; rows sum to 1."""
    interval_pos = np.arange(N, dtype=float)
    knot_pos = np.linspace(0.0, N - 1, knots) if knots > 1 else np.zeros(1)
    return jnp.asarray(np.stack([np.interp(interval_pos, knot_pos, np.eye(knots)[j])
                                 for j in range(knots)], axis=1))


def weights(S, temperature):
    """Median-normalized exponential weights; returns (w, spread).

    The spread has a floor (relative to |S_min|, plus an absolute one) so that equal
    costs give uniform weights instead of 0 / 0.
    """
    S_min = jnp.min(S)
    floor = jnp.finfo(S.dtype).eps * jnp.abs(S_min) + 1e-150
    spread = jnp.maximum(jnp.median(S) - S_min, floor)
    return jax.nn.softmax(-(S - S_min) / (temperature * spread)), spread


def sample_plans(spec, params, V, key, sigma):
    """K candidate plans, shape (K, N); row 0 is V itself."""
    N, K, knots, _, _ = spec
    white = sigma * jax.random.normal(key, (K, knots), dtype=V.dtype)
    eps = white @ interpolation_matrix(N, knots).T
    eps = eps.at[0].set(0.0)
    return jnp.clip(V + eps, 0.0, 1.0)


def iteration(spec, params, V, x0, d_prev, key, sigma):
    """One sampling round. Returns (new plan, info dict)."""
    Vs = sample_plans(spec, params, V, key, sigma)
    S = jax.vmap(hz.cost, in_axes=(None, None, 0, None))(params, x0, Vs, d_prev)
    S = jnp.where(jnp.isfinite(S), S, jnp.inf)
    w, spread = weights(S, params["temperature"])
    V_new = jnp.clip(w @ Vs, 0.0, 1.0)
    return V_new, {"samples": Vs, "costs": S, "weights": w, "spread": spread,
                   "ess": 1.0 / jnp.sum(w**2)}


def sigma_schedule(params, i, n_iter):
    ratio = params["final_sigma_fraction"] ** (1.0 / jnp.maximum(n_iter - 1, 1))
    return params["noise_sigma"] * ratio**i


def update(spec, params, t, y, state):
    N, K, knots, iterations, first_iterations = spec
    V_warm, key, d_prev, k = state
    n_iter = jnp.where(k == 0, first_iterations, iterations)

    def step(i, carry):
        V, key, _, _ = carry
        key, sub = jax.random.split(key)
        V, info = iteration(spec, params, V, y, d_prev, sub, sigma_schedule(params, i, n_iter))
        return V, key, info["ess"], info["spread"]

    zero = jnp.zeros((), dtype=V_warm.dtype)
    V, key, ess, spread = jax.lax.fori_loop(0, n_iter, step, (V_warm, key, zero, zero))
    V = jnp.where(jnp.all(jnp.isfinite(V)), V, V_warm)
    u_cmd = params["F_max"] * V[0]
    diag = {"cost": hz.cost(params, y, V, d_prev),
            "cost_initial": hz.cost(params, y, V_warm, d_prev),
            "ess": ess, "spread": spread, "plan": V}
    return u_cmd, (hz.shift_plan(V), key, V[0], k + 1), diag


def build(nominal, reference, *, update_interval_s, horizon_s, samples=256, noise_knots=None,
          iterations=8, first_iterations=40, noise_sigma=0.2, final_sigma_fraction=0.05,
          temperature=0.05, initial_duty=0.0, seed=0, **cost_settings):
    """Build the MPPI controller from the nominal model and the reference.

    update_interval_s    : replanning period T_c (the simulator holds the command).
    horizon_s            : prediction horizon; N = horizon_s / T_c intervals.
    samples              : sampled plans K per round, including the unperturbed plan.
    noise_knots          : noise points over the horizon (at most N); None = one per interval.
    iterations           : sampling rounds of a warm-started update.
    first_iterations     : rounds of the first (cold-started) update.
    noise_sigma          : initial sampling standard deviation of the duty cycle.
    final_sigma_fraction : sigma of the last round as a fraction of noise_sigma.
    temperature          : weighting temperature relative to S_median - S_min.
    initial_duty         : duty cycle of the cold-start plan.
    seed                 : seed of the sampling random stream.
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
    sigma0 = base.check_positive("noise_sigma", noise_sigma)
    sigma_end = base.check_positive("final_sigma_fraction", final_sigma_fraction)
    if sigma_end > 1.0:
        raise ValueError("final_sigma_fraction must be at most 1.")
    temperature = base.check_positive("temperature", temperature)
    d0 = base.check_nonnegative("initial_duty", initial_duty)
    if d0 > 1.0:
        raise ValueError("initial_duty must be at most 1.")
    seed = base.check_seed(seed)
    params, cost_resolved = hz.cost_params(nominal, reference, Tc, cost_settings)
    params.update(noise_sigma=jnp.asarray(sigma0), final_sigma_fraction=jnp.asarray(sigma_end),
                  temperature=jnp.asarray(temperature))

    def make_state(seed):
        # Explicit dtypes: a weakly typed initial state would retrace compiled updates.
        return (jnp.full((N,), d0, dtype=float), base.stream_key(seed, "controller"),
                jnp.zeros((), dtype=float), jnp.zeros((), dtype=jnp.int32))

    design = {
        "solver": "annealed MPPI, median-normalized temperature, clipped samples",
        "prediction_model": "nominal mass and F_max, no external force",
        "update_interval_s": Tc, "horizon_s": N * Tc, "horizon_steps": N, "samples": K,
        "noise_knots": knots, "iterations": iterations, "first_iterations": first_iterations,
        "noise_sigma": sigma0, "final_sigma_fraction": sigma_end, "temperature": temperature,
        "initial_duty": d0, "seed": seed, **cost_resolved,
    }
    return base.Controller("mppi", update, (N, K, knots, iterations, first_iterations), params,
                           make_state(seed), Tc, design, make_state=make_state, seed=seed)


def sample_trace(controller, y, state=None, iterations=None):
    """Analysis helper: run the sampling rounds of one update at measured state y and keep
    everything. Returns a list with one dict per round: sigma, plan (before the round),
    samples (K, N), costs (K,), weights (K,), ess, predicted_states (K, N, 2), and the
    final plan under the key "plan_after". Not used in the control loop.
    """
    spec, params = controller.spec, controller.params
    V, key, d_prev, _ = controller.init_state if state is None else state
    n = spec[4] if iterations is None else int(iterations)
    y = jnp.asarray(y, dtype=float)
    rounds = []
    for i in range(n):
        key, sub = jax.random.split(key)
        sigma = sigma_schedule(params, i, n)
        V_new, info = iteration(spec, params, V, y, d_prev, sub, sigma)
        states = jax.vmap(hz.predict, in_axes=(None, None, 0))(params, y, info["samples"])
        rounds.append({"sigma": float(sigma), "plan": V, "plan_after": V_new,
                       "predicted_states": states, **info})
        V = V_new
    return rounds
