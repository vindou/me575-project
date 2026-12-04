"""MPPI: sampling, weighting, annealing, warm start, seeds, closed-loop statistics."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import Reference, build_controller, make_plant, result_metrics, simulate
from cubesat_sim.controllers import horizon as hz
from cubesat_sim.controllers import mpc, mppi
from helpers import CONTROLLERS, make_scenario

PLANT = make_plant(11.0, 0.1)


def build(seed=0, **settings):
    return build_controller("mppi", PLANT, Reference(1.0, 0.0),
                            {**CONTROLLERS["mppi"], **settings}, seed=seed)


def test_sampling_dimensions_nominal_sample_and_clipping():
    c = build(samples=200, horizon_s=10.0, noise_sigma=0.4)
    V = jnp.full((20,), 0.1)
    Vs = mppi.sample_plans(c.spec, c.params, V, jax.random.key(1), 0.4)
    assert Vs.shape == (200, 20)
    np.testing.assert_array_equal(Vs[0], V)                       # unperturbed plan included
    assert float(Vs.min()) == 0.0 and float(Vs.max()) == 1.0      # clipped to the actuator range
    assert float(jnp.mean(Vs == 0.0)) > 0.2                       # many samples at zero thrust
    # perturbations before clipping are N(0, sigma^2), independent per interval
    mid = mppi.sample_plans(c.spec, c.params, jnp.full((20,), 0.5), jax.random.key(2), 0.05)[1:]
    eps = np.asarray(mid) - 0.5
    assert abs(eps.mean()) < 5 * 0.05 / np.sqrt(eps.size)
    assert eps.std() == pytest.approx(0.05, rel=0.05)
    assert abs(np.corrcoef(eps[:, 0], eps[:, 1])[0, 1]) < 0.25


def test_noise_knots_interpolate_the_perturbations():
    M = np.asarray(mppi.interpolation_matrix(20, 5))
    assert M.shape == (20, 5)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    np.testing.assert_allclose(M[0], [1, 0, 0, 0, 0])
    np.testing.assert_allclose(M[-1], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(mppi.interpolation_matrix(20, 20), np.eye(20))
    c = build(noise_knots=3, horizon_s=10.0)
    eps = np.asarray(mppi.sample_plans(c.spec, c.params, jnp.full((20,), 0.5),
                                       jax.random.key(0), 0.01))[1:] - 0.5
    np.testing.assert_allclose(np.diff(eps[:, :10], n=2, axis=1), 0.0, atol=1e-12)  # piecewise linear


def test_rollout_costs_match_the_shared_cost():
    c = build()
    y, V = jnp.array([0.4, 0.01]), jnp.full((20,), 0.3)
    _, info = mppi.iteration(c.spec, c.params, V, y, 0.0, jax.random.key(3), 0.2)
    for j in (0, 7, 63):
        assert float(info["costs"][j]) == pytest.approx(
            float(hz.cost(c.params, y, info["samples"][j], 0.0)), rel=1e-12)
    # MPC and MPPI share the cost function: equal settings give equal costs
    m = build_controller("mpc", PLANT, Reference(1.0, 0.0), CONTROLLERS["mpc"])
    assert float(hz.cost(m.params, y, V, 0.0)) == pytest.approx(float(hz.cost(c.params, y, V, 0.0)))


def test_weights():
    S = jnp.array([3.0, 1.0, 2.0, 5.0, 9.0])
    w, spread = mppi.weights(S, 0.5)
    assert float(spread) == pytest.approx(2.0)                    # median 3 - min 1
    expected = np.exp(-(np.asarray(S) - 1.0) / (0.5 * 2.0))
    np.testing.assert_allclose(w, expected / expected.sum(), rtol=1e-12)
    assert float(w.sum()) == pytest.approx(1.0) and int(jnp.argmax(w)) == 1
    # invariant to the scale and offset of the costs
    w2, _ = mppi.weights(1e6 * S + 1e9, 0.5)
    np.testing.assert_allclose(w2, w, rtol=1e-6)
    # low temperature concentrates on the best sample, high temperature flattens
    assert float(mppi.weights(S, 1e-3)[0][1]) == pytest.approx(1.0)
    assert float(mppi.weights(S, 1e3)[0].max()) < 0.21


@pytest.mark.parametrize("S", [[1e-300, 1e-300, 1e-300], [5.0, 5.0, 5.0], [1e300, 1.0, 2.0],
                               [0.0, 1e-320, 1e-310], [1.0, np.inf, 2.0, 3.0]])
def test_weights_are_numerically_stable(S):
    w, _ = mppi.weights(jnp.array(S), 0.05)
    assert bool(jnp.all(jnp.isfinite(w))) and float(w.sum()) == pytest.approx(1.0)
    assert float(w[np.argmax(S)]) <= float(w[np.argmin(S)])


def test_annealing_schedule():
    c = build(noise_sigma=0.3, final_sigma_fraction=0.1)
    sig = [float(mppi.sigma_schedule(c.params, i, 5)) for i in range(5)]
    assert sig[0] == pytest.approx(0.3) and sig[-1] == pytest.approx(0.03)
    np.testing.assert_allclose(np.diff(np.log(sig)), np.log(0.1) / 4)          # geometric
    assert float(mppi.sigma_schedule(c.params, 0, 1)) == pytest.approx(0.3)    # single round
    rounds = mppi.sample_trace(c, [0.2, 0.0], iterations=6)
    assert [r["sigma"] for r in rounds] == pytest.approx([0.3 * 0.1 ** (i / 5) for i in range(6)])
    spread = [float(np.std(np.asarray(r["samples"][1:]) - np.asarray(r["plan"]))) for r in rounds]
    assert spread[-1] < 0.5 * spread[0]


def test_sample_trace_contents_and_improvement():
    c = build(samples=128)
    rounds = mppi.sample_trace(c, [0.0, 0.0], iterations=10)
    first = rounds[0]
    assert first["samples"].shape == (128, 20) and first["costs"].shape == (128,)
    assert first["weights"].shape == (128,) and first["predicted_states"].shape == (128, 20, 2)
    np.testing.assert_array_equal(first["samples"][0], first["plan"])
    np.testing.assert_allclose(first["predicted_states"][5],
                               hz.predict(c.params, jnp.zeros(2), first["samples"][5]))
    assert 1.0 <= float(first["ess"]) <= 128.0
    cost = [float(hz.cost(c.params, jnp.zeros(2), r["plan_after"], 0.0)) for r in rounds]
    start = float(hz.cost(c.params, jnp.zeros(2), rounds[0]["plan"], 0.0))
    assert cost[-1] < 0.9 * start
    # with enough rounds the plan approaches the exact optimum of the shared problem
    reference = build_controller("mpc", PLANT, Reference(1.0, 0.0), CONTROLLERS["mpc"])
    _, best = mpc.reference_solution(reference, [0.0, 0.0])
    assert best <= cost[-1] < 1.1 * best


def test_update_applies_first_action_and_shifts_the_warm_start():
    c = build()
    y = jnp.array([0.3, 0.0])
    u, (V_next, key, d_prev, k), diag = c.update(c.spec, c.params, 0.0, y, c.init_state)
    plan = np.asarray(diag["plan"])
    assert float(u) == pytest.approx(0.1 * plan[0]) and float(d_prev) == pytest.approx(plan[0])
    np.testing.assert_array_equal(V_next, np.r_[plan[1:], plan[-1]])
    assert plan.min() >= 0.0 and plan.max() <= 1.0 and int(k) == 1
    assert float(diag["cost"]) < float(diag["cost_initial"])
    assert not np.array_equal(jax.random.key_data(key), jax.random.key_data(c.init_state[1]))
    # iteration budgets: the cold start runs more rounds, so it draws from a later key state
    many = build(first_iterations=25)
    assert not np.array_equal(
        jax.random.key_data(many.update(many.spec, many.params, 0.0, y, many.init_state)[1][1]),
        jax.random.key_data(key))


def test_seed_reproducibility_and_reset():
    sc = make_scenario()
    a = simulate(sc, sc.controller("mppi"))
    b = simulate(sc, sc.controller("mppi"))
    np.testing.assert_array_equal(a["u_cmd"], b["u_cmd"])
    other = dataclasses.replace(sc, seeds={**sc.seeds, "controller": 4})
    d = simulate(other, other.controller("mppi"))
    assert not np.array_equal(a["u_cmd"], d["u_cmd"])
    assert d.meta["controller"]["seed"] == 4 and d.meta["controller"]["design"]["seed"] == 4
    # reset(seed) gives the state of a controller built with that seed
    c = sc.controller("mppi")
    e = simulate(sc, c, controller_state=c.reset(4))
    np.testing.assert_array_equal(e["u_cmd"], d["u_cmd"])
    np.testing.assert_array_equal(jax.random.key_data(c.reset()[1]), jax.random.key_data(c.init_state[1]))


def test_closed_loop_diagnostics_and_limits():
    sc = make_scenario()
    r = simulate(sc, sc.controller("mppi"))
    d = r.diagnostics
    assert set(d) == {"cost", "cost_initial", "ess", "spread", "plan"}       # no samples stored
    assert d["plan"].shape == (40, 20)
    assert np.all(d["ess"] >= 1.0) and np.all(d["ess"] <= 64.0) and np.all(np.isfinite(d["cost"]))
    assert r["u_cmd"].min() >= 0.0 and r["u_cmd"].max() <= 0.1
    np.testing.assert_allclose(r["u_cmd"][::10], 0.1 * d["plan"][:, 0], atol=1e-15)


@pytest.mark.slow
def test_performance_across_seeds():
    """20 seeds of the tuned design on the nominal scenario. The outcome varies with the
    seed, so the assertions are on the ensemble: every run is bounded and within limits,
    the mean hold thrust balances the disturbance, and the spread of the final position is
    small compared with the step."""
    from cubesat_sim import load_scenario
    sc = load_scenario("config/scenarios/nominal_matched.yaml")
    finals, means, variation = [], [], []
    for seed in range(20):
        variant = dataclasses.replace(sc, seeds={**sc.seeds, "controller": seed})
        r = simulate(variant, variant.controller("mppi"))
        m = result_metrics(r)
        assert m["finite"] and m["constraints_ok"] and m["peak_abs_error_m"] <= 1.0 + 1e-9
        finals.append(m["ss_mean_error_m"])
        means.append(np.mean(r["F_applied"][-1200:]))
        variation.append(m["control_variation_N"])
    finals = np.array(finals)
    assert np.all(np.abs(finals) < 0.2) and np.std(finals) < 0.05
    assert np.mean(means) == pytest.approx(0.01, rel=0.05)
    assert len(set(np.round(variation, 6))) == 20                # the seeds really differ


@pytest.mark.parametrize("settings, message", [
    (dict(samples=1), "at least 2"),
    (dict(noise_knots=21), "at most the number of horizon steps"),
    (dict(noise_sigma=0.0), "positive"),
    (dict(final_sigma_fraction=2.0), "at most 1"),
    (dict(temperature=-1.0), "positive"),
    (dict(horizon_s=10.3), "whole multiple"),
    (dict(iterations=0), "positive integer"),
    (dict(q_position=-1.0), "nonnegative"),
])
def test_rejects_bad_parameters(settings, message):
    with pytest.raises(ValueError, match=message):
        build(**settings)


def test_rejects_bad_seed():
    with pytest.raises(ValueError, match="seed must be a nonnegative integer"):
        build(seed=1.5)
