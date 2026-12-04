"""MPC: prediction model, cost, parameterization, gradients, solver, warm start, schedule."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import Reference, build_controller, make_plant, result_metrics, simulate
from cubesat_sim import thruster1d as th
from cubesat_sim.controllers import horizon as hz
from cubesat_sim.controllers import mpc
from helpers import CONTROLLERS, make_scenario

PLANT = make_plant(11.0, 0.1)


def build(**settings):
    return build_controller("mpc", PLANT, Reference(1.0, 0.0), {**CONTROLLERS["mpc"], **settings})


def test_prediction_matches_the_plant_without_disturbance():
    c = build(horizon_s=5.0)
    D = jnp.array([1.0, 0.3, 0.0, 0.0, 0.7, 0.2, 0.0, 1.0, 0.5, 0.1])
    x0 = jnp.array([0.2, 0.01])
    X = hz.predict(c.params, x0, D)
    assert X.shape == (10, 2)
    x, expected = x0, []
    for d in D:                                   # 10 plant steps of 0.05 s per interval
        for _ in range(10):
            x = th.rk4_step(x, 0.1 * d, 0.0, 0.05, PLANT)
        expected.append(x)
    np.testing.assert_allclose(X, expected, rtol=1e-12, atol=1e-14)
    # horizon indexing: row k is the state after k + 1 intervals; zero plan = pure coast
    coast = hz.predict(c.params, x0, jnp.zeros(10))
    np.testing.assert_allclose(coast[:, 0], 0.2 + 0.01 * 0.5 * np.arange(1, 11), rtol=1e-13)
    np.testing.assert_allclose(coast[:, 1], 0.01)


def test_prediction_model_has_no_disturbance_and_uses_nominal_parameters():
    sc = make_scenario(true_plant={"mass_kg": 20.0, "F_max_N": 0.2},
                       disturbance={"components": [{"type": "constant", "force_N": -0.05}]})
    c = sc.controller("mpc")
    assert float(c.params["mass"]) == 11.0 and float(c.params["F_max"]) == 0.1
    assert c.design["prediction_model"] == "nominal mass and F_max, no external force"
    assert set(c.params) == {"mass", "F_max", "Tc", "x_ref", "q_position", "q_velocity",
                             "r_control", "r_control_rate", "q_terminal_position",
                             "q_terminal_velocity", "position_scale_m", "velocity_scale_m_s",
                             "squash_margin", "z_limit", "gradient_tolerance"}


def test_stage_and_terminal_cost_by_hand():
    c = build(horizon_s=1.5, q_position=2.0, q_velocity=3.0, r_control=0.5, r_control_rate=0.25,
              q_terminal_position=7.0, q_terminal_velocity=11.0, position_scale_m=0.5,
              velocity_scale_m_s=0.01)
    D, x0, d_prev = jnp.array([1.0, 0.4, 0.0]), jnp.array([0.9, 0.002]), 0.6
    X = np.asarray(hz.predict(c.params, x0, D))
    ep, ev = (X[:, 0] - 1.0) / 0.5, X[:, 1] / 0.01
    T = 0.5
    stage = T * np.sum(2.0 * ep[:2] ** 2 + 3.0 * ev[:2] ** 2)
    effort = T * 0.5 * (1.0 + 0.16 + 0.0)
    rate = T * 0.25 * ((1.0 - 0.6) ** 2 + 0.6**2 + 0.4**2)
    terminal = 7.0 * ep[2] ** 2 + 11.0 * ev[2] ** 2
    np.testing.assert_allclose(hz.cost_terms(c.params, x0, D, d_prev),
                               [stage, effort, rate, terminal], rtol=1e-12)
    assert float(hz.cost(c.params, x0, D, d_prev)) == pytest.approx(stage + effort + rate + terminal)
    # the input cost is not centred on a hold thrust: zero thrust has zero input cost
    assert float(hz.cost_terms(c.params, x0, jnp.zeros(3), 0.0)[1]) == 0.0


@pytest.mark.parametrize("eps", [0.0, 0.02, 0.1])
def test_bounded_parameterization(eps):
    z = jnp.linspace(-30.0, 30.0, 2001)
    d = mpc.duty(z, eps)
    assert float(d.min()) >= 0.0 and float(d.max()) <= 1.0
    assert np.all(np.diff(d) >= -1e-15) and float(mpc.duty(0.0, eps)) == pytest.approx(0.5)
    c = build(squash_margin=eps)
    z_limit = c.design["z_limit"]
    if eps > 0.0:
        z_edge = np.arctanh(1.0 / (1.0 + 2.0 * eps))
        assert float(mpc.duty(-z_edge - 1e-9, eps)) == 0.0 and float(mpc.duty(z_edge + 1e-9, eps)) == 1.0
        assert 0.0 < float(mpc.duty(-z_edge + 1e-3, eps)) < 1e-2          # limits reached exactly
        assert z_limit < z_edge
    else:
        assert float(mpc.duty(-3.0, 0.0)) > 0.0 and z_limit == 3.0        # zero only as z -> -inf
    # warm starts keep a usable gradient at the limit
    slope = jax.grad(lambda z: mpc.duty(z, eps))
    assert float(slope(z_limit)) > 1e-3 and float(slope(-z_limit)) > 1e-3
    # inverse
    for target in (0.0, 0.1, 0.5, 1.0):
        back = float(mpc.duty(mpc.duty_inverse(jnp.asarray(target), eps, z_limit), eps))
        assert back == pytest.approx(target, abs=0.01)
    u_max = 0.1 * float(mpc.duty(1e6, eps))
    assert u_max == 0.1


def test_gradient_matches_finite_differences():
    c = build(horizon_s=3.0, r_control_rate=0.1)
    x0, d_prev = jnp.array([0.6, 0.01]), 0.2
    f = lambda Z: hz.cost(c.params, x0, mpc.duty(Z, c.params["squash_margin"]), d_prev)
    Z = jnp.array([0.4, -0.3, 1.1, -1.0, 0.05, 0.7])       # all inside the unsaturated range
    g = np.asarray(jax.grad(f)(Z))
    h = 1e-6
    fd = [(float(f(Z.at[i].add(h))) - float(f(Z.at[i].add(-h)))) / (2 * h) for i in range(6)]
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-9)
    assert np.all(np.abs(g) > 1e-8)


@pytest.mark.parametrize("y, d_prev", [([0.0, 0.0], 0.0), ([0.9, 0.02], 0.0), ([0.99, 0.0], 0.1),
                                       ([1.0, 0.01], 0.3), ([0.5, 0.03], 1.0)])
@pytest.mark.parametrize("rate", [0.0, 0.05])
def test_solver_reaches_the_exact_optimum(y, d_prev, rate):
    """The problem is a box-constrained linear least-squares problem; L-BFGS on the
    squashed variables reaches the optimum found by scipy.optimize.lsq_linear."""
    c = build(r_control_rate=rate)
    plan_ref, cost_ref = mpc.reference_solution(c, y, d_prev)
    assert float(hz.cost(c.params, jnp.array(y), jnp.asarray(plan_ref), d_prev)) == pytest.approx(cost_ref, rel=1e-9)
    state = (c.init_state[0], jnp.asarray(d_prev), c.init_state[2])
    trace = mpc.solve_trace(c, y, state=state, iterations=400)
    assert trace["cost"][-1] <= cost_ref * (1 + 1e-5) + 1e-12
    assert trace["cost"][-1] >= cost_ref * (1 - 1e-9) - 1e-15            # cannot beat the optimum
    np.testing.assert_allclose(trace["plan"][0], plan_ref[0], atol=2e-3)
    assert np.all(np.diff(trace["cost"]) <= 1e-12)                       # monotone descent
    assert trace["predicted_states"].shape == (20, 2)


def test_iteration_budgets_first_versus_later_updates():
    c = build(iterations=3, first_iterations=17)
    y = jnp.array([0.5, 0.0])
    _, state, diag = c.update(c.spec, c.params, 0.0, y, c.init_state)
    assert int(diag["iterations"]) == 17 and int(state[2]) == 1
    _, state, diag = c.update(c.spec, c.params, 0.5, y, state)
    assert int(diag["iterations"]) == 3 and int(state[2]) == 2
    # a gradient tolerance stops an update early
    loose = build(iterations=3, first_iterations=200, gradient_tolerance=1e-3)
    assert int(loose.update(loose.spec, loose.params, 0.0, y, loose.init_state)[2]["iterations"]) < 200


def test_update_applies_first_action_and_shifts_the_warm_start():
    c = build(horizon_s=5.0)
    y = jnp.array([0.3, 0.0])
    u, (Z_next, d_prev, k), diag = c.update(c.spec, c.params, 0.0, y, c.init_state)
    plan = np.asarray(diag["plan"])
    assert float(u) == pytest.approx(0.1 * plan[0]) and float(d_prev) == pytest.approx(plan[0])
    assert plan.shape == (10,) and 0.0 <= plan.min() and plan.max() <= 1.0
    eps, z_limit = c.params["squash_margin"], c.design["z_limit"]
    warm = np.asarray(mpc.duty(Z_next, eps))
    assert np.all(np.abs(np.asarray(Z_next)) <= z_limit + 1e-12)
    # shifted by one interval, last one repeated (up to the warm-start clip near the limits)
    lo, hi = float(mpc.duty(-z_limit, eps)), float(mpc.duty(z_limit, eps))
    np.testing.assert_allclose(warm, np.clip(np.r_[plan[1:], plan[-1]], lo, hi), atol=1e-12)
    assert float(diag["cost"]) <= float(diag["cost_initial"]) and int(diag["status"]) == 0
    np.testing.assert_array_equal(hz.shift_plan(jnp.arange(4.0)), [1.0, 2.0, 3.0, 3.0])


def test_non_finite_measurement_is_handled():
    """A NaN measurement makes the cost non-finite: the update keeps the warm-start plan,
    flags the failure and still returns a finite command inside the limits."""
    c = build()
    y = jnp.array([0.4, 0.0])
    _, state, _ = c.update(c.spec, c.params, 0.0, y, c.init_state)
    u, bad_state, diag = c.update(c.spec, c.params, 0.5, jnp.array([jnp.nan, 0.0]), state)
    assert int(diag["status"]) == 1 and mpc.STATUS[1].startswith("non-finite")
    assert bool(jnp.isfinite(u)) and 0.0 <= float(u) <= 0.1
    assert bool(jnp.all(jnp.isfinite(bad_state[0])))
    eps = c.params["squash_margin"]
    assert float(u) == pytest.approx(0.1 * float(mpc.duty(state[0][0], eps)))
    # the next update with a valid measurement works again
    u, _, diag = c.update(c.spec, c.params, 1.0, y, bad_state)
    assert int(diag["status"]) == 0 and bool(jnp.isfinite(u))


def test_closed_loop_diagnostics_and_limits():
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 40.0})
    r = simulate(sc, sc.controller("mpc"))
    d = r.diagnostics
    assert d["plan"].shape == (80, 20) and d["cost"].shape == (80,)
    # the budget is 30 for the first update and 8 afterwards; an update stops earlier only
    # when its gradient is exactly zero (every interval at a limit)
    assert d["iterations"][0] <= 30 and np.all(d["iterations"][1:] <= 8)
    assert np.median(d["iterations"][1:]) == 8
    assert np.all(d["status"] == 0) and np.all(d["cost"] <= d["cost_initial"] + 1e-12)
    np.testing.assert_allclose(r["u_cmd"][::10], 0.1 * d["plan"][:, 0], atol=1e-15)
    assert r["u_cmd"].min() >= 0.0 and r["u_cmd"].max() <= 0.1          # bounded by construction
    assert np.any(r["u_cmd"] == 0.1) and result_metrics(r)["constraints_ok"]


@pytest.mark.slow
def test_holds_short_of_the_reference_under_the_unknown_force():
    """The disturbance-free model cannot predict the hold thrust: the loop settles where the
    first planned thrust at rest equals -F_d, which is short of the reference."""
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 300.0})
    c = sc.controller("mpc", iterations=20)
    r = simulate(sc, c)
    offset = 1.0 - r["p"][-1]
    assert 0.002 < offset < 0.2 and abs(r["v"][-1]) < 2e-4
    assert np.mean(r["F_applied"][-200:]) == pytest.approx(0.01, rel=0.02)
    # the controller's own optimum at the resting state requests the hold thrust
    plan, _ = mpc.reference_solution(c, [r["p"][-1], 0.0], d_prev=0.1)
    assert 0.1 * plan[0] == pytest.approx(0.01, rel=0.1)


@pytest.mark.slow
def test_short_horizon_without_any_braking_force_overshoots_for_good():
    """F_d = 0 and a 10 s horizon: the plan accelerates because no overshoot is visible
    inside the horizon, and afterwards neither the model nor the plant can brake."""
    free = make_scenario(disturbance=None, simulation={"dt_s": 0.05, "duration_s": 300.0})
    r = simulate(free, free.controller("mpc", iterations=20))
    assert r["p"][-1] > 2.0 and r["v"][-1] > 0.0
    assert np.all(r["F_applied"][r["p"][:-1] > 1.01] < 1e-4)           # it stops thrusting


@pytest.mark.parametrize("settings, message", [
    (dict(horizon_s=10.2), "whole multiple"),
    (dict(horizon_s=0.5), "at least 2"),
    (dict(iterations=0), "positive integer"),
    (dict(first_iterations=2.5), "positive integer"),
    (dict(iterations=True), "positive integer"),
    (dict(r_control=-1.0), "nonnegative"),
    (dict(position_scale_m=0.0), "positive"),
    (dict(squash_margin=0.7), "at most 0.5"),
    (dict(initial_duty=1.5), "at most 1"),
    (dict(w_torque=1.0), "unknown cost settings: w_torque"),
])
def test_rejects_bad_parameters(settings, message):
    with pytest.raises(ValueError, match=message):
        build(**settings)
