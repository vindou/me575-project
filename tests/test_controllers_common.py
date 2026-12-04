"""Checks every registered controller must pass through the common interface."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import Reference, build_controller, make_plant, result_metrics, simulate
from cubesat_sim.controllers import CONTROLLERS, Controller
from cubesat_sim.results import to_jsonable
from helpers import CONTROLLERS as SETTINGS, interval_blocks, make_scenario

NAMES = sorted(CONTROLLERS)
PLANT = make_plant(11.0, 0.1)


def build(name, **overrides):
    return build_controller(name, PLANT, Reference(1.0, 0.0), {**SETTINGS[name], **overrides})


def test_registry():
    assert NAMES == ["lqr", "mpc", "mppi", "pid"]
    with pytest.raises(ValueError, match="unknown controller"):
        build_controller("bang", PLANT, (1.0, 0.0), {"update_interval_s": 0.5})


@pytest.mark.parametrize("name", NAMES)
def test_interface(name):
    c = build(name)
    assert isinstance(c, Controller) and c.name == name and c.interval_s == 0.5
    u, state = c(0.0, jnp.array([0.2, 0.01]), c.init_state)
    assert u.shape == () and u.dtype == jnp.float64 and bool(jnp.isfinite(u))
    # the state keeps its structure, shapes and dtypes (required by the scan and by jit caches)
    before = jax.tree_util.tree_structure(c.init_state)
    assert jax.tree_util.tree_structure(state) == before
    for a, b in zip(jax.tree_util.tree_leaves(c.init_state), jax.tree_util.tree_leaves(state)):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert getattr(a, "weak_type", False) is False
    # the design metadata is serializable
    import json
    json.dumps(to_jsonable(c.design))
    assert c.design["update_interval_s"] == 0.5
    # a reference given as a pair is accepted
    build_controller(name, PLANT, (1.0, 0.0), SETTINGS[name])


@pytest.mark.parametrize("name", NAMES)
def test_reset_and_determinism(name):
    c, twin = build(name), build(name)
    y = jnp.array([0.3, 0.005])
    s0 = c.reset()
    for a, b in zip(jax.tree_util.tree_leaves(s0), jax.tree_util.tree_leaves(c.init_state)):
        np.testing.assert_array_equal(jax.random.key_data(a) if jnp.issubdtype(a.dtype, jax.dtypes.prng_key) else a,
                                      jax.random.key_data(b) if jnp.issubdtype(b.dtype, jax.dtypes.prng_key) else b)
    u1, s1 = c(0.0, y, c.init_state)
    u2, _ = c(0.0, y, c.reset())                 # same state in, same command out
    u3, _ = twin(0.0, y, twin.init_state)        # identical configuration and seed
    assert float(u1) == float(u2) == float(u3)
    c(0.5, y, s1)                                # using a state does not change init_state
    u4, _ = c(0.0, y, c.init_state)
    assert float(u4) == float(u1)


@pytest.mark.parametrize("name", NAMES)
def test_jit_and_vmap(name):
    c = build(name)
    ys = jnp.array([[0.0, 0.0], [0.5, 0.02], [0.99, 0.0], [1.3, -0.01]])
    direct = [float(c(0.0, y, c.init_state)[0]) for y in ys]
    jitted = jax.jit(lambda y: c(0.0, y, c.init_state)[0])
    batched = jax.vmap(lambda y: c(0.0, y, c.init_state)[0])(ys)
    np.testing.assert_allclose([float(jitted(y)) for y in ys], direct, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(batched, direct, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_response_to_tracking_error(name):
    """Below the reference the controller thrusts, more when further away; above it, or
    when approaching too fast, it does not (the plant would clip a negative request)."""
    c = build(name)
    applied = lambda y: float(jnp.clip(c(0.0, jnp.array(y), c.init_state)[0], 0.0, 0.1))
    far, near = applied([0.0, 0.0]), applied([0.9, 0.0])
    assert far > 0.25 * 0.1 and far >= near > 0.0
    assert applied([2.0, 0.0]) <= 0.02 * 0.1
    assert applied([0.99, 0.05]) <= 0.02 * 0.1


@pytest.mark.parametrize("name", ["pid", "lqr", "mpc"])
def test_zero_input_at_the_reference_without_disturbance(name):
    """At the reference, at rest, the deterministic controllers request (almost) no thrust."""
    c = build(name, first_iterations=200) if name == "mpc" else build(name)
    u, _ = c(0.0, jnp.array([1.0, 0.0]), c.init_state)
    assert abs(float(u)) <= (1e-4 * 0.1 if name == "mpc" else 1e-15)
    sc = make_scenario(disturbance=None, initial_state={"position_m": 1.0, "velocity_m_s": 0.0})
    r = simulate(sc, sc.controller(name, **({"first_iterations": 200} if name == "mpc" else {})))
    assert np.max(np.abs(r["p"] - 1.0)) < 1e-4 and np.max(r["F_applied"]) <= 1e-4 * 0.1


def test_mppi_at_the_reference_without_disturbance():
    """MPPI's samples are clipped at zero thrust, so its average is biased upward; the
    thrust at the reference is small and nonnegative, not zero."""
    sc = make_scenario(disturbance=None, initial_state={"position_m": 1.0, "velocity_m_s": 0.0})
    r = simulate(sc, sc.controller("mppi"))
    assert np.all(r["F_applied"] >= 0.0) and np.mean(r["duty"]) < 0.02
    assert 0.0 <= r["p"][-1] - 1.0 < 0.05                # drifts forward; it cannot come back


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("interval", [0.25, 1.0])
def test_closed_loop_schedule_and_limits(name, interval):
    sc = make_scenario()
    c = sc.controller(name, update_interval_s=interval)
    r = simulate(sc, c)
    hold = int(round(interval / sc.dt))
    blocks = interval_blocks(r["u_cmd"], hold)
    np.testing.assert_array_equal(blocks, np.repeat(blocks[:, :1], hold, axis=1))
    assert r.meta["controller"]["evaluations"] == sc.steps // hold
    m = result_metrics(r)
    assert m["finite"] and m["constraints_ok"]
    assert r["duty"].min() >= 0.0 and r["duty"].max() <= 1.0
    np.testing.assert_allclose(r["F_applied"], np.clip(r["u_cmd"], 0.0, 0.1), atol=1e-15)
    assert 0.1 < r["p"][-1] < 1.2 and r["v"][-1] > 0.0     # on its way to the reference


@pytest.mark.parametrize("name", NAMES)
def test_runs_are_reproducible_and_independent(name):
    sc = make_scenario()
    c = sc.controller(name)
    a = simulate(sc, c)
    other = simulate(make_scenario(initial_state={"position_m": 0.5, "velocity_m_s": 0.0}),
                     sc.controller(name))                # a different run in between
    b = simulate(sc, c)
    np.testing.assert_array_equal(a["u_cmd"], b["u_cmd"])
    np.testing.assert_array_equal(a["p"], b["p"])
    assert not np.array_equal(a["p"], other["p"])


@pytest.mark.parametrize("name", NAMES)
def test_controller_uses_the_nominal_model_only(name):
    """Changing the true plant or the disturbance does not change the built controller."""
    base = make_scenario().controller(name)
    varied = make_scenario(true_plant={"mass_kg": 20.0, "F_max_N": 0.05, "effectiveness": 0.7},
                           disturbance={"components": [{"type": "constant", "force_N": -0.05}]}
                           ).controller(name)
    for a, b in zip(jax.tree_util.tree_leaves(base.params), jax.tree_util.tree_leaves(varied.params)):
        np.testing.assert_array_equal(a, b)
    redesigned = make_scenario(nominal_plant={"mass_kg": 20.0, "F_max_N": 0.1}).controller(name)
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(base.params),
                                                        jax.tree_util.tree_leaves(redesigned.params)))


@pytest.mark.slow
@pytest.mark.parametrize("name", NAMES)
def test_tuned_controllers_on_the_nominal_scenario(nominal, name):
    """The tuned designs: bounded, within limits, close to the reference at the end, and
    holding against the disturbance with the equilibrium thrust. Performance objectives
    (settling time, overshoot) are reported by experiments/nominal.py, not asserted here."""
    r = simulate(nominal, nominal.controller(name))
    m = result_metrics(r)
    assert m["finite"] and m["constraints_ok"]
    assert abs(m["ss_mean_error_m"]) < 0.15 and m["ss_rms_velocity_m_s"] < 2e-3
    assert m["peak_abs_error_m"] <= 1.0 + 1e-9 or m["overshoot_fraction"] < 0.5
    window = r["t"][:-1] >= 240.0
    assert np.mean(r["F_applied"][window]) == pytest.approx(0.01, rel=0.05)
    # momentum balance: impulse = -F_d T + m (v_T - v_0)
    assert m["impulse_N_s"] == pytest.approx(0.01 * 300.0 + 11.0 * r["v"][-1], rel=1e-9)
