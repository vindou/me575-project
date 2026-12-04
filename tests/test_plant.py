"""Physical plant: derivatives, limits, closed-form motion, equilibrium analysis."""
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import make_plant, simulate
from cubesat_sim import thruster1d as th
from cubesat_sim.sim import rollout
from cubesat_sim import disturbances as dist, measurements as meas
from helpers import constant_controller, make_scenario

PLANT = make_plant(11.0, 0.1)


def test_state_derivative():
    x = jnp.array([0.3, -0.02])
    np.testing.assert_allclose(th.state_derivative(x, 0.04, -0.01, PLANT),
                               [-0.02, (0.04 - 0.01) / 11.0], rtol=1e-15)
    # the command is limited inside the plant: above F_max and below zero
    np.testing.assert_allclose(th.state_derivative(x, 5.0, 0.0, PLANT), [-0.02, 0.1 / 11.0])
    np.testing.assert_allclose(th.state_derivative(x, -5.0, 0.0, PLANT), [-0.02, 0.0])


@pytest.mark.parametrize("u, duty", [(-1.0, 0.0), (0.0, 0.0), (0.025, 0.25), (0.1, 1.0),
                                     (7.0, 1.0)])
def test_duty_cycle_and_force_limits(u, duty):
    assert float(th.duty_cycle(u, PLANT)) == pytest.approx(duty)
    assert float(th.applied_force(u, PLANT)) == pytest.approx(duty * 0.1)


def test_effectiveness_scales_force_but_not_the_saturation_point():
    weak = make_plant(11.0, 0.1, effectiveness=0.8)
    assert float(th.applied_force(0.05, weak)) == pytest.approx(0.04)
    assert float(th.duty_cycle(0.1, weak)) == 1.0 and float(th.duty_cycle(0.099, weak)) < 1.0
    # a smaller F_max moves the saturation point instead
    small = make_plant(11.0, 0.05)
    assert float(th.applied_force(0.04, small)) == pytest.approx(0.04)
    assert float(th.applied_force(0.08, small)) == pytest.approx(0.05)


@pytest.mark.parametrize("u, F_d, x0", [(1e3, -0.012, (0.7, -0.03)), (0.03, -0.01, (0.0, 0.0)),
                                        (0.0, -0.01, (2.0, 0.05)), (-1.0, 0.004, (0.0, 0.0))])
def test_constant_forces_match_closed_form(u, F_d, x0):
    """p(t) = p0 + v0 t + (F + F_d) t^2 / (2 m), v(t) = v0 + (F + F_d) t / m."""
    sc = make_scenario(initial_state={"position_m": x0[0], "velocity_m_s": x0[1]},
                       simulation={"dt_s": 0.05, "duration_s": 120.0},
                       disturbance={"components": [{"type": "constant", "force_N": F_d}]})
    r = simulate(sc, constant_controller(u))
    a = (float(np.clip(u, 0.0, 0.1)) + F_d) / 11.0
    t = r["t"]
    np.testing.assert_allclose(r["p"], x0[0] + x0[1] * t + 0.5 * a * t**2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r["v"], x0[1] + a * t, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(r["F_applied"], np.clip(u, 0.0, 0.1))
    np.testing.assert_allclose(r["F_dist"], F_d)


def test_rk4_matches_exact_zero_order_hold_step():
    x = jnp.array([0.2, 0.01])
    exact = th.zoh_step(x, 0.07 - 0.01, PLANT.mass, 0.5)
    np.testing.assert_allclose(th.rk4_step(x, 0.07, -0.01, 0.5, PLANT), exact, rtol=1e-14)
    Ad, Bd = th.zoh_matrices(PLANT.mass, 0.5)
    np.testing.assert_allclose(Ad @ x + Bd[:, 0] * 0.07, th.zoh_step(x, 0.07, PLANT.mass, 0.5),
                               rtol=1e-14)


def test_step_size_does_not_change_piecewise_constant_motion():
    """Halving the plant step gives the same states at the common times."""
    def run(dt):
        sc = make_scenario(simulation={"dt_s": dt, "duration_s": 10.0})
        return simulate(sc, constant_controller(0.06, interval_s=0.5))
    a, b = run(0.05), run(0.025)
    np.testing.assert_allclose(a["p"], b["p"][::2], rtol=1e-12, atol=1e-14)


def test_linear_model_matrices():
    A, B = th.continuous_matrices(11.0)
    np.testing.assert_array_equal(A, [[0.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(B, [[0.0], [1.0 / 11.0]])
    Ad, Bd = th.zoh_matrices(11.0, 0.5)
    np.testing.assert_allclose(Ad, [[1.0, 0.5], [0.0, 1.0]])
    np.testing.assert_allclose(Bd, [[0.25 / 22.0], [0.5 / 11.0]])
    # against the matrix exponential of the augmented system
    import scipy.linalg
    M = np.zeros((3, 3)); M[:2, :2] = A; M[:2, 2:] = B
    E = scipy.linalg.expm(0.5 * M)
    np.testing.assert_allclose(Ad, E[:2, :2], atol=1e-15)
    np.testing.assert_allclose(Bd, E[:2, 2:], atol=1e-15)


def test_equilibrium_conditions():
    eq = th.equilibrium(PLANT, -0.01)
    assert eq["F_eq_N"] == pytest.approx(0.01) and eq["duty_eq"] == pytest.approx(0.1)
    assert eq["feasible"] and eq["interior"]
    assert th.equilibrium(PLANT, 0.0)["feasible"] and not th.equilibrium(PLANT, 0.0)["interior"]
    assert th.equilibrium(PLANT, -0.1)["feasible"] and not th.equilibrium(PLANT, -0.1)["interior"]
    assert not th.equilibrium(PLANT, 0.002)["feasible"]       # would need negative thrust
    assert not th.equilibrium(PLANT, -0.12)["feasible"]       # beyond F_max
    # with reduced effectiveness a larger command is needed for the same thrust
    assert th.equilibrium(make_plant(11.0, 0.1, 0.5), -0.01)["u_eq_N"] == pytest.approx(0.02)


def test_equilibrium_thrust_holds_the_state():
    sc = make_scenario(initial_state={"position_m": 0.4, "velocity_m_s": 0.0})
    r = simulate(sc, constant_controller(th.equilibrium(PLANT, -0.01)["u_eq_N"]))
    np.testing.assert_allclose(r["p"], 0.4, atol=1e-13)
    np.testing.assert_allclose(r["v"], 0.0, atol=1e-14)


def test_acceleration_authority_and_minimum_time():
    a = th.acceleration_authority(PLANT, -0.01)
    assert a["a_forward_m_s2"] == pytest.approx(0.09 / 11.0)
    assert a["a_brake_m_s2"] == pytest.approx(0.01 / 11.0)
    assert a["asymmetry"] == pytest.approx(9.0)
    assert th.stopping_distance(0.03, PLANT, -0.01) == pytest.approx(0.03**2 * 11.0 / 0.02)
    assert th.stopping_distance(0.03, PLANT, 0.0) == math.inf
    mt = th.minimum_time_maneuver(1.0, PLANT, -0.01)
    # exact propagation of full thrust, then coasting: ends at the target, at rest
    x = th.zoh_step(jnp.zeros(2), 0.1 - 0.01, PLANT.mass, mt["t_switch_s"])
    assert float(x[1]) == pytest.approx(mt["v_peak_m_s"], rel=1e-12)
    x = th.zoh_step(x, -0.01, PLANT.mass, mt["t_total_s"] - mt["t_switch_s"])
    np.testing.assert_allclose(x, [1.0, 0.0], atol=1e-12)
    assert mt["t_total_s"] == pytest.approx(49.4, abs=0.05)
    with pytest.raises(ValueError, match="rest-to-rest"):
        th.minimum_time_maneuver(1.0, PLANT, 0.0)


def test_without_opposing_force_overshoot_is_permanent():
    """F_d = 0: the thruster cannot brake, so the mass coasts past the target forever."""
    sc = make_scenario(disturbance=None, simulation={"dt_s": 0.05, "duration_s": 60.0})
    from helpers import function_controller
    r = simulate(sc, function_controller(lambda t, y: jnp.where(t < 5.0, 1.0, -1.0)))
    after = r["t"] >= 5.0
    assert np.ptp(r["v"][after]) < 1e-15 and r["v"][-1] > 0.0


@pytest.mark.parametrize("args, message", [
    ((0.0, 0.1), "mass_kg must be positive"), ((11.0, -0.1), "F_max_N must be positive"),
    ((float("nan"), 0.1), "mass_kg must be finite"), (("11", 0.1), "mass_kg must be a number"),
    ((11.0, 0.1, 0.0), "effectiveness must be positive"),
])
def test_plant_parameter_validation(args, message):
    with pytest.raises(ValueError, match=message):
        make_plant(*args)


def test_grad_and_vmap_through_rollout():
    """rollout is differentiable in the true mass and batchable over initial states."""
    c = constant_controller(1.0)

    def final_position(mass, x0):
        plant = dataclasses.replace(PLANT, mass=mass)
        out = rollout(plant, x0, c.params, c.init_state, dist.none(), meas.identity(),
                      (jax.random.key(0), jax.random.key(1)), update=c.update, spec=c.spec,
                      dt=0.05, steps=200, hold=1)
        return out["p"][-1]

    x0 = jnp.zeros(2)
    g = jax.grad(final_position)(jnp.asarray(11.0), x0)
    assert float(g) == pytest.approx(-0.5 * 0.1 * 10.0**2 / 11.0**2, rel=1e-10)
    batch = jax.vmap(lambda x: final_position(jnp.asarray(11.0), x))(
        jnp.array([[0.0, 0.0], [1.0, 0.1], [-2.0, -0.2]]))
    assert batch.dtype == jnp.float64 and batch.shape == (3,)
    np.testing.assert_allclose(batch[1] - batch[0], 1.0 + 0.1 * 10.0, rtol=1e-12)
