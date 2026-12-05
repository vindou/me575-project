"""Integrated controllers: every family commands the four wheels and the thruster."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cubesat_sim  # noqa: F401
from cubesat_sim import quaternion as quat
from cubesat_sim.attitude import load_config as load_attitude_config
from cubesat_sim.attitude.controller import fl_lqr_controller, pd_controller
from cubesat_sim.config import ROOT
from cubesat_sim.controllers import build_controller
from cubesat_sim.controllers import lqr as lqr1d
from cubesat_sim.integrated import plant as pl
from cubesat_sim.integrated.controllers import CONTROLLERS, common, horizon as hz, mpc, mppi, pid
from cubesat_sim.metrics import result_metrics
from cubesat_sim.sim import simulate

from integrated_helpers import make

NAMES = ("pid", "lqr", "mpc", "mppi")


def state(rng, angle_deg=10.0):
    axis = rng.normal(size=3)
    q = pl.axis_angle_quaternion(axis, angle_deg)
    return pl.make_state(r=(0.01, -0.02, 0.2), v=(0.0, 0.001, 0.01), q=q,
                         w=0.004 * rng.normal(size=3), h=0.002 * rng.normal(size=4))


def command(controller, y):
    return np.asarray(controller(0.0, jnp.asarray(y), controller.init_state)[0])


def test_registry_and_factory_dispatch_on_the_nominal_model():
    s = make()
    assert set(CONTROLLERS) == set(NAMES)
    for name in NAMES:
        c = s.controller(name)
        assert c.name == name and command(c, s.x0).shape == (5,)
    with pytest.raises(ValueError, match="unknown controller"):
        build_controller("pd", s.nominal_plant, s.reference, {"update_interval_s": 0.5})
    with pytest.raises(ValueError, match="update_interval_s"):
        build_controller("pid", s.nominal_plant, s.reference, {"att_wn_rad_s": 0.2})


@pytest.mark.parametrize("name", NAMES)
def test_measured_quaternion_sign_does_not_change_the_command(name):
    s = make()
    c = s.controller(name)
    y = state(np.random.default_rng(0))
    u = command(c, y)
    u_neg = command(c, y.at[pl.Q_].set(-y[pl.Q_]))
    tol = 1e-12 if name in ("pid", "lqr") else 1e-9
    np.testing.assert_allclose(u_neg, u, atol=tol * max(1.0, np.abs(u).max()))


@pytest.mark.parametrize("name", ("pid", "lqr"))
def test_feedback_laws_are_zero_at_the_reference_at_rest(name):
    s = make(reference={"axis": [1.0, 1.0, 0.5], "position_m": 0.4, "roll_deg": 30.0})
    c = s.controller(name)
    a = np.asarray(s.reference.axis)
    y = pl.make_state(r=0.4 * a, q=s.reference.q_ref)
    np.testing.assert_allclose(command(c, y), 0.0, atol=1e-15)


def test_pid_attitude_gains_place_the_poles():
    kp, ki, kd = pid.attitude_gains(0.3, 0.8, 0.05)
    roots = np.roots([1.0, kd, kp, ki])
    expected = np.roots(np.polymul([1.0, 2 * 0.8 * 0.3, 0.09], [1.0, 0.05]))
    np.testing.assert_allclose(np.sort_complex(roots), np.sort_complex(expected), atol=1e-12)
    assert pid.attitude_gains(0.2, 1.0, 0.0) == (pytest.approx(0.04), 0.0, pytest.approx(0.4))


def test_pid_attitude_part_equals_the_historical_pd_law():
    """With no integral, no rate limit and inertia-scaled gains the wheel commands are
    those of the restored PD controller (same error, same allocation)."""
    cfg = load_attitude_config(ROOT / "config/attitude/cubesat_6u.yaml")
    s = make(controllers={"pid": {"update_interval_s": 0.5, "att_wn_rad_s": 0.25,
                                  "att_zeta": 0.9, "pole_rad_s": 0.03}})
    c = s.controller("pid")
    assert c.design["architecture"] == "attitude PD"
    pd = pd_controller(cfg, jnp.asarray(s.reference.q_ref), wn_rad_s=0.25, zeta=0.9)
    rng = np.random.default_rng(1)
    for _ in range(5):
        y = state(rng, 25.0)
        x_att = jnp.concatenate([y[pl.Q_], y[pl.W_], y[pl.H_]])
        np.testing.assert_allclose(command(c, y)[:4], pd(0.0, x_att), atol=1e-15)


def test_pid_rate_limit_and_integral_anti_windup():
    s = make()
    c = s.controller("pid")
    limit = c.design["attitude"]["error_limit_rad"]
    kp, kd = c.design["attitude"]["kp_per_s2"], c.design["attitude"]["kd_per_s"]
    assert limit == pytest.approx(kd * math.radians(0.5) / kp)
    # large error: the commanded torque is that of an error of size `limit`
    q_ref = jnp.asarray(s.reference.q_ref)
    y = pl.make_state(q=pl.axis_angle_quaternion([1, 0, 0], 60.0))
    u, (I_att, I_pos), diag = c.update(c.spec, c.params, 0.0, y, c.init_state)
    tau = np.asarray(s.nominal_plant.A) @ np.asarray(u[:4])
    e = np.asarray(common.attitude_error(y[pl.Q_], q_ref))
    np.testing.assert_allclose(tau, np.diag(s.nominal_plant.J) * kp * limit * e / np.linalg.norm(e),
                               atol=1e-15)
    np.testing.assert_allclose(I_att, 0.0)                  # frozen while the error is limited
    assert bool(diag["gated"]) and float(u[4]) == 0.0 and float(I_pos) == 0.0
    # small error: the integral accumulates T_c e_R
    y = pl.make_state(q=pl.axis_angle_quaternion([0, 1, 0], 0.01))
    _, (I_att, _), _ = c.update(c.spec, c.params, 0.0, y, c.init_state)
    np.testing.assert_allclose(I_att, 0.5 * np.asarray(common.attitude_error(y[pl.Q_], q_ref)))


def test_thrust_gate_opens_inside_the_gate_angle_only():
    s = make()
    for name in ("pid", "lqr"):
        c = s.controller(name)
        inside = command(c, pl.make_state(q=pl.axis_angle_quaternion([1, 0, 0], 4.9)))
        outside = command(c, pl.make_state(q=pl.axis_angle_quaternion([1, 0, 0], 5.1)))
        assert inside[4] > 0.0 and outside[4] == 0.0
        # a rotation about the thrust axis does not close the gate
        rolled = command(c, pl.make_state(q=pl.axis_angle_quaternion([0, 0, 1], 60.0)))
        assert rolled[4] > 0.0
    free = make(controllers={"pid": {"update_interval_s": 0.5, "att_wn_rad_s": 0.2,
                                     "pole_rad_s": 0.03, "thrust_gate_deg": None}})
    assert command(free.controller("pid"),
                   pl.make_state(q=pl.axis_angle_quaternion([1, 0, 0], 60.0)))[4] > 0.0


def test_lqr_attitude_part_is_alberts_feedback_linearization_law():
    """Wheel commands equal fl_lqr_controller (cubesat_sim/attitude/controller.py) for the
    same state when no rate limit is set; the axial gain is the 1D discrete LQR gain."""
    cfg = load_attitude_config(ROOT / "config/attitude/cubesat_6u.yaml")
    settings = {"update_interval_s": 0.5, "att_Q": 0.1, "att_R": 100.0,
                "bryson": {"position_m": 0.05, "velocity_m_s": 0.002, "force_N": 0.1}}
    s = make(reference={"axis": [0.3, -0.2, 1.0], "position_m": 1.0},
             controllers={"lqr": settings})
    c = s.controller("lqr")
    albert = fl_lqr_controller(cfg, jnp.asarray(s.reference.q_ref), Q=0.1, R=100.0)
    np.testing.assert_allclose(c.design["attitude"]["K1"], np.sqrt(0.001) * np.eye(3), atol=1e-9)
    rng = np.random.default_rng(2)
    for _ in range(5):
        y = state(rng, 30.0)
        y = y.at[pl.Q_].set(jnp.where(y[9] < 0, -y[pl.Q_], y[pl.Q_]))
        x_att = jnp.concatenate([y[pl.Q_], y[pl.W_], y[pl.H_]])
        np.testing.assert_allclose(command(c, y)[:4], albert(0.0, x_att), atol=1e-15)
    K = lqr1d.synthesize(11.0, 0.5, *lqr1d.weights(bryson=settings["bryson"]))["K"][0]
    np.testing.assert_allclose(c.design["translation"]["K"], K)
    y = pl.make_state(r=(0.5, 0.2, 0.3), v=(0.0, 0.0, 0.01), q=s.reference.q_ref)
    a = np.asarray(s.reference.axis)
    p, v = a @ np.asarray(y[pl.R_]), a @ np.asarray(y[pl.V_])
    assert command(c, y)[4] == pytest.approx(-K @ (np.array([p, v]) - [1.0, 0.0]))


def test_lqr_feedback_linearization_gives_the_double_integrator():
    """With the exact model and no limits q_v_ddot = v: the torque from the law, put into
    the plant equations, produces the commanded second derivative."""
    s = make(controllers={"lqr": {"update_interval_s": 0.5, "att_Q": 0.1, "att_R": 100.0,
                                  "bryson": {"position_m": 0.05, "velocity_m_s": 0.002,
                                             "force_N": 0.1}}})
    c = s.controller("lqr")
    plant = s.nominal_plant
    y = state(np.random.default_rng(3), 15.0)
    y = y.at[pl.Q_].set(jnp.where(y[9] < 0, -y[pl.Q_], y[pl.Q_]))
    u = jnp.asarray(command(c, y)).at[4].set(0.0)

    def q_v_dot(x):
        return quat.kinematics(x[pl.Q_], x[pl.W_])[:3]

    x_dot = pl.state_derivative(y, u, jnp.zeros(3), jnp.zeros(3), plant)
    _, q_v_ddot = jax.jvp(q_v_dot, (y,), (x_dot,))
    K1, K2 = c.params["K1"], c.params["K2"]
    v = -K1 @ (y[pl.Q_][:3] - c.params["q_ref"][:3]) - K2 @ q_v_dot(y)
    np.testing.assert_allclose(q_v_ddot, v, atol=1e-13)


def test_lqr_rejects_a_singular_reference():
    with pytest.raises(ValueError, match="singular"):
        make(reference={"axis": [0.0, 0.0, -1.0], "position_m": 1.0}).controller("lqr")


def test_predictive_cost_matches_a_hand_rollout_and_ignores_quaternion_sign():
    s = make()
    c = s.controller("mpc")
    N, _, _, substeps = c.spec
    rng = np.random.default_rng(4)
    P = jnp.asarray(np.concatenate([rng.uniform(-0.05, 0.05, (N, 4)),
                                    rng.uniform(0, 1, (N, 1))], axis=1))
    y = state(rng, 8.0)
    X = hz.predict(c.params, y, P, substeps)
    x = y
    for k in range(N):
        u = jnp.concatenate([0.004 * P[k, :4], 0.1 * P[k, 4:]])
        x = pl.rk4_step(x, u, jnp.zeros(3), jnp.zeros(3), 0.5, s.nominal_plant)
        np.testing.assert_allclose(X[k], x, atol=1e-14)
    J = float(hz.cost(c.params, y, P, substeps))
    assert J == pytest.approx(float(hz.cost(c.params, y.at[pl.Q_].set(-y[pl.Q_]), P, substeps)),
                              rel=1e-12)
    assert J == pytest.approx(sum(float(v) for v in hz.cost_terms(c.params, y, P, substeps)))


def test_prediction_model_has_no_external_loads():
    s = make()
    c = s.controller("mpc")
    N, _, _, substeps = c.spec
    X = hz.predict(c.params, pl.make_state(v=(0.0, 0.0, 0.02)), jnp.zeros((N, 5)), substeps)
    np.testing.assert_allclose(X[:, 5], 0.02, atol=1e-15)       # coasts: no braking force


def test_mpc_plan_respects_limits_and_has_no_null_space_torque():
    s = make()
    c = s.controller("mpc")
    Z = jnp.asarray(np.random.default_rng(5).normal(size=(c.spec[0], 5)) * 800.0)
    P = np.asarray(mpc.plan(Z, c.params["squash_margin"], c.params["wheel_scale"],
                            c.params["projector"]))
    assert np.all(np.abs(P[:, :4]) <= 1.0) and np.all((P[:, 4] >= 0.0) & (P[:, 4] <= 1.0))
    u = command(c, state(np.random.default_rng(6), 20.0))
    assert np.all(np.abs(u[:4]) <= 0.004 + 1e-15) and 0.0 <= u[4] <= 0.1
    null = pl.allocation(s.nominal_plant.A)["null"]
    assert abs(null @ u[:4]) < 1e-12 * 0.004 + 1e-18


def test_mppi_is_seeded_bounded_and_projects_out_the_null_space():
    s = make()
    c = s.controller("mppi")
    y = state(np.random.default_rng(7), 20.0)
    u = command(c, y)
    np.testing.assert_array_equal(u, command(s.controller("mppi"), y))
    other = build_controller("mppi", s.nominal_plant, s.reference, s.controllers["mppi"], seed=5)
    assert np.abs(command(other, y) - u).max() > 0.0
    assert np.all(np.abs(u[:4]) <= 0.004 + 1e-15) and 0.0 <= u[4] <= 0.1
    null = pl.allocation(s.nominal_plant.A)["null"]
    _, (V, _, _), diag = c.update(c.spec, c.params, 0.0, y, c.init_state)
    assert np.abs(np.asarray(V[:, :4]) @ null).max() < 1e-12
    assert 1.0 <= float(diag["ess"]) <= c.spec[1]
    samples = mppi.sample_plans(c.spec, c.params, c.init_state[0], jax.random.key(0), 1.0)
    np.testing.assert_array_equal(samples[0], c.init_state[0])
    # wheel noise and thrust noise have their own scales
    assert np.std(np.asarray(samples[1:, :, :4])) < 0.02 < np.std(np.asarray(samples[1:, :, 4]))


@pytest.mark.parametrize("name", NAMES)
def test_combined_maneuver_uses_all_five_actuators(name):
    s = make(simulation={"dt_s": 0.05, "duration_s": 40.0},
             initial_state={"attitude_error": {"axis": [1, 1, -1], "angle_deg": 3.0},
                            "rate_deg_s": [0.05, -0.04, 0.03]})
    res = simulate(s, s.controller(name))
    a, m = res.arrays, result_metrics(res)
    assert m["finite"] and m["constraints_ok"]
    assert np.all(np.abs(a["u_wheel"]).max(axis=0) > 0.0)           # every wheel was used
    assert m["impulse_N_s"] > 0.2                                    # and the thruster
    assert a["att_err_rad"][-1] < 0.5 * a["att_err_rad"][0]          # attitude error reduced
    assert a["p"][-1] > 0.05                                         # moving to the target
    assert m["angular_momentum_change_Nms"] < 1e-9                   # wheels only exchange


def test_attitude_error_moves_thrust_off_axis_in_closed_loop():
    """The coupling: the same controller and maneuver, started 4 deg off, ends with lateral
    velocity that nothing can remove."""
    base = dict(simulation={"dt_s": 0.05, "duration_s": 60.0})
    aligned = make(**base)
    tilted = make(**base, initial_state={"attitude_error": {"axis": [1, 0, 0],
                                                            "angle_deg": 4.0}})
    m0 = result_metrics(simulate(aligned, aligned.controller("pid")))
    m1 = result_metrics(simulate(tilted, tilted.controller("pid")))
    assert m0["final_lateral_speed_m_s"] < 1e-12 and m0["lateral_impulse_N_s"] < 1e-12
    assert m1["final_lateral_speed_m_s"] > 1e-4
    # the lateral impulse sums magnitudes, so it bounds the lateral momentum from above
    bound = m1["lateral_impulse_N_s"] / 11.0
    assert 0.5 * bound < m1["final_lateral_speed_m_s"] <= bound * (1 + 1e-9)
