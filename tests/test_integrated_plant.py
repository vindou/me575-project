"""Integrated plant (four wheels + thruster): physics, limits, coupling and reductions."""
import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import cubesat_sim  # noqa: F401
from cubesat_sim import quaternion as quat
from cubesat_sim import thruster1d
from cubesat_sim.attitude import dynamics as att_dyn
from cubesat_sim.attitude.config import BodyParams, WheelParams
from cubesat_sim.config import scenario_from_dict
from cubesat_sim.integrated import plant as pl
from cubesat_sim.integrated import scenario as sc
from cubesat_sim.integrated import sensors, wrench
from cubesat_sim.integrated.scenario import true_inertia
from cubesat_sim.sim import simulate

from integrated_helpers import BASE, constant_command, make, nominal_plant

Z3 = jnp.zeros(3)


def random_state(rng, h_bound=0.012):
    q = rng.normal(size=4)
    return pl.make_state(rng.normal(size=3), 0.1 * rng.normal(size=3), q / np.linalg.norm(q),
                         0.05 * rng.normal(size=3), rng.uniform(-h_bound, h_bound, 4))


def propagate(plant, x, u, steps, dt, F=Z3, tau=Z3):
    xs, us = [x], []
    step = jax.jit(pl.rk4_step_with_torque)
    for _ in range(steps):
        x, applied = step(x, jnp.asarray(u), jnp.asarray(F), jnp.asarray(tau), dt, plant)
        xs.append(x)
        us.append(applied)
    return np.array(xs), np.array(us)


# --- parameters, allocation ----------------------------------------------------------------

def test_baseline_parameters_and_wheel_geometry():
    p = nominal_plant()
    assert float(p.mass) == 11.0 and float(p.F_max) == 0.1
    np.testing.assert_allclose(np.diag(p.J), [0.1192, 0.0917, 0.0458])
    # uniform box 0.10 x 0.20 x 0.30 m at 11 kg
    a, b, c, m = 0.10, 0.20, 0.30, 11.0
    box = m / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    np.testing.assert_allclose(np.diag(p.J), box, atol=5e-5)
    A = np.asarray(p.A)
    np.testing.assert_allclose(np.linalg.norm(A, axis=0), 1.0)
    np.testing.assert_allclose(A @ A.T, 4.0 / 3.0 * np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.asarray(p.J_inv) @ np.asarray(p.J), np.eye(3), atol=1e-12)


def test_allocation_rank_null_space_and_minimum_norm():
    A = np.asarray(nominal_plant().A)
    alloc = pl.allocation(A)
    assert alloc["rank"] == 3
    np.testing.assert_allclose(np.abs(alloc["null"]), 0.5, atol=1e-9)
    np.testing.assert_allclose(alloc["null"], [0.5, -0.5, 0.5, -0.5], atol=1e-9)
    np.testing.assert_allclose(A @ alloc["null"], 0.0, atol=1e-12)
    np.testing.assert_allclose(alloc["pinv"], 0.75 * A.T, atol=1e-6)     # A A^T = (4/3) I
    tau = np.array([1e-3, -2e-3, 5e-4])
    u = alloc["pinv"] @ tau
    np.testing.assert_allclose(A @ u, tau, atol=1e-15)
    assert abs(alloc["null"] @ u) < 1e-15                                # no null component
    np.testing.assert_allclose(alloc["projector"] @ alloc["null"], 0.0, atol=1e-12)


def test_torque_authority_and_momentum_capacity_match_hand_calculation():
    p = nominal_plant()
    auth = pl.torque_authority(p)
    cb = math.cos(math.radians(35.2644))
    # along body x and y all four wheels saturate together: 4 u_max cos(b) cos(45 deg)
    assert auth["torque_Nm"]["x"] == pytest.approx(4 * 0.004 * cb * math.sqrt(0.5), rel=1e-6)
    assert auth["torque_Nm"]["z"] == pytest.approx(4 * 0.004 * math.sin(math.radians(35.2644)),
                                                   rel=1e-6)
    assert 0.0 < auth["worst_direction_torque_Nm"] <= min(auth["torque_Nm"].values()) + 1e-12
    cap = pl.momentum_capacity(p)
    assert cap["x"] == pytest.approx(4 * 0.015 * cb * math.sqrt(0.5), rel=1e-6)


def test_saturation_time_under_constant_torque():
    p = nominal_plant()
    tau = np.array([1e-5, 0.0, 0.0])
    t = pl.saturation_time(p, tau)
    rate = np.abs(pl.allocation(p.A)["pinv"] @ tau).max()
    assert t == pytest.approx(0.015 / rate)
    assert pl.saturation_time(p, np.zeros(3)) == math.inf


# --- kinematics and thrust direction ---------------------------------------------------------

def test_quaternion_stays_normalized_and_sign_does_not_matter():
    rng = np.random.default_rng(0)
    p = nominal_plant()
    x = random_state(rng)
    u = jnp.array([1e-3, -2e-3, 5e-4, 1e-3, 0.05])
    X, _ = propagate(p, x, u, 400, 0.05)
    assert np.abs(np.linalg.norm(X[:, pl.Q_], axis=1) - 1.0).max() < 1e-13
    x_neg = x.at[pl.Q_].set(-x[pl.Q_])
    d1 = pl.state_derivative(x, u, Z3, Z3, p)
    d2 = pl.state_derivative(x_neg, u, Z3, Z3, p)
    for part in (pl.R_, pl.V_, pl.W_, pl.H_):
        np.testing.assert_allclose(d1[part], d2[part], atol=1e-15)
    np.testing.assert_allclose(d1[pl.Q_], -d2[pl.Q_], atol=1e-15)


def test_thrust_acts_along_the_rotated_body_axis():
    rng = np.random.default_rng(1)
    p = nominal_plant()
    for _ in range(20):
        x = random_state(rng)
        d = pl.state_derivative(x, jnp.array([0, 0, 0, 0, 0.07]), Z3, Z3, p)
        R = Rotation.from_quat(np.asarray(x[pl.Q_])).as_matrix()          # scalar last
        np.testing.assert_allclose(d[pl.V_], R @ np.array([0, 0, 1.0]) * 0.07 / 11.0,
                                   atol=1e-15)
        np.testing.assert_allclose(pl.thrust_direction(x[pl.Q_], p), R[:, 2], atol=1e-14)


@pytest.mark.parametrize("angle_deg", [0.0, 1.0, 5.0, 30.0, 90.0, 150.0])
def test_misalignment_splits_thrust_into_axial_and_lateral_parts(angle_deg):
    p = nominal_plant()
    axis = np.array([0.0, 0.0, 1.0])
    q = pl.axis_angle_quaternion([1.0, 0.0, 0.0], angle_deg)
    d = np.asarray(pl.state_derivative(pl.make_state(q=q), jnp.array([0, 0, 0, 0, 0.1]),
                                       Z3, Z3, p))[pl.V_]
    a0 = 0.1 / 11.0
    theta = math.radians(angle_deg)
    assert d @ axis == pytest.approx(a0 * math.cos(theta), abs=1e-15)
    assert np.linalg.norm(d - (d @ axis) * axis) == pytest.approx(a0 * math.sin(theta),
                                                                  abs=1e-15)
    c, s = pl.useful_thrust(q, [0, 0, 0, 1.0], p)
    assert (c, s) == (pytest.approx(math.cos(theta), abs=1e-12),
                      pytest.approx(math.sin(theta), abs=1e-12))


def test_thruster_is_one_directional_and_limited():
    p = make(true_plant={"thruster": {"effectiveness": 0.9}}).true_plant
    for u, expected in [(-1.0, 0.0), (0.0, 0.0), (0.04, 0.036), (0.1, 0.09), (5.0, 0.09)]:
        assert float(pl.applied_thrust(jnp.asarray(u), p)) == pytest.approx(expected, abs=1e-15)
    assert float(pl.duty_cycle(jnp.asarray(0.05), p)) == pytest.approx(0.5)


# --- momentum balances -------------------------------------------------------------------------

def test_angular_momentum_is_conserved_without_external_torque():
    rng = np.random.default_rng(2)
    p = nominal_plant()
    x = random_state(rng)
    u = jnp.array([3e-3, -4e-3, 2e-3, 1e-3, 0.08])        # thrust through the centre of mass
    X, _ = propagate(p, x, u, 600, 0.05)
    H = np.array([pl.angular_momentum_inertial(jnp.asarray(s), p) for s in X])
    assert np.abs(H - H[0]).max() < 1e-10 * max(1.0, np.abs(H[0]).max()) + 2e-9
    # with a smaller step the residual drops with the integrator's order
    X2, _ = propagate(p, x, u, 2400, 0.0125)
    H2 = np.array([pl.angular_momentum_inertial(jnp.asarray(s), p) for s in X2])
    assert np.abs(H2 - H2[0]).max() < 0.05 * max(np.abs(H - H[0]).max(), 1e-13) + 1e-13


def test_external_torque_changes_angular_momentum_by_its_impulse():
    p = nominal_plant()
    tau = jnp.array([2e-5, -1e-5, 3e-5])                     # body frame
    dt, steps = 0.01, 3000
    X, _ = propagate(p, pl.make_state(w=(0.01, -0.02, 0.015)), jnp.zeros(5), steps, dt, tau=tau)
    H = np.array([pl.angular_momentum_inertial(jnp.asarray(s), p) for s in X])
    torque_inertial = np.array([Rotation.from_quat(s[pl.Q_]).as_matrix() @ np.asarray(tau)
                                for s in X])
    impulse = dt * (torque_inertial.sum(axis=0) - 0.5 * (torque_inertial[0] + torque_inertial[-1]))
    np.testing.assert_allclose(H[-1] - H[0], impulse, atol=5e-9)
    assert np.linalg.norm(H[-1] - H[0]) > 1e-4


def test_offset_thrust_torque_is_r_cross_f():
    raw = copy.deepcopy(BASE)
    raw["true_plant"] = {"thruster": {"offset_m": [0.01, -0.02, 0.0]}}
    p = scenario_from_dict(raw).true_plant
    d = pl.state_derivative(pl.make_state(), jnp.array([0, 0, 0, 0, 0.1]), Z3, Z3, p)
    torque = np.cross([0.01, -0.02, 0.0], [0.0, 0.0, 0.1])
    np.testing.assert_allclose(np.asarray(p.J) @ np.asarray(d[pl.W_]), torque, atol=1e-16)
    # baseline: thrust through the centre of mass gives no torque
    d0 = pl.state_derivative(pl.make_state(), jnp.array([0, 0, 0, 0, 0.1]), Z3, Z3,
                             nominal_plant())
    np.testing.assert_allclose(d0[pl.W_], 0.0, atol=1e-18)


def test_linear_momentum_balance():
    rng = np.random.default_rng(3)
    p = nominal_plant()
    x = random_state(rng)
    F_ext = jnp.array([1e-3, -2e-3, -0.01])
    dt, steps = 0.01, 2000
    X, _ = propagate(p, x, jnp.array([1e-3, 0, -1e-3, 0, 0.06]), steps, dt, F=F_ext)
    thrust = np.array([Rotation.from_quat(s[pl.Q_]).as_matrix()[:, 2] * 0.06 for s in X])
    impulse = dt * (thrust.sum(axis=0) - 0.5 * (thrust[0] + thrust[-1])) \
        + np.asarray(F_ext) * dt * steps
    np.testing.assert_allclose(11.0 * (X[-1, pl.V_] - X[0, pl.V_]), impulse, atol=1e-8)


# --- wheel limits ------------------------------------------------------------------------------

def test_wheel_torque_limit_and_effectiveness():
    p = make(true_plant={"wheels": {"effectiveness": 0.8}}).true_plant
    u = pl.applied_wheel_torque(jnp.array([0.01, -0.01, 0.002, 0.0]), jnp.zeros(4), p)
    np.testing.assert_allclose(u, [0.0032, -0.0032, 0.0016, 0.0], atol=1e-18)


def test_momentum_limit_blocks_torque_and_keeps_the_bookkeeping_exact():
    p = nominal_plant()
    dt = 0.05
    x = pl.make_state(h=(0.0148, -0.0148, 0.0, 0.0))
    u = jnp.array([-0.004, 0.004, -0.004, 0.0, 0.0])        # h_dot = -u: wheels 1, 2 fill up
    X, U = propagate(p, x, u, 60, dt)                       # wheel 3 stays below capacity
    h = X[:, pl.H_]
    assert np.abs(h).max() <= 0.015 + 0.004 * dt + 1e-15     # at most one step past the limit
    np.testing.assert_allclose(h[1:], h[:-1] - dt * U, atol=1e-16)       # h_dot = -u exactly
    assert np.all(np.abs(U) <= 0.004 + 1e-15)
    np.testing.assert_allclose(U[-1, :2], 0.0, atol=1e-18)   # blocked wheels exert no torque
    assert U[-1, 2] == pytest.approx(-0.004)
    H = np.array([pl.angular_momentum_inertial(jnp.asarray(s), p) for s in X])
    assert np.abs(H - H[0]).max() < 1e-9                     # no momentum created at the limit
    # a blocked wheel can still be unloaded
    back = pl.limited_wheel_torque(jnp.array([0.004, 0.0, 0.0, 0.0]),
                                   jnp.array([0.0151, 0.0, 0.0, 0.0]), p)
    assert float(back[0]) == pytest.approx(0.004)


# --- reductions to the two historical models -----------------------------------------------------

def test_reduces_to_the_1d_translational_plant_at_fixed_aligned_attitude():
    p = nominal_plant()
    plant1d = thruster1d.make_plant(11.0, 0.1)
    rng = np.random.default_rng(4)
    x = pl.make_state(r=(0.3, -0.2, 0.1), v=(0.0, 0.0, 0.02))
    x1 = jnp.array([0.1, 0.02])
    F_d = jnp.array([0.0, 0.0, -0.01])
    for _ in range(300):
        u = float(rng.uniform(-0.05, 0.15))
        x = pl.rk4_step(x, jnp.array([0, 0, 0, 0, u]), F_d, Z3, 0.05, p)
        x1 = thruster1d.rk4_step(x1, u, -0.01, 0.05, plant1d)
    np.testing.assert_allclose([x[2], x[5]], x1, atol=1e-13)
    np.testing.assert_allclose(x[pl.Q_], [0, 0, 0, 1.0], atol=1e-15)
    np.testing.assert_allclose([x[0], x[1], x[3], x[4]], [0.3, -0.2, 0.0, 0.0], atol=1e-15)


def test_reduces_to_the_historical_attitude_plant_when_thrust_has_no_torque():
    p = nominal_plant()
    body = BodyParams(p.mass, p.J)
    wheels = WheelParams(p.A, p.u_max, p.h_max, p.rotor_inertia)
    rng = np.random.default_rng(5)
    x = random_state(rng)
    xa = jnp.concatenate([x[pl.Q_], x[pl.W_], x[pl.H_]])
    tau = jnp.array([1e-5, -2e-5, 5e-6])
    for _ in range(300):
        u_w = jnp.asarray(rng.uniform(-0.006, 0.006, 4))
        x = pl.rk4_step(x, jnp.append(u_w, 0.1), Z3, tau, 0.05, p)       # thrust on
        xa = att_dyn.rk4_step(xa, u_w, tau, 0.05, body, wheels)
    np.testing.assert_allclose(jnp.concatenate([x[pl.Q_], x[pl.W_], x[pl.H_]]), xa, atol=1e-12)


def test_integration_converges_with_fourth_order():
    p = nominal_plant()
    x0 = pl.make_state(q=pl.axis_angle_quaternion([1, 1, -1], 20.0), w=(0.02, -0.03, 0.01),
                       h=(0.002, -0.001, 0.0015, -0.0005))
    u = jnp.array([1e-4, -5e-5, 2e-5, 8e-5, 0.05])      # the wheels stay below their capacity
    F = jnp.array([0.0, 0.0, -0.01])

    def end(dt):
        return propagate(p, x0, u, int(round(20.0 / dt)), dt, F=F)[0][-1]

    ref = end(0.003125)
    errors = [np.abs(end(dt) - ref).max() for dt in (0.2, 0.1, 0.05)]
    assert errors[0] / errors[1] > 10.0 and errors[1] / errors[2] > 10.0
    assert errors[2] < 1e-9          # the plant step used in the experiments


# --- reference and scenario handling -------------------------------------------------------------

def test_reference_attitude_points_the_thrust_axis_along_the_positioning_axis():
    rng = np.random.default_rng(6)
    b = np.array([0.0, 0.0, 1.0])
    for _ in range(30):
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        for roll in (0.0, 37.0):
            q = pl.aligned_attitude(a, b, roll)
            assert q[3] >= 0.0 and abs(np.linalg.norm(q) - 1.0) < 1e-12
            np.testing.assert_allclose(Rotation.from_quat(q).as_matrix() @ b, a, atol=1e-12)
    np.testing.assert_allclose(pl.aligned_attitude(b, b), [0, 0, 0, 1.0])
    q = pl.aligned_attitude(-b, b)                         # opposite: any perpendicular axis
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix() @ b, -b, atol=1e-12)


def test_scenario_builds_state_reference_and_separate_plants():
    s = make(reference={"axis": [1.0, 2.0, -1.0], "position_m": 0.7, "roll_deg": 20.0},
             initial_state={"attitude_error": {"axis": [1, 1, -1], "angle_deg": 20.0},
                            "axial_velocity_m_s": 0.01, "rate_deg_s": [0.2, -0.15, 0.1],
                            "wheel_momentum_Nms": [0.002, -0.001, 0.0015, -0.0005]},
             true_plant={"mass_kg": 12.1, "inertia_scale": [1.1, 1.0, 0.9],
                         "wheels": {"h_max_Nms": 0.012, "effectiveness": 0.9},
                         "thruster": {"effectiveness": 0.95}})
    assert s.model == "cubesat" and len(s.x0) == 17
    x0 = np.array(s.x0)
    a = np.array(s.reference.axis)
    assert np.linalg.norm(a) == pytest.approx(1.0)
    np.testing.assert_allclose(x0[pl.V_], 0.01 * a, atol=1e-15)
    assert float(quat.angle_between(jnp.asarray(x0[pl.Q_]), jnp.asarray(s.reference.q_ref))) \
        == pytest.approx(math.radians(20.0), abs=1e-12)
    np.testing.assert_allclose(np.degrees(x0[pl.W_]), [0.2, -0.15, 0.1])
    # the nominal plant is untouched by the true-plant overrides
    assert float(s.nominal_plant.mass) == 11.0 and float(s.true_plant.mass) == 12.1
    np.testing.assert_allclose(np.diag(s.true_plant.J),
                               np.array([0.1192, 0.0917, 0.0458]) * [1.1, 1.0, 0.9])
    assert float(s.nominal_plant.h_max) == 0.015 and float(s.true_plant.h_max) == 0.012
    np.testing.assert_allclose(s.nominal_plant.wheel_effectiveness, 1.0)
    np.testing.assert_allclose(s.true_plant.wheel_effectiveness, 0.9)
    # controllers are built from the nominal plant only
    c1 = s.controller("pid")
    c2 = make().controller("pid")
    np.testing.assert_allclose(c1.params["plant"].J, c2.params["plant"].J)
    assert float(c1.params["plant"].mass) == 11.0


def test_rotated_inertia_keeps_the_principal_moments():
    J = np.diag([0.1192, 0.0917, 0.0458])
    Jr = true_inertia(J, rotation_deg=[15.0, -20.0, 25.0])
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(Jr)), np.sort(np.diag(J)), atol=1e-12)
    assert np.abs(Jr - np.diag(np.diag(Jr))).max() > 5e-3
    # the historical coupled configuration used the same rotation
    np.testing.assert_allclose(Jr[0, 0], 0.10998845397651129, atol=1e-9)


@pytest.mark.parametrize("change, message", [
    ({"nominal_plant": {**{}, "inertia_scale": 1.1}}, "true-plant"),
    ({"initial_state": {"wheel_momentum_Nms": [0.02, 0, 0, 0]}}, "capacity"),
    ({"initial_state": {"quaternion": [0, 0, 0, 2.0]}}, "unit length"),
    ({"reference": {"axis": [0, 0, 0], "position_m": 1.0}}, "nonzero"),
    ({"measurement": {"type": "gaussian_noise"}}, "identity or sensors"),
    ({"disturbance": {"torque": [{"type": "constant", "force_N": 1.0}]}}, "force_N"),
])
def test_scenario_rejects_bad_input(change, message):
    raw = copy.deepcopy(BASE)
    for key, value in change.items():
        if key == "nominal_plant":
            raw[key] = sc.merge(sc_plant_mapping(), value)
        else:
            raw[key] = value
    with pytest.raises(ValueError, match=message):
        scenario_from_dict(raw)


def sc_plant_mapping():
    import yaml
    from cubesat_sim.config import ROOT
    return yaml.safe_load((ROOT / "config/integrated/plant/cubesat_6u.yaml").read_text())


# --- loads and sensors ---------------------------------------------------------------------------

def test_wrench_directions_and_torque_keys():
    w = wrench.from_config(
        {"components": [{"type": "constant", "force_N": -0.01}],
         "force": [{"type": "constant", "force_N": 0.002, "direction": [1, 0, 0]}],
         "torque": [{"type": "constant", "torque_Nm": 1e-6, "axis": [0, 2, 0]},
                    {"type": "pulse", "torque_Nm": 5e-6, "t_start_s": 10.0, "duration_s": 5.0,
                     "axis": [0, 0, 1]}]}, [0.0, 0.0, 1.0])
    key = jax.random.key(0)
    F, tau = w(0.0, pl.make_state(), key)
    np.testing.assert_allclose(F, [0.002, 0.0, -0.01])
    np.testing.assert_allclose(tau, [0.0, 1e-6, 0.0])
    np.testing.assert_allclose(w(12.0, pl.make_state(), key)[1], [0.0, 1e-6, 5e-6])


def test_sensor_noise_is_a_small_rotation_and_reproducible():
    model = sensors.from_config({"type": "sensors", "attitude_std_arcsec": 20.0,
                                 "rate_std_deg_s": 0.002, "position_std_m": 0.001,
                                 "velocity_std_m_s": 1e-4}, [0, 0, 1.0])
    rng = np.random.default_rng(7)
    x = random_state(rng)
    key = jax.random.key(3)
    f = jax.jit(lambda t: model(t, x, (), key)[0])
    Y = np.array([f(0.5 * k) for k in range(2000)])
    assert np.abs(np.linalg.norm(Y[:, pl.Q_], axis=1) - 1.0).max() < 1e-14
    angle = np.array([float(quat.angle_between(jnp.asarray(q), x[pl.Q_])) for q in Y[:, pl.Q_]])
    sigma = 20.0 * sensors.ARCSEC
    assert np.sqrt(np.mean(angle**2)) == pytest.approx(math.sqrt(3.0) * sigma, rel=0.05)
    assert np.std(Y[:, 0] - float(x[0])) == pytest.approx(0.001, rel=0.06)
    assert np.std(Y[:, 10] - float(x[10])) == pytest.approx(math.radians(0.002), rel=0.06)
    np.testing.assert_array_equal(Y[:, pl.H_], np.tile(np.asarray(x[pl.H_]), (2000, 1)))
    np.testing.assert_allclose(f(3.0), f(3.0))                       # same time, same sample
    assert np.abs(f(3.0) - f(3.5)).max() > 0.0
    other = model(3.0, x, (), jax.random.key(4))[0]
    assert np.abs(np.asarray(other) - np.asarray(f(3.0))).max() > 0.0


def test_sensor_bias_and_identity():
    model = sensors.from_config({"type": "sensors", "position_bias_m": 0.01,
                                 "rate_bias_deg_s": [0.01, 0.0, 0.0],
                                 "attitude_bias_arcsec": [0.0, 0.0, 3600.0]}, [0, 0, 1.0])
    x = pl.make_state()
    y = model(0.0, x, (), jax.random.key(0))[0]
    np.testing.assert_allclose(y[pl.R_], [0, 0, 0.01], atol=1e-15)
    np.testing.assert_allclose(y[pl.W_], [math.radians(0.01), 0, 0], atol=1e-15)
    assert float(quat.angle_between(y[pl.Q_], x[pl.Q_])) == pytest.approx(math.radians(1.0))
    np.testing.assert_allclose(sensors.identity()(0.0, x, (), None)[0], x)


# --- closed loop: conventions, determinism, coupling ---------------------------------------------

def test_rollout_arrays_and_physical_consistency():
    s = make(simulation={"dt_s": 0.05, "duration_s": 20.0},
             initial_state={"attitude_error": {"axis": [1, 0, 0], "angle_deg": 30.0}})
    res = simulate(s, constant_command([0.0, 0.0, 0.0, 0.0, 0.1], 0.5))
    a = res.arrays
    n = s.steps
    assert a["r"].shape == (n + 1, 3) and a["q"].shape == (n + 1, 4)
    assert a["u_wheel"].shape == (n, 4) and a["F_applied"].shape == (n,)
    assert a["y_update"].shape == (n // 10, 17) and res.meta["model"] == "cubesat"
    np.testing.assert_allclose(a["thrust_err_rad"], math.radians(30.0), atol=1e-12)
    # constant attitude: straight line along R(q) b_T, split by cos / sin of the error
    acc_axial = (0.1 * math.cos(math.radians(30.0)) - 0.01) / 11.0
    acc_lat = 0.1 * math.sin(math.radians(30.0)) / 11.0
    assert a["v"][-1] == pytest.approx(acc_axial * 20.0, rel=1e-12)
    assert a["lat_speed"][-1] == pytest.approx(acc_lat * 20.0, rel=1e-12)
    assert np.linalg.norm(a["lat"][-1]) == pytest.approx(0.5 * acc_lat * 400.0, rel=1e-12)
    np.testing.assert_allclose(a["F_dist"], -0.01)
    assert np.all(a["sat_upper"]) and not np.any(a["sat_lower"])


def test_same_seeds_same_run_and_noise_streams_are_independent():
    noise = {"type": "sensors", "attitude_std_arcsec": 10.0, "rate_std_deg_s": 0.001,
             "position_std_m": 0.002, "velocity_std_m_s": 2e-4}
    s = make(measurement=noise, simulation={"dt_s": 0.05, "duration_s": 30.0})
    a = simulate(s, s.controller("pid")).arrays
    b = simulate(s, s.controller("pid")).arrays
    np.testing.assert_array_equal(a["p"], b["p"])
    np.testing.assert_array_equal(a["q"], b["q"])
    other = make(measurement=noise, simulation={"dt_s": 0.05, "duration_s": 30.0},
                 seeds={"controller": 0, "measurement": 9, "disturbance": 2})
    c = simulate(other, other.controller("pid")).arrays
    assert np.abs(c["y_update"] - a["y_update"]).max() > 0.0
    # the controller is given the measurement, never the true state
    assert np.abs(a["y_update"][:, 2] - a["p"][:-1:10]).max() > 0.0
    # the measurement at an instant does not depend on the controller
    d = simulate(s, s.controller("lqr")).arrays
    np.testing.assert_allclose(a["y_update"][0], d["y_update"][0])
