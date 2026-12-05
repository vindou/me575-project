"""Feedback-linearization LQR (Navabi & Hosseini): gains, the D/E identity, and the benchmark."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from cubesat_sim import quaternion as quat
from cubesat_sim.attitude import dynamics, load_config, run
from cubesat_sim.attitude.controller import CONTROLLERS, fl_lqr_controller, fl_terms, lqr_double_integrator
from attitude_helpers import inertias, states
from cubesat_sim.attitude.runner import build_command

ROOT = Path(__file__).resolve().parents[2]
BENCH_PLANT = ROOT / "config" / "attitude" / "navabi_benchmark.yaml"
BENCH_CONTROL = ROOT / "config" / "attitude" / "control" / "navabi_benchmark.yaml"


def test_paper_weights_give_paper_gains():
    K1, K2, _, _ = lqr_double_integrator(0.1, 100.0)
    # Paper eqs. (49)-(50), and the scalar closed form K1 = sqrt(q1/r), K2 = sqrt(q2/r + 2 K1).
    np.testing.assert_allclose(K1, 0.0316 * np.eye(3), atol=1e-4)
    np.testing.assert_allclose(K2, 0.2535 * np.eye(3), atol=1e-4)
    np.testing.assert_allclose(np.diag(K1), np.sqrt(0.001), rtol=1e-10)
    np.testing.assert_allclose(np.diag(K2), np.sqrt(0.001 + 2 * np.sqrt(0.001)), rtol=1e-10)


def test_per_axis_weights_follow_closed_form():
    q1, q2, r = np.array([1.0, 0.2, 3.0]), np.array([0.5, 0.0, 2.0]), np.array([10.0, 1.0, 4.0])
    K1, K2, _, _ = lqr_double_integrator(np.concatenate([q1, q2]), r)
    np.testing.assert_allclose(np.diag(K1), np.sqrt(q1 / r), rtol=1e-9)
    np.testing.assert_allclose(np.diag(K2), np.sqrt(q2 / r + 2 * np.sqrt(q1 / r)), rtol=1e-9)
    assert np.count_nonzero(K1 - np.diag(np.diag(K1))) == 0


@pytest.mark.parametrize("Q, R", [
    ([0.1] * 5, 1.0), (0.1, [1.0, 1.0]), (-0.1, 1.0), (0.1, 0.0), (float("nan"), 1.0),
    ([0.0, 1, 1, 1, 1, 1], 1.0),
])
def test_rejects_bad_weights(Q, R):
    with pytest.raises(ValueError):
        lqr_double_integrator(Q, R)


@given(states(), inertias())
def test_D_and_E_reproduce_the_second_derivative(x, J):
    """q_v_ddot from the plant equals D + E T_C for any state, inertia and wheel torque."""
    cfg = load_config(BENCH_PLANT)
    body = replace(cfg.body, J=J)
    wheels = replace(cfg.wheels, u_max=jnp.asarray(1e6), h_max=jnp.asarray(1e6))
    u = jnp.array([0.003, -0.001, 0.002, -0.004])
    x_dot = dynamics.state_derivative(x, u, jnp.zeros(3), body, wheels)

    def q_v_dot(state):
        return quat.kinematics(state[0:4], state[4:7])[:3]

    _, q_v_ddot = jax.jvp(q_v_dot, (x,), (x_dot,))
    D, M, _ = fl_terms(x, J, wheels.A)
    E = 0.5 * M @ jnp.linalg.inv(J)
    np.testing.assert_allclose(D + E @ (wheels.A @ u), q_v_ddot, atol=1e-12)


def test_initial_torque_matches_hand_calculation():
    cfg = load_config(BENCH_PLANT)
    command, q_target, _ = build_command(cfg, "fl_lqr", BENCH_CONTROL)
    # At rest at the identity M = I and D = 0, so T_C(0) = 2 K1 J q_v,d.
    T_C = cfg.wheels.A @ command(0.0, cfg.sim.x0)
    np.testing.assert_allclose(T_C, 2 * np.sqrt(0.001) * cfg.body.J @ q_target[:3], rtol=1e-10)
    np.testing.assert_allclose(T_C, [0.0423, -0.0540, 0.0665], atol=1e-4)


def test_target_sign_and_zero_command_at_target(cfg):
    q_target = jnp.array([0.2, -0.1, 0.3, 0.9]) / jnp.linalg.norm(jnp.array([0.2, -0.1, 0.3, 0.9]))
    x = cfg.sim.x0.at[4:7].set(jnp.array([0.01, -0.02, 0.005]))
    a = fl_lqr_controller(cfg, q_target)
    b = fl_lqr_controller(cfg, -q_target)
    np.testing.assert_allclose(a(0.0, x), b(0.0, x), atol=1e-14)
    at_rest_on_target = x.at[0:4].set(q_target).at[4:7].set(0.0).at[7:].set(0.0)
    np.testing.assert_allclose(a(0.0, at_rest_on_target), 0.0, atol=1e-14)


def test_benchmark_matches_paper_and_is_exactly_linear():
    cfg = load_config(BENCH_PLANT)
    command, q_target, settings = build_command(cfg, "fl_lqr", BENCH_CONTROL)
    assert "fl_lqr" in CONTROLLERS and settings["resolved_design"]["zeta"][0] == pytest.approx(0.713, abs=1e-3)
    res = run(cfg, command)
    t, q, w, h = (np.asarray(res[k]) for k in ("t", "q", "w", "h"))
    np.testing.assert_allclose(q[-1], q_target, atol=5e-4)
    # Peak body rate about z: about 0.057 rad/s near 6.4 s.
    k = np.argmax(np.abs(w[:, 2]))
    assert w[k, 2] == pytest.approx(0.0573, abs=5e-4) and t[k] == pytest.approx(6.4, abs=0.1)
    # Wheel 4 peaks near -3480 rpm with the paper's 0.0005 kg m^2 rotor.
    rpm4 = h[:, 3] / 0.0005 * 60 / (2 * np.pi)
    assert rpm4.min() == pytest.approx(-3480, abs=10)
    # After cancellation every axis is e'' + K2 e' + K1 e = 0 from e(0) = -q_v,d, e'(0) = 0.
    K1 = np.sqrt(0.001)
    s1, s2 = np.roots([1.0, np.sqrt(0.001 + 2 * K1), K1])
    shape = np.real((s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1))
    e_linear = np.outer(shape, -np.asarray(q_target)[:3])
    # The only gap is the torque hold over each 0.01 s step (it halves when dt halves).
    assert np.abs(q[:, :3] - np.asarray(q_target)[:3] - e_linear).max() < 3e-4
