"""LQR: discretization, Riccati solution, gain, closed loop, saturation, steady offset."""
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg

from cubesat_sim import Reference, build_controller, make_plant, result_metrics, simulate
from cubesat_sim.controllers import lqr
from helpers import make_scenario

PLANT = make_plant(11.0, 0.1)
BRYSON = {"position_m": 0.05, "velocity_m_s": 0.002, "force_N": 0.1}


def build(interval=0.5, **settings):
    settings = settings or {"bryson": BRYSON}
    return build_controller("lqr", PLANT, Reference(1.0, 0.0),
                            {"update_interval_s": interval, **settings})


@pytest.mark.parametrize("Tc", [0.05, 0.5, 2.0])
def test_exact_discretization(Tc):
    d = build(Tc).design
    np.testing.assert_allclose(d["Ad"], [[1.0, Tc], [0.0, 1.0]])
    np.testing.assert_allclose(d["Bd"], [Tc**2 / 22.0, Tc / 11.0])
    M = np.zeros((3, 3)); M[0, 1] = 1.0; M[1, 2] = 1.0 / 11.0
    E = scipy.linalg.expm(Tc * M)                       # independent derivation
    np.testing.assert_allclose(d["Ad"], E[:2, :2], atol=1e-14)
    np.testing.assert_allclose(d["Bd"], E[:2, 2], atol=1e-14)


def test_controllability_and_detectability():
    Ad, Bd = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.25 / 22.0], [0.5 / 11.0]])
    C = lqr.controllability_matrix(Ad, Bd)
    np.testing.assert_allclose(C, np.hstack([Bd, Ad @ Bd]))
    assert np.linalg.matrix_rank(C) == 2 and build().design["controllability_rank"] == 2
    assert lqr.detectable(Ad, np.diag([1.0, 0.0]))       # position weight alone suffices
    assert not lqr.detectable(Ad, np.diag([0.0, 1.0]))   # velocity weight alone does not
    with pytest.raises(ValueError, match="not detectable"):
        build(Q=[0.0, 1.0], R=1.0)


def test_riccati_solution_and_gain():
    c = build()
    d = c.design
    Ad, Bd = np.array(d["Ad"]), np.array(d["Bd"])[:, None]
    Q, R, P, K = np.array(d["Q"]), np.array([[d["R"]]]), np.array(d["P"]), np.array([d["K"]])
    np.testing.assert_allclose(Q, np.diag([1 / 0.05**2, 1 / 0.002**2]))
    assert d["R"] == pytest.approx(100.0)
    # P solves the DARE, is symmetric positive definite
    rhs = Ad.T @ P @ Ad - Ad.T @ P @ Bd @ np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad) + Q
    np.testing.assert_allclose(P, rhs, rtol=1e-9)
    assert d["riccati_residual"] < 1e-9
    np.testing.assert_allclose(P, P.T, rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(P) > 0)
    # K = (R + B'PB)^-1 B'PA, and P is the cost-to-go of u = -K x
    np.testing.assert_allclose(K, np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad), rtol=1e-10)
    Acl = Ad - Bd @ K
    np.testing.assert_allclose(P, scipy.linalg.solve_discrete_lyapunov(Acl.T, Q + K.T @ R @ K),
                               rtol=1e-7)
    # independent value iteration converges to the same P
    Pi = Q.copy()
    for _ in range(5000):
        Pi = Ad.T @ Pi @ Ad - Ad.T @ Pi @ Bd @ np.linalg.solve(R + Bd.T @ Pi @ Bd, Bd.T @ Pi @ Ad) + Q
    np.testing.assert_allclose(Pi, P, rtol=1e-8)
    eig = np.linalg.eigvals(Acl)
    assert np.max(np.abs(eig)) < 1.0 and d["spectral_radius"] == pytest.approx(np.max(np.abs(eig)))
    np.testing.assert_allclose(sorted(np.abs(eig)),
                               sorted(np.hypot(*np.array(d["closed_loop_eigenvalues"]).T)))


def test_gain_is_optimal():
    """Perturbing K in any direction raises the infinite-horizon cost from a test state."""
    d = build().design
    Ad, Bd = np.array(d["Ad"]), np.array(d["Bd"])[:, None]
    Q, R = np.array(d["Q"]), d["R"]
    x0 = np.array([1.0, 0.01])

    def cost(K):
        Acl = Ad - Bd @ K
        return x0 @ scipy.linalg.solve_discrete_lyapunov(Acl.T, Q + R * K.T @ K) @ x0

    K = np.array([d["K"]])
    best = cost(K)
    assert best == pytest.approx(x0 @ np.array(d["P"]) @ x0, rel=1e-8)
    for dK in ([0.02, 0.0], [-0.02, 0.0], [0.0, 0.5], [0.0, -0.5]):
        assert cost(K + np.array([dK])) > best


def test_feedback_law_and_sign():
    c = build()
    K = np.array(c.design["K"])
    assert K[0] > 0 and K[1] > 0
    y = jnp.array([0.7, 0.01])
    u, state = c(0.0, y, c.init_state)
    assert float(u) == pytest.approx(-K @ (np.array([0.7, 0.01]) - np.array([1.0, 0.0])))
    assert state == ()
    assert float(c(0.0, jnp.array([0.9, 0.0]), ())[0]) > 0      # below the reference: push
    assert float(c(0.0, jnp.array([1.1, 0.0]), ())[0]) < 0      # above: negative request
    assert float(c(0.0, jnp.array([1.0, 0.02]), ())[0]) < 0     # moving away: negative request
    # the request is not limited by the controller; the plant limits it
    assert float(c(0.0, jnp.array([-50.0, 0.0]), ())[0]) > 0.1
    # explicit Q and R give the same design as the equivalent Bryson scales
    same = build(Q=[[400.0, 0.0], [0.0, 250000.0]], R=100.0)
    np.testing.assert_allclose(same.design["K"], c.design["K"], rtol=1e-12)


def test_weights_change_the_gain_as_expected():
    base = build().design["K"]
    stiffer = build(bryson={**BRYSON, "position_m": 0.02}).design["K"]
    cheaper = build(bryson={**BRYSON, "force_N": 0.3}).design["K"]
    assert stiffer[0] > base[0] and cheaper[0] > base[0] and cheaper[1] > base[1]
    # the gain depends on the update interval through the discretization
    assert build(0.05).design["K"] != base


def test_unsaturated_loop_matches_the_linear_closed_loop():
    """Regulation to a nearby reference with a command inside (0, F_max): the states at the
    update instants follow x[k+1] - x* = (Ad - Bd K)(x[k] - x*) around the offset state."""
    F_d = -0.05
    sc = make_scenario(disturbance={"components": [{"type": "constant", "force_N": F_d}]},
                       initial_state={"position_m": 0.99, "velocity_m_s": 0.0},
                       simulation={"dt_s": 0.05, "duration_s": 60.0})
    c = sc.controller("lqr")
    r = simulate(sc, c)
    assert not r["sat_upper"].any() and not r["sat_lower"].any()
    d = c.design
    Ad, Bd, K = np.array(d["Ad"]), np.array(d["Bd"]), np.array(d["K"])
    x_star = np.array([1.0 + F_d / K[0], 0.0])              # equilibrium of the disturbed loop
    Acl = Ad - np.outer(Bd, K)
    x = np.array([0.99, 0.0]) - x_star
    expected = []
    for _ in range(120):
        expected.append(x + x_star)
        x = Acl @ x
    k = np.flatnonzero(r["update"])
    np.testing.assert_allclose(np.c_[r["p"][k], r["v"][k]], expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("F_d", [-0.005, -0.01, -0.03, -0.08])
def test_steady_state_offset_under_constant_disturbance(F_d):
    """No integral action: the position stops short by -F_d / K_p (interior equilibrium)."""
    sc = make_scenario(disturbance={"components": [{"type": "constant", "force_N": F_d}]},
                       simulation={"dt_s": 0.05, "duration_s": 2000.0})
    c = sc.controller("lqr")
    r = simulate(sc, c)
    Kp = c.design["K_position_N_per_m"]
    assert 1.0 - r["p"][-1] == pytest.approx(-F_d / Kp, rel=1e-6)
    assert -F_d * c.design["steady_state_offset_m_per_N"] == pytest.approx(-F_d / Kp)
    assert abs(r["v"][-1]) < 1e-9 and r["F_applied"][-1] == pytest.approx(-F_d, rel=1e-6)
    assert result_metrics(r)["ss_mean_error_m"] == pytest.approx(-F_d / Kp, rel=1e-5)


def test_offset_relation_needs_an_interior_equilibrium():
    """F_d = 0 (boundary case): this gain overshoots, nothing can brake the mass, and the
    saturated law requests negative thrust forever. There is no equilibrium to settle at,
    so the offset relation does not apply."""
    sc = make_scenario(disturbance=None, simulation={"dt_s": 0.05, "duration_s": 400.0})
    r = simulate(sc, sc.controller("lqr"))
    late = r["t"][:-1] > 200.0
    assert r["p"][-1] > 2.0 and r["v"][-1] > 0.01
    assert np.ptp(r["v"][1:][late]) == 0.0                       # coasting at constant speed
    assert np.all(r["u_cmd"][late] < 0.0) and np.all(r["F_applied"][late] == 0.0)


def test_saturated_law_differs_from_the_linear_law():
    sc = make_scenario()
    r = simulate(sc, sc.controller("lqr"))
    assert r["u_cmd"][0] > 0.1 and r["F_applied"][0] == 0.1 and r["sat_upper"][0]
    assert r["sat_lower"].any() and np.all(r["F_applied"][r["sat_lower"]] == 0.0)
    assert r["u_cmd"].min() < 0.0
    np.testing.assert_array_equal(r["F_applied"], np.clip(r["u_cmd"], 0.0, 0.1))


@pytest.mark.parametrize("settings, message", [
    (dict(Q=[[1.0, 0.0], [0.0, 1.0]]), "Give Q and R, or bryson"),
    (dict(Q=[1.0, 1.0], R=0.0), "R must be finite and positive"),
    (dict(Q=[[1.0, 2.0], [0.0, 1.0]], R=1.0), "symmetric"),
    (dict(Q=[[1.0, 0.0], [0.0, -1.0]], R=1.0), "positive semidefinite"),
    (dict(Q=[1.0, 1.0, 1.0], R=1.0), "2x2"),
    (dict(Q=[1.0, 1.0], R=1.0, bryson=BRYSON), "not both"),
    (dict(bryson={"position_m": 0.1}), "exactly"),
    (dict(bryson={**BRYSON, "force_N": 0.0}), "positive"),
])
def test_rejects_bad_parameters(settings, message):
    with pytest.raises(ValueError, match=message):
        build(**settings)
