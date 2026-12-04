"""PID: gain synthesis, characteristic polynomial, integral state, anti-windup."""
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import Reference, build_controller, make_plant, result_metrics, simulate
from cubesat_sim.controllers import pid
from helpers import make_scenario

PLANT = make_plant(11.0, 0.1)


def build(**settings):
    return build_controller("pid", PLANT, Reference(1.0, 0.0),
                            {"update_interval_s": 0.5, **settings})


def integral(r):
    """The integral state at each controller update."""
    return r.diagnostics["integral"]


def test_pole_placement_gains_and_characteristic_polynomial():
    m, p = 11.0, 0.05
    Kp, Ki, Kd, mode = pid.pid_gains(m, pole_rad_s=p)
    assert (Kp, Ki, Kd) == pytest.approx((3 * m * p**2, m * p**3, 3 * m * p)) and mode == "pole_placement"
    poly = pid.characteristic_polynomial(m, Kp, Ki, Kd)
    assert poly == pytest.approx([m, Kd, Kp, Ki])
    np.testing.assert_allclose(poly, m * np.poly([-p, -p, -p]), rtol=1e-12)
    roots = np.roots(poly)
    np.testing.assert_allclose(roots.real, -p, rtol=1e-4)
    np.testing.assert_allclose(roots.imag, 0.0, atol=1e-5)
    assert build(pole_rad_s=p).design["characteristic_polynomial"] == pytest.approx(poly)


def test_closed_loop_state_matrix_has_the_placed_poles():
    """Continuous unsaturated loop with states (p, v, I): eigenvalues of the state matrix."""
    m, p = 11.0, 0.07
    Kp, Ki, Kd, _ = pid.pid_gains(m, pole_rad_s=p)
    A = np.array([[0.0, 1.0, 0.0], [-Kp / m, -Kd / m, Ki / m], [-1.0, 0.0, 0.0]])
    eig = np.linalg.eigvals(A)
    np.testing.assert_allclose(eig.real, -p, rtol=1e-4)
    assert np.max(np.abs(eig.imag)) < 1e-5


def test_routh_hurwitz():
    assert pid.routh_hurwitz_stable(11.0, 1.0, 0.01, 10.0)
    assert not pid.routh_hurwitz_stable(11.0, 1.0, 1.0, 10.0)        # Kd Kp < m Ki
    assert not pid.routh_hurwitz_stable(11.0, 1.0, 0.0, 10.0)
    for Kp, Ki, Kd in ((1.0, 0.01, 10.0), (1.0, 1.0, 10.0), (0.3, 0.02, 1.0)):
        stable = np.all(np.roots([11.0, Kd, Kp, Ki]).real < 0)
        assert pid.routh_hurwitz_stable(11.0, Kp, Ki, Kd) == stable
    assert build(pole_rad_s=0.05).design["routh_hurwitz_stable"]


def test_manual_gains_and_control_law():
    c = build(Kp=2.0, Ki=0.5, Kd=7.0)
    assert c.design["mode"] == "manual" and c.design["pole_rad_s"] is None
    y, I = jnp.array([0.98, 0.004]), jnp.asarray(0.02)
    u, I_next = c(0.0, y, I)
    assert float(u) == pytest.approx(2.0 * 0.02 + 0.5 * 0.02 + 7.0 * (-0.004))
    assert float(I_next) == pytest.approx(0.02 + 0.5 * 0.02)          # I += T_c e
    # velocity reference enters the derivative term
    c = build_controller("pid", PLANT, Reference(1.0, 0.01), {"update_interval_s": 0.5,
                                                               "Kp": 0.0, "Ki": 0.0, "Kd": 7.0})
    assert float(c(0.0, y, I)[0]) == pytest.approx(7.0 * (0.01 - 0.004))


@pytest.mark.parametrize("interval", [0.05, 0.5, 1.0])
def test_integral_uses_the_controller_update_interval(interval):
    """Unsaturated run: I[j+1] = I[j] + T_c e[j], with e sampled at the update instants."""
    sc = make_scenario(reference={"position_m": 0.02, "velocity_m_s": 0.0})
    c = sc.controller("pid", update_interval_s=interval, pole_rad_s=0.05, anti_windup=False)
    r = simulate(sc, c)
    k = np.flatnonzero(r["update"])
    e = 0.02 - r["p"][k]
    np.testing.assert_allclose(integral(r), np.r_[0.0, np.cumsum(interval * e)[:-1]],
                               rtol=1e-10, atol=1e-14)
    assert c.design["update_interval_s"] == interval


def test_unsaturated_loop_matches_the_linear_discrete_model():
    """Small step, no disturbance, command inside (0, F_max): the simulation equals the
    discrete linear closed loop built from the exact plant discretization."""
    T, m = 0.5, 11.0
    Kp, Ki, Kd, _ = pid.pid_gains(m, pole_rad_s=0.05)
    sc = make_scenario(disturbance={"components": [{"type": "constant", "force_N": -0.05}]},
                       initial_state={"position_m": 1.0, "velocity_m_s": 0.0},
                       reference={"position_m": 1.0, "velocity_m_s": 0.0},
                       simulation={"dt_s": 0.05, "duration_s": 150.0})
    r = simulate(sc, sc.controller("pid", pole_rad_s=0.05, update_interval_s=T))
    assert not r["sat_upper"].any() and not r["sat_lower"][10:].any()
    x, I, P = np.array([1.0, 0.0]), 0.0, []
    for _ in range(300):
        e = 1.0 - x[0]
        u = max(Kp * e + Ki * I - Kd * x[1], 0.0)
        I += T * e if not (u <= 0.0 and e < 0.0) else 0.0
        a = (u - 0.05) / m
        P.append(x[0])
        x = np.array([x[0] + T * x[1] + 0.5 * T**2 * a, x[1] + T * a])
    np.testing.assert_allclose(r["p"][::10][:300], P, rtol=1e-10, atol=1e-12)


def test_rejects_constant_disturbance_from_below():
    """Approach without overshoot: zero steady-state error, the integral supplies -F_d."""
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 900.0})
    c = sc.controller("pid", pole_rad_s=0.02)
    r = simulate(sc, c)
    assert r["p"].max() <= 1.0 + 1e-3
    assert abs(r["p"][-1] - 1.0) < 1e-4 and abs(r["v"][-1]) < 1e-5
    assert r["F_applied"][-1] == pytest.approx(0.01, rel=1e-3)
    assert c.design["Ki_N_per_m_s"] * integral(r)[-1] == pytest.approx(0.01, rel=1e-3)
    # a different disturbance is rejected by the same controller: nothing is hardcoded
    sc2 = make_scenario(simulation={"dt_s": 0.05, "duration_s": 900.0},
                        disturbance={"components": [{"type": "constant", "force_N": -0.03}]})
    r2 = simulate(sc2, c)
    assert abs(r2["p"][-1] - 1.0) < 1e-3 and r2["F_applied"][-1] == pytest.approx(0.03, rel=1e-2)


def test_anti_windup_at_the_upper_limit():
    """From 20 s to 170 s an extra force cancels full thrust: the mass stalls short of the
    reference at D = 1 with e > 0. Conditional integration freezes the integral; without
    it the integral grows and the mass later overshoots far past the reference."""
    profile = {"components": [{"type": "constant", "force_N": -0.01},
                              {"type": "piecewise", "segments": [
                                  {"t_start_s": 20.0, "t_end_s": 170.0, "force_N": -0.09}]}]}
    sc = make_scenario(disturbance=profile, simulation={"dt_s": 0.05, "duration_s": 600.0})
    runs = {aw: simulate(sc, sc.controller("pid", pole_rad_s=0.05, anti_windup=aw,
                                           update_interval_s=0.05)) for aw in (True, False)}
    t = runs[True]["t"][:-1]
    push = (t >= 40.0) & (t < 170.0)
    for r in runs.values():
        assert np.all(r["duty"][push] == 1.0) and np.all(r["sat_upper"][push])
        assert np.all(1.0 - r["p"][:-1][push] > 0.1)
    I_aw, I_no = integral(runs[True]), integral(runs[False])
    assert np.ptp(I_aw[push]) < 1e-9
    assert np.ptp(I_no[push]) > 50.0
    overshoot = lambda r: max(0.0, (r["p"] - 1.0).max())
    assert overshoot(runs[False]) > 4.0 * overshoot(runs[True])
    assert abs(runs[True]["p"][-1] - 1.0) < 0.05
    assert runs[False]["p"][-1] - 1.0 > 10.0


def test_anti_windup_at_the_lower_limit():
    """Start above the reference: the thruster cannot pull back, so the command is below
    zero with e < 0 while the disturbance carries the mass back. The integral is frozen
    in those intervals; without anti-windup it winds negative and the mass falls further
    below the reference before recovering."""
    sc = make_scenario(initial_state={"position_m": 1.5, "velocity_m_s": 0.0},
                       simulation={"dt_s": 0.05, "duration_s": 400.0})
    runs = {aw: simulate(sc, sc.controller("pid", pole_rad_s=0.05, anti_windup=aw,
                                           update_interval_s=0.05)) for aw in (True, False)}
    k = np.flatnonzero(runs[True]["update"])
    for aw, r in runs.items():
        coast = r["sat_lower"][k] & ((1.0 - r["p"][k]) < 0.0)
        assert coast[:200].all()                                   # first 10 s: u <= 0, e < 0
        dI = np.diff(integral(r))[coast[:-1]]
        assert np.all(dI == 0.0) if aw else np.all(dI < 0.0)
    # After the coast the command is positive again (derivative term) while e < 0, so the
    # integral does go negative with anti-windup too, but far less.
    assert integral(runs[False]).min() < 3.0 * integral(runs[True]).min() < 0.0
    undershoot = lambda r: max(0.0, (1.0 - r["p"]).max())
    assert undershoot(runs[False]) > 1.5 * undershoot(runs[True]) > 0.0
    m = result_metrics(runs[True])
    assert m["constraints_ok"] and abs(runs[True]["p"][-1] - 1.0) < 0.02


@pytest.mark.parametrize("settings, message", [
    (dict(Kp=1.0, Kd=1.0), "all of Kp, Ki and Kd"),
    (dict(Kp=1.0, Ki=0.1, Kd=1.0, pole_rad_s=0.1), "not both"),
    (dict(), "Give pole_rad_s"),
    (dict(pole_rad_s=-0.1), "positive"),
    (dict(Kp=-1.0, Ki=0.1, Kd=1.0), "nonnegative"),
    (dict(pole_rad_s=0.05, anti_windup="yes"), "true or false"),
    (dict(pole_rad_s=0.05, update_interval_s=0.0), "positive"),
    (dict(pole_rad_s="fast"), "must be a number"),
])
def test_rejects_bad_parameters(settings, message):
    with pytest.raises(ValueError, match=message):
        build(**settings)
