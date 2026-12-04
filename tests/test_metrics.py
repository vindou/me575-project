"""Metrics against trajectories with known answers."""
import math

import numpy as np
import pytest

from cubesat_sim.metrics import DEFAULT_SETTINGS, compute_metrics, metric_settings


def arrays(p, v=None, F=None, dt=0.1, p_ref=1.0, hold=1):
    p = np.asarray(p, dtype=float)
    n = p.size - 1
    v = np.gradient(p, dt) if v is None else np.asarray(v, dtype=float)
    F = np.zeros(n) if F is None else np.asarray(F, dtype=float)
    return {"t": np.arange(n + 1) * dt, "p": p, "v": v, "p_ref": np.full(n + 1, p_ref),
            "v_ref": np.zeros(n + 1), "F_applied": F, "u_cmd": F.copy(),
            "sat_upper": F >= 0.1, "sat_lower": F <= 0.0, "update": np.arange(n) % hold == 0}


def exponential(tau=5.0, T=100.0, dt=0.01):
    t = np.arange(int(round(T / dt)) + 1) * dt
    return t, 1.0 - np.exp(-t / tau), np.exp(-t / tau) / tau


def test_first_order_response():
    """p = 1 - exp(-t / tau): closed forms for every time metric."""
    tau, T, dt = 5.0, 100.0, 0.01
    t, p, v = exponential(tau, T, dt)
    settings = {"position_tolerance_m": 0.02, "velocity_tolerance_m_s": 1.0}
    m = compute_metrics(arrays(p, v, dt=dt), settings)
    assert m["rise_time_s"] == pytest.approx(tau * math.log(9.0), abs=dt)
    assert m["settling_time_s"] == pytest.approx(tau * math.log(50.0), abs=dt)
    assert m["settled"] and m["overshoot_m"] == 0.0 and m["overshoot_fraction"] == 0.0
    assert m["iae_m_s"] == pytest.approx(tau * (1 - math.exp(-T / tau)), rel=1e-5)
    assert m["ise_m2_s"] == pytest.approx(tau / 2 * (1 - math.exp(-2 * T / tau)), rel=1e-5)
    assert m["peak_abs_error_m"] == 1.0 and m["peak_speed_m_s"] == pytest.approx(1 / tau)
    assert m["final_position_error_m"] == pytest.approx(math.exp(-T / tau))
    # the velocity tolerance can be the binding one: |v| <= 0.002 at t = tau ln(1 / (0.002 tau))
    m = compute_metrics(arrays(p, v, dt=dt), {"position_tolerance_m": 0.5,
                                              "velocity_tolerance_m_s": 0.002})
    assert m["settling_time_s"] == pytest.approx(tau * math.log(1 / (0.002 * tau)), abs=dt)


def test_overshoot_and_steady_window():
    t = np.arange(3001) * 0.1
    p = 1.0 + 0.3 * np.exp(-t / 20.0) * np.sin(2 * np.pi * t / 40.0) - np.exp(-t / 4.0)
    m = compute_metrics(arrays(p, dt=0.1))
    assert m["overshoot_m"] == pytest.approx(p.max() - 1.0)
    assert m["overshoot_fraction"] == pytest.approx(p.max() - 1.0)
    # constant offset in the steady window
    p = np.where(t < 100.0, t / 100.0 * 0.97, 0.97)
    m = compute_metrics(arrays(p, v=np.zeros_like(p), dt=0.1), {"steady_window_s": 50.0})
    assert m["ss_mean_error_m"] == pytest.approx(0.03) and m["ss_rms_error_m"] == pytest.approx(0.03)
    assert m["ss_rms_velocity_m_s"] == 0.0
    # a negative step: overshoot is measured in the direction of travel
    m = compute_metrics(arrays([2.0, 1.5, 0.9, 0.8, 1.0, 1.0], v=np.zeros(6), p_ref=1.0))
    assert m["overshoot_m"] == pytest.approx(0.2) and m["overshoot_fraction"] == pytest.approx(0.2)


def test_steady_state_rms_of_a_sinusoid():
    t = np.arange(20001) * 0.01
    p = 1.0 + 0.004 * np.sin(2 * np.pi * t / 10.0)
    v = 0.004 * 2 * np.pi / 10.0 * np.cos(2 * np.pi * t / 10.0)
    m = compute_metrics(arrays(p, v, dt=0.01), {"steady_window_s": 100.0})
    assert m["ss_rms_error_m"] == pytest.approx(0.004 / math.sqrt(2), rel=1e-3)
    assert m["ss_rms_velocity_m_s"] == pytest.approx(0.004 * 2 * np.pi / 10.0 / math.sqrt(2), rel=1e-3)
    assert abs(m["ss_mean_error_m"]) < 1e-6


def test_unsettled_runs_report_no_settling_time():
    t, p, v = exponential(tau=5.0, T=100.0, dt=0.01)
    never = compute_metrics(arrays(0.9 * p, 0.9 * v, dt=0.01))             # stays 0.1 m short
    assert math.isnan(never["settling_time_s"]) and never["settled"] is False
    # enters the band only 5 s before the end: shorter than settle_hold_s = 10 s
    late = np.where(t < 95.0, 0.9, 1.0)
    m = compute_metrics(arrays(late, np.zeros_like(late), dt=0.01))
    assert math.isnan(m["settling_time_s"]) and not m["settled"]
    m = compute_metrics(arrays(late, np.zeros_like(late), dt=0.01), {"settle_hold_s": 4.0})
    assert m["settled"] and m["settling_time_s"] == pytest.approx(95.0, abs=0.011)
    # leaves the band again at the very end
    bounce = np.where(t > 99.5, 1.2, p)
    assert not compute_metrics(arrays(bounce, v, dt=0.01))["settled"]
    # never reaches 90 %: no rise time
    assert math.isnan(compute_metrics(arrays(0.5 * p, 0.5 * v, dt=0.01))["rise_time_s"])
    # always inside the band
    assert compute_metrics(arrays(np.ones(200), np.zeros(200)))["settling_time_s"] == 0.0


def test_actuation_metrics_use_exactly_the_intervals():
    F = np.array([0.1, 0.1, 0.0, 0.05, 0.05, 0.0])                         # 6 intervals
    a = arrays(np.linspace(0, 1, 7), F=F, dt=0.5, hold=2)
    m = compute_metrics(a, F_cap=0.1)
    assert m["impulse_N_s"] == pytest.approx(0.3 * 0.5)
    assert m["control_energy_N2_s"] == pytest.approx((2 * 0.01 + 2 * 0.0025) * 0.5)
    assert m["control_variation_N"] == pytest.approx(0.1 + 0.05 + 0.05)
    assert m["time_sat_upper_s"] == pytest.approx(1.0) and m["time_sat_lower_s"] == pytest.approx(1.0)
    assert m["controller_evaluations"] == 3
    assert m["constraints_ok"] and m["finite"]
    a["F_applied"] = F * 1.5
    assert not compute_metrics(a, F_cap=0.1)["constraints_ok"]
    a["F_applied"] = -F
    assert not compute_metrics(a)["constraints_ok"]


def test_non_finite_run():
    a = arrays(np.r_[np.linspace(0, 1, 50), np.nan])
    m = compute_metrics(a)
    assert m["finite"] is False and m["constraints_ok"] is False and m["settled"] is False
    assert math.isnan(m["settling_time_s"]) and math.isnan(m["iae_m_s"])


def test_metric_settings_validation():
    assert metric_settings() == DEFAULT_SETTINGS
    assert metric_settings({"steady_window_s": 30})["steady_window_s"] == 30.0
    for bad, message in (({"tolerance": 1.0}, "unknown keys"), ({"steady_window_s": -1.0}, "nonnegative"),
                         ({"rise_low": 0.95}, "rise_low < rise_high"), ([1], "must be a mapping")):
        with pytest.raises(ValueError, match=message):
            metric_settings(bad)
