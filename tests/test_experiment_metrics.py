"""New metrics and statistics checked against synthetic data with known properties."""
import math

import numpy as np
import pytest

from cubesat_sim import stats
from cubesat_sim.metrics import (compute_metrics, harmonic_fit, harmonic_response,
                                 recovery_metrics)


def run_arrays(t, p, u=None, F_dist=None, p_ref=1.0, F_max=0.1):
    """A synthetic run in the simulator's array layout from a position history."""
    t, p = np.asarray(t, dtype=float), np.asarray(p, dtype=float)
    n = t.size - 1
    u = np.zeros(n) if u is None else np.asarray(u, dtype=float)
    return {"t": t, "p": p, "v": np.gradient(p, t), "p_ref": np.full(t.size, p_ref),
            "v_ref": np.zeros(t.size), "u_cmd": u, "F_applied": np.clip(u, 0.0, F_max),
            "duty": np.clip(u / F_max, 0.0, 1.0),
            "F_dist": np.full(n, -0.01) if F_dist is None else np.asarray(F_dist, dtype=float),
            "sat_upper": u >= F_max, "sat_lower": u <= 0.0,
            "update": np.ones(n, dtype=bool), "t_update": t[:-1]}


# --- harmonic regression ----------------------------------------------------------------

@pytest.mark.parametrize("amplitude, phase, bias", [(0.003, 0.4, 0.01), (1.0, -2.5, 0.0),
                                                    (2e-6, 3.0, -0.2)])
def test_harmonic_fit_recovers_amplitude_phase_and_bias(amplitude, phase, bias):
    f = 0.05
    t = np.arange(0.0, 100.0, 0.05)                              # 5 whole periods
    fit = harmonic_fit(t, bias + amplitude * np.sin(2 * np.pi * f * t + phase), f)
    assert fit["amplitude"] == pytest.approx(amplitude, rel=1e-9)
    assert fit["phase_rad"] == pytest.approx(phase, abs=1e-9)
    assert fit["bias"] == pytest.approx(bias, abs=1e-9 * max(1.0, amplitude))
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["residual_rms"] < 1e-9 * max(1.0, amplitude)


def test_harmonic_fit_in_noise_and_with_a_second_harmonic():
    rng = np.random.default_rng(0)
    f, t = 0.02, np.arange(0.0, 500.0, 0.05)                     # 10 periods
    signal = 0.01 + 0.004 * np.sin(2 * np.pi * f * t + 1.0) \
        + 0.002 * np.sin(2 * np.pi * 2 * f * t) + 0.001 * rng.standard_normal(t.size)
    fit = harmonic_fit(t, signal, f)
    assert fit["amplitude"] == pytest.approx(0.004, rel=0.02)    # orthogonal over whole periods
    assert fit["phase_rad"] == pytest.approx(1.0, abs=0.02)
    assert fit["residual_rms"] == pytest.approx(math.hypot(0.002 / math.sqrt(2), 0.001),
                                                rel=0.03)
    assert 0.6 < fit["r2"] < 0.9


def response_arrays(f, A_e, phase_e, duration=600.0, decay=None, bias=0.004):
    t = np.arange(0.0, duration + 1e-9, 0.05)
    e = bias + A_e * np.sin(2 * np.pi * f * t + phase_e)
    if decay:
        e = e + 0.5 * np.exp(-t / decay)
    return run_arrays(t, 1.0 - e)


def test_harmonic_response_gain_and_phase_convention():
    """Force A_d sin(wt + 0.3), error A_e sin(wt + 0.3 - 1.2): gain A_e / A_d and a phase
    of -1.2 rad (the error lags the force)."""
    out = harmonic_response(response_arrays(0.02, 0.006, 0.3 - 1.2), 0.02, 0.002,
                            phase_rad=0.3, periods=5)
    assert out["error_amplitude_m"] == pytest.approx(0.006, rel=1e-6)
    assert out["gain_m_per_N"] == pytest.approx(3.0, rel=1e-6)
    assert out["phase_lag_rad"] == pytest.approx(-1.2, abs=1e-6)
    assert out["error_bias_m"] == pytest.approx(0.004, abs=1e-8)
    assert out["window_periods"] == 5 and out["window_end_s"] == 600.0
    assert out["window_start_s"] == pytest.approx(600.0 - 5 / 0.02)
    assert out["amplitude_change"] < 1e-6 and out["fit_r2"] == pytest.approx(1.0)


def test_harmonic_window_holds_whole_periods_after_the_transient():
    arrays = response_arrays(0.004, 0.006, 0.0, duration=600.0)          # period 250 s
    out = harmonic_response(arrays, 0.004, 0.002, periods=5, t_min=80.0)
    assert out["window_periods"] == 2 and out["window_start_s"] == pytest.approx(100.0)
    none = harmonic_response(arrays, 0.004, 0.002, periods=5, t_min=400.0)
    assert math.isnan(none["gain_m_per_N"]) and math.isnan(none["error_amplitude_m"])


def test_harmonic_response_flags_a_transient_that_has_not_died_out():
    steady = harmonic_response(response_arrays(0.02, 0.006, 0.0), 0.02, 0.002, periods=4)
    moving = harmonic_response(response_arrays(0.02, 0.006, 0.0, decay=300.0), 0.02, 0.002,
                               periods=4)
    assert steady["amplitude_change"] < 1e-6
    assert moving["fit_r2"] < 0.9 and moving["fit_residual_rms_m"] > 1e-3


def test_zero_disturbance_amplitude_gives_no_gain():
    out = harmonic_response(response_arrays(0.02, 0.006, 0.0), 0.02, 0.0)
    assert math.isnan(out["gain_m_per_N"]) and math.isnan(out["phase_lag_rad"])
    assert out["error_amplitude_m"] == pytest.approx(0.006, rel=1e-6)    # still reported


def test_phase_is_wrapped():
    out = harmonic_response(response_arrays(0.02, 0.006, 3.0), 0.02, 0.002, phase_rad=-3.0)
    assert out["phase_lag_rad"] == pytest.approx(6.0 - 2 * np.pi, abs=1e-6)


# --- recovery, drift, saturation, boundedness -------------------------------------------

SETTINGS = {"position_tolerance_m": 0.02, "velocity_tolerance_m_s": 0.002,
            "settle_hold_s": 10.0, "steady_window_s": 60.0}


def test_recovery_time_of_an_exponential_return():
    """e(t) = 0.1 exp(-(t - 100) / 8) after t = 100 s re-enters the 20 mm band at
    100 + 8 ln 5 (the velocity band is entered earlier: 12.5 mm/s exp(...) <= 2 mm/s
    at 100 + 8 ln 6.25, which is later, so the velocity decides)."""
    t = np.arange(0.0, 300.0 + 1e-9, 0.05)
    e = np.where(t >= 100.0, 0.1 * np.exp(-(t - 100.0) / 8.0), 0.0)
    out = recovery_metrics(run_arrays(t, 1.0 - e), 100.0, SETTINGS)
    assert out["recovered"]
    assert out["recovery_time_s"] == pytest.approx(8.0 * math.log(6.25), abs=0.15)
    assert out["peak_deviation_m"] == pytest.approx(0.1, rel=1e-6)
    assert out["error_before_m"] == pytest.approx(0.0, abs=1e-12)


def test_recovery_is_undefined_when_the_band_is_not_regained():
    t = np.arange(0.0, 300.0 + 1e-9, 0.05)
    e = np.where(t >= 100.0, 0.05, 0.0)
    out = recovery_metrics(run_arrays(t, 1.0 - e), 100.0, SETTINGS)
    assert not out["recovered"] and math.isnan(out["recovery_time_s"])
    assert out["peak_deviation_m"] == pytest.approx(0.05)
    quiet = recovery_metrics(run_arrays(t, np.ones(t.size)), 100.0, SETTINGS)
    assert quiet["recovered"] and quiet["recovery_time_s"] == 0.0


def test_peak_deviation_is_relative_to_the_error_before_the_event():
    t = np.arange(0.0, 300.0 + 1e-9, 0.05)
    e = 0.01 + np.where((t >= 100.0) & (t < 110.0), 0.03, 0.0)
    out = recovery_metrics(run_arrays(t, 1.0 - e), 100.0, SETTINGS)
    assert out["error_before_m"] == pytest.approx(0.01)
    assert out["peak_deviation_m"] == pytest.approx(0.03)
    assert out["peak_abs_error_after_m"] == pytest.approx(0.04)


def test_drift_bias_and_error_statistics():
    """e(t) = 2 mm + 10 um/s (t - 270): slope, mean and RMS over the last 60 s."""
    t = np.arange(0.0, 300.0 + 1e-9, 0.05)
    e = 0.002 + 1e-5 * (t - 270.0)
    metrics = compute_metrics(run_arrays(t, 1.0 - e), SETTINGS)
    assert metrics["ss_drift_m_s"] == pytest.approx(1e-5, rel=1e-9)
    assert metrics["ss_mean_error_m"] == pytest.approx(0.002, abs=1e-9)
    assert metrics["ss_max_abs_error_m"] == pytest.approx(0.002 + 1e-5 * 30.0)
    assert metrics["mean_error_m"] == pytest.approx(np.mean(e))
    assert metrics["rms_error_m"] == pytest.approx(np.sqrt(np.mean(e**2)))
    assert metrics["bounded"]


def test_saturation_fractions_and_thrust_statistics():
    t = np.arange(0.0, 100.0 + 1e-9, 0.05)
    n = t.size - 1
    u = np.zeros(n)
    u[: n // 4] = 0.2                      # a quarter of the run above the limit
    u[n // 4: n // 2] = 0.04               # a quarter inside the range
    metrics = compute_metrics(run_arrays(t, np.ones(t.size), u=u), SETTINGS, F_cap=0.1)
    assert metrics["sat_upper_fraction"] == pytest.approx(0.25)
    assert metrics["sat_lower_fraction"] == pytest.approx(0.5)
    assert metrics["thrust_max_N"] == pytest.approx(0.1)
    assert metrics["thrust_mean_N"] == pytest.approx(0.25 * 0.1 + 0.25 * 0.04)
    assert metrics["impulse_N_s"] == pytest.approx(100.0 * (0.25 * 0.1 + 0.25 * 0.04))


def test_boundedness_is_an_empirical_flag():
    t = np.arange(0.0, 300.0 + 1e-9, 0.05)
    growing = compute_metrics(run_arrays(t, 1.0 - 0.001 * t), SETTINGS)          # ends at 0.3 m
    assert growing["finite"] and not growing["bounded"]
    excursion = compute_metrics(run_arrays(t, 1.0 - 20.0 * np.exp(-t / 5.0)), SETTINGS)
    assert not excursion["bounded"]                                             # 20 m > 10 m
    diverged = compute_metrics(run_arrays(t, np.full(t.size, np.nan)), SETTINGS)
    assert not diverged["finite"] and not diverged["bounded"]


# --- statistics -------------------------------------------------------------------------

def test_describe_matches_closed_forms():
    values = np.arange(1.0, 101.0)                          # 1 .. 100
    out = stats.describe(values)
    assert out["n"] == 100 and out["n_undefined"] == 0
    assert out["mean"] == pytest.approx(50.5)
    assert out["std"] == pytest.approx(math.sqrt(100 * 101 / 12))       # ddof = 1
    assert out["q50"] == pytest.approx(50.5) and out["q05"] == pytest.approx(5.95)
    assert out["min"] == 1.0 and out["max"] == 100.0
    assert out["cvar"] == pytest.approx(np.mean(np.arange(81.0, 101.0)))  # worst 20 %
    half = 1.9842169515086827 * out["std"] / 10.0                        # t(0.975, 99)
    assert out["ci_low"] == pytest.approx(50.5 - half)
    assert out["ci_high"] == pytest.approx(50.5 + half)


def test_cvar_uses_the_ceiling_of_the_tail_count():
    assert stats.cvar([1.0, 2.0, 3.0], 0.2) == 3.0                       # ceil(0.6) = 1
    assert stats.cvar([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.2) == pytest.approx(5.5)   # ceil(1.2) = 2
    assert stats.cvar([1.0, 2.0, 3.0], 0.2, upper=False) == 1.0


def test_undefined_values_are_counted_not_averaged():
    out = stats.describe([1.0, None, float("nan"), 3.0, ""])
    assert out["n"] == 2 and out["n_undefined"] == 3 and out["mean"] == 2.0
    empty = stats.describe([None, float("nan")])
    assert empty["n"] == 0 and math.isnan(empty["mean"])


def test_mean_interval_covers_the_true_mean_at_the_nominal_rate():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(2000):
        lo, hi = stats.mean_interval(rng.normal(3.0, 2.0, size=8))
        hits += lo <= 3.0 <= hi
    assert hits / 2000 == pytest.approx(0.95, abs=0.015)


def test_wilson_interval_values():
    lo, hi = stats.rate_interval(8, 10)
    assert (lo, hi) == pytest.approx((0.4901625, 0.9433178), abs=1e-6)
    assert stats.rate_interval(0, 10)[0] == 0.0
    assert stats.rate_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-12)
    assert stats.rate_interval(0, 10)[1] == pytest.approx(0.2775328, abs=1e-6)


def test_bootstrap_interval_is_seeded_and_brackets_the_median():
    values = np.random.default_rng(2).normal(10.0, 1.0, size=200)
    a = stats.bootstrap_interval(values, seed=3)
    assert a == stats.bootstrap_interval(values, seed=3)
    assert a[0] < np.median(values) < a[1] and a[1] - a[0] < 0.6


def rows_for_summary():
    rows = []
    for controller, offset in (("pid", 0.0), ("lqr", 10.0)):
        for i in range(10):
            rows.append({"controller": controller, "family": "nominal", "replicate": i,
                         "status": "ok", "finite": True, "constraints_ok": True,
                         "settled": i < 8, "bounded": True, "iae": offset + i,
                         "settling_time_s": float(i) if i < 8 else None})
    rows[3]["status"] = "error: boom"                       # pid, replicate 3: did not run
    rows[3].update(finite=None, settled=None, iae=None, settling_time_s=None)
    rows[14]["finite"] = False                              # lqr, replicate 4: diverged
    return rows


def test_summary_counts_failures_and_keeps_them_in_the_rates():
    summary = {row["controller"]: row for row in stats.summarize(
        rows_for_summary(), ["controller"], ["iae", "settling_time_s"])}
    pid, lqr = summary["pid"], summary["lqr"]
    assert (pid["n_runs"], pid["n_failed"], pid["failure_rate"]) == (10, 1, 0.1)
    assert (lqr["n_runs"], lqr["n_failed"]) == (10, 1)
    assert pid["iae__n"] == 9 and pid["iae__mean"] == pytest.approx((45 - 3) / 9)
    assert lqr["iae__mean"] == pytest.approx(10.0 + (45 - 4) / 9)
    # settled: 8 of 10 before the failures; the failed runs (both settled ones) count as not
    assert pid["settled__rate"] == pytest.approx(0.7)
    assert lqr["settled__rate"] == pytest.approx(0.7)
    assert pid["settled__ci_low"] < 0.7 < pid["settled__ci_high"]
    # settling time: defined for the settled runs that did not fail
    assert pid["settling_time_s__n"] == 7 and pid["settling_time_s__n_undefined"] == 2


def test_paired_differences():
    rows = []
    for i in range(12):
        for family, value in (("nominal", 10.0 + i), ("ensemble", 9.0 + i + 0.1 * (i % 3))):
            rows.append({"family": family, "condition": f"c{i}", "controller": "pid",
                         "status": "ok", "finite": True, "constraints_ok": True, "iae": value})
    rows[1]["finite"] = False                                   # ensemble run of c0 failed
    rows.append({"family": "nominal", "condition": "extra", "controller": "pid",
                 "status": "ok", "finite": True, "constraints_ok": True, "iae": 1.0})
    (out,) = stats.paired_differences(rows, "iae", "family", "nominal", "ensemble",
                                      pair_by=("condition",), by=("controller",))
    expected = np.array([-1.0 + 0.1 * (i % 3) for i in range(1, 12)])
    assert out["n_pairs"] == 11 and out["n_incomplete"] == 2
    assert out["mean"] == pytest.approx(np.mean(expected))
    assert out["fraction_b_lower"] == 1.0
    assert out["sign_test_p"] == pytest.approx(2 * 0.5**11)
    assert out["ci_low"] < out["mean"] < out["ci_high"] < 0.0


def test_degradation_relative_to_the_baseline_condition():
    rows = []
    for controller, base in (("pid", 2.0), ("lqr", 4.0)):
        for condition, factor, baseline in (("c0", 1.0, True), ("c1", 1.5, False)):
            rows.append({"controller": controller, "family": "nominal", "replicate": 0,
                         "controller_seed": 0, "condition": condition,
                         "is_baseline": baseline, "status": "ok", "finite": True,
                         "constraints_ok": True, "iae": base * factor})
    rows.append({"controller": "mpc", "family": "nominal", "replicate": 0,
                 "controller_seed": 0, "condition": "c1", "is_baseline": False,
                 "status": "ok", "finite": True, "constraints_ok": True, "iae": 1.0})
    missing = stats.add_degradation(rows, ["iae"])
    assert missing == 1 and math.isnan(rows[-1]["iae__ratio"])
    assert rows[1]["iae__ratio"] == pytest.approx(1.5) and rows[1]["iae__delta"] == pytest.approx(1.0)
    assert rows[3]["iae__delta"] == pytest.approx(2.0)
    assert rows[0]["iae__ratio"] == 1.0 and rows[0]["iae__delta"] == 0.0
