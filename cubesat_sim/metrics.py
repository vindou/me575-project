"""Performance metrics, computed the same way for every controller.

All metrics use the TRUE state and the APPLIED thrust, never the measurements. Inputs
follow the array conventions of sim.py: state samples p, v at t[0..N]; interval values
F_applied etc. for the N intervals [t[k], t[k+1]). With e_k = p_ref - p_k,
step = p_ref - p_0, dt the plant step and T = t[N]:

  final_position_error_m      e_N
  ss_mean_error_m             mean of e over the steady window  t >= T - steady_window_s
  ss_rms_error_m              sqrt(mean e^2) over the steady window
  ss_rms_velocity_m_s         sqrt(mean (v - v_ref)^2) over the steady window
  peak_abs_error_m            max |e_k|
  overshoot_m                 max(0, max_k sign(step) (p_k - p_ref))
  overshoot_fraction          overshoot_m / |step|                       (NaN if step = 0)
  rise_time_s                 time from rise_low to rise_high of the step (first
                              crossings, linear interpolation); NaN if not reached
  settling_time_s             earliest t_s with |e| <= position_tolerance_m and
                              |v - v_ref| <= velocity_tolerance_m_s at every sample
                              t >= t_s. Reported only if t_s <= T - settle_hold_s, i.e.
                              the band is held for at least settle_hold_s; otherwise NaN
  settled                     whether settling_time_s is defined
  iae_m_s                     integral of |e| dt (trapezoid)
  ise_m2_s                    integral of e^2 dt (trapezoid)
  peak_speed_m_s              max |v_k|
  impulse_N_s                 sum F_applied[k] dt   (exact: thrust is piecewise constant).
                              Thrust impulse only; not a propellant mass (no Isp model)
  control_energy_N2_s         sum F_applied[k]^2 dt
  control_variation_N         sum |F_applied[k] - F_applied[k-1]|, k = 1..N-1
  time_sat_upper_s            dt * number of intervals with u_cmd >= F_max (true plant)
  time_sat_lower_s            dt * number of intervals with u_cmd <= 0
  controller_evaluations      number of controller updates
  finite                      every state and force sample is finite
  constraints_ok              0 <= F_applied <= effectiveness * F_max in every interval

The terminal state sample t[N] has no interval after it, so the interval sums have exactly
N terms and no terminal command is involved.
"""
import math

import numpy as np

DEFAULT_SETTINGS = {
    "position_tolerance_m": 0.02,
    "velocity_tolerance_m_s": 0.002,
    "settle_hold_s": 10.0,
    "steady_window_s": 60.0,
    "rise_low": 0.1,
    "rise_high": 0.9,
}

UNITS = {
    "final_position_error_m": "m", "ss_mean_error_m": "m", "ss_rms_error_m": "m",
    "ss_rms_velocity_m_s": "m/s", "peak_abs_error_m": "m", "overshoot_m": "m",
    "overshoot_fraction": "-", "rise_time_s": "s", "settling_time_s": "s", "settled": "bool",
    "iae_m_s": "m s", "ise_m2_s": "m^2 s", "peak_speed_m_s": "m/s", "impulse_N_s": "N s",
    "control_energy_N2_s": "N^2 s", "control_variation_N": "N", "time_sat_upper_s": "s",
    "time_sat_lower_s": "s", "controller_evaluations": "-", "finite": "bool",
    "constraints_ok": "bool",
}


def metric_settings(overrides=None):
    """DEFAULT_SETTINGS with checked overrides."""
    overrides = overrides or {}
    if not isinstance(overrides, dict):
        raise ValueError("metrics must be a mapping")
    extra = set(overrides) - set(DEFAULT_SETTINGS)
    if extra:
        raise ValueError(f"metrics has unknown keys: {', '.join(sorted(extra))}")
    settings = {**DEFAULT_SETTINGS, **overrides}
    for name, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0.0:
            raise ValueError(f"metrics.{name} must be a finite nonnegative number")
        settings[name] = float(value)
    if not 0.0 <= settings["rise_low"] < settings["rise_high"] <= 1.0:
        raise ValueError("metrics needs 0 <= rise_low < rise_high <= 1")
    return settings


def _first_crossing(t, s, level):
    """Time at which s first reaches `level` (linear interpolation); NaN if never."""
    above = np.flatnonzero(s >= level)
    if above.size == 0:
        return math.nan
    k = above[0]
    if k == 0:
        return float(t[0])
    return float(t[k - 1] + (level - s[k - 1]) * (t[k] - t[k - 1]) / (s[k] - s[k - 1]))


def _trapezoid(y, dt):
    return float(dt * (np.sum(y) - 0.5 * (y[0] + y[-1])))


def compute_metrics(arrays, settings=None, F_cap=None):
    """Metrics of one run.

    arrays   : SimResult.arrays (or any mapping with the same keys).
    settings : overrides of DEFAULT_SETTINGS.
    F_cap    : largest thrust the true plant can apply (effectiveness * F_max), for
               constraints_ok; if None the check uses only F_applied >= 0.
    """
    s = metric_settings(settings)
    t, p, v = (np.asarray(arrays[k], dtype=float) for k in ("t", "p", "v"))
    p_ref = np.asarray(arrays["p_ref"], dtype=float)
    v_ref = np.asarray(arrays["v_ref"], dtype=float)
    F = np.asarray(arrays["F_applied"], dtype=float)
    dt = float(t[1] - t[0])
    T = float(t[-1])
    finite = bool(np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and np.all(np.isfinite(F))
                  and np.all(np.isfinite(np.asarray(arrays["u_cmd"], dtype=float))))
    e = p_ref - p
    ev = v - v_ref
    step = float(p_ref[0] - p[0])
    out = {name: math.nan for name in UNITS}
    out.update(finite=finite, settled=False,
               controller_evaluations=int(np.count_nonzero(arrays["update"])),
               constraints_ok=bool(finite and np.all(F >= 0.0)
                                   and (F_cap is None or np.all(F <= F_cap * (1 + 1e-12)))))
    if not finite:
        return out

    window = t >= T - s["steady_window_s"]
    out["final_position_error_m"] = float(e[-1])
    out["ss_mean_error_m"] = float(np.mean(e[window]))
    out["ss_rms_error_m"] = float(np.sqrt(np.mean(e[window] ** 2)))
    out["ss_rms_velocity_m_s"] = float(np.sqrt(np.mean(ev[window] ** 2)))
    out["peak_abs_error_m"] = float(np.max(np.abs(e)))
    out["peak_speed_m_s"] = float(np.max(np.abs(v)))
    out["iae_m_s"] = _trapezoid(np.abs(e), dt)
    out["ise_m2_s"] = _trapezoid(e**2, dt)

    if step != 0.0:
        sign = math.copysign(1.0, step)
        out["overshoot_m"] = float(max(0.0, np.max(sign * (p - p_ref))))
        out["overshoot_fraction"] = out["overshoot_m"] / abs(step)
        progress = (p - p[0]) / step
        t_low = _first_crossing(t, progress, s["rise_low"])
        t_high = _first_crossing(t, progress, s["rise_high"])
        out["rise_time_s"] = t_high - t_low

    outside = np.flatnonzero((np.abs(e) > s["position_tolerance_m"])
                             | (np.abs(ev) > s["velocity_tolerance_m_s"]))
    if outside.size == 0:
        t_settle = float(t[0])
    elif outside[-1] == t.size - 1:
        t_settle = math.inf
    else:
        t_settle = float(t[outside[-1] + 1])
    if t_settle <= T - s["settle_hold_s"] + 1e-9:
        out["settling_time_s"] = t_settle
        out["settled"] = True

    out["impulse_N_s"] = float(np.sum(F) * dt)
    out["control_energy_N2_s"] = float(np.sum(F**2) * dt)
    out["control_variation_N"] = float(np.sum(np.abs(np.diff(F))))
    out["time_sat_upper_s"] = float(np.count_nonzero(arrays["sat_upper"]) * dt)
    out["time_sat_lower_s"] = float(np.count_nonzero(arrays["sat_lower"]) * dt)
    return out


def window_metrics(arrays, t_start, t_end):
    """Tracking over the time window [t_start, t_end] of a run: mean, RMS and largest
    absolute position error and RMS velocity error (true state). Used to compare a
    finite-window accuracy with a later one in long runs."""
    t = np.asarray(arrays["t"], dtype=float)
    inside = (t >= t_start - 1e-9) & (t <= t_end + 1e-9)
    if not np.any(inside):
        raise ValueError(f"the window [{t_start}, {t_end}] s holds no samples")
    e = (np.asarray(arrays["p_ref"], dtype=float) - np.asarray(arrays["p"], dtype=float))[inside]
    ev = (np.asarray(arrays["v"], dtype=float) - np.asarray(arrays["v_ref"], dtype=float))[inside]
    return {"t_start_s": float(t_start), "t_end_s": float(t_end),
            "mean_error_m": float(np.mean(e)), "rms_error_m": float(np.sqrt(np.mean(e**2))),
            "max_abs_error_m": float(np.max(np.abs(e))),
            "rms_velocity_m_s": float(np.sqrt(np.mean(ev**2)))}


def result_metrics(result, settings=None):
    """Metrics of a SimResult, with the settings and the true plant stored in its metadata."""
    plant = result.meta["true_plant"]
    if settings is None:
        settings = result.meta.get("metrics_settings")
    return compute_metrics(result.arrays, settings,
                           F_cap=plant["effectiveness"] * plant["F_max_N"])
