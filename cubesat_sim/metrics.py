"""Performance metrics, computed the same way for every controller.

All metrics use the TRUE state and the APPLIED thrust, never the measurements. Inputs
follow the array conventions of sim.py: state samples p, v at t[0..N]; interval values
F_applied etc. for the N intervals [t[k], t[k+1]). With e_k = p_ref - p_k,
step = p_ref - p_0, dt the plant step and T = t[N]:

  final_position_error_m      e_N
  mean_error_m, rms_error_m   mean and RMS of e over the whole run
  ss_mean_error_m             mean of e over the steady window  t >= T - steady_window_s
  ss_rms_error_m              sqrt(mean e^2) over the steady window
  ss_std_error_m              standard deviation of e over the steady window, so that
                              ss_rms_error_m^2 = ss_mean_error_m^2 + ss_std_error_m^2
  ss_in_band_fraction         fraction of the steady-window samples with |e| and
                              |v - v_ref| inside the settling tolerances
  ss_rms_velocity_m_s         sqrt(mean (v - v_ref)^2) over the steady window
  ss_max_abs_error_m          max |e| over the steady window
  ss_drift_m_s                residual drift: least-squares slope of e over the steady window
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
  peak_forward_speed_m_s      max_k sign(step) v_k: the largest speed towards the reference
  time_at_peak_forward_speed_s, error_at_peak_forward_speed_m
                              time of that maximum and the distance left to the reference
                              there, sign(step) e. Taken as the onset of braking: the net
                              force changes sign at this instant        (NaN if step = 0)
  impulse_N_s                 sum F_applied[k] dt   (exact: thrust is piecewise constant).
                              Thrust impulse only; not a propellant mass (no Isp model)
  control_energy_N2_s         sum F_applied[k]^2 dt
  control_variation_N         sum |F_applied[k] - F_applied[k-1]|, k = 1..N-1
  time_sat_upper_s            dt * number of intervals with u_cmd >= F_max (true plant)
  time_sat_lower_s            dt * number of intervals with u_cmd <= 0
  sat_upper_fraction, sat_lower_fraction   the two saturation times divided by T
  thrust_mean_N, thrust_std_N, thrust_max_N   statistics of F_applied over the intervals
  time_no_braking_s           dt * number of intervals with F_dist >= 0: the external force
                              does not decelerate the mass, so nothing can brake it
  time_no_forward_s           dt * number of intervals with F_dist <= -F_cap: full thrust
                              cannot accelerate the mass forward (needs F_cap)
  bounded                     empirical boundedness over the simulated time only:
                              finite, max |e| <= bound_error_m over the run and
                              max |e| <= bound_final_error_m over the steady window.
                              Not a stability statement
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
    "bound_error_m": 10.0,          # boundedness: largest |e| allowed at any time
    "bound_final_error_m": 0.1,     # boundedness: largest |e| allowed in the steady window
}

UNITS = {
    "final_position_error_m": "m", "ss_mean_error_m": "m", "ss_rms_error_m": "m",
    "ss_rms_velocity_m_s": "m/s", "peak_abs_error_m": "m", "overshoot_m": "m",
    "overshoot_fraction": "-", "rise_time_s": "s", "settling_time_s": "s", "settled": "bool",
    "iae_m_s": "m s", "ise_m2_s": "m^2 s", "peak_speed_m_s": "m/s", "impulse_N_s": "N s",
    "control_energy_N2_s": "N^2 s", "control_variation_N": "N", "time_sat_upper_s": "s",
    "time_sat_lower_s": "s", "controller_evaluations": "-", "finite": "bool",
    "constraints_ok": "bool",
    "mean_error_m": "m", "rms_error_m": "m", "ss_max_abs_error_m": "m", "ss_drift_m_s": "m/s",
    "sat_upper_fraction": "-", "sat_lower_fraction": "-", "thrust_mean_N": "N",
    "thrust_std_N": "N", "thrust_max_N": "N", "time_no_braking_s": "s",
    "time_no_forward_s": "s", "bounded": "bool",
    "ss_std_error_m": "m", "ss_in_band_fraction": "-", "peak_forward_speed_m_s": "m/s",
    "time_at_peak_forward_speed_s": "s", "error_at_peak_forward_speed_m": "m",
    "opt_iterations_mean": "-", "opt_iterations_max": "-", "opt_iterations_first": "-",
    "opt_cost_mean": "-", "opt_cost_ss_mean": "-", "opt_cost_decrease_mean": "-",
    "opt_grad_norm_median": "-", "opt_grad_norm_ss_median": "-",
    "opt_nonfinite_fraction": "-", "opt_cost_increase_fraction": "-",
    "opt_ess_mean": "-", "opt_ess_ss_mean": "-", "opt_ess_min": "-",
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
    out.update(finite=finite, settled=False, bounded=False,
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
    out["ss_std_error_m"] = float(np.std(e[window]))
    out["ss_in_band_fraction"] = float(np.mean(
        (np.abs(e[window]) <= s["position_tolerance_m"])
        & (np.abs(ev[window]) <= s["velocity_tolerance_m_s"])))
    out["mean_error_m"] = float(np.mean(e))
    out["rms_error_m"] = float(np.sqrt(np.mean(e**2)))
    out["ss_max_abs_error_m"] = float(np.max(np.abs(e[window])))
    tw = t[window] - np.mean(t[window])
    out["ss_drift_m_s"] = float(np.sum(tw * e[window]) / np.sum(tw**2)) if tw.size > 1 else 0.0
    out["peak_abs_error_m"] = float(np.max(np.abs(e)))
    out["bounded"] = bool(out["peak_abs_error_m"] <= s["bound_error_m"]
                          and out["ss_max_abs_error_m"] <= s["bound_final_error_m"])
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
        k_peak = int(np.argmax(sign * v))
        out["peak_forward_speed_m_s"] = float(sign * v[k_peak])
        out["time_at_peak_forward_speed_s"] = float(t[k_peak])
        out["error_at_peak_forward_speed_m"] = float(sign * e[k_peak])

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
    out["sat_upper_fraction"] = out["time_sat_upper_s"] / T
    out["sat_lower_fraction"] = out["time_sat_lower_s"] / T
    out["thrust_mean_N"] = float(np.mean(F))
    out["thrust_std_N"] = float(np.std(F))
    out["thrust_max_N"] = float(np.max(F))
    if "F_dist" in arrays:
        F_dist = np.asarray(arrays["F_dist"], dtype=float)
        out["time_no_braking_s"] = float(np.count_nonzero(F_dist >= 0.0) * dt)
        if F_cap is not None:
            out["time_no_forward_s"] = float(np.count_nonzero(F_dist <= -F_cap) * dt)
    return out


def window_metrics(arrays, t_start, t_end, settings=None):
    """Tracking and actuation over the time window [t_start, t_end] of a run (true state,
    applied thrust). Used to compare a finite-window accuracy with a later one in long
    runs and as the regulation evaluation window of the noise experiments.

      mean_error_m, std_error_m, rms_error_m   signed bias, fluctuation about it and
                              their combination: rms^2 = mean^2 + std^2
      max_abs_error_m, rms_velocity_m_s
      in_band_fraction        fraction of the samples with |e| and |v - v_ref| inside the
                              settling tolerances of `settings`

    and, if the arrays hold the thrust, from the plant intervals that start in the window:

      thrust_mean_N, thrust_std_N   mean of the applied thrust and RMS fluctuation about it
      command_std_N           the same fluctuation of the unclipped command u_cmd
      thrust_variation_N_per_s      sum |F_j - F_(j-1)| over successive controller updates
                              divided by the window length
      control_energy_N2_s     sum F^2 dt
      sat_upper_fraction, sat_lower_fraction   fraction of the time with the command at
                              or above F_max, at or below zero
      thrust_lag1_autocorrelation   sum x_j x_(j+1) / sum x_j^2 of the update sequence
                              x_j = F_j - mean F. -1 for a pure period-two alternation,
                              near 0 for uncorrelated fluctuations (NaN for constant thrust)
      thrust_nyquist_fraction fraction of the power of x_j (periodogram, mean removed) at
                              frequencies of at least 0.9 times the Nyquist frequency of
                              the controller. About 0.1 for a white sequence, 1 for a pure
                              period-two alternation (NaN for constant thrust)

    These describe the thrust sequence; an alternating or noisy command is not by itself
    an instability."""
    s = metric_settings(settings)
    t = np.asarray(arrays["t"], dtype=float)
    inside = (t >= t_start - 1e-9) & (t <= t_end + 1e-9)
    if not np.any(inside):
        raise ValueError(f"the window [{t_start}, {t_end}] s holds no samples")
    e = (np.asarray(arrays["p_ref"], dtype=float) - np.asarray(arrays["p"], dtype=float))[inside]
    ev = (np.asarray(arrays["v"], dtype=float) - np.asarray(arrays["v_ref"], dtype=float))[inside]
    out = {"t_start_s": float(t_start), "t_end_s": float(t_end),
           "mean_error_m": float(np.mean(e)), "rms_error_m": float(np.sqrt(np.mean(e**2))),
           "max_abs_error_m": float(np.max(np.abs(e))),
           "rms_velocity_m_s": float(np.sqrt(np.mean(ev**2))),
           "std_error_m": float(np.std(e)),
           "in_band_fraction": float(np.mean((np.abs(e) <= s["position_tolerance_m"])
                                             & (np.abs(ev) <= s["velocity_tolerance_m_s"])))}
    if "F_applied" not in arrays:
        return out
    steps = (t[:-1] >= t_start - 1e-9) & (t[:-1] < t_end - 1e-9)
    if not np.any(steps):
        return out
    F = np.asarray(arrays["F_applied"], dtype=float)
    dt = float(t[1] - t[0])
    out.update(thrust_mean_N=float(np.mean(F[steps])), thrust_std_N=float(np.std(F[steps])),
               control_energy_N2_s=float(np.sum(F[steps] ** 2) * dt))
    if "u_cmd" in arrays:
        out["command_std_N"] = float(np.std(np.asarray(arrays["u_cmd"], dtype=float)[steps]))
    for name in ("sat_upper", "sat_lower"):
        if name in arrays:
            out[f"{name}_fraction"] = float(np.mean(np.asarray(arrays[name])[steps]))
    update = np.asarray(arrays["update"], dtype=bool) if "update" in arrays \
        else np.ones(F.size, dtype=bool)
    out.update(thrust_sequence_metrics(F[steps & update]))
    out["thrust_variation_N_per_s"] = out.pop("variation_N") / (np.count_nonzero(steps) * dt)
    return out


def thrust_sequence_metrics(sequence, band=0.9):
    """Diagnostics of a thrust sequence sampled once per controller update:
    variation_N = sum |F_j - F_(j-1)|, thrust_lag1_autocorrelation and
    thrust_nyquist_fraction (see window_metrics). The last two are NaN for fewer than 8
    samples or a constant sequence."""
    F = np.asarray(sequence, dtype=float)
    out = {"variation_N": float(np.sum(np.abs(np.diff(F)))) if F.size > 1 else 0.0,
           "thrust_lag1_autocorrelation": math.nan, "thrust_nyquist_fraction": math.nan}
    x = F - np.mean(F) if F.size else F
    power = float(np.sum(x**2))
    if F.size < 8 or power <= 1e-24 * F.size:
        return out
    out["thrust_lag1_autocorrelation"] = float(np.sum(x[1:] * x[:-1]) / power)
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    spectrum[1:(F.size + 1) // 2] *= 2.0            # one-sided: double all but DC, Nyquist
    frequency = np.fft.rfftfreq(F.size)             # cycles per update; Nyquist = 0.5
    out["thrust_nyquist_fraction"] = float(np.sum(spectrum[frequency >= band * 0.5 - 1e-12])
                                           / np.sum(spectrum[1:]))
    return out


def optimizer_metrics(arrays, settings=None):
    """Summary of the per-update diagnostics of an optimizing controller (MPC, MPPI);
    an empty dict for a controller without a plan cost. "ss" restricts to the updates in
    the steady window. All values describe the optimization of the controller's own
    prediction model, not the closed loop.

      opt_iterations_mean, _max    L-BFGS iterations actually executed per update (MPC)
      opt_iterations_first         iterations of the first (cold-started) update (MPC)
      opt_cost_mean, opt_cost_ss_mean   plan cost after the update
      opt_cost_decrease_mean       mean of (cost_initial - cost) / cost_initial over the
                                   updates with cost_initial > 0: what one update gains
                                   over its warm start
      opt_grad_norm_median, _ss_median  max |dJ/dz| at the last gradient evaluation (MPC)
      opt_nonfinite_fraction       updates that fell back to the warm-start plan (MPC
                                   status 1)
      opt_cost_increase_fraction   updates whose final cost is above the warm-start cost
      opt_ess_mean, _ss_mean, _min effective sample size 1 / sum w^2 of the last sampling
                                   round (MPPI)"""
    if "diag/cost" not in arrays:
        return {}
    s = metric_settings({k: v for k, v in (settings or {}).items() if k in DEFAULT_SETTINGS})
    t = np.asarray(arrays["t_update"], dtype=float)
    T = float(np.asarray(arrays["t"], dtype=float)[-1])
    ss = t >= T - s["steady_window_s"] - 1e-9
    cost = np.asarray(arrays["diag/cost"], dtype=float)
    start = np.asarray(arrays["diag/cost_initial"], dtype=float)

    def mean(v, mask=None):
        v = np.asarray(v, dtype=float) if mask is None else np.asarray(v, dtype=float)[mask]
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if v.size else math.nan

    def median(v, mask=None):
        v = np.asarray(v, dtype=float) if mask is None else np.asarray(v, dtype=float)[mask]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else math.nan

    gain = np.where(start > 0, (start - cost) / np.where(start > 0, start, 1.0), np.nan)
    out = {"opt_cost_mean": mean(cost), "opt_cost_ss_mean": mean(cost, ss),
           "opt_cost_decrease_mean": mean(gain),
           "opt_cost_increase_fraction": float(np.mean(cost > start))}
    if "diag/iterations" in arrays:
        used = np.asarray(arrays["diag/iterations"], dtype=float)
        status = np.asarray(arrays["diag/status"])
        grad = np.asarray(arrays["diag/grad_norm"], dtype=float)
        out.update(opt_iterations_mean=mean(used), opt_iterations_max=float(np.max(used)),
                   opt_iterations_first=float(used[0]),
                   opt_grad_norm_median=median(grad), opt_grad_norm_ss_median=median(grad, ss),
                   opt_nonfinite_fraction=float(np.mean(status == 1)))
    if "diag/ess" in arrays:
        ess = np.asarray(arrays["diag/ess"], dtype=float)
        out.update(opt_ess_mean=mean(ess), opt_ess_ss_mean=mean(ess, ss),
                   opt_ess_min=float(np.nanmin(ess)))
    return out


def result_metrics(result, settings=None):
    """Metrics of a SimResult, with the settings and the true plant stored in its metadata.
    A result of the integrated model (meta["model"] == "cubesat") gets the metrics of
    integrated/metrics.py."""
    if result.meta.get("model") == "cubesat":
        from .integrated.metrics import result_metrics as cubesat_metrics
        return cubesat_metrics(result, settings)
    plant = result.meta["true_plant"]
    if settings is None:
        settings = result.meta.get("metrics_settings")
    return compute_metrics(result.arrays, settings,
                           F_cap=plant["effectiveness"] * plant["F_max_N"])


# --- response to a periodic disturbance -----------------------------------------------------

def harmonic_fit(t, signal, frequency_hz):
    """Least-squares fit  signal(t) ~ b + a_s sin(2 pi f t) + a_c cos(2 pi f t).

    Returns bias b, a_s, a_c, amplitude A = sqrt(a_s^2 + a_c^2), phase phi = atan2(a_c, a_s)
    (so that the fit is b + A sin(2 pi f t + phi)), the RMS of the residual, r2 (the
    fraction of the signal's variance about its mean that the harmonic explains; NaN for a
    constant signal) and the number of periods in the data.
    """
    t, signal = np.asarray(t, dtype=float), np.asarray(signal, dtype=float)
    if t.size < 4 or not frequency_hz > 0.0:
        raise ValueError("harmonic_fit needs at least 4 samples and a positive frequency")
    w = 2.0 * np.pi * frequency_hz
    basis = np.column_stack([np.ones_like(t), np.sin(w * t), np.cos(w * t)])
    (b, a_s, a_c), *_ = np.linalg.lstsq(basis, signal, rcond=None)
    residual = signal - basis @ np.array([b, a_s, a_c])
    variance = float(np.var(signal))
    return {"bias": float(b), "a_s": float(a_s), "a_c": float(a_c),
            "amplitude": float(np.hypot(a_s, a_c)), "phase_rad": float(np.arctan2(a_c, a_s)),
            "residual_rms": float(np.sqrt(np.mean(residual**2))),
            "r2": float(1.0 - np.var(residual) / variance) if variance > 0.0 else math.nan,
            "periods": float((t[-1] - t[0]) * frequency_hz)}


def harmonic_response(arrays, frequency_hz, amplitude_N, phase_rad=0.0, periods=5.0,
                      t_end=None, t_min=0.0):
    """Empirical response of the tracking error e = p_ref - p to the periodic force
    A_d sin(2 pi f t + phi_d), from a harmonic fit over the last whole number of periods.

    The window ends at t_end (default: the end of the run) and spans floor(periods)
    periods, or as many whole periods as fit after t_min (the time allowed for the
    transient) if that is fewer. With less than one whole period after t_min every
    result is NaN.

      error_amplitude_m   A_e, amplitude of the fundamental of e
      gain_m_per_N        G_d = A_e / A_d; NaN if A_d = 0 (reported separately, never
                          divided)
      phase_lag_rad       phi_e - phi_d wrapped to (-pi, pi]: phase of the error relative
                          to the force
      error_bias_m        mean offset b of the fit
      fit_r2, fit_residual_rms_m   quality of the fit
      amplitude_change    |A_e(second half) - A_e(first half)| / A_e over the two halves of
                          the window; large values indicate a transient that has not died
                          out (NaN if a half holds less than one period)
      window_start_s, window_end_s, window_periods
      error_rms_m         RMS of e over the window (bias and all harmonics)
      sat_upper_fraction, sat_lower_fraction   fraction of the window with the command at
                          or above F_max, at or below zero
      no_braking_fraction fraction of the window with F_dist >= 0 (no braking authority)

    The closed loop is nonlinear (one-sided, saturating actuator), so G_d depends on the
    amplitude as well as the frequency. It is an empirical describing quantity for the
    fundamental, not a transfer function.
    """
    t = np.asarray(arrays["t"], dtype=float)
    e = np.asarray(arrays["p_ref"], dtype=float) - np.asarray(arrays["p"], dtype=float)
    out = {key: math.nan for key in (
        "error_amplitude_m", "gain_m_per_N", "phase_lag_rad", "error_bias_m", "fit_r2",
        "fit_residual_rms_m", "amplitude_change", "window_start_s", "window_end_s",
        "window_periods", "error_rms_m", "sat_upper_fraction", "sat_lower_fraction",
        "no_braking_fraction")}
    if not (np.all(np.isfinite(e)) and frequency_hz > 0.0):
        return out
    t_end = float(t[-1]) if t_end is None else float(t_end)
    available = math.floor((t_end - max(float(t[0]), t_min)) * frequency_hz + 1e-9)
    n = min(math.floor(periods + 1e-9), available)
    if n < 1:
        return out
    t_start = t_end - n / frequency_hz
    inside = (t >= t_start - 1e-9) & (t < t_end - 1e-9)       # whole periods, end excluded
    fit = harmonic_fit(t[inside], e[inside], frequency_hz)
    lag = (fit["phase_rad"] - phase_rad + np.pi) % (2.0 * np.pi) - np.pi
    out.update(error_amplitude_m=fit["amplitude"], error_bias_m=fit["bias"],
               gain_m_per_N=fit["amplitude"] / abs(amplitude_N) if amplitude_N != 0.0
               else math.nan,
               phase_lag_rad=float(np.pi if lag == -np.pi else lag) if amplitude_N != 0.0
               else math.nan,
               fit_r2=fit["r2"], fit_residual_rms_m=fit["residual_rms"],
               window_start_s=t_start, window_end_s=t_end, window_periods=float(n),
               error_rms_m=float(np.sqrt(np.mean(e[inside] ** 2))))
    steps = inside[:-1]                                   # plant intervals of the window
    for name, key in (("sat_upper_fraction", "sat_upper"), ("sat_lower_fraction", "sat_lower")):
        if key in arrays:
            out[name] = float(np.mean(np.asarray(arrays[key])[steps]))
    if "F_dist" in arrays:
        out["no_braking_fraction"] = float(np.mean(np.asarray(arrays["F_dist"])[steps] >= 0.0))
    if n >= 2 and fit["amplitude"] > 0.0:
        middle = t_start + (n // 2) / frequency_hz
        first = harmonic_fit(t[inside & (t < middle)], e[inside & (t < middle)], frequency_hz)
        second = harmonic_fit(t[inside & (t >= middle)], e[inside & (t >= middle)],
                              frequency_hz)
        out["amplitude_change"] = abs(second["amplitude"] - first["amplitude"]) / fit["amplitude"]
    return out


def recovery_metrics(arrays, t_event, settings=None, t_pre=None, t_pre_end=None):
    """Response to a disturbance event at time t_event (its onset or its end).

    e_pre and v_pre are the mean error and velocity over [t_pre, t_pre_end) (default: the
    10 s before the event): the controller's operating point before the disturbance. For
    the END of a pulse the window must be given and lie before the pulse's onset. For a
    controller with a steady offset e_pre is not zero, so two recoveries are reported.

      error_before_m         e_pre (pre-disturbance tracking bias)
      peak_deviation_m       max |e - e_pre| after the event
      peak_abs_error_after_m max |e| after the event
      peak_velocity_deviation_m_s   max |v - v_pre| after the event
      recovery_time_s        to the COMMANDED REFERENCE: time from t_event until the
                             settling band (|e| and |v - v_ref| within the tolerances) is
                             entered and held to the end of the run, for at least
                             settle_hold_s; NaN if that does not happen, 0 if the band is
                             never left after the event
      recovered              whether recovery_time_s is defined
      return_time_s          to the PRE-DISTURBANCE OPERATING POINT: the same with the
                             band centred on e_pre, |e - e_pre| <= position tolerance
      returned               whether return_time_s is defined
      rms_error_after_m      RMS of e over t >= t_event
      residual_offset_m      (mean of e over the steady window at the end of the run)
                             - e_pre: what the event left behind
      time_sat_upper_after_s, time_sat_lower_after_s   saturation time after the event
      control_energy_after_N2_s, control_variation_after_N   sum F^2 dt and sum |dF| of
                             the applied thrust after the event
    """
    s = metric_settings(settings)
    t = np.asarray(arrays["t"], dtype=float)
    e = np.asarray(arrays["p_ref"], dtype=float) - np.asarray(arrays["p"], dtype=float)
    ev = np.asarray(arrays["v"], dtype=float) - np.asarray(arrays["v_ref"], dtype=float)
    out = {"recovery_time_s": math.nan, "recovered": False, "return_time_s": math.nan,
           "returned": False, "peak_deviation_m": math.nan,
           "peak_abs_error_after_m": math.nan, "peak_velocity_deviation_m_s": math.nan,
           "error_before_m": math.nan, "rms_error_after_m": math.nan,
           "residual_offset_m": math.nan, "time_sat_upper_after_s": math.nan,
           "time_sat_lower_after_s": math.nan, "control_energy_after_N2_s": math.nan,
           "control_variation_after_N": math.nan}
    after = t >= t_event - 1e-9
    if not (np.all(np.isfinite(e)) and np.any(after)):
        return out
    t_pre_end = t_event if t_pre_end is None else t_pre_end
    before = (t >= (t_pre_end - 10.0 if t_pre is None else t_pre) - 1e-9) \
        & (t < t_pre_end - 1e-9)
    e_pre = float(np.mean(e[before])) if np.any(before) else 0.0
    v_pre = float(np.mean(ev[before])) if np.any(before) else 0.0
    steady = t >= t[-1] - s["steady_window_s"] - 1e-9
    out.update(error_before_m=e_pre, peak_deviation_m=float(np.max(np.abs(e[after] - e_pre))),
               peak_abs_error_after_m=float(np.max(np.abs(e[after]))),
               peak_velocity_deviation_m_s=float(np.max(np.abs(ev[after] - v_pre))),
               rms_error_after_m=float(np.sqrt(np.mean(e[after] ** 2))),
               residual_offset_m=float(np.mean(e[steady])) - e_pre)
    dt = float(t[1] - t[0])
    steps = after[:-1]
    if "sat_upper" in arrays:
        out["time_sat_upper_after_s"] = float(np.count_nonzero(np.asarray(arrays["sat_upper"])[steps]) * dt)
        out["time_sat_lower_after_s"] = float(np.count_nonzero(np.asarray(arrays["sat_lower"])[steps]) * dt)
    if "F_applied" in arrays:
        F = np.asarray(arrays["F_applied"], dtype=float)[steps]
        out["control_energy_after_N2_s"] = float(np.sum(F**2) * dt)
        out["control_variation_after_N"] = float(np.sum(np.abs(np.diff(F))))

    def back(centre):
        outside = np.flatnonzero(after & ((np.abs(e - centre) > s["position_tolerance_m"])
                                          | (np.abs(ev) > s["velocity_tolerance_m_s"])))
        if outside.size == 0:
            t_back = float(t_event)
        elif outside[-1] == t.size - 1:
            return math.nan
        else:
            t_back = float(t[outside[-1] + 1])
        return t_back - float(t_event) if t_back <= t[-1] - s["settle_hold_s"] + 1e-9 \
            else math.nan

    for name, flag, centre in (("recovery_time_s", "recovered", 0.0),
                               ("return_time_s", "returned", e_pre)):
        value = back(centre)
        out[name], out[flag] = value, math.isfinite(value)
    return out
