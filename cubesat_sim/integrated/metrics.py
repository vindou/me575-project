"""Performance metrics of the integrated model, the same for every controller.

All metrics use the TRUE state and the APPLIED actuator outputs.

Translation along the positioning axis (p = a . r): every metric of the 1D model
(cubesat_sim/metrics.py) computed by the same function, with three names changed so that
the unqualified names describe the whole spacecraft:

    trans_settled, trans_settling_time_s, trans_bounded      (1D: settled, settling_time_s, bounded)

Attitude (theta = rotation angle between q and q_ref, |w| = body rate):

  final_att_error_arcsec, peak_att_error_deg
  ss_mean_att_error_arcsec, ss_rms_att_error_arcsec, ss_max_att_error_arcsec
                              over the steady window t >= T - steady_window_s
  ss_rms_thrust_err_arcsec    RMS angle between the thrust axis and the positioning axis
  ss_rms_rate_deg_s, peak_rate_deg_s
  att_iae_deg_s               integral of theta dt
  rate_limit_excess_deg_s     max(0, peak |w| - max_slew_rate_deg_s)
  time_above_rate_limit_s     time with |w| > max_slew_rate_deg_s
  att_settling_time_s         earliest t_s with theta <= attitude_tolerance_arcsec and
                              |w| <= rate_tolerance_deg_s at every later sample, reported
                              only if held for settle_hold_s
  att_settled, att_bounded    att_bounded: theta <= bound_final_attitude_deg in the steady
                              window (finite-time observation, not a stability statement)

Thrust direction and lateral motion (no actuator acts on the lateral motion):

  lateral_impulse_N_s         sum F sin(thrust error) dt: impulse delivered off the axis
                              (magnitudes, so m * final lateral speed <= this value, with
                              equality when the error direction does not change)
  thrust_weighted_err_deg     asin(lateral_impulse / impulse): mean misalignment while
                              thrusting (NaN without thrust)
  final_lateral_m, peak_lateral_m     distance from the axis through the start point
  final_lateral_speed_m_s

Wheels:

  peak_wheel_momentum_frac, final_wheel_momentum_frac     max_i |h_i| / h_max
  time_wheel_above_warning_s  time with any wheel above wheel_momentum_warning_frac
  time_wheel_at_limit_s       time with any wheel at or above h_max
  wheel_sat_fraction          fraction of the time with any wheel torque command at the limit
  wheel_torque_rms_Nm         RMS of the applied wheel torques (all wheels)
  wheel_energy_N2m2_s         sum |u|^2 dt
  wheel_variation_Nm          sum over wheels of sum |u_j - u_(j-1)|
  final_null_momentum_Nms     |n . h| at the end, n the unit null vector of A: momentum
                              stored in the direction that produces no body torque
  angular_momentum_change_Nms max |H_I(t) - H_I(0)|; zero without external torque

Whole spacecraft:

  settled                     trans_settled and att_settled
  settling_time_s             the later of the two settling times
  bounded                     trans_bounded and att_bounded
  finite                      every state, command and force is finite
  constraints_ok              0 <= F <= eta_T F_max, |u_i| <= eta_i u_max,
                              |h_i| <= h_max + u_max dt (one plant step), |q| = 1
"""
import math

import numpy as np

from .. import metrics as base
from .sensors import ARCSEC, DEG

ATTITUDE_SETTINGS = {
    "attitude_tolerance_arcsec": 60.0,
    "rate_tolerance_deg_s": 0.01,
    "max_slew_rate_deg_s": 0.5,
    "wheel_momentum_warning_frac": 0.8,
    "bound_final_attitude_deg": 1.0,
}
DEFAULT_SETTINGS = {**base.DEFAULT_SETTINGS, **ATTITUDE_SETTINGS}

UNITS = {
    **base.UNITS,
    "trans_settled": "bool", "trans_settling_time_s": "s", "trans_bounded": "bool",
    "final_att_error_arcsec": "arcsec", "peak_att_error_deg": "deg",
    "ss_mean_att_error_arcsec": "arcsec", "ss_rms_att_error_arcsec": "arcsec",
    "ss_max_att_error_arcsec": "arcsec", "ss_rms_thrust_err_arcsec": "arcsec",
    "ss_rms_rate_deg_s": "deg/s", "peak_rate_deg_s": "deg/s", "att_iae_deg_s": "deg s",
    "rate_limit_excess_deg_s": "deg/s", "time_above_rate_limit_s": "s",
    "att_settling_time_s": "s", "att_settled": "bool", "att_bounded": "bool",
    "lateral_impulse_N_s": "N s", "thrust_weighted_err_deg": "deg",
    "final_lateral_m": "m", "peak_lateral_m": "m", "final_lateral_speed_m_s": "m/s",
    "peak_wheel_momentum_frac": "-", "final_wheel_momentum_frac": "-",
    "time_wheel_above_warning_s": "s", "time_wheel_at_limit_s": "s",
    "wheel_sat_fraction": "-", "wheel_torque_rms_Nm": "N m", "wheel_energy_N2m2_s": "N^2 m^2 s",
    "wheel_variation_Nm": "N m", "final_null_momentum_Nms": "N m s",
    "angular_momentum_change_Nms": "N m s",
}


def metric_settings(overrides=None):
    """DEFAULT_SETTINGS with checked overrides."""
    overrides = overrides or {}
    if not isinstance(overrides, dict):
        raise ValueError("metrics must be a mapping")
    extra = set(overrides) - set(DEFAULT_SETTINGS)
    if extra:
        raise ValueError(f"metrics has unknown keys: {', '.join(sorted(extra))}")
    translation = base.metric_settings({k: v for k, v in overrides.items()
                                        if k in base.DEFAULT_SETTINGS})
    attitude = {**ATTITUDE_SETTINGS, **{k: v for k, v in overrides.items()
                                        if k in ATTITUDE_SETTINGS}}
    for name, value in attitude.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"metrics.{name} must be a finite positive number")
        attitude[name] = float(value)
    return {**translation, **attitude}


def _translation_settings(settings):
    return {k: v for k, v in settings.items() if k in base.DEFAULT_SETTINGS}


def _settling(t, outside, hold_s):
    """(settling time or NaN, settled) for a boolean `outside the band` sequence."""
    T = float(t[-1])
    index = np.flatnonzero(outside)
    if index.size == 0:
        t_settle = float(t[0])
    elif index[-1] == t.size - 1:
        t_settle = math.inf
    else:
        t_settle = float(t[index[-1] + 1])
    if t_settle <= T - hold_s + 1e-9:
        return t_settle, True
    return math.nan, False


def compute_metrics(arrays, settings, plant):
    """Metrics of one run. `plant` is the true plant as a mapping (plant.plant_to_dict)."""
    s = metric_settings(settings)
    F_cap = plant["thrust_effectiveness"] * plant["F_max_N"]
    out = {name: math.nan for name in UNITS}
    out.update(base.compute_metrics(arrays, _translation_settings(s), F_cap=F_cap))
    out["trans_settled"] = out.pop("settled")
    out["trans_settling_time_s"] = out.pop("settling_time_s")
    out["trans_bounded"] = out.pop("bounded")
    out.update(settled=False, settling_time_s=math.nan, bounded=False, att_settled=False,
               att_bounded=False)

    t = np.asarray(arrays["t"], dtype=float)
    q, w, h = (np.asarray(arrays[k], dtype=float) for k in ("q", "w", "h"))
    u = np.asarray(arrays["u_wheel"], dtype=float)
    u_cmd = np.asarray(arrays["u_wheel_cmd"], dtype=float)
    F = np.asarray(arrays["F_applied"], dtype=float)
    dt, T = float(t[1] - t[0]), float(t[-1])
    finite = bool(out["finite"] and all(np.all(np.isfinite(a)) for a in (q, w, h, u, u_cmd))
                  and np.all(np.isfinite(np.asarray(arrays["r"], dtype=float))))
    out["finite"] = finite
    if not finite:
        out["constraints_ok"] = False
        return out

    h_max, u_max = plant["h_max_Nms"], plant["u_max_Nm"]
    eta_w = np.asarray(plant["wheel_effectiveness"], dtype=float)
    out["constraints_ok"] = bool(
        out["constraints_ok"]
        and np.all(np.abs(u) <= eta_w * u_max * (1 + 1e-9) + 1e-15)
        and np.all(np.abs(h) <= h_max + u_max * dt * (1 + 1e-9))
        and np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)) < 1e-9)

    theta = np.asarray(arrays["att_err_rad"], dtype=float)
    thrust_err = np.asarray(arrays["thrust_err_rad"], dtype=float)
    rate = np.linalg.norm(w, axis=1)
    window = t >= T - s["steady_window_s"]
    out["final_att_error_arcsec"] = float(theta[-1] / ARCSEC)
    out["peak_att_error_deg"] = float(np.max(theta) / DEG)
    out["ss_mean_att_error_arcsec"] = float(np.mean(theta[window]) / ARCSEC)
    out["ss_rms_att_error_arcsec"] = float(np.sqrt(np.mean(theta[window] ** 2)) / ARCSEC)
    out["ss_max_att_error_arcsec"] = float(np.max(theta[window]) / ARCSEC)
    out["ss_rms_thrust_err_arcsec"] = float(np.sqrt(np.mean(thrust_err[window] ** 2)) / ARCSEC)
    out["ss_rms_rate_deg_s"] = float(np.sqrt(np.mean(rate[window] ** 2)) / DEG)
    out["peak_rate_deg_s"] = float(np.max(rate) / DEG)
    out["att_iae_deg_s"] = base._trapezoid(theta, dt) / DEG
    limit = s["max_slew_rate_deg_s"] * DEG
    out["rate_limit_excess_deg_s"] = float(max(0.0, np.max(rate) - limit) / DEG)
    out["time_above_rate_limit_s"] = float(np.count_nonzero(rate[:-1] > limit) * dt)
    outside = (theta > s["attitude_tolerance_arcsec"] * ARCSEC) \
        | (rate > s["rate_tolerance_deg_s"] * DEG)
    out["att_settling_time_s"], out["att_settled"] = _settling(t, outside, s["settle_hold_s"])
    out["att_bounded"] = bool(np.max(theta[window]) <= s["bound_final_attitude_deg"] * DEG)

    lateral_impulse = float(np.sum(F * np.sin(thrust_err[:-1])) * dt)
    impulse = float(np.sum(F) * dt)
    out["lateral_impulse_N_s"] = lateral_impulse
    if impulse > 0.0:
        out["thrust_weighted_err_deg"] = math.degrees(math.asin(min(1.0, lateral_impulse
                                                                    / impulse)))
    lateral = np.linalg.norm(np.asarray(arrays["lat"], dtype=float), axis=1)
    out["final_lateral_m"] = float(lateral[-1])
    out["peak_lateral_m"] = float(np.max(lateral))
    out["final_lateral_speed_m_s"] = float(np.asarray(arrays["lat_speed"], dtype=float)[-1])

    h_frac = np.max(np.abs(h), axis=1) / h_max
    out["peak_wheel_momentum_frac"] = float(np.max(h_frac))
    out["final_wheel_momentum_frac"] = float(h_frac[-1])
    out["time_wheel_above_warning_s"] = float(
        np.count_nonzero(h_frac[:-1] > s["wheel_momentum_warning_frac"]) * dt)
    out["time_wheel_at_limit_s"] = float(np.count_nonzero(h_frac[:-1] >= 1.0) * dt)
    out["wheel_sat_fraction"] = float(np.mean(np.any(np.asarray(arrays["wheel_sat"]), axis=1)))
    out["wheel_torque_rms_Nm"] = float(np.sqrt(np.mean(u**2)))
    out["wheel_energy_N2m2_s"] = float(np.sum(u**2) * dt)
    out["wheel_variation_Nm"] = float(np.sum(np.abs(np.diff(u, axis=0))))
    A = np.asarray(plant["wheel_axes"], dtype=float)
    null = np.linalg.svd(A)[2][-1]
    out["final_null_momentum_Nms"] = float(abs(null @ h[-1]))
    H = np.asarray(arrays["H_inertial"], dtype=float)
    out["angular_momentum_change_Nms"] = float(np.max(np.linalg.norm(H - H[0], axis=1)))

    out["settled"] = bool(out["trans_settled"] and out["att_settled"])
    if out["settled"]:
        out["settling_time_s"] = max(out["trans_settling_time_s"], out["att_settling_time_s"])
    out["bounded"] = bool(out["trans_bounded"] and out["att_bounded"])
    return out


def result_metrics(result, settings=None):
    if settings is None:
        settings = result.meta.get("metrics_settings")
    return compute_metrics(result.arrays, settings, result.meta["true_plant"])


def window_metrics(arrays, t_start, t_end, settings=None):
    """The 1D window metrics of the axial motion plus, over the same window:

      mean_att_error_arcsec, rms_att_error_arcsec, max_att_error_arcsec, rms_rate_deg_s,
      rms_thrust_err_arcsec, wheel_torque_rms_Nm, wheel_variation_Nm_per_s,
      peak_wheel_momentum_frac_window (needs `h_max_Nms` in the arrays' metadata: not
      available here, so the momentum is reported in N m s as peak_wheel_momentum_Nms),
      wheel_lag1_autocorrelation (update sequence of wheel 1, mean removed)
    """
    s = metric_settings(settings)
    out = base.window_metrics(arrays, t_start, t_end, _translation_settings(s))
    t = np.asarray(arrays["t"], dtype=float)
    inside = (t >= t_start - 1e-9) & (t <= t_end + 1e-9)
    theta = np.asarray(arrays["att_err_rad"], dtype=float)[inside]
    rate = np.linalg.norm(np.asarray(arrays["w"], dtype=float), axis=1)[inside]
    out.update(mean_att_error_arcsec=float(np.mean(theta) / ARCSEC),
               rms_att_error_arcsec=float(np.sqrt(np.mean(theta**2)) / ARCSEC),
               max_att_error_arcsec=float(np.max(theta) / ARCSEC),
               rms_rate_deg_s=float(np.sqrt(np.mean(rate**2)) / DEG),
               rms_thrust_err_arcsec=float(np.sqrt(np.mean(
                   np.asarray(arrays["thrust_err_rad"], dtype=float)[inside] ** 2)) / ARCSEC),
               peak_wheel_momentum_Nms=float(np.max(np.abs(
                   np.asarray(arrays["h"], dtype=float)[inside]))))
    steps = (t[:-1] >= t_start - 1e-9) & (t[:-1] < t_end - 1e-9)
    if np.any(steps):
        u = np.asarray(arrays["u_wheel"], dtype=float)
        update = np.asarray(arrays["update"], dtype=bool)
        seq = u[steps & update]
        out["wheel_torque_rms_Nm"] = float(np.sqrt(np.mean(u[steps] ** 2)))
        dt = float(t[1] - t[0])
        out["wheel_variation_Nm_per_s"] = float(np.sum(np.abs(np.diff(seq, axis=0)))
                                                / (np.count_nonzero(steps) * dt))
        x = seq[:, 0] - np.mean(seq[:, 0]) if seq.shape[0] > 2 else np.zeros(1)
        power = float(np.sum(x**2))
        out["wheel_lag1_autocorrelation"] = float(np.sum(x[:-1] * x[1:]) / power) \
            if power > 1e-30 else math.nan
    return out
