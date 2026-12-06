"""The tuning and evaluation objective of the integrated model: one scalar per run that
counts attitude, translation, the coupling between them and all five actuators.

    J = translation terms (as in the 1D objective, cubesat_sim/tuning.py)
          tracking   iae / S_iae
          steady     ss_rms_error / S                      [10 mm]
          velocity   ss_rms_velocity / S                   [1 mm/s]
          overshoot  overshoot_fraction / S                [5 %]
          actuation  0.5 (thrust energy / S + thrust variation / S)
      + attitude terms
          att_tracking  att_iae / S_att_iae
          att_steady    ss_rms_att_error / S               [30 arcsec]
          att_rate      ss_rms_rate / S                    [0.01 deg/s]
          slew          rate_limit_excess / S              [0.5 deg/s limit; S = 0.1 deg/s]
          wheels        0.5 (wheel energy / S + wheel variation / S)
          momentum      max(0, peak wheel momentum fraction - warning) / (1 - warning)
      + coupling
          lateral    final lateral speed / S               [1 mm/s]
      + settling     settling_time / S_settling if BOTH attitude and translation settle,
                     else unsettled_penalty

Each term is multiplied by its weight. A design cannot score well by controlling one
subsystem and neglecting the other: the settling term needs both, and each subsystem has
its own tracking and steady-state terms with the same weights.

Scenario-relative scales. The time scale of a scenario is that of the simplest feasible
strategy, "slew at the rate limit, then translate in minimum time":

    T_slew = initial attitude error / max_slew_rate
    during the slew the thruster is off and the external force moves the spacecraft;
    T_trans = minimum time (full thrust, then coast) from the state reached at T_slew
    T_char = T_slew + T_trans

    S_iae      = |step| * iae_time_factor * T_char
    S_settling = settling_time_factor * T_char
    S_att_iae  = att_iae_factor * (initial error * T_slew / 2) + att_iae_floor_deg_s
    S_thrust_energy    = F_max * |F_d| * T
    S_thrust_variation = thrust_variation_N_per_300_s * T / 300
    S_wheel_energy     = 4 * (wheel_torque_fraction * u_max)^2 * T
    S_wheel_variation  = wheel_variation_Nm_per_300_s * T / 300

with T the simulated duration. A controller that thrusts during the slew can beat T_char;
it is a scale, not a bound. The scales use the TRUE plant and force of the scenario and
are part of the evaluation only; no controller receives them.

Feasibility is a requirement, not a penalty: a run is infeasible if any value is not
finite, an actuator limit is violated, or |axial position error| exceeds
divergence_error_m. A run that stays bounded but does not settle is feasible and pays
unsettled_penalty.
"""
import math

import numpy as np

from .. import thruster1d
from .sensors import DEG

# Classification objectives of the integrated benchmark (docs/requirements.md, R4 and
# R8 to R13); used with stats.classify(row, OBJECTIVES).
OBJECTIVES = {"ss_rms_error_m": 0.010, "ss_rms_velocity_m_s": 0.001,
              "overshoot_fraction": 0.05, "ss_rms_att_error_arcsec": 30.0,
              "ss_rms_rate_deg_s": 0.01, "rate_limit_excess_deg_s": 0.05,
              "final_lateral_speed_m_s": 0.001}

TERMS = ("tracking", "steady", "velocity", "overshoot", "actuation", "att_tracking",
         "att_steady", "att_rate", "slew", "wheels", "momentum", "lateral", "settling")
NORMALIZATION = ("iae_time_factor", "settling_time_factor", "ss_rms_error_m",
                 "ss_rms_velocity_m_s", "overshoot_fraction", "thrust_variation_N_per_300_s",
                 "att_iae_factor", "att_iae_floor_deg_s", "ss_rms_att_error_arcsec",
                 "ss_rms_rate_deg_s", "slew_excess_deg_s", "wheel_torque_fraction",
                 "wheel_variation_Nm_per_300_s", "lateral_speed_m_s")


def check_objective(config):
    if not isinstance(config, dict):
        raise ValueError("objective must be a mapping")
    extra = set(config) - {"model", "weights", "normalization", "unsettled_penalty",
                           "divergence_error_m", "risk", "regulation", "description"}
    if extra:
        raise ValueError(f"objective has unknown keys: {', '.join(sorted(extra))}")
    weights, norm = config.get("weights") or {}, config.get("normalization") or {}
    if set(weights) != set(TERMS):
        raise ValueError(f"objective.weights needs exactly: {', '.join(TERMS)}")
    if set(norm) != set(NORMALIZATION):
        raise ValueError(f"objective.normalization needs exactly: {', '.join(NORMALIZATION)}")
    for name, value in weights.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0):
            raise ValueError(f"objective.weights.{name} must be finite and nonnegative")
    for name, value in norm.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
            raise ValueError(f"objective.normalization.{name} must be finite and positive")
    for name in ("unsettled_penalty", "divergence_error_m"):
        value = config.get(name)
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
            raise ValueError(f"objective.{name} must be finite and positive")
    risk = config.get("risk") or {}
    if set(risk) != {"lambda", "tail_fraction"}:
        raise ValueError("objective.risk needs exactly: lambda, tail_fraction")
    if not 0.0 <= risk["lambda"] <= 1.0 or not 0.0 < risk["tail_fraction"] <= 1.0:
        raise ValueError("objective.risk: lambda in [0, 1], tail_fraction in (0, 1]")
    if set(config.get("regulation") or {}) - {"weight"}:
        raise ValueError("objective.regulation accepts only: weight")
    return config


def constant_axial_force(scenario):
    """The constant axial force of a scenario (the sum of its constant axial components)."""
    components = (scenario.raw.get("disturbance") or {}).get("components") or []
    return float(sum(c["force_N"] for c in components if c.get("type") == "constant"))


def characteristic_times(scenario):
    """T_slew, T_trans and T_char of the "slew, then translate" strategy (module docstring)."""
    from .. import quaternion as quat
    import jax.numpy as jnp
    x0 = np.asarray(scenario.x0, dtype=float)
    ref, plant = scenario.reference, scenario.true_plant
    a = np.asarray(ref.axis, dtype=float)
    theta0 = float(quat.angle_between(jnp.asarray(x0[6:10]), jnp.asarray(ref.q_ref)))
    w_max = scenario.metrics["max_slew_rate_deg_s"] * DEG
    t_slew = theta0 / w_max
    force = constant_axial_force(scenario)
    m = float(plant.mass)
    plant1d = thruster1d.make_plant(m, float(plant.F_max), float(plant.thrust_effectiveness))
    p0, v0 = float(a @ x0[0:3]), float(a @ x0[3:6])
    p1 = p0 + v0 * t_slew + 0.5 * force / m * t_slew**2
    v1 = v0 + force / m * t_slew
    step = ref.position - p1
    try:
        t_trans = thruster1d.minimum_time_maneuver(abs(step), plant1d, force,
                                                   v0=math.copysign(1.0, step) * v1)["t_total_s"]
    except ValueError:      # no braking force, or the mass cannot stop within the distance
        t_trans = thruster1d.minimum_time_maneuver(
            max(abs(ref.position - p0), 1e-3), plant1d, min(force, -1e-3), v0=0.0)["t_total_s"]
    return {"initial_attitude_error_deg": theta0 / DEG, "slew_time_s": t_slew,
            "translation_time_s": t_trans, "characteristic_time_s": t_slew + t_trans}


def scenario_scales(scenario, objective):
    norm = objective["normalization"]
    times = characteristic_times(scenario)
    plant = scenario.true_plant
    x0 = np.asarray(scenario.x0, dtype=float)
    step = abs(scenario.reference.position - float(np.asarray(scenario.reference.axis) @ x0[:3]))
    T = scenario.duration_s
    force = abs(constant_axial_force(scenario))
    t_char = times["characteristic_time_s"]
    return {
        **times,
        "iae_m_s": max(step, 0.1) * norm["iae_time_factor"] * t_char,
        "settling_time_s": norm["settling_time_factor"] * t_char,
        "ss_rms_error_m": norm["ss_rms_error_m"],
        "ss_rms_velocity_m_s": norm["ss_rms_velocity_m_s"],
        "overshoot_fraction": norm["overshoot_fraction"],
        "control_energy_N2_s": float(plant.F_max) * max(force, 1e-3) * T,
        "control_variation_N": norm["thrust_variation_N_per_300_s"] * T / 300.0,
        "att_iae_deg_s": norm["att_iae_factor"] * 0.5 * times["initial_attitude_error_deg"]
        * times["slew_time_s"] + norm["att_iae_floor_deg_s"],
        "ss_rms_att_error_arcsec": norm["ss_rms_att_error_arcsec"],
        "ss_rms_rate_deg_s": norm["ss_rms_rate_deg_s"],
        "slew_excess_deg_s": norm["slew_excess_deg_s"],
        "wheel_energy_N2m2_s": 4.0 * (norm["wheel_torque_fraction"] * float(plant.u_max)) ** 2 * T,
        "wheel_variation_Nm": norm["wheel_variation_Nm_per_300_s"] * T / 300.0,
        "lateral_speed_m_s": norm["lateral_speed_m_s"],
    }


def _feasible(metrics, objective):
    if not metrics["finite"]:
        return "non-finite"
    if not metrics["constraints_ok"]:
        return "actuator limits violated"
    if metrics["peak_abs_error_m"] > objective["divergence_error_m"]:
        return "diverged"
    return None


def scenario_objective(metrics, scenario, objective):
    """(feasible, status, {term: weighted value}) of one run."""
    problem = _feasible(metrics, objective)
    if problem:
        return False, problem, {}
    s, w = scenario_scales(scenario, objective), objective["weights"]
    warning = scenario.metrics["wheel_momentum_warning_frac"]
    overshoot = metrics["overshoot_fraction"]
    terms = {
        "tracking": metrics["iae_m_s"] / s["iae_m_s"],
        "steady": metrics["ss_rms_error_m"] / s["ss_rms_error_m"],
        "velocity": metrics["ss_rms_velocity_m_s"] / s["ss_rms_velocity_m_s"],
        "overshoot": (0.0 if math.isnan(overshoot) else overshoot) / s["overshoot_fraction"],
        "actuation": 0.5 * (metrics["control_energy_N2_s"] / s["control_energy_N2_s"]
                            + metrics["control_variation_N"] / s["control_variation_N"]),
        "att_tracking": metrics["att_iae_deg_s"] / s["att_iae_deg_s"],
        "att_steady": metrics["ss_rms_att_error_arcsec"] / s["ss_rms_att_error_arcsec"],
        "att_rate": metrics["ss_rms_rate_deg_s"] / s["ss_rms_rate_deg_s"],
        "slew": metrics["rate_limit_excess_deg_s"] / s["slew_excess_deg_s"],
        "wheels": 0.5 * (metrics["wheel_energy_N2m2_s"] / s["wheel_energy_N2m2_s"]
                         + metrics["wheel_variation_Nm"] / s["wheel_variation_Nm"]),
        "momentum": max(0.0, metrics["peak_wheel_momentum_frac"] - warning) / (1.0 - warning),
        "lateral": metrics["final_lateral_speed_m_s"] / s["lateral_speed_m_s"],
        "settling": (metrics["settling_time_s"] / s["settling_time_s"] if metrics["settled"]
                     else objective["unsettled_penalty"]),
    }
    terms = {name: w[name] * value for name, value in terms.items()}
    return True, "ok" if metrics["settled"] else "not settled", terms


def regulation_terms(metrics, scenario, objective):
    """Long-duration regulation score of one run: steady-state attitude, rate, position
    and velocity errors, wheel momentum above the warning level, and the unsettled penalty
    if the two settling bands are not held to the end."""
    problem = _feasible(metrics, objective)
    if problem:
        return False, problem, {}
    norm, w = objective["normalization"], objective["weights"]
    warning = scenario.metrics["wheel_momentum_warning_frac"]
    terms = {
        "steady": w["steady"] * metrics["ss_rms_error_m"] / norm["ss_rms_error_m"],
        "velocity": w["velocity"] * metrics["ss_rms_velocity_m_s"] / norm["ss_rms_velocity_m_s"],
        "att_steady": w["att_steady"] * metrics["ss_rms_att_error_arcsec"]
        / norm["ss_rms_att_error_arcsec"],
        "att_rate": w["att_rate"] * metrics["ss_rms_rate_deg_s"] / norm["ss_rms_rate_deg_s"],
        "momentum": w["momentum"] * max(0.0, metrics["peak_wheel_momentum_frac"] - warning)
        / (1.0 - warning),
        "settling": w["settling"] * (0.0 if metrics["settled"]
                                     else objective["unsettled_penalty"]),
    }
    return True, "ok" if metrics["settled"] else "not settled", terms
