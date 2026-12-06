"""Scenario ensembles of the integrated model: reproducible sets of operating conditions
that vary rotation and translation together.

Same idea and file format as cubesat_sim/ensembles.py (name, base, method, seed,
duration_s, ranges, metrics, scenarios), with `model: cubesat` and these variables. The
magnitudes are sampled space-filling (scrambled Sobol or Latin hypercube); the
directions that go with them are drawn from the scenario's own recorded seed and stored
in the row, so a definition file fully determines its scenarios.

  true plant         mass_kg, inertia_scale_x / _y / _z (principal moments),
                     thrust_effectiveness, wheel_effectiveness (all four wheels)
  loads              force_N (constant, along the positioning axis, negative),
                     torque_Nm (constant body torque; direction torque_axis)
  maneuver           step_m, initial_velocity_m_s (axial),
                     attitude_error_deg (direction error_axis),
                     rate_deg_s (direction rate_axis),
                     wheel_momentum_frac (largest |h_i| / h_max; pattern momentum_dir),
                     reference_tilt_deg (angle of the positioning axis from inertial +z;
                     direction reference_axis)
  sensors            position_noise_std_m, velocity_noise_std_m_s,
                     attitude_noise_std_arcsec, rate_noise_std_deg_s

The nominal plant never varies. Controller seeds are not part of an ensemble.
"""
import math
from pathlib import Path

import numpy as np

from ..config import load_scenario

VARIABLES = ("mass_kg", "inertia_scale_x", "inertia_scale_y", "inertia_scale_z",
             "thrust_effectiveness", "wheel_effectiveness", "force_N", "torque_Nm", "step_m",
             "initial_velocity_m_s", "attitude_error_deg", "rate_deg_s", "wheel_momentum_frac",
             "reference_tilt_deg", "position_noise_std_m", "velocity_noise_std_m_s",
             "attitude_noise_std_arcsec", "rate_noise_std_deg_s")
DIRECTIONS = ("error_axis", "rate_axis", "momentum_dir", "torque_axis", "reference_axis")
POSITIVE = ("mass_kg", "inertia_scale_x", "inertia_scale_y", "inertia_scale_z",
            "thrust_effectiveness", "wheel_effectiveness", "step_m")
NONNEGATIVE = ("torque_Nm", "attitude_error_deg", "rate_deg_s", "wheel_momentum_frac",
               "reference_tilt_deg", "position_noise_std_m", "velocity_noise_std_m_s",
               "attitude_noise_std_arcsec", "rate_noise_std_deg_s")


def check_ranges(ranges):
    if not isinstance(ranges, dict) or set(ranges) != set(VARIABLES):
        raise ValueError(f"ranges needs exactly: {', '.join(VARIABLES)}")
    out = {}
    for name in VARIABLES:
        try:
            low, high = (float(x) for x in ranges[name])
        except (TypeError, ValueError):
            raise ValueError(f"ranges.{name} must be [low, high]") from None
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"ranges.{name} needs finite low <= high")
        out[name] = [low, high]
    for name in POSITIVE:
        if out[name][0] <= 0.0:
            raise ValueError(f"ranges.{name} must be positive")
    for name in NONNEGATIVE:
        if out[name][0] < 0.0:
            raise ValueError(f"ranges.{name} must be nonnegative")
    if out["force_N"][1] >= 0.0:
        raise ValueError("ranges.force_N must be negative (the force is the only brake)")
    if out["wheel_momentum_frac"][1] > 1.0 or out["reference_tilt_deg"][1] >= 180.0:
        raise ValueError("ranges: wheel_momentum_frac <= 1 and reference_tilt_deg < 180")
    return out


def _unit(rng, n=3):
    v = rng.normal(size=n)
    return [float(x) for x in v / np.linalg.norm(v)]


def directions(seed, index):
    """The recorded directions of scenario `index` (independent of the magnitudes)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(index), 7]))
    momentum = rng.normal(size=4)
    momentum = momentum / np.abs(momentum).max()            # largest entry has size 1
    azimuth = rng.uniform(0.0, 2.0 * math.pi)
    return {"error_axis": _unit(rng), "rate_axis": _unit(rng),
            "momentum_dir": [float(x) for x in momentum], "torque_axis": _unit(rng),
            "reference_azimuth_rad": float(azimuth)}


def anchor_row(name, base, m_seed, d_seed):
    """The base scenario itself, with exact measurements."""
    from .objective import constant_axial_force
    raw = base.raw
    init = raw.get("initial_state") or {}
    error = init.get("attitude_error") or {"axis": [1.0, 0.0, 0.0], "angle_deg": 0.0}
    rate = np.asarray(init.get("rate_deg_s", [0.0, 0.0, 0.0]), dtype=float)
    h0 = np.asarray(init.get("wheel_momentum_Nms", [0.0] * 4), dtype=float)
    h_max = float(base.true_plant.h_max)
    torque = (raw.get("disturbance") or {}).get("torque") or []
    tau = float(torque[0].get("torque_Nm", 0.0)) if torque else 0.0
    x0 = np.asarray(base.x0)
    a = np.asarray(base.reference.axis)
    return {
        "id": f"{name}-anchor", "anchor": True, "mass_kg": float(base.true_plant.mass),
        "inertia_scale_x": 1.0, "inertia_scale_y": 1.0, "inertia_scale_z": 1.0,
        "thrust_effectiveness": float(base.true_plant.thrust_effectiveness),
        "wheel_effectiveness": float(np.asarray(base.true_plant.wheel_effectiveness)[0]),
        "force_N": constant_axial_force(base), "torque_Nm": tau,
        "step_m": float(base.reference.position - a @ x0[:3]),
        "initial_velocity_m_s": float(a @ x0[3:6]),
        "attitude_error_deg": float(error["angle_deg"]),
        "rate_deg_s": float(np.linalg.norm(rate)),
        "wheel_momentum_frac": float(np.abs(h0).max() / h_max),
        "reference_tilt_deg": float(np.degrees(np.arccos(np.clip(a[2], -1.0, 1.0)))),
        "position_noise_std_m": 0.0, "velocity_noise_std_m_s": 0.0,
        "attitude_noise_std_arcsec": 0.0, "rate_noise_std_deg_s": 0.0,
        "error_axis": [float(x) for x in error["axis"]],
        "rate_axis": [float(x) for x in (rate / np.linalg.norm(rate)
                                         if np.linalg.norm(rate) > 0 else [1.0, 0.0, 0.0])],
        "momentum_dir": [float(x) for x in (h0 / np.abs(h0).max()
                                            if np.abs(h0).max() > 0 else np.zeros(4))],
        "torque_axis": [float(x) for x in (torque[0].get("axis", [1.0, 0.0, 0.0])
                                           if torque else [1.0, 0.0, 0.0])],
        "reference_axis": [float(x) for x in a],
        "measurement_seed": m_seed, "disturbance_seed": d_seed,
    }


def sampled_row(name, index, point, ranges, seed, m_seed, d_seed):
    row = {"id": f"{name}-{index:03d}", "anchor": False}
    for variable, u in zip(VARIABLES, point):
        low, high = ranges[variable]
        row[variable] = float(low + (high - low) * u)
    d = directions(seed, index)
    tilt = math.radians(row["reference_tilt_deg"])
    az = d.pop("reference_azimuth_rad")
    row.update(d)
    row["reference_axis"] = [math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az),
                             math.cos(tilt)]
    row["measurement_seed"], row["disturbance_seed"] = m_seed, d_seed
    return row


def scenario_definition(ensemble, row, base=None):
    """The scenario mapping (`model: cubesat`) of one ensemble row."""
    base = base or load_scenario(ensemble["base"])
    nominal = base.raw["nominal_plant"]
    h_max = float(base.nominal_plant.h_max)
    rate = row["rate_deg_s"] * np.asarray(row["rate_axis"])
    h0 = row["wheel_momentum_frac"] * h_max * np.asarray(row["momentum_dir"])
    return {
        "model": "cubesat",
        "name": row["id"],
        "nominal_plant": nominal,
        "true_plant": {
            "mass_kg": row["mass_kg"],
            "inertia_scale": [row["inertia_scale_x"], row["inertia_scale_y"],
                              row["inertia_scale_z"]],
            "wheels": {"effectiveness": row["wheel_effectiveness"]},
            "thruster": {"effectiveness": row["thrust_effectiveness"]}},
        "initial_state": {
            "axial_velocity_m_s": row["initial_velocity_m_s"],
            "attitude_error": {"axis": list(row["error_axis"]),
                               "angle_deg": row["attitude_error_deg"]},
            "rate_deg_s": [float(x) for x in rate],
            "wheel_momentum_Nms": [float(x) for x in h0]},
        "reference": {"axis": list(row["reference_axis"]), "position_m": row["step_m"]},
        "simulation": {"dt_s": base.dt, "duration_s": ensemble["duration_s"]},
        "disturbance": {
            "components": [{"type": "constant", "force_N": row["force_N"]}],
            "torque": [{"type": "constant", "torque_Nm": row["torque_Nm"],
                        "axis": list(row["torque_axis"])}]},
        "measurement": {"type": "sensors",
                        "position_std_m": row["position_noise_std_m"],
                        "velocity_std_m_s": row["velocity_noise_std_m_s"],
                        "attitude_std_arcsec": row["attitude_noise_std_arcsec"],
                        "rate_std_deg_s": row["rate_noise_std_deg_s"]},
        "seeds": {"controller": 0, "measurement": row["measurement_seed"],
                  "disturbance": row["disturbance_seed"]},
        "metrics": {**base.metrics, **(ensemble.get("metrics") or {})},
    }
