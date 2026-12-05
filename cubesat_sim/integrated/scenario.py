"""Scenario files of the integrated model (`model: cubesat`).

Same sections and meaning as the 1D scenario files (config.py): the nominal plant is
what the controllers are designed for, the true plant is what the simulator propagates.

    model: cubesat
    nominal_plant: config/plant/cubesat_6u_full.yaml        # or an inline mapping
    true_plant:                                              # optional; overrides of the nominal
      mass_kg: 12.1
      inertia_scale: [1.1, 1.0, 0.9]         # scales the principal moments
      inertia_rotation_deg: [15, -20, 25]    # rotates the principal axes (xyz fixed angles)
      wheels: {effectiveness: 0.9, h_max_Nms: 0.012}
      thruster: {effectiveness: 0.9, F_max_N: 0.08, offset_m: [0, 0, 0]}
    initial_state:
      position_m: [0, 0, 0]
      velocity_m_s: [0, 0, 0]
      axial_velocity_m_s: 0.0                # added along the positioning axis
      attitude_error: {axis: [1, 1, -1], angle_deg: 20.0}   # rotation away from q_ref
      # or  quaternion: [x, y, z, w]         # absolute attitude
      rate_deg_s: [0.2, -0.15, 0.1]          # body frame
      wheel_momentum_Nms: [0.002, -0.001, 0.0015, -0.0005]
    reference:
      axis: [0, 0, 1]                        # inertial positioning axis a
      position_m: 1.0                        # target of p = a . r
      roll_deg: 0.0                          # roll of the reference attitude about a
      attitude_offset: {axis: [1, 0, 0], angle_deg: 0.0}   # deliberate misalignment
    simulation: {dt_s: 0.05, duration_s: 300.0}
    disturbance: ...                         # wrench.py
    measurement: ...                         # sensors.py
    seeds, controllers, metrics, output      # as in the 1D model

The reference attitude q_ref rotates the body thrust axis b_T (of the NOMINAL plant) onto
a by the shortest rotation, then rolls about a, then applies attitude_offset in the body
frame. With a zero offset the reference is physically compatible: R(q_ref) b_T = a.

`true_plant` is merged over the nominal plant mapping, so a scenario states only what
differs. `effectiveness`, `inertia_scale` and `inertia_rotation_deg` are properties of
the true plant; the nominal plant must not set them.
"""
import copy
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np

from .. import quaternion as quat
from . import plant as pl
from . import sensors, wrench

TOP_KEYS = {"model", "name", "description", "nominal_plant", "true_plant", "initial_state",
            "reference", "simulation", "disturbance", "measurement", "seeds", "controllers",
            "metrics", "output"}
SEED_KEYS = ("controller", "measurement", "disturbance")
PLANT_KEYS = {"description", "mass_kg", "inertia_kg_m2", "inertia_scale",
              "inertia_rotation_deg", "wheels", "thruster"}
WHEEL_KEYS = {"beta_from_xy_deg", "azimuth_deg", "u_max_Nm", "h_max_Nms",
              "rotor_inertia_kg_m2", "effectiveness"}
THRUSTER_KEYS = {"F_max_N", "axis_body", "offset_m", "effectiveness"}
TRUE_ONLY = "effectiveness, inertia_scale and inertia_rotation_deg"


@dataclass(frozen=True)
class CubesatReference:
    axis: tuple                 # inertial positioning axis a (unit)
    position: float             # target of p = a . r, m
    q_ref: tuple                # reference attitude, body-to-inertial, scalar last
    velocity: float = 0.0       # target of v = a . v, m/s

    @property
    def array(self):
        return jnp.array([float(self.position), float(self.velocity)])


@dataclass(frozen=True)
class CubesatScenario:
    name: str
    nominal_plant: pl.SpacecraftParams
    true_plant: pl.SpacecraftParams
    x0: tuple                      # 17 numbers
    reference: CubesatReference
    dt: float
    duration_s: float
    disturbance: Any               # wrench.Wrench
    measurement: Any               # sensors model
    seeds: dict
    controllers: dict
    metrics: dict
    output_dir: str
    raw: dict = field(compare=False, default_factory=dict)
    model: str = "cubesat"

    @property
    def steps(self):
        return int(round(self.duration_s / self.dt))

    def controller(self, name, **overrides):
        from ..controllers import build_controller, hold_steps
        if name not in self.controllers:
            raise ValueError(f"scenario {self.name!r} has no settings for controller {name!r}")
        settings = {**self.controllers[name], **overrides}
        controller = build_controller(name, self.nominal_plant, self.reference, settings,
                                      seed=self.seeds["controller"])
        hold_steps(controller.interval_s, self.dt)
        return controller


def _only(section, allowed, where):
    if not isinstance(section, dict):
        raise ValueError(f"{where} must be a mapping")
    extra = set(section) - set(allowed)
    if extra:
        raise ValueError(f"{where} has unknown keys: {', '.join(sorted(extra))}")


def _vector(section, key, n, where, default=None):
    value = section.get(key, default)
    if value is None:
        raise ValueError(f"{where}.{key} is missing")
    try:
        v = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{where}.{key} must be {n} numbers") from None
    if v.shape != (n,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{where}.{key} must be {n} finite numbers")
    return v


def _number(section, key, where, default=None):
    value = section.get(key, default)
    if value is None:
        raise ValueError(f"{where}.{key} is missing")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{where}.{key} must be a finite number")
    return float(value)


def merge(base, update):
    """`update` merged over `base`, mapping by mapping."""
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def true_inertia(J, scale=None, rotation_deg=None):
    """Inertia of the true plant: principal moments scaled, then principal axes rotated.

    scale        : a number or three numbers s; J' = D J D with D = diag(sqrt(s)), which
                   multiplies a diagonal J's moments by s and keeps J' symmetric.
    rotation_deg : xyz fixed angles of a rotation C; J'' = C J' C^T.
    """
    from scipy.spatial.transform import Rotation
    J = np.asarray(J, dtype=float)
    if scale is not None:
        s = np.broadcast_to(np.asarray(scale, dtype=float), (3,))
        if not (np.all(np.isfinite(s)) and np.all(s > 0.0)):
            raise ValueError("inertia_scale must be positive")
        D = np.diag(np.sqrt(s))
        J = D @ J @ D
    if rotation_deg is not None:
        angles = np.asarray(rotation_deg, dtype=float)
        if angles.shape != (3,) or not np.all(np.isfinite(angles)):
            raise ValueError("inertia_rotation_deg must be three finite numbers")
        C = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        J = C @ J @ C.T
    return 0.5 * (J + J.T)


def plant_from_config(section, where, nominal=False):
    _only(section, PLANT_KEYS, where)
    wheels, thruster = section.get("wheels") or {}, section.get("thruster") or {}
    _only(wheels, WHEEL_KEYS, f"{where}.wheels")
    _only(thruster, THRUSTER_KEYS, f"{where}.thruster")
    if nominal and ("effectiveness" in wheels or "effectiveness" in thruster
                    or "inertia_scale" in section or "inertia_rotation_deg" in section):
        raise ValueError(f"{where} must not set {TRUE_ONLY} (true-plant properties)")
    for key in ("mass_kg", "inertia_kg_m2"):
        if key not in section:
            raise ValueError(f"{where}.{key} is missing")
    for key in ("beta_from_xy_deg", "azimuth_deg", "u_max_Nm", "h_max_Nms",
                "rotor_inertia_kg_m2"):
        if key not in wheels:
            raise ValueError(f"{where}.wheels.{key} is missing")
    if "F_max_N" not in thruster:
        raise ValueError(f"{where}.thruster.F_max_N is missing")
    try:
        J = true_inertia(section["inertia_kg_m2"], section.get("inertia_scale"),
                         section.get("inertia_rotation_deg"))
        A = pl.wheel_axes(wheels["beta_from_xy_deg"], _vector(wheels, "azimuth_deg", 4,
                                                             f"{where}.wheels"))
        return pl.make_plant(
            section["mass_kg"], J, A, wheels["u_max_Nm"], wheels["h_max_Nms"],
            wheels["rotor_inertia_kg_m2"], thruster["F_max_N"],
            thruster.get("axis_body", [0.0, 0.0, 1.0]), thruster.get("offset_m", [0.0] * 3),
            thruster.get("effectiveness", 1.0), wheels.get("effectiveness", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from None


def reference_from_config(section, nominal):
    _only(section, ("axis", "position_m", "velocity_m_s", "roll_deg", "attitude_offset"),
          "reference")
    axis = _vector(section, "axis", 3, "reference", [0.0, 0.0, 1.0])
    if np.linalg.norm(axis) < 1e-9:
        raise ValueError("reference.axis must be nonzero")
    axis = axis / np.linalg.norm(axis)
    q_ref = pl.aligned_attitude(axis, np.asarray(nominal.thrust_axis),
                                _number(section, "roll_deg", "reference", 0.0))
    offset = section.get("attitude_offset")
    if offset:
        _only(offset, ("axis", "angle_deg"), "reference.attitude_offset")
        dq = pl.axis_angle_quaternion(_vector(offset, "axis", 3, "reference.attitude_offset"),
                                      _number(offset, "angle_deg", "reference.attitude_offset"))
        q_ref = np.asarray(quat.quarternion_product(jnp.asarray(q_ref), jnp.asarray(dq)))
    q_ref = q_ref / np.linalg.norm(q_ref)
    q_ref = -q_ref if q_ref[3] < 0.0 else q_ref
    return CubesatReference(tuple(float(x) for x in axis),
                            _number(section, "position_m", "reference"),
                            tuple(float(x) for x in q_ref),
                            _number(section, "velocity_m_s", "reference", 0.0))


def initial_state_from_config(section, reference, plant):
    _only(section, ("position_m", "velocity_m_s", "axial_velocity_m_s", "attitude_error",
                    "quaternion", "rate_deg_s", "wheel_momentum_Nms"), "initial_state")
    axis = np.asarray(reference.axis)
    r = _vector(section, "position_m", 3, "initial_state", [0.0] * 3)
    v = _vector(section, "velocity_m_s", 3, "initial_state", [0.0] * 3) \
        + _number(section, "axial_velocity_m_s", "initial_state", 0.0) * axis
    if "quaternion" in section and "attitude_error" in section:
        raise ValueError("initial_state: give quaternion or attitude_error, not both")
    if "quaternion" in section:
        q = _vector(section, "quaternion", 4, "initial_state")
        if abs(np.linalg.norm(q) - 1.0) > 1e-3:
            raise ValueError("initial_state.quaternion must have unit length")
    else:
        error = section.get("attitude_error") or {"axis": [1.0, 0.0, 0.0], "angle_deg": 0.0}
        _only(error, ("axis", "angle_deg"), "initial_state.attitude_error")
        dq = pl.axis_angle_quaternion(_vector(error, "axis", 3, "initial_state.attitude_error"),
                                      _number(error, "angle_deg", "initial_state.attitude_error"))
        q = np.asarray(quat.quarternion_product(jnp.asarray(reference.q_ref), jnp.asarray(dq)))
    q = q / np.linalg.norm(q)
    w = np.radians(_vector(section, "rate_deg_s", 3, "initial_state", [0.0] * 3))
    h = _vector(section, "wheel_momentum_Nms", 4, "initial_state", [0.0] * 4)
    if np.any(np.abs(h) > float(plant.h_max)):
        raise ValueError("initial_state.wheel_momentum_Nms exceeds the wheel capacity")
    return tuple(float(x) for x in np.concatenate([r, v, q, w, h]))


def scenario_from_dict(raw, base_dir=None, name=None):
    """Check a `model: cubesat` scenario mapping and build the CubesatScenario."""
    from ..config import ROOT, _resolve, controllers_from_config
    from .metrics import metric_settings
    base_dir = base_dir or ROOT
    _only(raw, TOP_KEYS, "scenario")
    for key in ("nominal_plant", "initial_state", "reference", "simulation"):
        if key not in raw:
            raise ValueError(f"scenario.{key} is missing")
    nominal_raw = _resolve(raw["nominal_plant"], base_dir, "nominal_plant")
    nominal = plant_from_config(nominal_raw, "nominal_plant", nominal=True)
    true_raw = raw.get("true_plant")
    if isinstance(true_raw, str):
        true_raw = _resolve(true_raw, base_dir, "true_plant")
    true_raw = merge(nominal_raw, true_raw or {})
    true = plant_from_config(true_raw, "true_plant")

    reference = reference_from_config(raw["reference"], nominal)
    x0 = initial_state_from_config(raw["initial_state"], reference, true)

    _only(raw["simulation"], ("dt_s", "duration_s"), "simulation")
    dt = _number(raw["simulation"], "dt_s", "simulation")
    duration = _number(raw["simulation"], "duration_s", "simulation")
    if not (dt > 0.0 and duration > 0.0):
        raise ValueError("simulation.dt_s and simulation.duration_s must be positive")
    if abs(duration / dt - round(duration / dt)) > 1e-9 * (duration / dt):
        raise ValueError("simulation.duration_s must be a whole multiple of simulation.dt_s")

    seeds_raw = raw.get("seeds") or {}
    _only(seeds_raw, SEED_KEYS, "seeds")
    seeds = {}
    for key in SEED_KEYS:
        value = seeds_raw.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"seeds.{key} must be a nonnegative integer")
        seeds[key] = value

    controllers = {}
    if raw.get("controllers") is not None:
        controllers = controllers_from_config(_resolve(raw["controllers"], base_dir,
                                                       "controllers"))
    output = raw.get("output") or {}
    _only(output, ("dir",), "output")
    scenario_name = str(raw.get("name") or name or "scenario")
    return CubesatScenario(
        name=scenario_name, nominal_plant=nominal, true_plant=true, x0=x0,
        reference=reference, dt=dt, duration_s=duration,
        disturbance=wrench.from_config(raw.get("disturbance"), reference.axis),
        measurement=sensors.from_config(raw.get("measurement"), reference.axis),
        seeds=seeds, controllers=controllers, metrics=metric_settings(raw.get("metrics")),
        output_dir=str(output.get("dir", f"results/integrated/{scenario_name}")),
        raw={**raw, "model": "cubesat", "nominal_plant": nominal_raw, "true_plant": true_raw,
             "controllers": controllers})
