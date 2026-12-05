"""Scenario files: load, check and build everything one experiment needs.

A scenario separates
  nominal_plant   the model the controllers are designed for
  true_plant      the plant the simulator propagates (defaults to the nominal plant)
  initial_state, reference, simulation (dt_s, duration_s)
  disturbance     external force on the true plant (disturbances.from_config)
  measurement     measurement model (measurements.from_config)
  seeds           controller, measurement and disturbance random streams
  controllers     a control file path, or an inline mapping {name: settings}
  metrics         evaluation settings (metrics.DEFAULT_SETTINGS)
  output          result folder

`nominal_plant`, `true_plant` and `controllers` may be given inline or as a path to
another YAML file (relative to the project root or to the scenario file).

A Scenario is a frozen dataclass: build variants for sweeps with dataclasses.replace, for
example replace(scenario, true_plant=make_plant(12.0, 0.1)); the controllers are not
redesigned because they are built from scenario.nominal_plant.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import disturbances, measurements
from .controllers import Reference, build_controller, hold_steps
from .metrics import metric_settings
from .thruster1d import PlantParams, make_plant

ROOT = Path(__file__).resolve().parents[1]
TOP_KEYS = {"model", "name", "description", "nominal_plant", "true_plant", "initial_state",
            "reference", "simulation", "disturbance", "measurement", "seeds", "controllers",
            "metrics", "output"}
SEED_KEYS = ("controller", "measurement", "disturbance")


@dataclass(frozen=True)
class Scenario:
    name: str
    nominal_plant: PlantParams
    true_plant: PlantParams
    x0: tuple                      # (position m, velocity m/s)
    reference: Reference
    dt: float
    duration_s: float
    disturbance: Any               # disturbance pytree
    measurement: Any               # measurement model pytree
    seeds: dict
    controllers: dict              # {name: settings}
    metrics: dict
    output_dir: str
    raw: dict = field(compare=False, default_factory=dict)
    model: str = "thruster_1d"

    @property
    def steps(self):
        return int(round(self.duration_s / self.dt))

    def controller(self, name, **overrides):
        """Build controller `name` from this scenario's nominal plant, reference, settings
        and controller seed. Keyword overrides replace individual settings."""
        if name not in self.controllers:
            raise ValueError(f"scenario {self.name!r} has no settings for controller {name!r}")
        settings = {**self.controllers[name], **overrides}
        controller = build_controller(name, self.nominal_plant, self.reference, settings,
                                      seed=self.seeds["controller"])
        hold_steps(controller.interval_s, self.dt)
        return controller


def _read_yaml(path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping")
    return data


def _resolve(value, base_dir, what):
    """An inline mapping, or a path to a YAML file (project root first, then base_dir)."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        for folder in (ROOT, base_dir):
            if (folder / value).is_file():
                return _read_yaml(folder / value)
        raise ValueError(f"{what}: file {value!r} not found")
    raise ValueError(f"{what} must be a mapping or a file path")


def _number(section, key, where):
    if not isinstance(section, dict) or key not in section:
        raise ValueError(f"{where}.{key} is missing")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number")
    if not np.isfinite(value):
        raise ValueError(f"{where}.{key} must be finite")
    return float(value)


def _only(section, allowed, where):
    if not isinstance(section, dict):
        raise ValueError(f"{where} must be a mapping")
    extra = set(section) - set(allowed)
    if extra:
        raise ValueError(f"{where} has unknown keys: {', '.join(sorted(extra))}")


def plant_from_config(section, where):
    _only(section, ("mass_kg", "F_max_N", "effectiveness", "description"), where)
    for key in ("mass_kg", "F_max_N"):
        _number(section, key, where)
    try:
        return make_plant(section["mass_kg"], section["F_max_N"],
                          section.get("effectiveness", 1.0))
    except ValueError as exc:
        raise ValueError(f"{where}.{exc}") from None


def controllers_from_config(section):
    """{name: settings} from a control file's contents or an inline mapping."""
    section = section.get("controllers", section) if isinstance(section, dict) else section
    if not isinstance(section, dict) or not all(isinstance(v, dict) for v in section.values()):
        raise ValueError("controllers must map controller names to settings")
    return {name: dict(settings) for name, settings in section.items()}


def scenario_from_dict(raw, base_dir=ROOT, name=None):
    """Check a scenario mapping and build the Scenario.

    `model: cubesat` selects the integrated attitude-and-translation model
    (integrated/scenario.py); without the key, or with `model: thruster_1d`, the mapping
    describes the 1D translational model."""
    model = raw.get("model", "thruster_1d") if isinstance(raw, dict) else None
    if model == "cubesat":
        from .integrated.scenario import scenario_from_dict as cubesat_scenario
        return cubesat_scenario(raw, base_dir=base_dir, name=name)
    if model != "thruster_1d":
        raise ValueError(f"scenario.model must be thruster_1d or cubesat; got {model!r}")
    _only(raw, TOP_KEYS, "scenario")
    for key in ("nominal_plant", "initial_state", "reference", "simulation"):
        if key not in raw:
            raise ValueError(f"scenario.{key} is missing")
    nominal_raw = _resolve(raw["nominal_plant"], base_dir, "nominal_plant")
    nominal = plant_from_config(nominal_raw, "nominal_plant")
    if float(nominal.effectiveness) != 1.0:
        raise ValueError("nominal_plant.effectiveness must be 1 (it is a true-plant property)")
    true_raw = _resolve(raw.get("true_plant", nominal_raw), base_dir, "true_plant")
    true = plant_from_config(true_raw, "true_plant")

    _only(raw["initial_state"], ("position_m", "velocity_m_s"), "initial_state")
    x0 = (_number(raw["initial_state"], "position_m", "initial_state"),
          _number(raw["initial_state"], "velocity_m_s", "initial_state"))
    _only(raw["reference"], ("position_m", "velocity_m_s"), "reference")
    reference = Reference(_number(raw["reference"], "position_m", "reference"),
                          _number(raw["reference"], "velocity_m_s", "reference"))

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
    return Scenario(
        name=scenario_name, nominal_plant=nominal, true_plant=true, x0=x0,
        reference=reference, dt=dt, duration_s=duration,
        disturbance=disturbances.from_config(raw.get("disturbance")),
        measurement=measurements.from_config(raw.get("measurement")),
        seeds=seeds, controllers=controllers, metrics=metric_settings(raw.get("metrics")),
        output_dir=str(output.get("dir", f"results/{scenario_name}")),
        raw={**raw, "nominal_plant": nominal_raw, "true_plant": true_raw,
             "controllers": controllers})


def load_scenario(path):
    path = Path(path)
    if not path.is_file() and (ROOT / path).is_file():
        path = ROOT / path
    return scenario_from_dict(_read_yaml(path), base_dir=path.parent, name=path.stem)


def load_controllers(path):
    """{name: settings} from a control file."""
    path = Path(path)
    if not path.is_file() and (ROOT / path).is_file():
        path = ROOT / path
    return controllers_from_config(_read_yaml(path))
