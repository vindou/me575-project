"""Scenario ensembles: reproducible sets of operating conditions.

An ensemble is a plain mapping (stored as YAML) that records everything needed to rebuild
its scenarios:

    name, base (scenario file), method, seed, duration_s, ranges, metrics (overrides),
    scenarios: [{id, anchor, mass_kg, force_N, step_m, effectiveness,
                 initial_velocity_m_s, position_noise_std_m, velocity_noise_std_m_s,
                 measurement_seed, disturbance_seed}, ...]

Each row varies the TRUE plant (mass, thrust effectiveness), the constant external force,
the reference displacement, the initial velocity and the measurement noise. The nominal
plant, from which controllers are built, is always the base scenario's and never varies.

Sampling is space-filling and seeded: scrambled Sobol points (default) or a Latin
hypercube from scipy.stats.qmc, scaled to the ranges. An ensemble may start with the
anchor: the base scenario itself with no noise. Measurement and disturbance seeds are
drawn per scenario from the ensemble seed and recorded, so the environmental random
numbers of a scenario are the same for every controller evaluated on it. The controller
seed is not part of an ensemble; the evaluation supplies it.

Nothing here depends on tuning: the same definitions serve tuning, validation, testing
and later experiments. `scenario_definition` returns a scenario mapping in the format of
config.scenario_from_dict, so ensemble scenarios run through the ordinary scenario,
controller-factory and simulation path.
"""
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

from .config import ROOT, load_scenario, scenario_from_dict

VARIABLES = ("mass_kg", "force_N", "step_m", "effectiveness", "initial_velocity_m_s",
             "position_noise_std_m", "velocity_noise_std_m_s")
METHODS = ("sobol", "lhs")


def _cubesat(ensemble_or_base):
    """Whether an ensemble (mapping) or a base scenario belongs to the integrated model."""
    if isinstance(ensemble_or_base, dict):
        return ensemble_or_base.get("model") == "cubesat"
    return getattr(ensemble_or_base, "model", "thruster_1d") == "cubesat"


def variables(ensemble):
    """The sampled variables of an ensemble (they depend on its model)."""
    if _cubesat(ensemble):
        from .integrated.ensembles import VARIABLES as cubesat_variables
        return cubesat_variables
    return VARIABLES


def check_ranges(ranges, model="thruster_1d"):
    if model == "cubesat":
        from .integrated.ensembles import check_ranges as check_cubesat
        return check_cubesat(ranges)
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
    if out["mass_kg"][0] <= 0.0 or out["effectiveness"][0] <= 0.0:
        raise ValueError("ranges: mass_kg and effectiveness must be positive")
    if out["force_N"][1] >= 0.0:
        raise ValueError("ranges.force_N must be negative (the force is the only brake)")
    if out["step_m"][0] <= 0.0:
        raise ValueError("ranges.step_m must be positive")
    if out["position_noise_std_m"][0] < 0.0 or out["velocity_noise_std_m_s"][0] < 0.0:
        raise ValueError("ranges: noise standard deviations must be nonnegative")
    return out


def unit_samples(n, dimensions, seed, method="sobol"):
    """n points in [0, 1)^dimensions. Sobol: the first n points of a scrambled sequence."""
    if method == "sobol":
        sampler = qmc.Sobol(d=dimensions, scramble=True, seed=seed)
        return sampler.random_base2(max(0, math.ceil(math.log2(max(n, 1)))))[:n]
    if method == "lhs":
        return qmc.LatinHypercube(d=dimensions, seed=seed).random(n)
    raise ValueError(f"method must be one of {', '.join(METHODS)}")


def _seeds(seed, index):
    """Recorded (measurement, disturbance) seeds of scenario `index`."""
    state = np.random.SeedSequence([int(seed), int(index)]).generate_state(2)
    return [int(x % (2**31 - 1)) for x in state]


def sample_ensemble(name, base, ranges, n, seed, *, method="sobol", anchor=False,
                    duration_s=None, metrics=None):
    """Create an ensemble definition with n scenarios (including the anchor, if any).

    base       : path of the base scenario file (nominal plant, step, metric settings).
    ranges     : {variable: [low, high]} for every name in VARIABLES.
    anchor     : put the base scenario (noise-free) first, with id "<name>-anchor".
    duration_s : simulated duration; default: the base scenario's.
    metrics    : overrides of the base scenario's metric settings (for example a longer
                 steady-state window for long runs).
    """
    base_scenario = load_scenario(base)
    model = "cubesat" if _cubesat(base_scenario) else "thruster_1d"
    ranges = check_ranges(ranges, model)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    rows = []
    if model == "cubesat":
        from .integrated import ensembles as cubesat
        if anchor:
            rows.append(cubesat.anchor_row(name, base_scenario, *_seeds(seed, 0)))
        points = unit_samples(n - len(rows), len(cubesat.VARIABLES), seed, method)
        for i, point in enumerate(points, start=1):
            rows.append(cubesat.sampled_row(name, i, point, ranges, seed, *_seeds(seed, i)))
        ensemble = {"model": "cubesat", "name": name, "base": Path(base).as_posix(),
                    "method": method, "seed": int(seed),
                    "duration_s": float(duration_s or base_scenario.duration_s),
                    "ranges": ranges, "metrics": dict(metrics or {}), "scenarios": rows}
        scenarios_of(ensemble)        # every scenario must build
        return ensemble
    if anchor:
        force = _constant_force(base_scenario)
        m_seed, d_seed = _seeds(seed, 0)
        rows.append({"id": f"{name}-anchor", "anchor": True,
                     "mass_kg": float(base_scenario.true_plant.mass),
                     "force_N": force,
                     "step_m": base_scenario.reference.position - base_scenario.x0[0],
                     "effectiveness": float(base_scenario.true_plant.effectiveness),
                     "initial_velocity_m_s": base_scenario.x0[1],
                     "position_noise_std_m": 0.0, "velocity_noise_std_m_s": 0.0,
                     "measurement_seed": m_seed, "disturbance_seed": d_seed})
    count = n - len(rows)
    points = unit_samples(count, len(VARIABLES), seed, method)
    for i, point in enumerate(points, start=1):
        row = {"id": f"{name}-{i:03d}", "anchor": False}
        for variable, u in zip(VARIABLES, point):
            low, high = ranges[variable]
            row[variable] = float(low + (high - low) * u)
        row["measurement_seed"], row["disturbance_seed"] = _seeds(seed, i)
        rows.append(row)
    ensemble = {"name": name, "base": Path(base).as_posix(), "method": method, "seed": int(seed),
                "duration_s": float(duration_s or base_scenario.duration_s), "ranges": ranges,
                "metrics": dict(metrics or {}), "scenarios": rows}
    scenarios_of(ensemble)        # every scenario must build
    return ensemble


def _constant_force(scenario):
    components = (scenario.raw.get("disturbance") or {}).get("components") or []
    if len(components) != 1 or components[0].get("type") != "constant":
        raise ValueError("the base scenario of an ensemble needs exactly one constant force")
    return float(components[0]["force_N"])


def scenario_definition(ensemble, row, base=None):
    """The scenario mapping (config.scenario_from_dict format) of one ensemble row."""
    base = base or load_scenario(ensemble["base"])
    if _cubesat(ensemble):
        from .integrated.ensembles import scenario_definition as cubesat_definition
        return cubesat_definition(ensemble, row, base)
    nominal = base.raw["nominal_plant"]
    x0 = base.x0[0]
    return {
        "name": row["id"],
        "nominal_plant": {"mass_kg": nominal["mass_kg"], "F_max_N": nominal["F_max_N"]},
        "true_plant": {"mass_kg": row["mass_kg"], "F_max_N": nominal["F_max_N"],
                       "effectiveness": row["effectiveness"]},
        "initial_state": {"position_m": x0, "velocity_m_s": row["initial_velocity_m_s"]},
        "reference": {"position_m": x0 + row["step_m"], "velocity_m_s": 0.0},
        "simulation": {"dt_s": base.dt, "duration_s": ensemble["duration_s"]},
        "disturbance": {"components": [{"type": "constant", "force_N": row["force_N"]}]},
        "measurement": {"type": "gaussian_noise",
                        "position_std_m": row["position_noise_std_m"],
                        "velocity_std_m_s": row["velocity_noise_std_m_s"]},
        "seeds": {"controller": 0, "measurement": row["measurement_seed"],
                  "disturbance": row["disturbance_seed"]},
        "metrics": {**base.metrics, **(ensemble.get("metrics") or {})},
    }


def scenario_definitions(ensemble):
    base = load_scenario(ensemble["base"])
    return [scenario_definition(ensemble, row, base) for row in ensemble["scenarios"]]


def scenarios_of(ensemble):
    """The Scenario objects of an ensemble (no controller settings attached)."""
    return [scenario_from_dict(d) for d in scenario_definitions(ensemble)]


def save_ensemble(ensemble, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Scenario ensemble {ensemble['name']!r}: generated by cubesat_sim.ensembles "
              f"(method {ensemble['method']}, seed {ensemble['seed']}).\n"
              "# A record, not an input to edit: regenerate with experiments/make_ensembles.py.\n")
    path.write_text(header + yaml.safe_dump(ensemble, sort_keys=False), encoding="utf-8")


def load_ensemble(path):
    path = Path(path)
    if not path.is_file() and (ROOT / path).is_file():
        path = ROOT / path
    ensemble = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("name", "base", "method", "seed", "duration_s", "ranges", "scenarios"):
        if key not in ensemble:
            raise ValueError(f"{path}: {key} is missing")
    check_ranges(ensemble["ranges"], ensemble.get("model", "thruster_1d"))
    return ensemble


def check_separate(*ensembles):
    """Raise if two ensembles share a seed, a scenario id, a sampled operating point or an
    environmental seed. The anchor (the documented nominal case) is exempt from the
    operating-point check."""
    seen_seeds, seen_ids, seen_points, seen_env = {}, {}, {}, {}
    for ensemble in ensembles:
        name = ensemble["name"]
        if ensemble["seed"] in seen_seeds:
            raise ValueError(f"ensembles {seen_seeds[ensemble['seed']]!r} and {name!r} "
                             "share a seed")
        seen_seeds[ensemble["seed"]] = name
        for row in ensemble["scenarios"]:
            checks = [(seen_ids, row["id"], "a scenario id"),
                      (seen_env, row["measurement_seed"], "a measurement seed")]
            if not row.get("anchor"):
                checks.append((seen_points, tuple(row[v] for v in variables(ensemble)),
                               "an operating point"))
            for seen, key, what in checks:
                if seen.get(key, name) != name:
                    raise ValueError(f"ensembles {seen[key]!r} and {name!r} share {what}")
                seen[key] = name
