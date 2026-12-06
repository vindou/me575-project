"""Automated hyperparameter tuning against one external objective for all controllers.

The tuning objective is computed from the closed-loop metrics of the nominal scenario
(metrics.py). It is separate from the internal costs of LQR, MPC and MPPI, and the same
for every controller:

    J = w_tracking  * iae / S_iae
      + w_steady    * ss_rms_error / S_ss_error
      + w_velocity  * ss_rms_velocity / S_ss_velocity
      + w_overshoot * overshoot_fraction / S_overshoot
      + w_settling  * (settling_time / S_settling   if settled, else unsettled_penalty)
      + w_actuation * 0.5 * (control_energy / S_energy + control_variation / S_variation)

Every term is dimensionless and equals 1 when its metric equals its reference scale S.
Scales and weights come from the objective file (config/tuning/objective.yaml).

Feasibility is a requirement, not a penalty: a candidate is infeasible, and can never be
selected, if its settings are rejected, any state or force is not finite, the applied
thrust leaves its limits, or |position error| exceeds `divergence_error_m`. A run that
stays bounded but does not settle is feasible and pays `unsettled_penalty`.

The tuner evaluates the true-plant scenario, so it "sees" the disturbance through the
closed-loop response, but it only ever selects controller settings; no disturbance value
or hold thrust is passed to or stored in a controller.

Search: reproducible random search in stages. Stage 1 draws from the full ranges (plus
any explicitly listed candidates); each later stage draws from ranges shrunk around the
best feasible candidate so far. A stochastic controller is evaluated on several
controller seeds and scored by its mean objective; the selected settings are then
checked on held-out seeds.
"""
import dataclasses
import math

import numpy as np

from .metrics import result_metrics
from .results import to_jsonable
from .sim import simulate

TERMS = ("tracking", "steady", "velocity", "overshoot", "settling", "actuation")
SCALES = ("iae_m_s", "ss_rms_error_m", "ss_rms_velocity_m_s", "overshoot_fraction",
          "settling_time_s", "control_energy_N2_s", "control_variation_N")


def check_objective(config):
    """Check an objective mapping: weights, scales, unsettled_penalty, divergence_error_m."""
    if not isinstance(config, dict):
        raise ValueError("objective must be a mapping")
    extra = set(config) - {"weights", "scales", "unsettled_penalty", "divergence_error_m",
                           "description"}
    if extra:
        raise ValueError(f"objective has unknown keys: {', '.join(sorted(extra))}")
    weights, scales = config.get("weights") or {}, config.get("scales") or {}
    if set(weights) != set(TERMS):
        raise ValueError(f"objective.weights needs exactly: {', '.join(TERMS)}")
    if set(scales) != set(SCALES):
        raise ValueError(f"objective.scales needs exactly: {', '.join(SCALES)}")
    for name, value in weights.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0):
            raise ValueError(f"objective.weights.{name} must be finite and nonnegative")
    for name, value in scales.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
            raise ValueError(f"objective.scales.{name} must be finite and positive")
    for name in ("unsettled_penalty", "divergence_error_m"):
        value = config.get(name)
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0):
            raise ValueError(f"objective.{name} must be finite and positive")
    return config


def objective_terms(metrics, objective):
    """(feasible, status, {term: weighted value}) for one run's metrics."""
    if not metrics["finite"]:
        return False, "non-finite", {}
    if not metrics["constraints_ok"]:
        return False, "actuator limits violated", {}
    if metrics["peak_abs_error_m"] > objective["divergence_error_m"]:
        return False, "diverged", {}
    s, w = objective["scales"], objective["weights"]
    settling = (metrics["settling_time_s"] / s["settling_time_s"] if metrics["settled"]
                else objective["unsettled_penalty"])
    overshoot = metrics["overshoot_fraction"]
    terms = {
        "tracking": metrics["iae_m_s"] / s["iae_m_s"],
        "steady": metrics["ss_rms_error_m"] / s["ss_rms_error_m"],
        "velocity": metrics["ss_rms_velocity_m_s"] / s["ss_rms_velocity_m_s"],
        "overshoot": (0.0 if math.isnan(overshoot) else overshoot) / s["overshoot_fraction"],
        "settling": settling,
        "actuation": 0.5 * (metrics["control_energy_N2_s"] / s["control_energy_N2_s"]
                            + metrics["control_variation_N"] / s["control_variation_N"]),
    }
    terms = {name: w[name] * value for name, value in terms.items()}
    return True, "ok" if metrics["settled"] else "not settled", terms


# --- ensemble objective: scenario-relative scales and risk-sensitive aggregation -------------

NORMALIZATION = ("iae_time_factor", "settling_time_factor", "ss_rms_error_m",
                 "ss_rms_velocity_m_s", "overshoot_fraction", "control_variation_N_per_300_s")


def check_ensemble_objective(config):
    """Check an ensemble objective mapping: weights, normalization, unsettled_penalty,
    divergence_error_m, risk {lambda, tail_fraction}, optional regulation settings."""
    if isinstance(config, dict) and config.get("model") == "cubesat":
        from .integrated.objective import check_objective as check_cubesat
        return check_cubesat(config)
    if not isinstance(config, dict):
        raise ValueError("objective must be a mapping")
    extra = set(config) - {"weights", "normalization", "unsettled_penalty",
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
    if not 0.0 <= risk["lambda"] <= 1.0:
        raise ValueError("objective.risk.lambda must be in [0, 1]")
    if not 0.0 < risk["tail_fraction"] <= 1.0:
        raise ValueError("objective.risk.tail_fraction must be in (0, 1]")
    regulation = config.get("regulation") or {}
    if set(regulation) - {"weight"}:
        raise ValueError("objective.regulation accepts only: weight")
    return config


def scenario_scales(scenario, objective):
    """Reference scales of the objective terms for one scenario.

    The time scale is the scenario's own minimum-time maneuver T* (full thrust, then
    coast, for the TRUE mass, effectiveness, force, displacement and initial velocity):

        S_iae      = |step| * iae_time_factor * T*
        S_settling = settling_time_factor * T*
        S_energy   = F_max * |F_d| * T          (hold impulse delivered on/off at F_max)
        S_variation = control_variation_N_per_300_s * T / 300 s

    with T the simulated duration. Steady-state error, residual velocity and overshoot
    fraction use fixed scales. The scales are part of the evaluation only; no controller
    receives them.
    """
    from .ensembles import _constant_force
    from .thruster1d import minimum_time_maneuver
    norm = objective["normalization"]
    step = scenario.reference.position - scenario.x0[0]
    force = _constant_force(scenario)
    direction = math.copysign(1.0, step)
    if direction < 0.0:
        raise ValueError("scenario_scales needs a positive displacement (the thruster "
                         "acts in the positive direction)")
    t_star = minimum_time_maneuver(abs(step), scenario.true_plant, force,
                                   v0=scenario.x0[1])["t_total_s"]
    T = scenario.duration_s
    return {"minimum_time_s": t_star,
            "iae_m_s": abs(step) * norm["iae_time_factor"] * t_star,
            "ss_rms_error_m": norm["ss_rms_error_m"],
            "ss_rms_velocity_m_s": norm["ss_rms_velocity_m_s"],
            "overshoot_fraction": norm["overshoot_fraction"],
            "settling_time_s": norm["settling_time_factor"] * t_star,
            "control_energy_N2_s": float(scenario.nominal_plant.F_max) * abs(force) * T,
            "control_variation_N": norm["control_variation_N_per_300_s"] * T / 300.0}


def scenario_objective(metrics, scenario, objective):
    """(feasible, status, {term: weighted value}) of one run under the ensemble objective."""
    if getattr(scenario, "model", "thruster_1d") == "cubesat":
        from .integrated.objective import scenario_objective as cubesat_objective
        return cubesat_objective(metrics, scenario, objective)
    scales = scenario_scales(scenario, objective)
    return objective_terms(metrics, {**objective, "scales": scales})


def regulation_terms(metrics, objective, scenario=None):
    """Long-duration regulation score of one run: steady-state RMS position error and RMS
    velocity over the run's final window, in the objective's units, plus the unsettled
    penalty if the settling band is not held to the end of the long run."""
    if getattr(scenario, "model", "thruster_1d") == "cubesat":
        from .integrated.objective import regulation_terms as cubesat_regulation
        return cubesat_regulation(metrics, scenario, objective)
    if not metrics["finite"]:
        return False, "non-finite", {}
    if not metrics["constraints_ok"]:
        return False, "actuator limits violated", {}
    if metrics["peak_abs_error_m"] > objective["divergence_error_m"]:
        return False, "diverged", {}
    norm, w = objective["normalization"], objective["weights"]
    terms = {"steady": w["steady"] * metrics["ss_rms_error_m"] / norm["ss_rms_error_m"],
             "velocity": w["velocity"] * metrics["ss_rms_velocity_m_s"]
             / norm["ss_rms_velocity_m_s"],
             "settling": w["settling"] * (0.0 if metrics["settled"]
                                          else objective["unsettled_penalty"])}
    return True, "ok" if metrics["settled"] else "not settled", terms


def cvar(values, tail_fraction):
    """Empirical conditional value at risk: the mean of the worst ceil(tail_fraction * n)
    values (largest = worst)."""
    values = np.sort(np.asarray(values, dtype=float))[::-1]
    if values.size == 0:
        raise ValueError("cvar needs at least one value")
    k = max(1, math.ceil(tail_fraction * values.size - 1e-12))
    return float(np.mean(values[:k]))


def aggregate(values, risk):
    """J_ensemble = (1 - lambda) * mean + lambda * CVaR over per-run objectives.
    Returns {"objective", "mean", "cvar", "worst", "n"}."""
    values = np.asarray(values, dtype=float)
    mean, tail = float(np.mean(values)), cvar(values, risk["tail_fraction"])
    return {"objective": (1.0 - risk["lambda"]) * mean + risk["lambda"] * tail,
            "mean": mean, "cvar": tail, "worst": float(np.max(values)), "n": int(values.size)}


def set_nested(settings, dotted, value):
    """settings["a"]["b"] = value for dotted = "a.b"."""
    *parents, leaf = dotted.split(".")
    for key in parents:
        settings = settings.setdefault(key, {})
    settings[leaf] = value


def nested(flat):
    out = {}
    for dotted, value in flat.items():
        set_nested(out, dotted, value)
    return out


def evaluate(scenario, name, settings, objective, seeds=(0,)):
    """Simulate controller `name` with `settings` once per controller seed.

    Returns a record: feasible, status, objective (mean over seeds; None if infeasible),
    objective_std, terms (mean), metrics (first seed) and per-seed objectives.
    """
    record = {"feasible": False, "status": "ok", "objective": None, "objective_std": None,
              "terms": {}, "metrics": {}, "seed_objectives": []}
    per_seed, term_sums = [], {}
    for seed in seeds:
        run = dataclasses.replace(scenario, controllers={name: settings},
                                  seeds={**scenario.seeds, "controller": int(seed)})
        try:
            controller = run.controller(name)
        except ValueError as exc:
            record["status"] = f"rejected: {exc}"
            return record
        metrics = result_metrics(simulate(run, controller))
        feasible, status, terms = objective_terms(metrics, objective)
        if not record["metrics"]:
            record["metrics"] = metrics
        if not feasible:
            record["status"] = status
            return record
        if status != "ok":
            record["status"] = status
        per_seed.append(sum(terms.values()))
        for term, value in terms.items():
            term_sums[term] = term_sums.get(term, 0.0) + value / len(seeds)
    record.update(feasible=True, objective=float(np.mean(per_seed)),
                  objective_std=float(np.std(per_seed)), terms=term_sums,
                  seed_objectives=per_seed)
    return record


def _sample(rng, spec):
    if "choices" in spec:
        return spec["choices"][int(rng.integers(len(spec["choices"])))]
    low, high = float(spec["low"]), float(spec["high"])
    if spec.get("scale", "linear") == "log":
        value = math.exp(rng.uniform(math.log(low), math.log(high)))
    else:
        value = rng.uniform(low, high)
    if "step" in spec:                      # snap to a grid (e.g. multiples of T_c)
        value = round(value / spec["step"]) * spec["step"]
        value = min(max(value, low), high)
    if spec.get("type") == "int":
        return int(round(value))
    return float(value)


def _shrink(spec, best, factor):
    """The range of `spec` reduced to `factor` of its width around `best`."""
    if "choices" in spec:
        return {"choices": [best]}
    low, high = float(spec["low"]), float(spec["high"])
    if spec.get("scale", "linear") == "log":
        half = 0.5 * factor * (math.log(high) - math.log(low))
        new_low = max(low, math.exp(math.log(best) - half))
        new_high = min(high, math.exp(math.log(best) + half))
    else:
        half = 0.5 * factor * (high - low)
        new_low, new_high = max(low, best - half), min(high, best + half)
    return {**spec, "low": new_low, "high": new_high}


def check_search(search):
    """Check one controller's search mapping: fixed, space, candidates, stages, seeds."""
    extra = set(search) - {"fixed", "space", "candidates", "stages", "seeds", "holdout_seeds"}
    if extra:
        raise ValueError(f"search has unknown keys: {', '.join(sorted(extra))}")
    for dotted, spec in (search.get("space") or {}).items():
        if "choices" in spec:
            if not spec["choices"]:
                raise ValueError(f"search.space.{dotted}.choices is empty")
        elif not ("low" in spec and "high" in spec and spec["low"] <= spec["high"]):
            raise ValueError(f"search.space.{dotted} needs choices, or low <= high")
        elif spec.get("scale", "linear") not in ("linear", "log"):
            raise ValueError(f"search.space.{dotted}.scale must be linear or log")
        elif spec.get("scale") == "log" and spec["low"] <= 0.0:
            raise ValueError(f"search.space.{dotted}: a log range needs low > 0")
    for stage in search.get("stages") or []:
        if not (isinstance(stage.get("samples"), int) and stage["samples"] >= 0):
            raise ValueError("each search stage needs a nonnegative integer `samples`")
        if not 0.0 < float(stage.get("shrink", 1.0)) <= 1.0:
            raise ValueError("a stage's shrink must be in (0, 1]")
    return search


def tune(scenario, name, search, objective, rng_seed=0, progress=None):
    """Search the settings of controller `name` on `scenario`.

    search:
      fixed         settings held constant (e.g. update_interval_s); dotted names allowed
      space         {dotted setting name: {low, high, scale: linear|log, type: int, step}
                     or {choices: [...]}}
      candidates    optional list of explicit settings mappings, evaluated first
      stages        [{samples: n}, {samples: n, shrink: f}, ...]
      seeds         controller seeds each candidate is evaluated on (default [0])
      holdout_seeds controller seeds for the final check of the selected settings

    Returns a JSON-serializable report with every candidate, the selected settings and
    the held-out check.
    """
    check_search(search)
    check_objective(objective)
    rng = np.random.default_rng(rng_seed)
    fixed = dict(search.get("fixed") or {})
    space = dict(search.get("space") or {})
    seeds = list(search.get("seeds") or [0])
    candidates, best = [], None

    def run(settings, stage, sampled):
        nonlocal best
        record = evaluate(scenario, name, settings, objective, seeds)
        record.update(id=len(candidates), stage=stage, settings=settings, sampled=sampled)
        candidates.append(record)
        if record["feasible"] and (best is None or record["objective"] < best["objective"]):
            best = record
        if progress:
            progress(record, best)

    for explicit in search.get("candidates") or []:
        run(nested({**fixed, **explicit}), 0, None)
    for stage_index, stage in enumerate(search.get("stages") or [], start=1):
        ranges = space
        if stage_index > 1 and best is not None and best["sampled"] is not None:
            ranges = {dotted: _shrink(spec, best["sampled"][dotted], float(stage.get("shrink", 1.0)))
                      for dotted, spec in space.items()}
        for _ in range(stage["samples"]):
            sampled = {dotted: _sample(rng, spec) for dotted, spec in ranges.items()}
            run(nested({**fixed, **sampled}), stage_index, sampled)

    report = {"controller": name, "scenario": scenario.name, "rng_seed": rng_seed,
              "search": search, "objective": objective, "evaluations": len(candidates),
              "simulations": len(candidates) * len(seeds),
              "feasible": sum(c["feasible"] for c in candidates),
              "selected": None, "holdout": None, "candidates": candidates}
    if best is not None:
        report["selected"] = {k: best[k] for k in ("id", "settings", "objective",
                                                   "objective_std", "terms", "metrics",
                                                   "status")}
        holdout_seeds = list(search.get("holdout_seeds") or [])
        if holdout_seeds:
            runs = [evaluate(scenario, name, best["settings"], objective, [s])
                    for s in holdout_seeds]
            values = [r["objective"] for r in runs if r["feasible"]]
            report["holdout"] = {
                "seeds": holdout_seeds, "feasible": len(values),
                "settled": sum(r["feasible"] and r["metrics"]["settled"] for r in runs),
                "objective_mean": float(np.mean(values)) if values else None,
                "objective_std": float(np.std(values)) if values else None,
                "objective_max": float(np.max(values)) if values else None,
                "runs": [{"seed": s, "objective": r["objective"], "status": r["status"],
                          "metrics": r["metrics"]} for s, r in zip(holdout_seeds, runs)],
            }
    return to_jsonable(report)
