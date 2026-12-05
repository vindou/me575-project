"""Declarative experiments: specification, validation and expansion into runs.

An experiment file (YAML) states

    name, description
    base            scenario file every condition starts from
    overrides       {path: value} applied to the base scenario for all conditions
    controllers     [pid, lqr, mpc, mppi]            architectures
    families        {label: control file}            frozen design families
    factors         independent variables (below)
    design          how factor levels are combined into conditions (below)
    replications    {n, seed, vary_by_condition}     environment noise realizations
    controller_seeds {mppi: [0, 1]}                  seeds of stochastic controllers
    analysis        {windows, harmonic, events, envelope}
    summary         {metrics, group_by}              statistics written by the runner
    execution       {workers, chunk, batch, trajectories, latency}
    plots           figures made from the dataset (viz_experiments)
    output          result folder
    reduced         overrides of this specification for a small representative run

Paths. A factor or override addresses one entry of the scenario mapping (the format of
config.scenario_from_dict) by a dotted path, list indices included:

    true_plant.mass_kg     disturbance.components.0.force_N     measurement.position_std_m
    reference.position_m   initial_state.velocity_m_s           simulation.duration_s

`nominal_plant` cannot be addressed: the model the controllers are designed for is the
same in every condition. A path that starts with `controller.` addresses a controller
setting instead, `controller.mpc.horizon_s` for one controller or
`controller.*.update_interval_s` for all of them. Such a factor is an intentionally
varied design parameter; every other setting stays as it is in the family's control file.

Factors. Each has a `path` (or a list of paths that receive the same value) and one of

    values:   [..]                 absolute levels
    relative: [..]                 multipliers of the value the base scenario (or the
                                   family's control file) has at the path
    range:    [lo, hi]             interval for sampled designs (scale: linear | log;
                                   relative: true makes the interval one of multipliers)
    levels:   [{label, set: {path: value}}]     explicit levels that set several paths

and optionally `baseline` (the level that leaves the base scenario unchanged; 1 for
relative factors), `label` and `unit` for figures, and `inactive`: a level at which the
factor switches its disturbance off (an amplitude of zero), so that the other factors
have no effect. A grid then holds ONE condition with that level, the other factors left
at the base scenario, instead of repeating the same physical case for each of them.

Designs.

    {type: grid}                         all combinations of the factors' levels
    {type: sweep}                        one factor at a time, the others at baseline,
                                         and the baseline condition once
    {type: list, conditions: [{factor: level}]}     explicit conditions
    {type: random | lhs | sobol, n, seed, anchor}   n sampled conditions
    {type: ensemble, file, first}        the recorded scenarios of an ensemble set
                                         (ensembles.py), with their recorded seeds;
                                         `first` keeps the first scenarios only
    {type: cross, parts: [{type, factors: [names], ...}]}   every combination of the
                                         conditions of several designs

Without factors the experiment has one condition, the base scenario.

Random numbers. Replicate r of every condition uses the measurement and disturbance
seeds derived from (replications.seed, r), so all controllers, families and conditions
see the same noise realization (common random numbers) unless vary_by_condition is set.
Controller seeds are separate and listed per controller. Conditions of an ensemble
design keep their recorded seeds.

expand(spec) returns the conditions; requests(spec, conditions) the evaluation requests
and the run table. Nothing here simulates.
"""
import copy
import itertools
import json
import math
from pathlib import Path

import numpy as np
import yaml

from . import ensembles
from .config import ROOT, load_controllers, load_scenario, scenario_from_dict
from .controllers import CONTROLLERS, build_controller, hold_steps
from .evaluation import Request
from .results import to_jsonable
from .tuning import set_nested

SPEC_KEYS = {"name", "description", "base", "overrides", "controllers", "families",
             "factors", "design", "replications", "controller_seeds", "analysis", "summary",
             "execution", "plots", "output", "reduced"}
FACTOR_KEYS = {"path", "values", "relative", "range", "scale", "levels", "baseline", "label",
               "unit", "inactive"}
DESIGNS = ("grid", "sweep", "list", "random", "lhs", "sobol", "ensemble", "cross")
SCENARIO_ROOTS = ("true_plant", "initial_state", "reference", "simulation", "disturbance",
                  "measurement", "metrics")
EXECUTION_KEYS = {"workers", "chunk", "batch", "trajectories", "latency"}
ANALYSIS_KEYS = {"windows", "harmonic", "events", "envelope"}


def is_metric(name):
    """Whether a run can have this column: a metric of metrics.py, a window metric
    (w<i>_), a harmonic result (h_), an event result (ev_<event>_) or the wall time."""
    import re

    from .integrated.metrics import UNITS      # includes the 1D metrics
    base = name.split("__")[0]
    return (base in UNITS or base in ("wall_s", "valid", "objectives_met", "outcome")
            or re.match(r"(w\d+_|h_|ev_[A-Za-z0-9]+_)\w+$", base) is not None)


def _fail(message):
    raise ValueError(f"experiment: {message}")


def _only(section, allowed, where):
    if not isinstance(section, dict):
        _fail(f"{where} must be a mapping")
    unknown = set(section) - set(allowed)
    if unknown:
        _fail(f"unknown key(s) in {where}: {', '.join(sorted(map(str, unknown)))}")


# --- paths ------------------------------------------------------------------------------

def _steps(path):
    return [int(s) if s.lstrip("-").isdigit() else s for s in str(path).split(".")]


def get_path(mapping, path):
    node = mapping
    for step in _steps(path):
        try:
            node = node[step]
        except (KeyError, IndexError, TypeError):
            raise KeyError(path) from None
    return node


def is_controller_path(path):
    return str(path).startswith("controller.")


def split_controller_path(path):
    """("mpc" or "*", "horizon_s") of "controller.mpc.horizon_s"."""
    parts = str(path).split(".", 2)
    if len(parts) != 3 or not parts[1] or not parts[2]:
        _fail(f"controller path {path!r} must be controller.<name or *>.<setting>")
    return parts[1], parts[2]


def _check_path(path, controllers):
    if is_controller_path(path):
        who, _ = split_controller_path(path)
        if who != "*" and who not in controllers:
            _fail(f"path {path!r} names a controller that is not in the experiment")
    elif str(path).split(".")[0] == "nominal_plant":
        _fail(f"path {path!r}: the nominal plant is the controllers' model and is never "
              "varied; change true_plant instead")
    elif str(path).split(".")[0] not in SCENARIO_ROOTS:
        _fail(f"path {path!r} must start with one of {', '.join(SCENARIO_ROOTS)} or "
              "controller.")


# --- specification ----------------------------------------------------------------------

def _merge(base, update):
    """Deep merge of mappings; anything else in `update` replaces the base value."""
    if isinstance(base, dict) and isinstance(update, dict):
        out = dict(base)
        for key, value in update.items():
            out[key] = _merge(base[key], value) if key in base else copy.deepcopy(value)
        return out
    return copy.deepcopy(update)


def _resolve_file(path):
    path = Path(path)
    return path if path.is_file() or path.is_absolute() else ROOT / path


def load_spec(source, reduced=False):
    """Read and check an experiment specification (a path or a mapping). With
    reduced = True the `reduced` section is merged into the specification and the output
    folder gets the suffix `_reduced`."""
    if isinstance(source, dict):
        raw = copy.deepcopy(source)
    else:
        with open(_resolve_file(source)) as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            _fail(f"{source} is not a mapping")
        raw.setdefault("name", Path(source).stem)
    _only(raw, SPEC_KEYS, "the specification")
    for key in ("name", "base", "controllers", "families"):
        if key not in raw:
            _fail(f"{key} is missing")
    small = raw.pop("reduced", None)
    if reduced:
        if not small:
            _fail("the specification has no `reduced` section")
        _only(small, SPEC_KEYS - {"reduced", "name"}, "reduced")
        output = raw.get("output") or f"results/experiments/{raw['name']}"
        raw = _merge(raw, small)
        raw["output"] = small.get("output", f"{output}_reduced")
    raw.setdefault("output", f"results/experiments/{raw['name']}")
    raw["reduced_run"] = bool(reduced)
    return check_spec(raw)


def check_spec(spec):
    controllers = spec["controllers"]
    if not isinstance(controllers, list) or not controllers:
        _fail("controllers must be a non-empty list")
    for name in controllers:
        if name not in CONTROLLERS:
            _fail(f"unknown controller {name!r}")
    if len(set(controllers)) != len(controllers):
        _fail("controllers lists a controller twice")
    if not isinstance(spec["families"], dict) or not spec["families"]:
        _fail("families must map a label to a control file")

    spec["overrides"] = dict(spec.get("overrides") or {})
    for path in spec["overrides"]:
        _check_path(path, controllers)
        if is_controller_path(path):
            _fail(f"overrides cannot change controller settings ({path}); use a factor so "
                  "that the varied design parameter is recorded")

    factors = spec.get("factors") or {}
    if not isinstance(factors, dict):
        _fail("factors must be a mapping")
    for name, factor in factors.items():
        where = f"factors.{name}"
        _only(factor, FACTOR_KEYS, where)
        kinds = [k for k in ("values", "relative", "range", "levels") if k in factor]
        if len(kinds) != 1 and not (set(kinds) == {"range", "relative"}
                                    and factor["relative"] is True):
            _fail(f"{where} needs exactly one of values, relative, range, levels")
        if "levels" in factor:
            if "path" in factor:
                _fail(f"{where}: levels carry their own paths; remove `path`")
            if not isinstance(factor["levels"], list) or not factor["levels"]:
                _fail(f"{where}.levels must be a non-empty list")
            labels = []
            for level in factor["levels"]:
                _only(level, ("label", "set"), f"{where}.levels")
                if "label" not in level or not isinstance(level.get("set"), dict):
                    _fail(f"{where}.levels entries need `label` and `set`")
                for path in level["set"]:
                    _check_path(path, controllers)
                labels.append(level["label"])
            if len(set(map(str, labels))) != len(labels):
                _fail(f"{where}.levels has repeated labels")
        else:
            if "path" not in factor:
                _fail(f"{where}.path is missing")
            paths = factor["path"] if isinstance(factor["path"], list) else [factor["path"]]
            for path in paths:
                _check_path(path, controllers)
            factor["path"] = paths
        if "range" in factor:
            lo, hi = map(float, factor["range"])
            if not lo < hi:
                _fail(f"{where}.range must be [low, high] with low < high")
            if factor.setdefault("scale", "linear") not in ("linear", "log"):
                _fail(f"{where}.scale must be linear or log")
            if factor["scale"] == "log" and lo <= 0.0:
                _fail(f"{where}: a log scale needs a positive range")
        else:
            key = "values" if "values" in factor else "relative" if "relative" in factor else None
            if key and (not isinstance(factor[key], list) or not factor[key]):
                _fail(f"{where}.{key} must be a non-empty list")
        if "relative" in factor and "baseline" not in factor:
            factor["baseline"] = 1.0
    spec["factors"] = factors

    design = spec.get("design") or {"type": "grid"}
    _check_design(design, factors, "design")
    spec["design"] = design

    replications = dict(spec.get("replications") or {})
    _only(replications, ("n", "seed", "vary_by_condition"), "replications")
    replications.setdefault("n", 1)
    replications.setdefault("seed", 0)
    replications.setdefault("vary_by_condition", False)
    if not (isinstance(replications["n"], int) and replications["n"] >= 1):
        _fail("replications.n must be a positive integer")
    if not (isinstance(replications["seed"], int) and replications["seed"] >= 0):
        _fail("replications.seed must be a nonnegative integer")
    spec["replications"] = replications

    seeds = dict(spec.get("controller_seeds") or {})
    for name, values in seeds.items():
        if name not in controllers:
            _fail(f"controller_seeds names {name!r}, which is not in the experiment")
        if (not isinstance(values, list) or not values or len(set(values)) != len(values)
                or not all(isinstance(v, int) and v >= 0 for v in values)):
            _fail(f"controller_seeds.{name} must be a list of distinct nonnegative integers")
    spec["controller_seeds"] = seeds

    analysis = dict(spec.get("analysis") or {})
    _only(analysis, ANALYSIS_KEYS, "analysis")
    for window in analysis.get("windows") or []:
        if len(window) != 2 or not float(window[0]) < float(window[1]):
            _fail("analysis.windows entries must be [t_start, t_end]")
    if analysis.get("harmonic"):
        _only(analysis["harmonic"], ("component", "periods", "transient_s"),
              "analysis.harmonic")
        if "component" not in analysis["harmonic"]:
            _fail("analysis.harmonic.component (index of the sinusoid) is missing")
    for event in analysis.get("events") or []:
        _only(event, ("name", "t_s", "component", "edge"), "analysis.events")
        if "name" not in event or ("t_s" in event) == ("component" in event):
            _fail("analysis.events entries need `name` and either `t_s` or `component`")
        if event.get("edge", "start") not in ("start", "end"):
            _fail("analysis.events edge must be start or end")
    for name in analysis.get("envelope") or {}:
        if name not in factors:
            _fail(f"analysis.envelope names the unknown factor {name!r}")
    spec["analysis"] = analysis

    execution = dict(spec.get("execution") or {})
    _only(execution, EXECUTION_KEYS, "execution")
    execution.setdefault("workers", 1)
    execution.setdefault("chunk", 8)
    execution.setdefault("batch", [c for c in controllers if c in ("pid", "lqr")])
    keep = execution.setdefault("trajectories", {"keep": "none"})
    if isinstance(keep, str):
        keep = execution["trajectories"] = {"keep": keep}
    _only(keep, ("keep", "conditions", "replicates", "stride"), "execution.trajectories")
    if not (isinstance(keep.setdefault("stride", 1), int) and keep["stride"] >= 1):
        _fail("execution.trajectories.stride must be a positive integer")
    if keep.setdefault("keep", "none") not in ("none", "all", "baseline", "conditions"):
        _fail("execution.trajectories.keep must be none, all, baseline or conditions")
    keep.setdefault("replicates", 1)
    if execution.get("latency"):
        _only(execution["latency"], ("updates",), "execution.latency")
    spec["execution"] = execution

    summary = dict(spec.get("summary") or {})
    _only(summary, ("metrics", "group_by"), "summary")
    for metric in summary.get("metrics") or []:
        if not is_metric(metric):
            _fail(f"summary.metrics names the unknown metric {metric!r}")
    for entry in spec.get("plots") or []:
        if not isinstance(entry, dict) or "type" not in entry:
            _fail("plots entries must be mappings with a type")
        maps = entry["type"] in ("heatmap", "success_map")
        for metric in (entry.get("z" if maps else "y"), entry.get("rate")):
            if metric is not None and not is_metric(metric):
                _fail(f"plots ({entry['type']}) names the unknown metric {metric!r}")
        names = [entry.get("group"), entry.get("y") if maps else None,
                 None if entry["type"] == "tradeoff" else entry.get("x")]
        for name in names:
            if name is not None and name not in factors:
                _fail(f"plots ({entry['type']}) names the unknown factor {name!r}")
    spec["summary"] = summary
    spec["plots"] = list(spec.get("plots") or [])
    family_settings(spec)                 # every family has every controller
    return spec


def _check_design(design, factors, where):
    _only(design, ("type", "conditions", "n", "seed", "anchor", "file", "first", "parts",
                   "factors"),
          where)
    kind = design.get("type")
    if kind not in DESIGNS:
        _fail(f"{where}.type must be one of {', '.join(DESIGNS)}")
    names = design.get("factors", list(factors))
    for name in names:
        if name not in factors:
            _fail(f"{where} names the unknown factor {name!r}")
    if kind == "cross":
        parts = design.get("parts")
        if not isinstance(parts, list) or len(parts) < 2:
            _fail(f"{where}.parts must list at least two designs")
        used = []
        for i, part in enumerate(parts):
            if part.get("type") != "ensemble" and "factors" not in part:
                _fail(f"{where}.parts[{i}].factors is missing")
            _check_design(part, factors, f"{where}.parts[{i}]")
            used += part.get("factors", [])
        if len(set(used)) != len(used):
            _fail(f"{where}: a factor appears in two parts")
    elif kind in ("random", "lhs", "sobol"):
        if not (isinstance(design.get("n"), int) and design["n"] >= 1):
            _fail(f"{where}.n must be a positive integer")
        if not (isinstance(design.get("seed"), int) and design["seed"] >= 0):
            _fail(f"{where}.seed must be a nonnegative integer")
        for name in names:
            if not ({"range", "values"} & set(factors[name])):
                _fail(f"{where}: sampled factor {name!r} needs `range` or `values`")
    elif kind == "list":
        if not isinstance(design.get("conditions"), list) or not design["conditions"]:
            _fail(f"{where}.conditions must be a non-empty list")
        for condition in design["conditions"]:
            for name in condition:
                if name not in names:
                    _fail(f"{where}.conditions names the unknown factor {name!r}")
    elif kind == "ensemble":
        if "file" not in design:
            _fail(f"{where}.file is missing")
    if kind in ("grid", "sweep"):
        for name in names:
            if "range" in factors[name]:
                _fail(f"{where}: factor {name!r} has a `range`; a {kind} needs levels")


# --- levels and designs -----------------------------------------------------------------

def _levels(factor):
    if "levels" in factor:
        return [level["label"] for level in factor["levels"]]
    return list(factor["values"] if "values" in factor else factor["relative"])


def _from_unit(factor, u):
    """Level of a sampled factor for u in [0, 1)."""
    if "range" in factor:
        lo, hi = map(float, factor["range"])
        if factor["scale"] == "log":
            return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
        return float(lo + u * (hi - lo))
    levels = _levels(factor)
    return levels[min(int(u * len(levels)), len(levels) - 1)]


def _design_points(design, factors):
    """List of {factor: level} (a factor that is absent stays at the base scenario) and
    of optional scenario definitions (ensemble designs)."""
    kind = design["type"]
    names = design.get("factors", list(factors))
    if kind == "grid":
        points, seen = [], set()
        for combo in itertools.product(*[_levels(factors[n]) for n in names]):
            levels = dict(zip(names, combo))
            off = {n: v for n, v in levels.items()
                   if _same(v, factors[n].get("inactive", _MISSING))}
            if off:                       # the other factors are irrelevant: one condition
                levels = off
            identity = json.dumps(to_jsonable(levels), sort_keys=True)
            if identity not in seen:
                seen.add(identity)
                points.append((levels, None))
        return points
    if kind == "sweep":
        points = [({}, None)]
        for name in names:
            points += [({name: level}, None) for level in _levels(factors[name])
                       if not _same(level, factors[name].get("baseline", _MISSING))]
        return points
    if kind == "list":
        return [(dict(condition), None) for condition in design["conditions"]]
    if kind in ("random", "lhs", "sobol"):
        n, d = design["n"], len(names)
        if kind == "random":
            unit = np.random.default_rng(design["seed"]).random((n, d))
        else:
            unit = ensembles.unit_samples(n, d, design["seed"], kind)
        points = [({}, None)] if design.get("anchor") else []
        return points + [({name: _from_unit(factors[name], float(u))
                           for name, u in zip(names, row)}, None) for row in unit]
    if kind == "ensemble":
        ensemble = ensembles.load_ensemble(_resolve_file(design["file"]))
        definitions = ensembles.scenario_definitions(ensemble)
        return [({}, definition) for definition in definitions[:design.get("first")]]
    points = [({}, None)]
    for part in design["parts"]:
        new = []
        for (levels, definition), (more, other) in itertools.product(
                points, _design_points(part, factors)):
            if definition is not None and other is not None:
                _fail("a cross design can hold one ensemble part")
            new.append(({**levels, **more}, definition or other))
        points = new
    return points


_MISSING = object()


def _same(a, b):
    if a is _MISSING or b is _MISSING:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    return a == b


def _assignments(name, factor, level):
    """[(path, value, relative)] of one factor level."""
    if "levels" in factor:
        for candidate in factor["levels"]:
            if _same(candidate["label"], level):
                return [(path, value, False) for path, value in candidate["set"].items()]
        _fail(f"factor {name!r} has no level {level!r}")
    relative = "relative" in factor
    return [(path, level, relative) for path in factor["path"]]


def base_definition(spec):
    """The scenario mapping every condition starts from: the base scenario with the
    specification's overrides, without controller settings and output folder."""
    scenario = load_scenario(spec["base"])
    definition = copy.deepcopy(to_jsonable(
        {k: v for k, v in scenario.raw.items()
         if k not in ("controllers", "output", "description")}))
    definition["name"] = spec["name"]
    definition.setdefault("seeds", {"controller": 0, "measurement": 0, "disturbance": 0})
    definition["metrics"] = dict(scenario.metrics)
    for path, value in spec["overrides"].items():
        _set_scenario(definition, path, value)
    return definition


def _set_scenario(definition, path, value):
    """Set one entry of a scenario mapping. A top-level section is replaced or created;
    below that everything above the last step must exist."""
    *parents, leaf = _steps(path)
    node = definition
    for step in parents:
        try:
            node = node[step]
        except (KeyError, IndexError, TypeError):
            _fail(f"path {path!r} does not exist in the scenario")
    if isinstance(node, dict) or (isinstance(node, list) and isinstance(leaf, int)
                                  and -len(node) <= leaf < len(node)):
        node[leaf] = copy.deepcopy(value)
    else:
        _fail(f"path {path!r} does not exist in the scenario")


def _envelope(spec, levels):
    envelope = spec["analysis"].get("envelope") or {}
    if not envelope:
        return None
    inside = True
    for name, (lo, hi) in envelope.items():
        level = levels.get(name, spec["factors"][name].get("baseline"))
        if not isinstance(level, (int, float)) or isinstance(level, bool):
            return None
        inside = inside and float(lo) - 1e-12 <= level <= float(hi) + 1e-12
    return inside


def expand(spec):
    """Conditions of the experiment, in a reproducible order:

        {"id", "levels": {factor: level}, "scenario": definition,
         "controller": [(path, value, relative)], "is_baseline", "in_distribution",
         "recorded_seeds"}

    and the number of duplicate conditions that were dropped. Every scenario is checked
    by building it.
    """
    factors, base = spec["factors"], base_definition(spec)
    conditions, seen, duplicates = [], set(), 0
    for levels, definition in _design_points(spec["design"], factors):
        scenario = copy.deepcopy(definition or base)
        if definition is not None:
            for path, value in spec["overrides"].items():
                _set_scenario(scenario, path, value)
        controller = []
        for name, level in levels.items():
            for path, value, relative in _assignments(name, factors[name], level):
                if is_controller_path(path):
                    controller.append((path, value, relative))
                    continue
                if relative:
                    try:
                        value = get_path(base, path) * value
                    except (KeyError, TypeError):
                        _fail(f"factor {name!r}: the base scenario has no number at {path!r}")
                _set_scenario(scenario, path, value)
        full = {name: levels.get(name, factors[name].get("baseline")) for name in factors}
        identity = json.dumps(to_jsonable([{k: v for k, v in scenario.items() if k != "name"},
                                           controller]), sort_keys=True)
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        is_baseline = definition is None and all(
            name not in levels or _same(levels[name], factors[name].get("baseline", _MISSING))
            for name in factors)
        try:
            scenario_from_dict(scenario)
        except ValueError as exc:
            _fail(f"condition {full} is not a valid scenario: {exc}")
        conditions.append({
            "id": f"c{len(conditions):04d}", "levels": full, "scenario": scenario,
            "controller": controller, "is_baseline": bool(is_baseline),
            "in_distribution": _envelope(spec, full),
            "recorded_seeds": definition is not None})
    if not conditions:
        _fail("the design has no conditions")
    return conditions, duplicates


# --- controllers ------------------------------------------------------------------------

def family_settings(spec):
    """{family: {controller: settings}} for the experiment's controllers."""
    out = {}
    for family, path in spec["families"].items():
        settings = load_controllers(path)
        missing = [c for c in spec["controllers"] if c not in settings]
        if missing:
            _fail(f"family {family!r} ({path}) has no settings for {', '.join(missing)}")
        out[family] = {c: settings[c] for c in spec["controllers"]}
    return out


def controller_settings(settings, controller, assignments):
    """A copy of a family's settings of one controller with a condition's intentionally
    varied design parameters applied. Returns (settings, {setting: value} that changed)."""
    out, changed = copy.deepcopy(settings), {}
    for path, value, relative in assignments:
        who, setting = split_controller_path(path)
        if who not in ("*", controller):
            continue
        if relative:
            try:
                node = out
                for step in setting.split("."):
                    node = node[step]
                value = node * value
            except (KeyError, TypeError):
                _fail(f"{controller} has no number at setting {setting!r} to scale")
            if isinstance(node, int) and not isinstance(node, bool) \
                    and float(value).is_integer():
                value = int(value)
        set_nested(out, setting, value)
        changed[setting] = value
    return out, changed


def replicate_seeds(spec, replicate, condition_index):
    """Measurement and disturbance seeds of one replicate."""
    entropy = [spec["replications"]["seed"], replicate]
    if spec["replications"]["vary_by_condition"]:
        entropy.append(condition_index)
    measurement, disturbance = np.random.SeedSequence(entropy).generate_state(2)
    return {"measurement": int(measurement % 2**31), "disturbance": int(disturbance % 2**31)}


def _analysis(spec, scenario):
    """The evaluator's analysis mapping of one condition (evaluation.run_analysis)."""
    analysis, out = spec["analysis"], {}
    components = (scenario.get("disturbance") or {}).get("components") or []

    def component(index, what):
        if not isinstance(index, int) or not 0 <= index < len(components):
            _fail(f"analysis.{what}: the scenario has no disturbance component {index}")
        return components[index]

    if analysis.get("harmonic"):
        part = component(analysis["harmonic"]["component"], "harmonic")
        if part.get("type") != "sinusoid":
            _fail("analysis.harmonic.component must be a sinusoid")
        out["harmonic"] = {"frequency_hz": float(part["frequency_hz"]),
                           "amplitude_N": float(part["amplitude_N"]),
                           "phase_rad": float(part.get("phase_rad", 0.0)),
                           "periods": float(analysis["harmonic"].get("periods", 5.0)),
                           "transient_s": float(analysis["harmonic"].get("transient_s", 0.0))}
    events = []
    for event in analysis.get("events") or []:
        if "t_s" in event:
            t = float(event["t_s"])
        else:
            part = component(event["component"], "events")
            t = float(part.get("t_start_s", 0.0))
            if event.get("edge", "start") == "end":
                if "duration_s" not in part:
                    _fail(f"analysis.events {event['name']!r}: the component has no end")
                # the operating point before the disturbance: the 10 s before its onset
                events.append({"name": str(event["name"]), "t_s": t + float(part["duration_s"]),
                               "pre_s": [t - 10.0, t]})
                continue
        events.append({"name": str(event["name"]), "t_s": t})
    if events:
        out["events"] = events
    return out


def _keep_trajectory(spec, condition, replicate):
    keep = spec["execution"]["trajectories"]
    if keep["keep"] == "none" or replicate >= keep["replicates"]:
        return False
    if keep["keep"] == "baseline":
        return condition["is_baseline"]
    if keep["keep"] == "conditions":
        return condition["id"] in (keep.get("conditions") or [])
    return True


def requests(spec, conditions, output=None):
    """Evaluation requests and the run table of an experiment.

    Returns (requests, runs): runs[i] lists, for request i, one row per scenario with
    run_id, condition, replicate, controller, family, controller_seed, the factor levels,
    the varied controller settings and the trajectory file (or None).
    """
    families = family_settings(spec)
    windows = tuple(tuple(map(float, w)) for w in spec["analysis"].get("windows") or [])
    n_rep = spec["replications"]["n"]
    out_requests, out_runs = [], []
    for controller in spec["controllers"]:
        for family, settings in families.items():
            groups = {}
            for index, condition in enumerate(conditions):
                varied, changed = controller_settings(settings[controller], controller,
                                                      condition["controller"])
                key = json.dumps(to_jsonable(varied), sort_keys=True)
                groups.setdefault(key, (varied, changed, []))[2].append((index, condition))
            for varied, changed, members in groups.values():
                for seed in spec["controller_seeds"].get(controller, [0]):
                    definitions, analyses, paths, rows = [], [], [], []
                    for index, condition in members:
                        replicates = 1 if condition["recorded_seeds"] else n_rep
                        for r in range(replicates):
                            definition = copy.deepcopy(condition["scenario"])
                            definition["name"] = f"{condition['id']}-r{r:02d}"
                            if not condition["recorded_seeds"]:
                                definition["seeds"] = {"controller": 0,
                                                       **replicate_seeds(spec, r, index)}
                            run_id = f"{definition['name']}-{controller}-{family}-s{seed}"
                            keep = output and _keep_trajectory(spec, condition, r)
                            path = str(Path(output) / "trajectories" / f"{run_id}.npz") \
                                if keep else None
                            definitions.append(definition)
                            analyses.append(_analysis(spec, definition) or None)
                            paths.append(path)
                            rows.append({
                                "run_id": run_id, "condition": condition["id"],
                                "replicate": r, "controller": controller, "family": family,
                                "controller_seed": seed,
                                "duration_s": definition["simulation"]["duration_s"],
                                "is_baseline": condition["is_baseline"],
                                "in_distribution": condition["in_distribution"],
                                **{f"x_{name}": level
                                   for name, level in condition["levels"].items()},
                                "varied_settings": json.dumps(to_jsonable(changed),
                                                              sort_keys=True) if changed
                                else "",
                                "measurement_seed": definition["seeds"]["measurement"],
                                "disturbance_seed": definition["seeds"]["disturbance"],
                                "trajectory": path})
                    out_requests.append(Request(
                        controller, varied, tuple(definitions), seed=seed,
                        batch=controller in spec["execution"]["batch"], windows=windows,
                        analyses=tuple(analyses), trajectories=tuple(paths),
                        stride=spec["execution"]["trajectories"]["stride"]))
                    out_runs.append(rows)
    return out_requests, out_runs


def check_designs(spec, conditions):
    """Build every distinct controller design of the experiment once (on the condition
    that first uses it) to validate the settings before anything is simulated. Returns

        {family: {controller: [{"varied": {...}, "settings": ..., "design": ...}]}}

    The design record lets a reader verify what a varied setting changed: a new update
    interval re-discretizes (the LQR gain is recomputed from the same weights, horizons
    in seconds become other step counts), which is not a retuning: no weight or gain
    setting is searched again.
    """
    families, out = family_settings(spec), {}
    for family, settings in families.items():
        out[family] = {}
        for controller in spec["controllers"]:
            seen, records = set(), []
            for condition in conditions:
                varied, changed = controller_settings(settings[controller], controller,
                                                      condition["controller"])
                key = json.dumps(to_jsonable(varied), sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                scenario = scenario_from_dict(condition["scenario"])
                try:
                    built = build_controller(controller, scenario.nominal_plant,
                                             scenario.reference, varied)
                    hold_steps(built.interval_s, scenario.dt)
                except ValueError as exc:
                    _fail(f"{family} {controller} with {changed or 'its settings'}: {exc}")
                records.append({"varied": changed, "settings": varied,
                                "design": to_jsonable(built.design)})
            out[family][controller] = records
    return out
