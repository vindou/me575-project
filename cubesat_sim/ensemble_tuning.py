"""Staged hyperparameter search of one controller over scenario ensembles.

The search extends tuning.py (same sampling, range shrinking and per-run objective terms)
from one scenario to ensembles (ensembles.py), evaluated through evaluation.Evaluator.

Objective of a candidate on a set of runs (tuning.aggregate):

    J_ensemble = (1 - lambda) * mean_s J(theta, s) + lambda * CVaR_alpha[J(theta, s)]

where J(theta, s) is the per-run objective with scenario-relative scales
(tuning.scenario_objective) and the runs are all (scenario, controller seed) pairs. A
candidate with any infeasible run (rejected settings, non-finite values, actuator limit
violation, divergence) is infeasible on that set and cannot advance or be selected.

Stages (the scenario subset of a stage is the same for every candidate in it):

  1. broad     explicit candidates and random draws from the full ranges, scored on the
               first n scenarios of the training ensemble (the anchor is the first).
  2. screen    the best `keep` candidates are scored on a larger prefix; repeated for each
               entry of `screen`.
  3. full      the best `keep` are scored on the whole training ensemble.
  4. refine    draws from ranges shrunk around the best full-training candidate, screened
               on a prefix, the best `keep` scored on the whole training ensemble.
  5. finalists the best `finalists` by full-training objective (re-scored with the
               finalist controller seeds if those differ from the search seeds) are scored
               on the VALIDATION ensemble with validation seeds, and on the long-duration
               REGULATION ensemble (tuning.regulation_terms).
  6. selection the feasible finalist with the smallest
                   J_select = J_ensemble(validation) + w_reg * J_ensemble(regulation).

Explicit candidates are pinned: they are scored on every training level whatever their
rank (so that reference designs, such as the nominally tuned one, get a complete record),
but they compete for selection like any other candidate.

The test ensemble is not an input of this module.

Everything is recorded: each candidate with its settings, origin and its aggregate and
per-run objectives at every level it reached; the per-run metrics are in the evaluator's
cache file under the same run keys. Re-running an interrupted search with the same cache
repeats no simulation.
"""
import time

import numpy as np

from . import tuning
from .config import scenario_from_dict
from .evaluation import Request
from .results import to_jsonable

STAGE_KEYS = {"broad", "screen", "full", "refine", "finalists"}


def check_search(search):
    extra = set(search) - {"fixed", "space", "candidates", "stages", "seeds", "batch"}
    if extra:
        raise ValueError(f"search has unknown keys: {', '.join(sorted(extra))}")
    tuning.check_search({k: search[k] for k in ("fixed", "space", "candidates")
                         if k in search})
    stages = search.get("stages") or {}
    if set(stages) - STAGE_KEYS or not {"broad", "full", "finalists"} <= set(stages):
        raise ValueError("search.stages needs broad, full, finalists and optionally "
                         "screen, refine")
    seeds = search.get("seeds") or {}
    if set(seeds) - {"search", "finalist", "validation"}:
        raise ValueError("search.seeds accepts only: search, finalist, validation")
    return search


def score_runs(records, scenarios, objective, kind="maneuver"):
    """Aggregate the records of one candidate's runs on a set of scenarios.

    records   : [[record per scenario] per controller seed] from the evaluator.
    scenarios : the Scenario objects, in the same order.
    kind      : "maneuver" (tuning.scenario_objective) or "regulation"
                (tuning.regulation_terms).
    """
    runs, values, term_sums, statuses = [], [], {}, {}
    for per_seed in records:
        for record, scenario in zip(per_seed, scenarios):
            if record["status"] != "ok":
                feasible, status, terms = False, record["status"], {}
            elif kind == "regulation":
                feasible, status, terms = tuning.regulation_terms(record["metrics"], objective,
                                                                 scenario)
            else:
                feasible, status, terms = tuning.scenario_objective(record["metrics"],
                                                                    scenario, objective)
            value = sum(terms.values()) if feasible else None
            runs.append({"scenario": record["scenario"], "seed": record["seed"],
                         "objective": value, "status": status})
            key = status if not status.startswith("rejected") else "rejected"
            statuses[key] = statuses.get(key, 0) + 1
            if feasible:
                values.append(value)
                for term, x in terms.items():
                    term_sums[term] = term_sums.get(term, 0.0) + x
    feasible = len(values) == len(runs)
    out = {"feasible": feasible, "objective": None, "runs": runs, "statuses": statuses,
           "settled": statuses.get("ok", 0), "n": len(runs)}
    if feasible:
        out.update(tuning.aggregate(values, objective["risk"]))
        out["terms"] = {term: x / len(values) for term, x in term_sums.items()}
    return out


def tune_ensemble(name, search, objective, ensembles, evaluator, rng_seed=0, progress=None):
    """Search the settings of controller `name`.

    search    : fixed, space, candidates (as tuning.tune), batch, and
                stages: {broad: {samples, scenarios}, screen: [{keep, scenarios}, ...],
                         full: {keep}, refine: {samples, shrink, scenarios, keep},
                         finalists: n}
                seeds: {search: [...], finalist: [...], validation: [...]} controller seeds
                (default [0] each; only stochastic controllers need more).
    objective : checked by tuning.check_ensemble_objective.
    ensembles : {"train": [...], "validation": [...], "regulation": [...]} lists of
                scenario definitions (ensembles.scenario_definitions).
    evaluator : evaluation.Evaluator.
    progress  : optional callable(text).

    Returns a JSON-serializable report.
    """
    check_search(search)
    tuning.check_ensemble_objective(objective)
    if set(ensembles) != {"train", "validation", "regulation"}:
        raise ValueError("ensembles needs exactly: train, validation, regulation")
    say = progress or (lambda text: None)
    rng = np.random.default_rng(rng_seed)
    fixed, space = dict(search.get("fixed") or {}), dict(search.get("space") or {})
    stages, batch = search["stages"], bool(search.get("batch", True))
    seeds = {"search": [0], "finalist": None, "validation": [0], **(search.get("seeds") or {})}
    seeds["finalist"] = seeds["finalist"] or seeds["search"]
    definitions = {key: list(value) for key, value in ensembles.items()}
    scenarios = {key: [scenario_from_dict(d) for d in value]
                 for key, value in definitions.items()}
    n_train = len(definitions["train"])
    started = time.perf_counter()
    runs_before, wall_before = evaluator.simulated_runs, evaluator.simulated_wall_s
    candidates, history = [], []

    def add(settings, origin, sampled):
        candidates.append({"id": len(candidates), "origin": origin, "settings": settings,
                           "sampled": sampled, "pinned": origin == "explicit", "levels": {}})
        return candidates[-1]

    def score(group, split, count, seed_list, level, kind="maneuver"):
        """Score every candidate of `group` on the first `count` scenarios of `split`."""
        group = [c for c in group if level not in c["levels"]]
        defs, scen = definitions[split][:count], scenarios[split][:count]
        windows = ()
        if kind == "regulation":
            T = scen[0].duration_s              # early and final tenth-of-run windows
            windows = ((0.08 * T, 0.1 * T), (0.9 * T, T))
        requests = [Request(name, c["settings"], tuple(defs), seed, batch, windows)
                    for c in group for seed in seed_list]
        records = evaluator.evaluate(requests)
        for i, c in enumerate(group):
            mine = records[i * len(seed_list):(i + 1) * len(seed_list)]
            c["levels"][level] = score_runs(mine, scen, objective, kind)
        feasible = [c["levels"][level]["objective"] for c in group
                    if c["levels"][level]["feasible"]]
        history.append({"level": level, "candidates": len(group), "feasible": len(feasible),
                        "best": min(feasible) if feasible else None,
                        "simulated_runs": evaluator.simulated_runs - runs_before,
                        "elapsed_s": time.perf_counter() - started})
        say(f"{name}: {level}: {len(group)} candidates, {len(feasible)} feasible, best "
            f"{min(feasible) if feasible else float('nan'):.3f}")

    def best(group, level, keep):
        """The `keep` best feasible candidates of `group` at `level`, plus pinned ones."""
        ranked = sorted((c for c in group if c["levels"].get(level, {}).get("feasible")),
                        key=lambda c: c["levels"][level]["objective"])[:keep]
        return ranked + [c for c in group if c["pinned"] and c not in ranked]

    def ladder(group, first_count, origin_level_keep):
        """Score `group` on growing prefixes of the training ensemble; returns the level
        name of the full ensemble."""
        count, level = first_count, f"train{first_count}"
        score(group, "train", count, seeds["search"], level)
        for step in origin_level_keep:
            group = best(group, level, step["keep"])
            count = min(step.get("scenarios", n_train), n_train)
            level = f"train{count}"
            score(group, "train", count, seeds["search"], level)
        return level

    # 1-3: broad search, screening, full training ensemble
    for explicit in search.get("candidates") or []:
        add(tuning.nested({**fixed, **explicit}), "explicit", None)
    for _ in range(stages["broad"]["samples"]):
        sampled = {dotted: tuning._sample(rng, spec) for dotted, spec in space.items()}
        add(tuning.nested({**fixed, **sampled}), "broad", sampled)
    steps = list(stages.get("screen") or []) + [{"keep": stages["full"]["keep"]}]
    full = ladder(list(candidates), min(stages["broad"]["scenarios"], n_train), steps)

    # 4: refinement around the best sampled candidate on the full training ensemble
    refine = stages.get("refine")
    centre = best([c for c in candidates if c["sampled"] is not None], full, 1)
    centre = [c for c in centre if c["sampled"] is not None]
    if refine and refine.get("samples") and centre:
        ranges = {dotted: tuning._shrink(spec, centre[0]["sampled"][dotted],
                                         float(refine.get("shrink", 0.3)))
                  for dotted, spec in space.items()}
        new = []
        for _ in range(refine["samples"]):
            sampled = {dotted: tuning._sample(rng, spec) for dotted, spec in ranges.items()}
            new.append(add(tuning.nested({**fixed, **sampled}), "refine", sampled))
        ladder(new, min(refine.get("scenarios", n_train), n_train),
               [{"keep": refine.get("keep", len(new))}])

    # 5: finalists on the training (finalist seeds), validation and regulation ensembles
    finalists = best([c for c in candidates if not c["pinned"] or full in c["levels"]],
                     full, stages["finalists"])
    finalists = [c for c in finalists if c["levels"].get(full, {}).get("feasible")]
    train_level = full
    if seeds["finalist"] != seeds["search"]:
        train_level = f"{full}_finalist"
        score(finalists, "train", n_train, seeds["finalist"], train_level)
    score(finalists, "validation", len(definitions["validation"]), seeds["validation"],
          "validation")
    score(finalists, "regulation", len(definitions["regulation"]), seeds["validation"][:1],
          "regulation", kind="regulation")

    # 6: selection
    weight = float((objective.get("regulation") or {}).get("weight", 1.0))
    selected = None
    for c in finalists:
        validation, regulation = c["levels"]["validation"], c["levels"]["regulation"]
        c["finalist"] = True
        if validation["feasible"] and regulation["feasible"]:
            c["selection_objective"] = validation["objective"] + weight * regulation["objective"]
            if selected is None or c["selection_objective"] < selected["selection_objective"]:
                selected = c
    report = {
        "controller": name, "rng_seed": rng_seed, "search": search, "objective": objective,
        "seeds": seeds, "train_level": train_level, "full_level": full,
        "ensemble_sizes": {key: len(value) for key, value in definitions.items()},
        "candidates_total": len(candidates),
        "expenditure": {"simulated_runs": evaluator.simulated_runs - runs_before,
                        "worker_time_s": evaluator.simulated_wall_s - wall_before,
                        "elapsed_s": time.perf_counter() - started,
                        "workers": evaluator.workers},
        "history": history,
        "finalists": [c["id"] for c in finalists],
        "selected": None if selected is None else
        {"id": selected["id"], "origin": selected["origin"], "settings": selected["settings"],
         "selection_objective": selected["selection_objective"],
         "train": _summary(selected["levels"][train_level]),
         "validation": _summary(selected["levels"]["validation"]),
         "regulation": _summary(selected["levels"]["regulation"])},
        "candidates": candidates,
    }
    return to_jsonable(report)


def _summary(level):
    return {key: level.get(key) for key in ("objective", "mean", "cvar", "worst", "n",
                                            "settled", "statuses", "terms")}
