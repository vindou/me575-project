"""Compare frozen design families on the nominal, validation, held-out test and
long-duration regulation scenarios (Phase 2A).

Usage:
    python experiments/evaluate_designs.py [config/evaluation/phase2a.yaml]
    python experiments/evaluate_designs.py --controllers pid lqr --no-figures

Nothing is tuned here. The script loads the control file of each design family, runs
every controller on every scenario set through evaluation.Evaluator (cached under the
output folder) and writes:
    summary.json   per family / controller / set: ensemble objective, objective terms,
                   statistics of the physical metrics, per-run values, paired differences
    tables.md      the comparison tables
    figures/       objective comparison, per-run distributions, tuning convergence,
                   representative trajectories, long-duration regulation
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import ensembles, simulate, tuning, viz  # noqa: E402
from cubesat_sim.config import load_controllers, scenario_from_dict  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.ensemble_tuning import score_runs  # noqa: E402
from cubesat_sim.evaluation import Evaluator, Request  # noqa: E402
from cubesat_sim.results import to_jsonable  # noqa: E402

LABELS = {"pid": "PID", "lqr": "LQR", "mpc": "MPC", "mppi": "MPPI"}
STATS = (("ss_rms_error_m", 1e3, "SS RMS error [mm]"),
         ("ss_rms_velocity_m_s", 1e3, "SS RMS velocity [mm/s]"),
         ("overshoot_fraction", 100.0, "Overshoot [%]"),
         ("settling_time_s", 1.0, "Settling time [s] (settled runs)"),
         ("iae_m_s", 1.0, "IAE [m s]"),
         ("control_variation_N", 1.0, "Thrust variation [N]"),
         ("impulse_N_s", 1.0, "Impulse [N s]"))


def load_config(path):
    config = yaml.safe_load((ROOT / path).read_text())
    for key in ("families", "objective", "sets", "output"):
        if key not in config:
            raise ValueError(f"{path}: {key} is missing")
    config["objective"] = tuning.check_ensemble_objective(
        yaml.safe_load((ROOT / config["objective"]).read_text()))
    return config


def stats(values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if values.size == 0:
        return {"n": 0}
    return {"n": int(values.size), "mean": float(values.mean()),
            "median": float(np.median(values)), "p90": float(np.percentile(values, 90)),
            "max": float(values.max()), "min": float(values.min())}


def evaluate_all(config, controllers, evaluator, say=print):
    """{set: {family: {controller: summary}}} plus the scenario sets."""
    objective = config["objective"]
    families = {name: load_controllers(path) for name, path in config["families"].items()}
    summary, sets = {}, {}
    for set_name, spec in config["sets"].items():
        ensemble = ensembles.load_ensemble(spec["ensemble"])
        rows = ensemble["scenarios"]
        if spec.get("anchor_only"):
            rows = [row for row in rows if row.get("anchor")]
        definitions = [ensembles.scenario_definition(ensemble, row) for row in rows]
        scenarios = [scenario_from_dict(d) for d in definitions]
        kind = spec.get("kind", "maneuver")
        windows = tuple(tuple(w) for w in spec.get("windows", ()))
        sets[set_name] = {"definitions": definitions, "scenarios": scenarios, "rows": rows,
                          "kind": kind}
        summary[set_name] = {}
        for family, settings in families.items():
            summary[set_name][family] = {}
            for name in controllers:
                seeds = spec.get("seeds", {}).get(name, [0])
                requests = [Request(name, settings[name], tuple(definitions), seed,
                                    batch=name in config.get("batch", ()), windows=windows)
                            for seed in seeds]
                records = evaluator.evaluate(requests)
                scored = score_runs(records, scenarios, objective, kind)
                flat = [r for per_seed in records for r in per_seed]
                entry = {key: scored.get(key) for key in
                         ("feasible", "objective", "mean", "cvar", "worst", "n", "settled",
                          "statuses", "terms")}
                entry["seeds"] = seeds
                entry["runs"] = [{**run, "metrics": rec["metrics"]}
                                 for run, rec in zip(scored["runs"], flat)]
                entry["metrics"] = {key: stats([rec["metrics"].get(key) for rec in flat])
                                    for key, _, _ in STATS}
                if windows:
                    entry["windows"] = [
                        {"t_start_s": a, "t_end_s": b,
                         "rms_error_m": stats([rec["metrics"]["windows"][i]["rms_error_m"]
                                               for rec in flat if "windows" in rec["metrics"]]),
                         "mean_error_m": [rec["metrics"]["windows"][i]["mean_error_m"]
                                          for rec in flat if "windows" in rec["metrics"]]}
                        for i, (a, b) in enumerate(windows)]
                summary[set_name][family][name] = entry
                say(f"{set_name:16s} {family:9s} {name:5s} J = "
                    f"{entry['objective'] if entry['objective'] is not None else float('nan'):8.3f}"
                    f"  settled {entry['settled']}/{entry['n']}  {entry['statuses']}")
        # paired differences between the first two families, run by run
        first, second = list(families)[:2]
        for name in controllers:
            a = summary[set_name][first][name]["runs"]
            b = summary[set_name][second][name]["runs"]
            if len(a) == len(b) and all(x["objective"] is not None and y["objective"] is not None
                                        for x, y in zip(a, b)):
                diff = np.array([x["objective"] - y["objective"] for x, y in zip(a, b)])
                summary[set_name][second][name]["paired"] = {
                    "against": first, "runs": int(diff.size),
                    "improved": int(np.sum(diff > 0)), "worse": int(np.sum(diff < 0)),
                    "median_change": float(np.median(-diff)),
                    "mean_change": float(np.mean(-diff))}
    return summary, sets


def fmt(value, digits=2):
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def tables(summary, controllers, families):
    lines = ["# Phase 2A: nominally tuned and ensemble-tuned designs", "",
             "Generated by `experiments/evaluate_designs.py`. `J`: ensemble objective "
             "(0.7 mean + 0.3 CVaR over the worst 20 % of runs, unless the objective file "
             "says otherwise) of the per-run objective with scenario-relative scales. "
             "Lower is better. `settled`: runs that enter and hold the settling band.", ""]
    for set_name, by_family in summary.items():
        lines += [f"## {set_name}", "",
                  "| controller | family | J | mean | CVaR | worst | settled | "
                  "SS RMS error median / p90 / max [mm] | overshoot median / p90 / max [%] | "
                  "settling median [s] | thrust variation median [N] |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in controllers:
            for family in families:
                e = by_family[family][name]
                m = e["metrics"]
                trio = lambda key, scale: " / ".join(  # noqa: E731
                    fmt(m[key].get(k) * scale if m[key].get(k) is not None else None)
                    for k in ("median", "p90", "max")) if m[key]["n"] else "n/a"
                settle = m["settling_time_s"]
                lines.append(
                    f"| {LABELS.get(name, name)} | {family} | {fmt(e['objective'], 3)} | "
                    f"{fmt(e['mean'], 3)} | {fmt(e['cvar'], 3)} | {fmt(e['worst'], 3)} | "
                    f"{e['settled']}/{e['n']} | {trio('ss_rms_error_m', 1e3)} | "
                    f"{trio('overshoot_fraction', 100.0)} | "
                    f"{fmt(settle.get('median'), 1) if settle['n'] else 'n/a'} | "
                    f"{fmt(m['control_variation_N'].get('median'), 3)} |")
        lines.append("")
        terms = [(name, family, by_family[family][name].get("terms"))
                 for name in controllers for family in families]
        if any(t for _, _, t in terms):
            keys = list(next(t for _, _, t in terms if t))
            lines += ["Mean objective terms:", "",
                      "| controller | family | " + " | ".join(keys) + " |",
                      "|---|---|" + "---|" * len(keys)]
            for name, family, t in terms:
                lines.append(f"| {LABELS.get(name, name)} | {family} | "
                             + " | ".join(fmt(t.get(k), 3) if t else "n/a" for k in keys) + " |")
            lines.append("")
        paired = [(name, by_family[families[1]][name].get("paired")) for name in controllers]
        if any(p for _, p in paired):
            lines += [f"Run-by-run change of the per-run objective, {families[1]} relative to "
                      f"{families[0]} (negative = better):", "",
                      "| controller | runs | improved | worse | median change | mean change |",
                      "|---|---|---|---|---|---|"]
            for name, p in paired:
                if p:
                    lines.append(f"| {LABELS.get(name, name)} | {p['runs']} | {p['improved']} | "
                                 f"{p['worse']} | {fmt(p['median_change'], 3)} | "
                                 f"{fmt(p['mean_change'], 3)} |")
            lines.append("")
        windows = [(name, family, by_family[family][name].get("windows"))
                   for name in controllers for family in families]
        if any(w for _, _, w in windows):
            spans = [f"{w['t_start_s']:.0f}-{w['t_end_s']:.0f} s"
                     for w in next(w for _, _, w in windows if w)]
            lines += ["RMS position error [mm] in time windows of the long runs "
                      "(median / max over the runs):", "",
                      "| controller | family | " + " | ".join(spans) + " |",
                      "|---|---|" + "---|" * len(spans)]
            for name, family, w in windows:
                if w:
                    cells = [f"{fmt(x['rms_error_m'].get('median', np.nan) * 1e3)} / "
                             f"{fmt(x['rms_error_m'].get('max', np.nan) * 1e3)}" for x in w]
                    lines.append(f"| {LABELS.get(name, name)} | {family} | "
                                 + " | ".join(cells) + " |")
            lines.append("")
    return lines


def convergence(tuning_dir, controllers):
    """{controller: (cumulative simulated runs, best full-training objective so far)}."""
    out = {}
    for name in controllers:
        path = tuning_dir / f"{name}.json"
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        full = report["full_level"]
        effort, best, current = [], [], np.inf
        for event in report["history"]:
            if event["level"] == full and event["best"] is not None:
                current = min(current, event["best"])
                effort.append(max(event["simulated_runs"], 1))
                best.append(current)
        if effort:
            out[name] = (np.array(effort), np.array(best))
    return out


def figures(config, summary, sets, controllers, out, say=print):
    families = list(config["families"])
    fig_dir = out / "figures"
    for set_name, by_family in summary.items():
        values = {name: {f: (by_family[f][name]["objective"]
                             if by_family[f][name]["objective"] is not None else np.nan)
                         for f in families} for name in controllers}
        label = ("Regulation score" if sets[set_name]["kind"] == "regulation"
                 else "Ensemble objective $J$")
        viz.save(viz.plot_family_bars(values, f"{label} ({set_name})", families,
                                      log_y=sets[set_name]["kind"] != "regulation"),
                 fig_dir / f"objective_{set_name}")
    for set_name in config.get("distribution_sets", ()):
        by_family = summary[set_name]
        per_run = lambda key, scale=1.0: {  # noqa: E731
            name: {f: [scale * r["metrics"][key] if r["metrics"].get(key) is not None
                       else np.nan for r in by_family[f][name]["runs"]] for f in families}
            for name in controllers}
        objective = {name: {f: [r["objective"] if r["objective"] is not None else np.nan
                                for r in by_family[f][name]["runs"]] for f in families}
                     for name in controllers}
        viz.save(viz.plot_family_distribution(objective, "Per-run objective $J(\\theta, s)$",
                                              families, log_y=True),
                 fig_dir / f"distribution_objective_{set_name}")
        viz.save(viz.plot_family_distribution(per_run("overshoot_fraction", 100.0),
                                              "Overshoot (% of displacement)", families),
                 fig_dir / f"distribution_overshoot_{set_name}")
        viz.save(viz.plot_family_distribution(per_run("ss_rms_error_m", 1e3),
                                              "Steady-state RMS error (mm)", families,
                                              log_y=True),
                 fig_dir / f"distribution_ss_error_{set_name}")
        viz.save(viz.plot_family_distribution(per_run("settling_time_s"),
                                              "Settling time (s), settled runs", families),
                 fig_dir / f"distribution_settling_{set_name}")
    history = convergence(ROOT / config["tuning_records"], controllers) \
        if config.get("tuning_records") else {}
    if history:
        viz.save(viz.plot_convergence(history, "Simulated runs",
                                      "Best training objective $J_{ensemble}$"),
                 fig_dir / "tuning_convergence")
    # representative trajectories: re-simulated, because the evaluator keeps metrics only
    control = {f: load_controllers(path) for f, path in config["families"].items()}
    for item in config.get("trajectories", ()):
        group = sets[item["set"]]
        index = next(i for i, d in enumerate(group["definitions"]) if d["name"] == item["scenario"])
        scenario = group["scenarios"][index]
        results = {}
        for family in families:
            results[family] = {}
            for name in controllers:
                controller = build_controller(name, scenario.nominal_plant, scenario.reference,
                                              control[family][name],
                                              seed=item.get("controller_seed", 0))
                results[family][name] = simulate(scenario, controller)
        fig = viz.plot_family_trajectories(results, families, settings=scenario.metrics,
                                           t_max=item.get("t_max"), log_t=item.get("log_t", False),
                                           error_limit_mm=item.get("error_limit_mm"))
        viz.save(fig, fig_dir / f"trajectory_{item['scenario']}")
        say(f"figure: trajectory_{item['scenario']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default="config/evaluation/phase2a.yaml")
    parser.add_argument("--controllers", nargs="+", default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    controllers = args.controllers or config.get("controllers", list(LABELS))
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    with Evaluator(out / "runs.jsonl", workers=args.workers or config.get("workers", 1),
                   chunk=config.get("chunk", 8)) as evaluator:
        summary, sets = evaluate_all(config, controllers, evaluator)
        spent = {"simulated_runs": evaluator.simulated_runs,
                 "worker_time_s": evaluator.simulated_wall_s}
    record = {"config": args.config, "families": config["families"],
              "objective": config["objective"], "controllers": controllers,
              "expenditure_this_call": spent, "sets": summary}
    (out / "summary.json").write_text(json.dumps(to_jsonable(record), indent=1))
    (out / "tables.md").write_text("\n".join(tables(summary, controllers,
                                                    list(config["families"]))) + "\n")
    if not args.no_figures:
        figures(config, summary, sets, controllers, out)
    print(f"wrote {config['output']}/summary.json, tables.md"
          + ("" if args.no_figures else ", figures/"))


if __name__ == "__main__":
    main()
