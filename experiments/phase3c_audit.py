"""Integrity audit of the Phase 3C datasets (docs/phase3c_methodology.md, Section 10).

    python experiments/phase3c_audit.py [results/phase3c]

For every closed-loop dataset, the checks of the Phase 3B audit (expected run ids and
factor levels against the stored specification, unique ids and keys, statuses,
non-finite values, metric identities, shared noise seeds, trajectory files), with the
control-file hashes compared with the ones recorded in the methodology, and in addition:

  * only the designated controller setting varies: every stored design differs from its
    family file in the settings named by the experiment's factors and in nothing else,
    and the built controller reports the requested value (requested against actual);
  * the number of controller evaluations of every run is duration / update interval;
  * the iterations an MPC run executed never exceed its budgets;
  * every run is in exactly one outcome class, and the classes add up to the runs;
  * no closed-loop dataset carries a latency column; all were produced from one commit;
  * the timing benchmark files describe one environment each, and the files of one
    benchmark folder agree on it.

Writes audit.json and audit.md next to the datasets and exits non-zero on a problem.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import phase3b_audit as b3  # noqa: E402
from cubesat_sim import stats  # noqa: E402
from cubesat_sim.config import load_controllers  # noqa: E402
from cubesat_sim.runner import load_dataset  # noqa: E402

# First 16 hex digits of the SHA-256 recorded in docs/phase3c_methodology.md, Section 1.
RECORDED = {"config/control/matched.yaml": "3838f0e95dfb6947",
            "config/control/ensemble_matched.yaml": "aaf8fa318da664f5",
            "config/control/multirate.yaml": "57052bf5633fcadd",
            "config/control/phase3c/lqr_fixed_gain_nominal.yaml": "9baff3b42287dade",
            "config/control/phase3c/lqr_fixed_gain_ensemble.yaml": "f7635a6afa84cbc0"}
# The controller settings each experiment is allowed to vary.
DESIGNATED = {"O1": {"update_interval_s"}, "O2": {"update_interval_s"},
              "O3": {"update_interval_s"}, "O4": {"update_interval_s"},
              "O5": {"update_interval_s"}, "O6": set(),
              "P1": {"horizon_s"}, "P2": {"horizon_s"},
              "Q1": {"iterations"}, "Q2": {"first_iterations"}, "Q3": {"iterations"},
              "R1": {"samples"}, "R2": {"samples"},
              "S1": {"horizon_s"}, "S2": {"iterations"}, "S3": {"temperature"},
              "S4": {"temperature"}, "S5": {"iterations"}}
EXPECTED_RUNS = {"O1": 126, "O2": 72, "O3": 160, "O4": 80, "O5": 160, "O6": 15, "P1": 48,
                 "P2": 60, "Q1": 48, "Q2": 24, "Q3": 60, "R1": 180, "R2": 480, "S1": 72,
                 "S2": 60, "S3": 60, "S4": 200, "S5": 200}
OUTCOMES = ("invalid", "unbounded", "bounded", "settled", "objectives_met")


def close(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def audit_experiment(folder):
    # The Phase 3B checks, without its control-file comparison (other files are legitimate here).
    data = load_dataset(folder)
    info, spec, rows = data["provenance"], data["spec"], data["rows"]
    frozen = b3.FROZEN
    b3.FROZEN = {family: path for family, path in spec["families"].items()}
    try:
        report = b3.audit_experiment(folder)
    finally:
        b3.FROZEN = frozen
    problems = report["problems"]
    tag = report["dataset"].split("_")[0]

    if report["runs"] != EXPECTED_RUNS.get(tag):
        problems.append(f"{report['runs']} runs, the methodology states {EXPECTED_RUNS.get(tag)}")
    for family, entry in (info.get("control_files") or {}).items():
        if RECORDED.get(entry["path"]) != entry["sha256"][:16]:
            problems.append(f"control file {entry['path']} is not the one recorded in the "
                            f"methodology")
        if hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            problems.append(f"control file {entry['path']} changed since the runs")

    # Only the designated setting varies; the built controller has the requested value.
    designs = json.loads((Path(folder) / "designs.json").read_text())
    allowed, variants = DESIGNATED[tag], 0
    for family, by_controller in designs.items():
        base = load_controllers(ROOT / spec["families"][family])
        for name, entries in by_controller.items():
            for entry in entries:
                variants += 1
                varied, settings, design = entry["varied"], entry["settings"], entry["design"]
                if not set(varied) <= allowed:
                    problems.append(f"{family}/{name}: varied {sorted(varied)}, designated "
                                    f"{sorted(allowed)}")
                keys = set(settings) | set(base[name])
                changed = {k for k in keys if not close(settings.get(k), base[name].get(k))}
                if not changed <= set(varied):
                    problems.append(f"{family}/{name}: settings {sorted(changed - set(varied))} "
                                    f"differ from the family file without being varied")
                for key, value in varied.items():
                    if not close(settings.get(key), value):
                        problems.append(f"{family}/{name}: {key} requested {value}, "
                                        f"settings hold {settings.get(key)}")
                    if key in design and not close(design[key], value):
                        problems.append(f"{family}/{name}: {key} requested {value}, the "
                                        f"controller reports {design[key]}")
                if "horizon_steps" in design and not close(
                        design["horizon_steps"] * design["update_interval_s"], design["horizon_s"]):
                    problems.append(f"{family}/{name}: horizon steps do not span the horizon")
    report["design_variants"] = variants

    # Per-run consistency of requested and executed settings.
    intervals = {}
    for family, by_controller in designs.items():
        for name, entries in by_controller.items():
            for entry in entries:
                key = (family, name, json.dumps(entry["varied"], sort_keys=True))
                intervals[key] = entry
    for row in rows:
        if stats.is_failed(row):
            continue
        varied = json.loads(row.get("varied_settings") or "{}")
        entry = intervals.get((row["family"], row["controller"],
                               json.dumps(varied, sort_keys=True)))
        if entry is None:
            problems.append(f"{row['run_id']}: no stored design for its settings")
            continue
        Tc = entry["design"]["update_interval_s"]
        if not close(row["controller_evaluations"], round(row["duration_s"] / Tc)):
            problems.append(f"{row['run_id']}: {row['controller_evaluations']} controller "
                            f"evaluations, expected {round(row['duration_s'] / Tc)}")
        if row["controller"] == "mpc":
            budget = max(entry["design"]["iterations"], entry["design"]["first_iterations"])
            if row["opt_iterations_max"] > budget:
                problems.append(f"{row['run_id']}: more iterations than the budget")
            if row["opt_iterations_first"] > entry["design"]["first_iterations"]:
                problems.append(f"{row['run_id']}: first update exceeded its budget")
        if row["controller"] == "mppi" and not \
                1.0 - 1e-9 <= row["opt_ess_min"] <= entry["design"]["samples"] + 1e-9:
            problems.append(f"{row['run_id']}: effective sample size outside [1, samples]")

    # Outcome classes partition the runs.
    counts = stats.outcome_summary(rows)
    if sum(counts[k] for k in ("invalid", "left_bounds", "bounded_not_settled",
                               "settled_not_objectives", "objectives_met")) != len(rows):
        problems.append("outcome classes do not add up to the runs")
    if any(row["outcome"] not in OUTCOMES for row in rows):
        problems.append("unknown outcome class")
    if any("latency" in column for column in rows[0]):
        problems.append("a closed-loop dataset carries latency columns")
    report["outcome_counts"] = counts
    report["platform"] = info.get("platform")
    return report


def audit_benchmark(folder):
    """One benchmark folder: its files exist, are complete and describe one environment."""
    problems = []
    environments = sorted(folder.glob("environment*.json"))
    if not environments:
        return {"folder": folder.name, "problems": ["no environment record"]}
    env = [json.loads(p.read_text()) for p in environments]
    for key in ("cpu", "machine", "os", "python", "jax", "jaxlib", "backend", "float_precision"):
        if len({json.dumps(e.get(key)) for e in env}) != 1:
            problems.append(f"environment files disagree on {key}")
        if env[0].get(key) is None:
            problems.append(f"environment does not record {key}")
    for banned in ("hostname", "user", "node"):
        if any(banned in e for e in env):
            problems.append(f"environment records {banned}")
    rows = {}
    for name in ("designs", "variants"):
        path = folder / f"{name}.csv"
        if not path.is_file():
            problems.append(f"{name}.csv is missing")
            continue
        with open(path, newline="") as handle:
            rows[name] = list(csv.DictReader(handle))
    designs = {(r["family"], r["controller"]) for r in rows.get("designs", [])}
    if rows.get("designs") and len(designs) != 12:
        problems.append(f"{len(designs)} designs benchmarked, expected 12 (8 frozen + 4 multirate)")
    for r in rows.get("designs", []):
        for column in ("median_ms", "p99_ms", "max_ms", "utilization_p99", "compile_ms",
                       "synthesis_ms"):
            if not (float(r[column]) >= 0.0):
                problems.append(f"{r['family']}/{r['controller']}/{r['phase']}: bad {column}")
        if not close(float(r["utilization_median"]),
                     float(r["median_ms"]) / 1e3 / float(r["update_interval_s"])):
            problems.append(f"{r['family']}/{r['controller']}: utilization != latency / interval")
    rejected = [r for r in rows.get("variants", []) if r["status"] != "ok"]
    return {"folder": folder.name, "environment": {k: env[0].get(k) for k in
                                                   ("cpu", "machine", "os", "python", "jax",
                                                    "backend", "float_precision")},
            "load_average_start": env[0].get("load_average_start"),
            "design_rows": len(rows.get("designs", [])),
            "variant_rows": len(rows.get("variants", [])),
            "rejected_variants": [f"{r['family']} {r['controller']} {r['setting']}={r['level']}"
                                  for r in rejected],
            "problems": problems}


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/phase3c")
    reports = [audit_experiment(folder) for folder in
               sorted(p for p in base.iterdir() if (p / "runs.csv").is_file())]
    overall = []
    names = {r["dataset"].split("_")[0] for r in reports}
    if names != set(EXPECTED_RUNS):
        overall.append(f"datasets missing or unexpected: {sorted(names ^ set(EXPECTED_RUNS))}")
    commits = {r["commit"] for r in reports}
    if len(commits) != 1:
        overall.append(f"datasets come from {len(commits)} commits")
    if any(r["dirty"] for r in reports):
        overall.append("a dataset was produced from a modified tree")
    benchmarks = [audit_benchmark(folder) for folder in sorted(base.glob("benchmark*"))
                  if folder.is_dir()]
    if not benchmarks:
        overall.append("no timing benchmark")
    out = {"datasets": reports, "benchmarks": benchmarks, "problems": overall}
    (base / "audit.json").write_text(json.dumps(out, indent=1))
    lines = ["# Phase 3C dataset audit", "",
             "Generated by `experiments/phase3c_audit.py`.", "",
             "| Dataset | Runs (expected) | Not completed | Invalid | Left bounds | Bounded, not "
             "settled | Settled, objectives not met | Objectives met | Design variants | "
             "Trajectories | Commit | Problems |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in reports:
        not_ok = sum(n for s, n in r["statuses"].items() if s not in ("ok", "not settled"))
        c = r["outcome_counts"]
        lines.append(f"| {r['dataset']} | {r['runs']} ({r['expected_runs']}) | {not_ok} | "
                     f"{c['invalid']} | {c['left_bounds']} | {c['bounded_not_settled']} | "
                     f"{c['settled_not_objectives']} | {c['objectives_met']} | "
                     f"{r['design_variants']} | {r['trajectories']} | {(r['commit'] or '')[:7]} | "
                     f"{'; '.join(r['problems']) or 'none'} |")
    lines += ["", f"Total runs: {sum(r['runs'] for r in reports)}. Platforms of the closed-loop "
              f"runs: {sorted({r['platform'] for r in reports})}.", "",
              "| Benchmark folder | CPU | OS | Python / JAX | Backend, precision | Load at "
              "start | Rows (designs, variants) | Rejected variants | Problems |",
              "|---|---|---|---|---|---|---|---|---|"]
    for b in benchmarks:
        e = b.get("environment", {})
        load = b.get("load_average_start")
        lines.append(f"| {b['folder']} | {e.get('cpu')} ({e.get('machine')}) | {e.get('os')} | "
                     f"{e.get('python')} / {e.get('jax')} | {e.get('backend')}, "
                     f"{e.get('float_precision')} | "
                     f"{', '.join(f'{x:.1f}' for x in load) if load else ''} | "
                     f"{b.get('design_rows')}, {b.get('variant_rows')} | "
                     f"{'; '.join(b.get('rejected_variants', [])) or 'none'} | "
                     f"{'; '.join(b['problems']) or 'none'} |")
    lines += ["", f"Overall: {'; '.join(overall) or 'no problem found'}."]
    (base / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    bad = overall or any(r["problems"] for r in reports) or any(b["problems"] for b in benchmarks)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
