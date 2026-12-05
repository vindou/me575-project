"""Integrity audit of the Phase 3B datasets (docs/phase3b_methodology.md, Section 8).

    python experiments/phase3b_audit.py [results/phase3b]

For every experiment dataset: the run ids and factor levels expected from the stored
specification against runs.csv, unique ids and keys, statuses, non-finite values,
control-file hashes against the frozen ones, the recorded commit, trajectory files.
Runs of an ensemble design are also checked against the recorded scenario set (seeds).
Writes audit.json and audit.md next to the datasets and exits non-zero on a problem.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import experiments, stats  # noqa: E402
from cubesat_sim.runner import load_dataset  # noqa: E402

FROZEN = {"nominal": "config/control/matched.yaml",
          "ensemble": "config/control/ensemble_matched.yaml"}
# columns that are legitimately empty for some runs
MAY_BE_UNDEFINED = ("settling_time_s", "rise_time_s", "overshoot", "h_", "ev_", "__delta",
                    "__ratio", "trajectory", "varied_settings", "x_", "autocorrelation",
                    "nyquist", "in_distribution")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def audit_experiment(folder):
    data = load_dataset(folder)
    rows, spec, info = data["rows"], data["spec"], data["provenance"]
    problems, notes = [], []
    conditions, _ = experiments.expand(spec)
    _, expected = experiments.requests(spec, conditions, output=folder)
    expected = {row["run_id"]: row for rows_ in expected for row in rows_}
    got = {row["run_id"]: row for row in rows}
    if len(got) != len(rows):
        problems.append(f"{len(rows) - len(got)} duplicate run ids")
    missing, extra = set(expected) - set(got), set(got) - set(expected)
    if missing or extra:
        problems.append(f"{len(missing)} missing and {len(extra)} unexpected runs")
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        problems.append(f"{len(keys) - len(set(keys))} runs share a key (identical simulations)")
    for run_id in set(expected) & set(got):
        for column, value in expected[run_id].items():
            if column.startswith("x_") or column in ("duration_s", "measurement_seed",
                                                     "disturbance_seed", "controller_seed"):
                have = got[run_id].get(column)
                same = (have == value or (value is None and have in (None, ""))
                        or (isinstance(value, (int, float)) and isinstance(have, (int, float))
                            and math.isclose(have, value, rel_tol=1e-12, abs_tol=1e-15)))
                if not same:
                    problems.append(f"{run_id}: {column} is {have!r}, expected {value!r}")
    statuses = {}
    for row in rows:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    not_ok = sum(n for s, n in statuses.items() if s != "ok")
    failed = sum(stats.is_failed(row) for row in rows)
    if not_ok:
        problems.append(f"{not_ok} runs did not complete: {statuses}")
    nonfinite = {}
    for row in rows:
        for column, value in row.items():
            if isinstance(value, float) and not math.isfinite(value) \
                    and not any(tag in column for tag in MAY_BE_UNDEFINED):
                nonfinite[column] = nonfinite.get(column, 0) + 1
    if nonfinite:
        problems.append(f"non-finite values in {nonfinite}")
    for family, entry in (info.get("control_files") or {}).items():
        if entry["sha256"] != sha(FROZEN[family]):
            problems.append(f"control file of {family} differs from the frozen design")
    if not info.get("control_files"):
        problems.append("no control-file hashes in provenance.json")
    # metric identities: rms^2 = mean^2 + std^2; fractions inside [0, 1]
    for row in rows:
        if stats.is_failed(row):
            continue
        for mean, std, rms in (("ss_mean_error_m", "ss_std_error_m", "ss_rms_error_m"),
                               ("w0_mean_error_m", "w0_std_error_m", "w0_rms_error_m")):
            if all(isinstance(row.get(c), (int, float)) for c in (mean, std, rms)) and \
                    not math.isclose(row[rms] ** 2, row[mean] ** 2 + row[std] ** 2,
                                     rel_tol=1e-6, abs_tol=1e-18):
                problems.append(f"{row['run_id']}: {rms}^2 != {mean}^2 + {std}^2")
        for column, value in row.items():
            if column.endswith("_fraction") and "overshoot" not in column \
                    and isinstance(value, (int, float)) and not -1e-12 <= value <= 1 + 1e-12:
                problems.append(f"{row['run_id']}: {column} = {value} outside [0, 1]")
    if len({(r["condition"], r["replicate"], r["measurement_seed"]) for r in rows}) != \
            len({(r["condition"], r["replicate"]) for r in rows}):
        problems.append("designs do not share the noise seed of a condition and replicate")
    kept = [row for row in rows if row.get("trajectory")]
    lost = [row["run_id"] for row in kept if not (Path(folder) / row["trajectory"]).is_file()]
    if lost:
        problems.append(f"{len(lost)} trajectory files are missing")
    outcomes = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    undefined = {c: sum(1 for r in rows if r.get(c) in (None, "") or
                        (isinstance(r.get(c), float) and math.isnan(r[c])))
                 for c in ("settling_time_s",)}
    return {"dataset": Path(folder).name, "runs": len(rows), "expected_runs": len(expected),
            "conditions": len(conditions), "statuses": statuses, "failed": failed,
            "outcomes": outcomes, "unsettled": undefined["settling_time_s"],
            "trajectories": len(kept), "commit": info.get("git_commit"),
            "commit_source": info.get("commit_source"), "dirty": info.get("git_dirty"),
            "wall_s": info["counts"]["wall_s"], "worker_s": info["counts"]["worker_s"],
            "simulated_now": info["counts"]["simulated_now"], "problems": problems,
            "notes": notes}


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/phase3b")
    reports = []
    for folder in sorted(p for p in base.iterdir() if (p / "runs.csv").is_file()):
        reports.append(audit_experiment(folder))
    (base / "audit.json").write_text(json.dumps(reports, indent=1))
    lines = ["# Phase 3B dataset audit", "",
             "Generated by `experiments/phase3b_audit.py`.", "",
             "| Dataset | Runs (expected) | Not completed | Invalid | Outcomes | Trajectories | "
             "Commit | Problems |", "|---|---|---|---|---|---|---|---|"]
    for r in reports:
        not_ok = sum(n for s, n in r["statuses"].items() if s not in ("ok", "not settled"))
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(r.get("outcomes", {}).items())) \
            or ", ".join(f"{k} {v}" for k, v in sorted(r["statuses"].items()))
        lines.append(f"| {r['dataset']} | {r['runs']} ({r['expected_runs']}) | {not_ok} | "
                     f"{r.get('failed', 0)} | {outcomes} | {r.get('trajectories', '')} | "
                     f"{(r.get('commit') or '')[:7]} | {'; '.join(r['problems']) or 'none'} |")
    total = sum(r["runs"] for r in reports)
    lines += ["", f"Total runs: {total}."]
    (base / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if any(r["problems"] for r in reports) else 0)


if __name__ == "__main__":
    main()
