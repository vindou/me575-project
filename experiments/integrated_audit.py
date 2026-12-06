"""Audit of the corrected integrated datasets (Recovery 3A, 3B, 3C).

Usage:
    python experiments/integrated_audit.py

Checks, for every dataset under results/integrated/phase3*/ :
  - the run table holds exactly the planned runs (log.jsonl), each once;
  - no run failed, is missing or is non-finite without being counted;
  - every valid run respects the actuator limits and keeps a unit quaternion
    (constraints_ok);
  - in the experiments without external torque and without thrust-line offset, the
    inertial angular momentum is conserved in every finite run (change below 1e-8 N m s:
    the wheels only exchange momentum with the body);
  - the control files used are the frozen ones (provenance.json against
    config/integrated/control/frozen.json);
and once:
  - the frozen control files equal the settings selected in their search reports;
  - the test ensembles are separate from the tuning ensembles.

Writes results/integrated/audit.json and audit.md and exits with status 1 if a check
fails. The audit verifies the bookkeeping of numerical experiments; it does not validate
the model against hardware.
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import ensembles  # noqa: E402
from cubesat_sim.stats import OUTCOMES  # noqa: E402

RESULTS = ROOT / "results" / "integrated"
# experiments with no external torque and no thrust-line offset in any condition
TORQUE_FREE = ("A0_nominal_attitude", "A0_nominal_combined", "A0_nominal_off_axis",
               "A0_nominal_translation", "A1_force", "G_sensor_noise", "H_combined_noise",
               "J_generalization", "O_update_interval", "P_mpc_horizon", "Q_mpc_iterations",
               "R_mppi_samples", "S_mppi_iterations", "T_mppi_horizon")
MOMENTUM_TOLERANCE_NMS = 1e-8
CONTROL = ROOT / "config" / "integrated" / "control"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def true(value):
    return str(value) in ("True", "true", "1", "1.0")


def audit_dataset(folder, frozen):
    problems = []
    with open(folder / "runs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    end = None
    for line in (folder / "log.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("event") == "end":
            end = event
    if end is None:
        problems.append("no end event in log.jsonl (the experiment did not finish)")
        end = {}
    ids = [r["run_id"] for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate run ids")
    if end and end.get("runs") != len(rows):
        problems.append(f"planned {end.get('runs')} runs, table has {len(rows)}")
    if end.get("not_completed"):
        problems.append(f"{end['not_completed']} runs not completed")
    failed = [r for r in rows if r["status"] != "ok"]
    nonfinite = [r for r in rows if r["status"] == "ok" and not true(r["finite"])]
    limits = [r for r in rows if r["status"] == "ok" and true(r["finite"])
              and not true(r["constraints_ok"])]
    if limits:
        problems.append(f"{len(limits)} finite runs outside the actuator limits")
    momentum = None
    if folder.name in TORQUE_FREE:
        momentum = max((float(r["angular_momentum_change_Nms"]) for r in rows
                        if r["status"] == "ok" and true(r["finite"])), default=0.0)
        if not momentum <= MOMENTUM_TOLERANCE_NMS:
            problems.append(f"angular momentum changed by {momentum:.3g} N m s without "
                            "external torque")
    provenance = json.loads((folder / "provenance.json").read_text())
    for family, entry in (provenance.get("control_files") or {}).items():
        expected = frozen["families"].get(family, {}).get("file_sha256")
        if entry.get("sha256") != expected:
            problems.append(f"control file of family {family!r} is not the frozen one")
    counts = Counter(r["outcome"] for r in rows)
    return {"experiment": folder.name, "set": folder.parent.name, "runs": len(rows),
            "conditions": end.get("conditions"), "failed": len(failed),
            "non_finite": len(nonfinite), "limit_violations": len(limits),
            "max_momentum_change_Nms": momentum,
            "outcomes": {name: counts.get(name, 0) for name in OUTCOMES},
            "commit": provenance.get("git_commit"), "problems": problems}


def main():
    frozen = json.loads((CONTROL / "frozen.json").read_text())
    report = {"designs": {}, "datasets": [], "problems": []}
    for family, entry in frozen["families"].items():
        path = ROOT / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["file_sha256"]:
            report["problems"].append(f"{entry['file']} changed after it was frozen")
        controllers = yaml.safe_load(path.read_text())["controllers"]
        for name, design in entry["designs"].items():
            selected = json.loads((ROOT / design["report"]).read_text())["selected"]["settings"]
            ok = (digest(controllers[name]) == design["settings_sha256"]
                  == digest(selected))
            report["designs"][f"{family}/{name}"] = {"sha256": design["settings_sha256"],
                                                     "report": design["report"],
                                                     "matches_search_report": ok}
            if not ok:
                report["problems"].append(f"{family}/{name} differs from its search report")
    sets = [ensembles.load_ensemble(f"config/integrated/ensembles/recovery/{name}.yaml")
            for name in ("train", "validation", "regulation", "test", "regulation_test")]
    try:
        ensembles.check_separate(*sets)
        report["ensembles_separate"] = True
    except ValueError as exc:
        report["ensembles_separate"] = False
        report["problems"].append(f"ensembles not separate: {exc}")
    for phase in ("phase3a", "phase3b", "phase3c"):
        for folder in sorted((RESULTS / phase).glob("*")):
            if (folder / "runs.csv").is_file():
                entry = audit_dataset(folder, frozen)
                report["datasets"].append(entry)
                report["problems"] += [f"{entry['experiment']}: {p}" for p in entry["problems"]]
    report["total_runs"] = sum(d["runs"] for d in report["datasets"])
    report["passed"] = not report["problems"]
    (RESULTS / "audit.json").write_text(json.dumps(report, indent=1) + "\n")
    lines = ["# Audit of the corrected integrated datasets", "",
             "Generated by `experiments/integrated_audit.py`. It checks the bookkeeping of the "
             "numerical experiments (planned runs present, limits respected, frozen designs "
             "used); it is not a validation against hardware.", "",
             f"**Result: {'all checks passed' if report['passed'] else 'CHECKS FAILED'}** "
             f"({len(report['datasets'])} datasets, {report['total_runs']} runs).", "",
             "## Frozen designs", "", "| design | settings SHA-256 (first 16) | equals its search "
             "report |", "|---|---|---|"]
    lines += [f"| {key} | `{d['sha256'][:16]}` | {'yes' if d['matches_search_report'] else 'NO'} |"
              for key, d in report["designs"].items()]
    lines += ["", f"Tuning and test ensembles separate: "
              f"{'yes' if report['ensembles_separate'] else 'NO'}.", "", "## Datasets", "",
              "| set | experiment | conditions | runs | failed | non-finite | limit violations | "
              "max momentum change without torque [N m s] | "
              + " | ".join(OUTCOMES) + " |", "|---|---|---|---|---|---|---|---|" + "---|" * len(OUTCOMES)]
    for d in report["datasets"]:
        lines.append(f"| {d['set']} | {d['experiment']} | {d['conditions']} | {d['runs']} | "
                     f"{d['failed']} | {d['non_finite']} | {d['limit_violations']} | "
                     f"{'–' if d['max_momentum_change_Nms'] is None else format(d['max_momentum_change_Nms'], '.2g')} | "
                     + " | ".join(str(d['outcomes'][name]) for name in OUTCOMES) + " |")
    if report["problems"]:
        lines += ["", "## Problems", "", *[f"- {p}" for p in report["problems"]]]
    (RESULTS / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
