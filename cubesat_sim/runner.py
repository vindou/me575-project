"""Run a declarative experiment (experiments.py) and write its dataset.

    run_experiment("config/experiments/mass_uncertainty.yaml", reduced=True)

The runner expands the specification, validates every scenario and controller design,
evaluates the runs through evaluation.Evaluator (the component the ensemble tuning uses:
worker processes, batching, cache) and writes to the output folder

    spec.yaml          the specification as executed (reduced overrides applied)
    conditions.json    every condition: factor levels, flags, full scenario definition
    designs.json       every controller design that was run (settings, design record)
    runs.csv           one row per run: identifiers, factor levels (x_<factor>), seeds,
                       status, failed, all scalar metrics, analysis results, wall time
    summary.csv        statistics per controller, family and condition (stats.summarize)
    latency.csv        controller update latencies (only with execution.latency)
    provenance.json    git commit, package versions, platform, timings, counts
    log.jsonl          machine-readable log of the run
    cache.jsonl        the evaluator's run cache: makes the experiment resumable
    trajectories/      arrays of the retained runs (<run_id>.npz)

An interrupted experiment is continued by running it again: finished runs are read from
the cache. Identical runs (same controller settings, scenario, seeds and analysis) are
simulated once. A run that fails is recorded with its status and the experiment goes on.
"""
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

from . import experiments, stats
from .config import ROOT, scenario_from_dict
from .evaluation import Evaluator, run_key
from .results import to_jsonable

ID_COLUMNS = ("run_id", "condition", "replicate", "controller", "family", "controller_seed")
DEFAULT_SUMMARY = ("iae_m_s", "ss_mean_error_m", "ss_rms_error_m", "settling_time_s",
                   "overshoot_fraction", "impulse_N_s", "peak_abs_error_m")


def flatten(metrics):
    """Scalar columns of a run's metrics: plain metrics, window metrics as w<i>_<name>,
    the harmonic fit as h_<name> and event metrics as ev_<event>_<name>."""
    out = {}
    for name, value in metrics.items():
        if name == "windows":
            for i, window in enumerate(value):
                out.update({f"w{i}_{k}": v for k, v in window.items()})
        elif name == "harmonic":
            out.update({f"h_{k}": v for k, v in value.items()})
        elif name == "events":
            for event, values in value.items():
                out.update({f"ev_{event}_{k}": v for k, v in values.items()})
        elif not isinstance(value, (dict, list)):
            out[name] = value
    return out


def write_csv(path, rows, first=()):
    """Write rows (dicts) with the union of their keys as columns; None becomes empty."""
    columns = list(first)
    for row in rows:
        columns += [k for k in row if k not in columns]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if v is None or (isinstance(v, float) and math.isnan(v))
                             else v for k, v in row.items()})


def read_csv(path):
    """Rows of a dataset file with numbers and booleans converted back; empty cells are
    None. Identifier columns stay strings."""
    def convert(key, value):
        if value == "":
            return None
        if key in ("run_id", "condition", "controller", "family", "status", "key",
                   "varied_settings", "trajectory"):
            return value
        if value in ("True", "False"):
            return value == "True"
        try:
            number = float(value)
        except ValueError:
            return value
        return int(number) if number.is_integer() and "." not in value and "e" not in value \
            and "inf" not in value.lower() and "nan" not in value.lower() else number

    with open(path, newline="") as handle:
        return [{k: convert(k, v) for k, v in row.items()} for row in csv.DictReader(handle)]


def provenance():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    versions = {}
    for package in ("jax", "jaxlib", "numpy", "scipy", "optax", "PyYAML", "matplotlib"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    status = git("status", "--porcelain", "--untracked-files=no")   # tracked files only
    commit, source = git("rev-parse", "HEAD"), "git"
    exported = ROOT / "EXPORTED_COMMIT"       # a copy of the tree without .git (remote hosts)
    if commit is None and exported.is_file():
        commit, source = exported.read_text().strip(), "exported tree (EXPORTED_COMMIT)"
    return {"git_commit": commit, "git_branch": git("branch", "--show-current"),
            "commit_source": source,
            "git_dirty": bool(status) if status is not None else None,
            "python": sys.version.split()[0], "packages": versions,
            "platform": platform.platform(), "machine": platform.machine(),
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


class Log:
    """Append-only JSON-lines log; every entry has a time stamp and an event name."""
    def __init__(self, path, echo=None):
        self.path, self.echo = Path(path), echo

    def __call__(self, event, **data):
        entry = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "event": event, **to_jsonable(data)}
        with self.path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        if self.echo:
            self.echo(f"{event}: " + ", ".join(f"{k}={v}" for k, v in data.items()))


def _latency(spec, conditions, designs, log):
    """Update latencies of every design on the first condition that uses it, measured one
    after another in this process (benchmarking.benchmark_controller)."""
    from .benchmarking import benchmark_controller
    from .controllers import build_controller

    rows = []
    for family, per_controller in designs.items():
        for controller, records in per_controller.items():
            for record in records:
                condition = next(
                    c for c in conditions
                    if experiments.controller_settings(
                        experiments.family_settings(spec)[family][controller], controller,
                        c["controller"])[0] == record["settings"])
                scenario = scenario_from_dict(condition["scenario"])
                built = build_controller(controller, scenario.nominal_plant,
                                         scenario.reference, record["settings"])
                bench = benchmark_controller(scenario, built,
                                             n_updates=spec["execution"]["latency"]["updates"])
                rows.append({"controller": controller, "family": family,
                             "condition": condition["id"],
                             "varied_settings": json.dumps(to_jsonable(record["varied"]),
                                                           sort_keys=True),
                             **{f"x_{k}": v for k, v in condition["levels"].items()},
                             "first_call_s": bench["first_call_s"],
                             "cold_update_s": bench["cold_update_s"],
                             **{f"latency_{k}": v for k, v in bench["warm"].items()}})
                log("latency", controller=controller, family=family,
                    varied=record["varied"], median_s=bench["warm"]["median_s"])
    return rows


def run_experiment(source, *, reduced=False, workers=None, output=None, echo=None,
                   dry_run=False):
    """Run an experiment specification (path or mapping). Returns a dict with the output
    folder, the run rows, the conditions and the counts that are also in provenance.json.
    With dry_run only the expansion and validation are done and nothing is written."""
    spec = experiments.load_spec(source, reduced=reduced)
    out = Path(output or spec["output"])
    if not out.is_absolute():
        out = ROOT / out
    conditions, duplicates = experiments.expand(spec)
    designs = experiments.check_designs(spec, conditions)
    requests, run_rows = experiments.requests(spec, conditions, output=out)
    n_runs = sum(len(rows) for rows in run_rows)
    counts = {"conditions": len(conditions), "duplicate_conditions_dropped": duplicates,
              "requests": len(requests), "runs": n_runs}
    if dry_run:
        return {"output": out, "spec": spec, "conditions": conditions, "counts": counts,
                "rows": [row for rows in run_rows for row in rows]}

    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.jsonl", echo)
    info = provenance()
    info["control_files"] = {
        family: {"path": str(path), "sha256": hashlib.sha256(
            experiments._resolve_file(path).read_bytes()).hexdigest()}
        for family, path in spec["families"].items()}
    info["design_hashes"] = {        # the complete settings of every design that runs
        f"{family}/{controller}" + (f"/{json.dumps(r['varied'], sort_keys=True)}"
                                    if r["varied"] else ""):
        hashlib.sha256(json.dumps(to_jsonable(r["settings"]), sort_keys=True)
                       .encode()).hexdigest()[:16]
        for family, by_controller in designs.items()
        for controller, records in by_controller.items() for r in records}
    log("start", name=spec["name"], reduced=spec["reduced_run"], **counts)
    (out / "spec.yaml").write_text(yaml.safe_dump(to_jsonable(spec), sort_keys=False))
    (out / "conditions.json").write_text(json.dumps(to_jsonable(
        [{k: v for k, v in c.items() if k != "controller"}
         | {"controller_assignments": c["controller"]} for c in conditions]), indent=1))
    (out / "designs.json").write_text(json.dumps(designs, indent=1))

    start = time.perf_counter()
    last = [start]

    def progress(done, total):
        if time.perf_counter() - last[0] > 30.0 or done == total:
            last[0] = time.perf_counter()
            log("progress", done=done, to_simulate=total,
                elapsed_s=round(time.perf_counter() - start, 1))

    execution = spec["execution"]
    with Evaluator(out / "cache.jsonl", workers=workers or execution["workers"],
                   chunk=execution["chunk"]) as evaluator:
        records = evaluator.evaluate(requests, progress=progress)
        simulated, worker_s = evaluator.simulated_runs, evaluator.simulated_wall_s

    rows, seen = [], {}
    for request, request_rows, request_records in zip(requests, run_rows, records):
        for j, (row, record) in enumerate(zip(request_rows, request_records)):
            key = run_key(request.controller, request.settings, request.scenarios[j],
                          request.seed, request.windows,
                          request.analyses[j] if request.analyses else None)
            metrics = flatten(record["metrics"])
            row = {**row, "status": record["status"], **metrics,
                   "wall_s": record["wall_s"], "cached": record["cached"], "key": key}
            row["failed"] = stats.is_failed(row)
            # runs of the integrated model have their own objectives (attitude, lateral)
            cubesat = request.scenarios[j].get("model") == "cubesat"
            row.update(stats.classify(row, integrated_objectives() if cubesat else None))
            if key in seen:
                log("duplicate_run", run_id=row["run_id"], same_as=seen[key])
            seen.setdefault(key, row["run_id"])
            if row["status"] != "ok":
                log("run_failed", run_id=row["run_id"], status=row["status"])
            elif row["failed"]:
                log("run_invalid", run_id=row["run_id"], finite=row.get("finite"),
                    constraints_ok=row.get("constraints_ok"))
            if row["trajectory"]:
                row["trajectory"] = str(Path(row["trajectory"]).relative_to(out)) \
                    if Path(row["trajectory"]).is_file() else None
            rows.append(row)

    summary_metrics = spec["summary"].get("metrics") or \
        [m for m in DEFAULT_SUMMARY if any(m in row for row in rows)]
    if any(row["is_baseline"] for row in rows):         # change relative to the baseline
        stats.add_degradation(rows, summary_metrics)
    write_csv(out / "runs.csv", rows, first=ID_COLUMNS)
    by = spec["summary"].get("group_by") or \
        ["controller", "family", "condition", *[f"x_{name}" for name in spec["factors"]]]
    write_csv(out / "summary.csv", stats.summarize(rows, by, summary_metrics))

    if execution.get("latency"):
        write_csv(out / "latency.csv", _latency(spec, conditions, designs, log))

    counts.update(simulated_now=int(simulated), read_from_cache=n_runs - int(simulated),
                  failed=sum(row["failed"] for row in rows),
                  not_completed=sum(row["status"] != "ok" for row in rows),
                  duplicate_runs=n_runs - len(seen),
                  trajectories=sum(bool(row["trajectory"]) for row in rows),
                  wall_s=round(time.perf_counter() - start, 2),
                  worker_s=round(worker_s, 2))
    info.update(counts=counts, workers=workers or execution["workers"],
                finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (out / "provenance.json").write_text(json.dumps(info, indent=1))
    log("end", **counts)
    return {"output": out, "spec": spec, "conditions": conditions, "counts": counts,
            "rows": rows}


def load_dataset(folder):
    """{"spec", "rows", "summary", "conditions", "provenance", "latency"} of a finished
    experiment; plotting and analysis start from here."""
    folder = Path(folder)
    if not folder.is_absolute() and not folder.is_dir():
        folder = ROOT / folder
    latency = folder / "latency.csv"
    return {"folder": folder,
            "spec": yaml.safe_load((folder / "spec.yaml").read_text()),
            "rows": read_csv(folder / "runs.csv"),
            "summary": read_csv(folder / "summary.csv"),
            "conditions": json.loads((folder / "conditions.json").read_text()),
            "provenance": json.loads((folder / "provenance.json").read_text()),
            "latency": read_csv(latency) if latency.is_file() else []}


def integrated_objectives():
    from .integrated.objective import OBJECTIVES
    return OBJECTIVES
