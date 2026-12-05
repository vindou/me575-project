"""Evaluate controller settings on sets of scenarios: parallel, cached, reproducible.

The unit of work is one closed-loop run, identified by plain data:

    (controller name, controller settings, scenario definition, controller seed, windows)

A scenario definition is a mapping in the format of config.scenario_from_dict (see
ensembles.scenario_definition). The run is built through the ordinary path: the scenario
is loaded, the controller is built by the factory from the scenario's NOMINAL plant and
reference, the TRUE plant is simulated, and metrics.py computes the metrics. Nothing
about the true plant, the force or the noise is passed to the controller.

Evaluator.evaluate(requests) returns one record per run:

    {"scenario": id, "seed": controller seed, "status": "ok" | "rejected: ..." |
     "error: ...", "metrics": {...}, "wall_s": seconds, "cached": bool}

"rejected" means the controller could not be built from the settings; "error" means the
simulation or the metrics raised an exception. Neither stops the other runs.

- Cache. With a cache file (JSON lines, append-only), a run that was already evaluated is
  read back instead of simulated. Keys are hashes of the run's data, so a cached value can
  only be reused for the identical run. An interrupted job is resumed by starting it
  again with the same cache. A compressed archive `<cache file>.gz` next to the cache
  file is read as well.
  Records are appended as each job finishes, so an interruption loses at most the jobs
  in progress.
- Analysis. A request may carry one analysis mapping per scenario (see run_analysis):
  a harmonic fit of the error at a disturbance frequency and recovery metrics after
  disturbance events. It is part of the run's identity. Runs without it keep the key they
  always had.
- Trajectories. A request may name one file per scenario; the run's arrays are saved
  there (compressed .npz, the arrays of results.ARRAYS). A cached run whose file is
  missing is simulated again.
- Parallel execution. Runs are grouped into jobs of up to `chunk` runs of one request and
  executed by a pool of worker processes (spawned, each with its own JAX compilations).
  workers = 1 runs in the calling process.
- Batching. With batch = True a job's runs are simulated together (sim.simulate_batch);
  this pays off for the cheap controllers. With batch = False they are simulated one by
  one, which is faster and exactly reproducible for iterative solvers.

Objectives are not computed here: records hold metrics only, so changing an objective
never needs a new simulation.
"""
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .results import to_jsonable


@dataclass(frozen=True)
class Request:
    """Runs of one controller design on several scenarios with one controller seed."""
    controller: str
    settings: dict = field(hash=False)
    scenarios: tuple = field(hash=False)      # scenario definitions (mappings)
    seed: int = 0
    batch: bool = True
    windows: tuple = ()                       # ((t_start, t_end), ...) extra window metrics
    analyses: tuple = field(default=(), hash=False)      # one mapping or None per scenario
    trajectories: tuple = field(default=(), hash=False)  # one file path or None per scenario
    stride: int = 1                           # keep every stride-th sample in the files


def run_key(controller, settings, definition, seed, windows=(), analysis=None):
    data = [controller, settings, definition, seed, list(windows)]
    if analysis:
        data.append(analysis)
    return hashlib.sha1(json.dumps(to_jsonable(data), sort_keys=True).encode()).hexdigest()


def run_analysis(result, analysis):
    """Extra metrics of one run, requested by an analysis mapping:

      harmonic: {frequency_hz, amplitude_N, phase_rad, periods, transient_s}
                                                                  -> metrics.harmonic_response
      events:   [{name, t_s, pre_s: [t0, t1] (optional)}, ...]    -> metrics.recovery_metrics
    """
    from .metrics import harmonic_response, recovery_metrics
    out = {}
    if analysis.get("harmonic"):
        h = analysis["harmonic"]
        out["harmonic"] = harmonic_response(
            result.arrays, h["frequency_hz"], h["amplitude_N"], h.get("phase_rad", 0.0),
            h.get("periods", 5.0), t_min=h.get("transient_s", 0.0))
    if analysis.get("events"):
        settings = result.meta.get("metrics_settings")
        out["events"] = {
            event["name"]: recovery_metrics(
                result.arrays, event["t_s"], settings,
                *(event["pre_s"] if event.get("pre_s") else ()))
            for event in analysis["events"]}
    return out


def save_trajectory(path, arrays, stride=1):
    """Arrays of one run as a compressed .npz: the arrays of results.ARRAYS and the
    controller's scalar per-update diagnostics (e.g. the PID integral state). With
    stride n > 1 every n-th plant sample is kept (values at those instants, not
    averages) and `stride` is stored; per-update arrays are thinned to about the same
    spacing."""
    per_update = int(np.asarray(arrays["t_update"]).size)
    hold = max(1, round((np.asarray(arrays["t"]).size - 1) / max(per_update, 1)))
    every = max(1, stride // hold)        # per-update arrays: about the same time spacing
    out = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if name.startswith("diag/"):
            if value.ndim == 1 and value.size == per_update:
                out[name] = value[::every]
        elif name in ("t_update", "y_update"):
            out[name] = value[::every]
        else:
            out[name] = value[::stride]
    out["stride"] = np.asarray(stride)
    np.savez_compressed(path, **out)


def run_job(job):
    """Simulate the runs of one job. A module-level function so that worker processes can
    import it. Returns one {"status", "metrics", "wall_s"} per scenario definition.

    job = (controller, settings, definitions, controller seed, batch, windows) and,
    optionally, (analyses, trajectory paths) with one entry per definition and the
    stride of the trajectory files."""
    from .config import scenario_from_dict
    from .controllers import build_controller, hold_steps
    from .metrics import optimizer_metrics, result_metrics, window_metrics
    from .sim import simulate, simulate_batch

    import numpy as np

    controller_name, settings, definitions, seed, batch, windows, *extra = job
    analyses, paths, stride = (*extra, 1)[:3] if extra else (None, None, 1)
    start = time.perf_counter()

    def failed(kind, exc):
        return [{"status": f"{kind}: {type(exc).__name__}: {exc}", "metrics": {},
                 "wall_s": 0.0} for _ in definitions]

    try:
        scenarios = [scenario_from_dict(d) for d in definitions]
        controllers = [build_controller(controller_name, s.nominal_plant, s.reference,
                                        settings, seed=seed) for s in scenarios]
        for s, c in zip(scenarios, controllers):
            hold_steps(c.interval_s, s.dt)
    except ValueError as exc:
        return [{"status": f"rejected: {exc}", "metrics": {}, "wall_s": 0.0}
                for _ in definitions]
    try:
        if batch:
            results = simulate_batch(scenarios, controllers, batch_size=len(scenarios))
        else:
            results = [simulate(s, c) for s, c in zip(scenarios, controllers)]
    except Exception as exc:                      # noqa: BLE001 - recorded, not hidden
        return failed("error", exc)
    records = []
    for i, result in enumerate(results):
        try:
            metrics = result_metrics(result)
            metrics.update(optimizer_metrics(result.arrays,
                                             result.meta.get("metrics_settings")))
            if result.meta.get("model") == "cubesat":
                from .integrated.metrics import window_metrics
            if windows and metrics["finite"]:
                metrics["windows"] = [window_metrics(result.arrays, a, b,
                                                     result.meta.get("metrics_settings"))
                                      for a, b in windows]
            if analyses and analyses[i] and metrics["finite"]:
                metrics.update(run_analysis(result, analyses[i]))
            if paths and paths[i]:
                path = Path(paths[i])
                path.parent.mkdir(parents=True, exist_ok=True)
                save_trajectory(path, result.arrays, stride)
            records.append({"status": "ok", "metrics": to_jsonable(metrics)})
        except Exception as exc:                  # noqa: BLE001
            records.append({"status": f"error: {type(exc).__name__}: {exc}", "metrics": {}})
    wall = (time.perf_counter() - start) / len(records)
    for record in records:
        record["wall_s"] = wall
    return records


class Evaluator:
    def __init__(self, cache_path=None, workers=1, chunk=8):
        self.cache_path = Path(cache_path) if cache_path else None
        self.workers, self.chunk = int(workers), int(chunk)
        self.cache = {}
        self.simulated_runs = 0          # runs simulated by this object (not cache hits)
        self.simulated_wall_s = 0.0      # their summed worker time
        self._pool = None
        for line in self._stored_lines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:            # a line cut off by an interruption
                continue
            self.cache[entry["key"]] = entry

    def _stored_lines(self):
        """Lines of the cache file and of its archived part `<cache file>.gz`, if present
        (records kept compressed in the repository; new runs go to the plain file)."""
        if not self.cache_path:
            return []
        lines = []
        archive = self.cache_path.with_name(self.cache_path.name + ".gz")
        if archive.is_file():
            with gzip.open(archive, "rt") as handle:
                lines += handle.read().splitlines()
        if self.cache_path.is_file():
            lines += self.cache_path.read_text().splitlines()
        return lines

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _map(self, jobs):
        """Results of the jobs, in order, yielded as they become available."""
        if self.workers <= 1 or len(jobs) <= 1:
            return (run_job(job) for job in jobs)
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"))
        return self._pool.map(run_job, jobs)

    def _append(self, entries):
        if not (entries and self.cache_path):
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        # start on a fresh line: the file may end in a line cut off by an interruption
        glue = ""
        if self.cache_path.is_file() and self.cache_path.stat().st_size:
            with self.cache_path.open("rb") as handle:
                handle.seek(-1, 2)
                glue = "" if handle.read(1) == b"\n" else "\n"
        with self.cache_path.open("a") as handle:
            handle.write(glue + "\n".join(json.dumps(e) for e in entries) + "\n")

    def evaluate(self, requests, progress=None):
        """Records of every run of every request: a list (per request) of lists (per
        scenario, in the request's order). progress(done_runs, total_runs), if given, is
        called after every finished job."""
        def analysis(r, j):
            return r.analyses[j] if r.analyses else None

        def path(r, j):
            return r.trajectories[j] if r.trajectories else None

        keys = [[run_key(r.controller, r.settings, d, r.seed, r.windows, analysis(r, j))
                 for j, d in enumerate(r.scenarios)] for r in requests]
        jobs, owners, queued = [], [], set()
        for i, request in enumerate(requests):
            missing = []
            for j, key in enumerate(keys[i]):
                target = path(request, j)
                stored = self.cache.get(key)
                redo = (target and not Path(target).is_file()
                        and (stored is None or stored["status"] == "ok"))
                if (stored is None or redo) and key not in queued:    # identical runs once
                    missing.append(j)
                    queued.add(key)
            for start in range(0, len(missing), self.chunk):
                part = missing[start:start + self.chunk]
                jobs.append((request.controller, request.settings,
                             [request.scenarios[j] for j in part], request.seed,
                             request.batch, tuple(request.windows),
                             [analysis(request, j) for j in part],
                             [path(request, j) and str(path(request, j)) for j in part],
                             request.stride))
                owners.append((i, part))
        fresh = set()
        total, done = sum(len(part) for _, part in owners), 0
        for (i, part), records in zip(owners, self._map(jobs)):
            entries = []
            for j, record in zip(part, records):
                entry = {"key": keys[i][j], "scenario": requests[i].scenarios[j]["name"],
                         "seed": requests[i].seed, **record}
                self.cache[entry["key"]] = entry
                fresh.add(entry["key"])
                entries.append(entry)
                self.simulated_runs += record["status"] == "ok"
                self.simulated_wall_s += record["wall_s"]
            self._append(entries)
            done += len(part)
            if progress:
                progress(done, total)
        return [[{**self.cache[key], "cached": key not in fresh} for key in request_keys]
                for request_keys in keys]
