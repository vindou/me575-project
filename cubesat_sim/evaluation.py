"""Evaluate controller settings on sets of scenarios: parallel, cached, reproducible.

The unit of work is one closed-loop run, identified by plain data:

    (controller name, controller settings, scenario definition, controller seed, windows)

A scenario definition is a mapping in the format of config.scenario_from_dict (see
ensembles.scenario_definition). The run is built through the ordinary path: the scenario
is loaded, the controller is built by the factory from the scenario's NOMINAL plant and
reference, the TRUE plant is simulated, and metrics.py computes the metrics. Nothing
about the true plant, the force or the noise is passed to the controller.

Evaluator.evaluate(requests) returns one record per run:

    {"scenario": id, "seed": controller seed, "status": "ok" | "rejected: ...",
     "metrics": {...}, "wall_s": seconds, "cached": bool}

- Cache. With a cache file (JSON lines, append-only), a run that was already evaluated is
  read back instead of simulated. Keys are hashes of the run's data, so a cached value can
  only be reused for the identical run. An interrupted job is resumed by starting it
  again with the same cache. A compressed archive `<cache file>.gz` next to the cache
  file is read as well.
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


def run_key(controller, settings, definition, seed, windows=()):
    data = json.dumps(to_jsonable([controller, settings, definition, seed, list(windows)]),
                      sort_keys=True)
    return hashlib.sha1(data.encode()).hexdigest()


def run_job(job):
    """Simulate the runs of one job. A module-level function so that worker processes can
    import it. Returns one {"status", "metrics", "wall_s"} per scenario definition."""
    from .config import scenario_from_dict
    from .controllers import build_controller, hold_steps
    from .metrics import result_metrics, window_metrics
    from .sim import simulate, simulate_batch

    controller_name, settings, definitions, seed, batch, windows = job
    start = time.perf_counter()
    scenarios = [scenario_from_dict(d) for d in definitions]
    try:
        controllers = [build_controller(controller_name, s.nominal_plant, s.reference,
                                        settings, seed=seed) for s in scenarios]
        for s, c in zip(scenarios, controllers):
            hold_steps(c.interval_s, s.dt)
    except ValueError as exc:
        return [{"status": f"rejected: {exc}", "metrics": {}, "wall_s": 0.0}
                for _ in definitions]
    if batch:
        results = simulate_batch(scenarios, controllers, batch_size=len(scenarios))
    else:
        results = [simulate(s, c) for s, c in zip(scenarios, controllers)]
    records = []
    for result in results:
        metrics = result_metrics(result)
        if windows and metrics["finite"]:
            metrics["windows"] = [window_metrics(result.arrays, a, b) for a, b in windows]
        records.append({"status": "ok", "metrics": to_jsonable(metrics)})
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
        if self.workers <= 1 or len(jobs) <= 1:
            return [run_job(job) for job in jobs]
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"))
        return list(self._pool.map(run_job, jobs))

    def evaluate(self, requests):
        """Records of every run of every request: a list (per request) of lists (per
        scenario, in the request's order)."""
        keys = [[run_key(r.controller, r.settings, d, r.seed, r.windows) for d in r.scenarios]
                for r in requests]
        jobs, owners = [], []
        for i, request in enumerate(requests):
            missing = [j for j, key in enumerate(keys[i]) if key not in self.cache]
            for start in range(0, len(missing), self.chunk):
                part = missing[start:start + self.chunk]
                jobs.append((request.controller, request.settings,
                             [request.scenarios[j] for j in part], request.seed,
                             request.batch, tuple(request.windows)))
                owners.append((i, part))
        fresh = set()
        lines = []
        for (i, part), records in zip(owners, self._map(jobs)):
            for j, record in zip(part, records):
                entry = {"key": keys[i][j], "scenario": requests[i].scenarios[j]["name"],
                         "seed": requests[i].seed, **record}
                self.cache[entry["key"]] = entry
                fresh.add(entry["key"])
                lines.append(json.dumps(entry))
                self.simulated_runs += record["status"] == "ok"
                self.simulated_wall_s += record["wall_s"]
        if lines and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # start on a fresh line: the file may end in a line cut off by an interruption
            text = self.cache_path.read_text() if self.cache_path.is_file() else ""
            with self.cache_path.open("a") as handle:
                handle.write(("" if not text or text.endswith("\n") else "\n")
                             + "\n".join(lines) + "\n")
        return [[{**self.cache[key], "cached": key not in fresh} for key in request_keys]
                for request_keys in keys]
