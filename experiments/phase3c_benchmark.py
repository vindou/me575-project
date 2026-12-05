"""Phase 3C, Experiment N: controlled timing benchmark on one host.

Run alone on the benchmark host (no experiment workers, no test run):

    python experiments/phase3c_benchmark.py                  # everything
    python experiments/phase3c_benchmark.py --only designs   # the frozen designs only
    python experiments/phase3c_benchmark.py --quick          # short, for checking the script

What is measured (cubesat_sim/benchmarking.py defines each quantity):

  synthesis_s      building the controller from the nominal model: gain or Riccati
                   solution, checks, initial state (median of 5 builds, after one unmeasured
                   build that imports the libraries)
  first_call_s     the first controller update, including JIT compilation
  cold_update_s    the same first update again, compiled: the cold-started optimization
  compile_s        first_call_s - cold_update_s
  latency          every later update along a closed-loop trajectory, stepped from Python,
                   one compiled update at a time, clock stopped after block_until_ready.
                   It includes the dispatch of one compiled call from Python and excludes
                   the plant step, the measurement model, logging and file output
  simulation       the whole compiled closed-loop simulation (sim.simulate), first call
                   (with compilation) and a second call

Controller states are the ones the loop actually reaches: the benchmark trajectory is a
1 m maneuver against -10 mN, a +20 mN pulse for 10 s at 200 s (no braking authority) and
300 s in total; every update is labelled acceleration, braking, regulation or recovery
(benchmarking.phase_labels). A second trajectory with measurement noise (1 mm, 0.1 mm/s)
gives the noisy-regulation states. Warm starts and the MPPI random key evolve as in a run.

Outputs in results/phase3c/benchmark/: environment.json, designs.csv (one row per design
and phase), variants.csv (one row per sensitivity variant), latencies.json (raw).
Wall-clock times of one host; they are not comparable with times from another host and
they are not real-time guarantees.
"""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402

from cubesat_sim import benchmarking as bm  # noqa: E402
from cubesat_sim.config import load_controllers, load_scenario, scenario_from_dict  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.experiments import base_definition, load_spec  # noqa: E402
from cubesat_sim.results import to_jsonable  # noqa: E402
from cubesat_sim.runner import write_csv  # noqa: E402
from cubesat_sim.sim import simulate  # noqa: E402

OUT = ROOT / "results/phase3c/benchmark"
FAMILIES = {"nominal": "config/control/matched.yaml",
            "ensemble": "config/control/ensemble_matched.yaml",
            "multirate": "config/control/multirate.yaml"}
CONTROLLERS = ("pid", "lqr", "mpc", "mppi")
PULSE = (200.0, 10.0, 0.02)            # onset (s), duration (s), force (N)
RECOVERY_S = 40.0                      # updates within this time of the onset: "recovery"
DURATION_S = 300.0
PHASES = ("acceleration", "braking", "regulation", "recovery", "noisy regulation")

# Sensitivity variants: (controller, setting, levels). Latency only; the closed-loop
# results of the same variants are Experiments O to S.
VARIANTS = (
    ("pid", "update_interval_s", (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)),
    ("lqr", "update_interval_s", (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)),
    ("mpc", "update_interval_s", (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)),
    ("mppi", "update_interval_s", (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)),
    ("mpc", "horizon_s", (5.0, 10.0, 20.0, 40.0, 60.0, 80.0)),
    ("mpc", "iterations", (1, 5, 10, 20, 50, 100)),
    ("mppi", "samples", (64, 128, 256, 512, 1024, 2048)),
    ("mppi", "horizon_s", (5.0, 10.0, 20.0, 30.0, 40.0, 60.0)),
    ("mppi", "iterations", (1, 4, 8, 16, 32)),
)


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    """The benchmark conditions. No host or user name is recorded."""
    import numpy
    import optax
    import scipy
    system = platform.system()
    if system == "Darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string")
        memory = command("sysctl", "-n", "hw.memsize")
        physical = command("sysctl", "-n", "hw.physicalcpu")
    else:
        cpu = next((line.split(":", 1)[1].strip() for line in
                    (command("cat", "/proc/cpuinfo") or "").splitlines()
                    if line.startswith("model name")), None)
        memory = next((str(int(line.split()[1]) * 1024) for line in
                       (command("cat", "/proc/meminfo") or "").splitlines()
                       if line.startswith("MemTotal")), None)
        physical = None
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {
        "cpu": cpu, "machine": platform.machine(), "logical_cpus": os.cpu_count(),
        "physical_cpus": int(physical) if physical else None,
        "memory_bytes": int(memory) if memory else None,
        "os": f"{system} {platform.release()}", "python": platform.python_version(),
        "jax": jax.__version__, "jaxlib": __import__("jaxlib").__version__,
        "numpy": numpy.__version__, "scipy": scipy.__version__, "optax": optax.__version__,
        "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()],
        "accelerator": "none used (CPU backend)" if jax.default_backend() == "cpu" else "see devices",
        "float_precision": "float64" if jax.config.jax_enable_x64 else "float32",
        "threads": {k: os.environ.get(k) for k in ("XLA_FLAGS", "OMP_NUM_THREADS",
                                                    "MKL_NUM_THREADS", "JAX_PLATFORMS")},
        "thread_note": "defaults: XLA's CPU thread pool may use all logical cores for one "
                       "update; no limit was set",
        "processes": "one Python process, controllers benchmarked one after another, no "
                     "experiment workers",
        "timer": "time.perf_counter",
        "load_average_start": list(load) if load else None,
        "date": time.strftime("%Y-%m-%d"),
    }


def scenarios():
    """(noise-free benchmark scenario, the same with low measurement noise)."""
    spec = load_spec(ROOT / "config/experiments/phase3c/O6_multirate.yaml")
    base = copy.deepcopy(base_definition(spec))
    base["simulation"]["duration_s"] = DURATION_S
    base["disturbance"]["components"] = [
        {"type": "constant", "force_N": -0.01},
        {"type": "pulse", "force_N": PULSE[2], "t_start_s": PULSE[0], "duration_s": PULSE[1]}]
    noisy = copy.deepcopy(base)
    noisy["measurement"] = {"type": "gaussian_noise", "position_std_m": 0.001,
                            "velocity_std_m_s": 0.0001}
    base["name"], noisy["name"] = "benchmark", "benchmark_noisy"
    return scenario_from_dict(base), scenario_from_dict(noisy), base, noisy


def labelled(scenario, controller, updates, passes):
    """Latencies of `passes` identical closed-loop passes with a phase label per update."""
    first = None
    latencies, labels = [], []
    for _ in range(passes):
        bench = bm.benchmark_controller(scenario, controller, n_updates=updates)
        if first is None:
            first = bench
        trace = dict(bench["trace"], **{k: scenario.metrics[k] for k in
                                        ("position_tolerance_m", "velocity_tolerance_m_s")})
        phase = bm.phase_labels(trace, [(PULSE[0], PULSE[0] + RECOVERY_S)])
        latencies.append(np.asarray(bench["latencies_s"]))
        labels.append(phase[1:])                     # the first update is the cold one
    return first, np.concatenate(latencies), np.concatenate(labels)


def stats_row(latencies, interval):
    s = bm.latency_stats(latencies, interval)
    return {"updates": s["updates"], "mean_ms": 1e3 * s["mean_s"], "median_ms": 1e3 * s["median_s"],
            "std_ms": 1e3 * s["std_s"], "p95_ms": 1e3 * s["p95_s"], "p99_ms": 1e3 * s["p99_s"],
            "max_ms": 1e3 * s["max_s"], "utilization_median": s["utilization_median"],
            "utilization_p95": s["utilization_p95"], "utilization_p99": s["utilization_p99"],
            "utilization_max": s["utilization_max"],
            "deadline_exceeded_fraction": s["deadline_exceeded_fraction"]}


def bench_designs(quick, raw):
    clean, noisy, _, _ = scenarios()
    rows = []
    for family, path in FAMILIES.items():
        settings = load_controllers(ROOT / path)
        for name in CONTROLLERS:
            def build():
                return build_controller(name, clean.nominal_plant, clean.reference, settings[name])
            build()                                             # imports, caches
            synthesis = bm.time_synthesis(build, repeats=5)["median_s"]
            controller = build()
            Tc = controller.interval_s
            updates = int(round(DURATION_S / Tc)) if not quick else int(round(30.0 / Tc))
            passes = 1 if quick else (3 if name in ("pid", "lqr") else 2)
            first, lat, lab = labelled(clean, controller, updates, passes)
            _, lat_n, lab_n = labelled(noisy, controller, updates, 1)
            sim = simulate(clean, controller, time_warm_run=True).meta["timing"]
            common = {"family": family, "controller": name, "update_interval_s": Tc,
                      "synthesis_ms": 1e3 * synthesis, "first_call_ms": 1e3 * first["first_call_s"],
                      "cold_update_ms": 1e3 * first["cold_update_s"],
                      "compile_ms": 1e3 * first["compile_s"],
                      "simulation_first_s": sim["first_call_s"],
                      "simulation_second_s": sim["warm_run_s"],
                      "simulation_updates": int(round(DURATION_S / Tc)),
                      "simulation_ms_per_update": 1e3 * sim["warm_run_s"] / round(DURATION_S / Tc)}
            overall = {**common, "phase": "all (noise-free trajectory)", **stats_row(lat, Tc)}
            rows.append(overall)
            for phase in PHASES[:4]:
                if np.any(lab == phase):
                    rows.append({**common, "phase": phase, **stats_row(lat[lab == phase], Tc)})
            keep = lab_n == "regulation"
            if np.any(keep):
                rows.append({**common, "phase": "noisy regulation", **stats_row(lat_n[keep], Tc)})
            raw[f"{family}/{name}"] = {"latency_s": lat.tolist(), "phase": lab.tolist(),
                                       "noisy_latency_s": lat_n.tolist(),
                                       "noisy_phase": lab_n.tolist()}
            print(f"  {family:9s} {name:4s} T_c {Tc:4.2f} s  median {overall['median_ms']:8.4f} ms"
                  f"  compile {1e3 * first['compile_s']:7.0f} ms", flush=True)
    return rows


def bench_variants(quick, raw):
    clean, _, _, _ = scenarios()
    rows = []
    for family in ("nominal", "ensemble"):
        settings = load_controllers(ROOT / FAMILIES[family])
        for name, setting, levels in VARIANTS:
            for level in levels:
                varied = dict(settings[name], **{setting: level})
                row = {"family": family, "controller": name, "setting": setting, "level": level,
                       "baseline": settings[name][setting] == level}
                try:
                    controller = build_controller(name, clean.nominal_plant, clean.reference,
                                                  varied)
                except ValueError as exc:
                    rows.append({**row, "status": f"rejected: {exc}"})
                    continue
                Tc = controller.interval_s
                updates = min(int(round(DURATION_S / Tc)), 60 if quick else 1500)
                bench = bm.benchmark_controller(clean, controller, n_updates=updates)
                design = controller.design
                rows.append({**row, "status": "ok", "update_interval_s": Tc,
                             "horizon_steps": design.get("horizon_steps"),
                             "iterations": design.get("iterations"),
                             "samples": design.get("samples"),
                             "simulated_s": updates * Tc,
                             "cold_update_ms": 1e3 * bench["cold_update_s"],
                             "compile_ms": 1e3 * bench["compile_s"],
                             **stats_row(bench["latencies_s"], Tc)})
                raw[f"variant/{family}/{name}/{setting}/{level}"] = bench["latencies_s"]
                print(f"  {family:9s} {name:4s} {setting} = {level}: "
                      f"median {rows[-1]['median_ms']:.4f} ms", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("designs", "variants"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    env["quick"] = args.quick
    raw = {}
    if args.only != "variants":
        print("frozen designs")
        write_csv(out / "designs.csv", bench_designs(args.quick, raw))
    if args.only != "designs":
        print("sensitivity variants")
        write_csv(out / "variants.csv", bench_variants(args.quick, raw))
    env["load_average_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    env["scenario"] = to_jsonable(scenarios()[2])
    if args.only:
        previous = out / "latencies.json"
        if previous.is_file():
            raw = {**json.loads(previous.read_text()), **raw}
    (out / "latencies.json").write_text(json.dumps(raw))
    (out / f"environment{'_' + args.only if args.only else ''}.json").write_text(
        json.dumps(to_jsonable(env), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
