"""Recovery 3C: controlled timing benchmark of the integrated controllers on one host.

Run alone on the benchmark host (no experiment workers, no test run):

    python experiments/integrated_benchmark.py              # frozen designs and variants
    python experiments/integrated_benchmark.py --quick      # short, for checking the script

Measured per design (definitions: cubesat_sim/benchmarking.py and
cubesat_sim/integrated/benchmarking.py): controller synthesis time, first call (with JIT
compilation), cold update, and the latency of every later update along the nominal
combined maneuver (400 updates = 200 s at 2 Hz: slew, translation and the start of
regulation). The variants repeat the measurement for other horizons, iteration counts
and sample counts of the nominal MPC and MPPI designs.

Outputs in results/integrated/phase3c/benchmark/: environment.json, designs.csv,
variants.csv, latencies.json (raw). Wall-clock times of one host; they are not comparable
with times from another host (including the translational-only benchmark of Phase 3C,
which timed different controllers) and they are not real-time guarantees.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import cubesat_sim  # noqa: E402,F401
from cubesat_sim.benchmarking import time_synthesis  # noqa: E402
from cubesat_sim.config import load_scenario  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.integrated.benchmarking import benchmark_controller  # noqa: E402
from phase3c_benchmark import environment  # noqa: E402

OUT = ROOT / "results" / "integrated" / "phase3c" / "benchmark"
SCENARIO = "config/integrated/scenarios/nominal_combined.yaml"
FAMILIES = {"nominal": "config/integrated/control/nominal.yaml",
            "ensemble": "config/integrated/control/ensemble.yaml"}
VARIANTS = {"mpc": {"horizon_s": [5.0, 10.0, 20.0, 30.0, 40.0, 60.0],
                    "iterations": [1, 2, 5, 10, 20, 50]},
            "mppi": {"samples": [32, 64, 128, 256, 512, 1024],
                     "iterations": [1, 2, 4, 8, 16],
                     "horizon_s": [5.0, 10.0, 20.0, 30.0, 40.0]}}
KEYS = ("updates", "median_s", "mean_s", "p95_s", "p99_s", "max_s", "utilization_median",
        "utilization_p99", "utilization_max", "deadline_exceeded_fraction")


def measure(scenario, name, settings, updates, raw, label):
    build = lambda: build_controller(name, scenario.nominal_plant, scenario.reference,
                                     settings, seed=0)
    build()
    synthesis = time_synthesis(build)
    result = benchmark_controller(scenario, build(), n_updates=updates)
    raw[label] = result["latencies_s"]
    row = {"synthesis_s": synthesis["median_s"], "first_call_s": result["first_call_s"],
           "cold_update_s": result["cold_update_s"], "compile_s": result["compile_s"]}
    row.update({key: result["warm"][key] for key in KEYS})
    return row


def write(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    updates = 20 if args.quick else 400
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    env["scenario"], env["updates"] = SCENARIO, updates
    scenario = load_scenario(ROOT / SCENARIO)
    families = {label: yaml.safe_load((ROOT / path).read_text())["controllers"]
                for label, path in FAMILIES.items()}
    raw, designs, variants = {}, [], []
    for family, controllers in families.items():
        for name in ("pid", "lqr", "mpc", "mppi"):
            row = measure(scenario, name, controllers[name], updates, raw, f"{family}/{name}")
            designs.append({"family": family, "controller": name, **row})
            print(f"{family}/{name}: median {row['median_s'] * 1e3:.3f} ms, p99 "
                  f"{row['p99_s'] * 1e3:.3f} ms, max {row['max_s'] * 1e3:.3f} ms", flush=True)
    write(out / "designs.csv", designs)
    for name, factors in VARIANTS.items():
        for factor, values in factors.items():
            for value in (values[:2] if args.quick else values):
                settings = {**families["nominal"][name], factor: value}
                row = measure(scenario, name, settings, updates, raw,
                              f"nominal/{name}/{factor}={value}")
                variants.append({"controller": name, "factor": factor, "value": value, **row})
                print(f"{name} {factor}={value}: median {row['median_s'] * 1e3:.3f} ms",
                      flush=True)
    write(out / "variants.csv", variants)
    (out / "latencies.json").write_text(json.dumps(raw))
    (out / "environment.json").write_text(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()
