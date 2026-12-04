"""Was the Phase 1 MPPI sampling configuration sufficient? (Phase 2A, Section 4.)

Usage:  python experiments/mppi_sampling_check.py

Runs the Phase 1 MPPI design (config/control/matched.yaml) on the nominal scenario with
one sampling setting changed at a time and reports the steady-state error. The exact
optimizer of the same cost would rest 9.96 mm short of the reference
(results/investigations/nominal_matched/report.md, Section 3); the distance from that
value measures how far the sampling optimizer is from the optimum of its own cost.
Writes results/phase2a/mppi_sampling_check.md and .json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import load_scenario, result_metrics, simulate  # noqa: E402

VARIANTS = [
    ("Phase 1 design", {}),
    ("noise_knots = 8", {"noise_knots": 8}),
    ("noise_knots = 16", {"noise_knots": 16}),
    ("noise_knots = N (independent)", {"noise_knots": None}),
    ("iterations = 16", {"iterations": 16}),
    ("iterations = 32", {"iterations": 32}),
    ("samples = 1024", {"samples": 1024}),
    ("samples = 128", {"samples": 128}),
    ("final_sigma_fraction = 0.3", {"final_sigma_fraction": 0.3}),
    ("final_sigma_fraction = 1 (no annealing)", {"final_sigma_fraction": 1.0}),
    ("temperature x 10", {"temperature": 0.0507}),
    ("temperature x 100", {"temperature": 0.507}),
    ("noise_sigma = 0.3", {"noise_sigma": 0.3}),
    ("noise_knots = 16, iterations = 16", {"noise_knots": 16, "iterations": 16}),
    ("noise_knots = N, iterations = 16", {"noise_knots": None, "iterations": 16}),
]


def main():
    scenario = load_scenario("config/scenarios/nominal_matched.yaml")
    rows = []
    for label, overrides in VARIANTS:
        start = time.perf_counter()
        m = result_metrics(simulate(scenario, scenario.controller("mppi", **overrides)))
        rows.append({"variant": label, "overrides": overrides,
                     "ss_mean_error_mm": 1e3 * m["ss_mean_error_m"],
                     "ss_rms_velocity_mm_s": 1e3 * m["ss_rms_velocity_m_s"],
                     "settling_time_s": m["settling_time_s"],
                     "overshoot_percent": 100 * m["overshoot_fraction"],
                     "control_variation_N": m["control_variation_N"],
                     "wall_s": time.perf_counter() - start})
        print(rows[-1], flush=True)
    out = ROOT / "results/phase2a"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mppi_sampling_check.json").write_text(json.dumps(rows, indent=1))
    lines = ["# MPPI sampling check (Phase 1 design, nominal scenario, seed 0)", "",
             "Exact optimizer of the same cost: 9.96 mm steady-state error.", "",
             "| variant | SS mean error [mm] | SS RMS velocity [mm/s] | settling [s] | "
             "overshoot [%] | thrust variation [N] | run time incl. compilation [s] |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        settle = "n/a" if r["settling_time_s"] != r["settling_time_s"] else f"{r['settling_time_s']:.1f}"
        lines.append(f"| {r['variant']} | {r['ss_mean_error_mm']:.2f} | "
                     f"{r['ss_rms_velocity_mm_s']:.3f} | {settle} | "
                     f"{r['overshoot_percent']:.1f} | {r['control_variation_N']:.3f} | "
                     f"{r['wall_s']:.1f} |")
    (out / "mppi_sampling_check.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
