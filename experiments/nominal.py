"""Nominal controller comparison: simulate, measure, benchmark, tabulate and plot.

Usage:
    python experiments/nominal.py                       # both nominal scenarios
    python experiments/nominal.py config/scenarios/nominal_matched.yaml
    python experiments/nominal.py --no-benchmark --mppi-seeds 0

For each scenario this writes, under the scenario's output folder:
    <controller>/run.npz, meta.json     standardized result (results.py)
    metrics.json                        metrics, tuning objective, MPPI seed statistics
    benchmark.json                      synthesis time and update latency (this host)
    metrics_table.md, metrics_table.csv comparison tables
    figures/*.pdf, *.png                report figures (viz.py)
The controllers are the fixed designs of the scenario's control file; nothing is tuned.
"""
import argparse
import csv
import dataclasses
import json
import platform
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import load_scenario, result_metrics, simulate, viz  # noqa: E402
from cubesat_sim.benchmarking import benchmark_controller, time_synthesis  # noqa: E402
from cubesat_sim.results import to_jsonable  # noqa: E402
from cubesat_sim.tuning import check_objective, objective_terms  # noqa: E402

DEFAULT_SCENARIOS = ["config/scenarios/nominal_matched.yaml",
                     "config/scenarios/nominal_multirate.yaml"]
TABLE = (  # (metric key, column title, scale, format)
    ("settling_time_s", "Settling time [s]", 1.0, ".2f"),
    ("overshoot_fraction", "Overshoot [%]", 100.0, ".2f"),
    ("ss_rms_error_m", "SS RMS error [mm]", 1e3, ".3f"),
    ("ss_mean_error_m", "SS mean error [mm]", 1e3, ".3f"),
    ("ss_rms_velocity_m_s", "SS RMS velocity [mm/s]", 1e3, ".4f"),
    ("final_position_error_m", "Final error [mm]", 1e3, ".3f"),
    ("rise_time_s", "Rise time [s]", 1.0, ".2f"),
    ("peak_abs_error_m", "Peak |error| [m]", 1.0, ".3f"),
    ("peak_speed_m_s", "Peak speed [mm/s]", 1e3, ".2f"),
    ("iae_m_s", "IAE [m s]", 1.0, ".2f"),
    ("ise_m2_s", "ISE [m^2 s]", 1.0, ".2f"),
    ("impulse_N_s", "Impulse [N s]", 1.0, ".3f"),
    ("control_energy_N2_s", "Control energy [N^2 s]", 1.0, ".4f"),
    ("control_variation_N", "Thrust variation [N]", 1.0, ".3f"),
    ("time_sat_upper_s", "Time at D=1 [s]", 1.0, ".2f"),
    ("time_sat_lower_s", "Time at D=0 [s]", 1.0, ".2f"),
    ("controller_evaluations", "Controller updates", 1, "d"),
)


def cell(value, scale, fmt):
    if isinstance(value, float) and not np.isfinite(value):
        return "n/a"
    return format(value * scale, fmt)


def write_tables(out_dir, scenario, metrics, objective, benchmarks, mppi_stats):
    names = list(metrics)
    rows = [[title] + [cell(metrics[n][key], scale, fmt) for n in names]
            for key, title, scale, fmt in TABLE]
    rows.append(["Update interval [s]"] + [f"{scenario.controllers[n]['update_interval_s']:g}"
                                           for n in names])
    rows.append(["Tuning objective J"] + [f"{objective[n]['J']:.3f}" if objective[n]["J"]
                                          is not None else objective[n]["status"] for n in names])
    if benchmarks:
        for key, title, scale in (("median_s", "Update latency, median [ms]", 1e3),
                                  ("p95_s", "Update latency, 95th pct [ms]", 1e3),
                                  ("max_s", "Update latency, max [ms]", 1e3),
                                  ("worst_case_load", "Worst latency / T_c [%]", 100.0)):
            rows.append([title] + [f"{benchmarks[n]['warm'][key] * scale:.4f}" for n in names])
        rows.append(["Cold-start update [ms]"] + [f"{benchmarks[n]['cold_update_s'] * 1e3:.3f}"
                                                  for n in names])
        rows.append(["First call incl. JIT [s]"] + [f"{benchmarks[n]['first_call_s']:.3f}"
                                                    for n in names])
        rows.append(["Synthesis time, median [ms]"]
                    + [f"{benchmarks[n]['synthesis']['median_s'] * 1e3:.3f}" for n in names])
        rows.append(["Whole simulation, compiled [s]"]
                    + [f"{benchmarks[n]['simulation_warm_s']:.4f}" for n in names])
    header = ["Metric"] + [n.upper() for n in names]
    with open(out_dir / "metrics_table.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    lines = [f"# Nominal comparison: {scenario.name}", "",
             f"Scenario: {scenario.raw.get('description', '')}. "
             f"Settling band: +/-{1e3 * scenario.metrics['position_tolerance_m']:g} mm and "
             f"+/-{1e3 * scenario.metrics['velocity_tolerance_m_s']:g} mm/s, held for at least "
             f"{scenario.metrics['settle_hold_s']:g} s. Steady-state window: last "
             f"{scenario.metrics['steady_window_s']:g} s. `n/a`: not defined (for the "
             "settling time: the run did not settle).", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    if benchmarks:
        lines += ["", f"Timing host: {platform.platform()}, {platform.processor() or platform.machine()}, "
                      "CPU, float64. Latencies are per controller update, measured one compiled "
                      "update at a time along the closed-loop trajectory (benchmarking.py)."]
    if mppi_stats:
        s = mppi_stats
        lines += ["", f"## MPPI over {len(s['seeds'])} controller seeds", "",
                  "| Metric | mean | std | min | max |", "|---|---|---|---|---|"]
        for key, title, scale, fmt in TABLE[:5] + TABLE[13:14]:
            v = np.array([m[key] for m in s["metrics"]], dtype=float) * scale
            if np.all(np.isnan(v)):
                lines.append(f"| {title} | n/a | n/a | n/a | n/a |")
                continue
            lines.append(f"| {title} | {np.nanmean(v):{fmt}} | {np.nanstd(v):{fmt}} | "
                         f"{np.nanmin(v):{fmt}} | {np.nanmax(v):{fmt}} |")
        lines.append(f"\nSettled in {s['settled']} of {len(s['seeds'])} runs.")
    (out_dir / "metrics_table.md").write_text("\n".join(lines) + "\n")


def run_scenario(path, benchmark=True, mppi_seeds=10, n_updates=300):
    scenario = load_scenario(path)
    out_dir = ROOT / scenario.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    objective_cfg = check_objective(yaml.safe_load((ROOT / "config/tuning/objective.yaml")
                                                   .read_text()))
    results, metrics, objective, benchmarks = {}, {}, {}, {}
    for name in scenario.controllers:
        controller = scenario.controller(name)
        result = simulate(scenario, controller, time_warm_run=True)
        result.save(out_dir / name)
        results[name], metrics[name] = result, result_metrics(result)
        feasible, status, terms = objective_terms(metrics[name], objective_cfg)
        objective[name] = {"feasible": feasible, "status": status, "terms": terms,
                           "J": sum(terms.values()) if feasible else None}
        if benchmark:
            b = benchmark_controller(scenario, controller, n_updates=n_updates)
            b["synthesis"] = time_synthesis(lambda: scenario.controller(name))
            b["simulation_warm_s"] = result.meta["timing"]["warm_run_s"]
            b["simulation_first_call_s"] = result.meta["timing"]["first_call_s"]
            benchmarks[name] = b
        m = metrics[name]
        print(f"{scenario.name:18s} {name:5s} J={objective[name]['J']:.3f} "
              f"settle={m['settling_time_s']:.1f}s overshoot={100 * m['overshoot_fraction']:.2f}% "
              f"ss_rms={1e3 * m['ss_rms_error_m']:.2f}mm")

    mppi_stats = None
    if "mppi" in scenario.controllers and mppi_seeds:
        seeds = list(range(1000, 1000 + mppi_seeds))
        runs = []
        for seed in seeds:
            variant = dataclasses.replace(scenario, seeds={**scenario.seeds, "controller": seed})
            runs.append(result_metrics(simulate(variant, variant.controller("mppi"))))
        mppi_stats = {"seeds": seeds, "metrics": runs,
                      "settled": int(sum(m["settled"] for m in runs))}

    (out_dir / "metrics.json").write_text(json.dumps(to_jsonable(
        {"scenario": scenario.name, "metrics_settings": scenario.metrics, "metrics": metrics,
         "tuning_objective": objective, "mppi_seed_runs": mppi_stats}), indent=1))
    if benchmark:
        (out_dir / "benchmark.json").write_text(json.dumps(to_jsonable(
            {"host": {"platform": platform.platform(), "machine": platform.machine(),
                      "python": platform.python_version()}, "controllers": benchmarks}), indent=1))
    write_tables(out_dir, scenario, metrics, objective, benchmarks, mppi_stats)

    figures = out_dir / "figures"
    scales = objective_cfg["scales"]
    viz.save(viz.plot_response(results, scenario.metrics), figures / "response")
    viz.save(viz.plot_response(results, scenario.metrics, width="single", t_max=120.0),
             figures / "response_single_column")
    viz.save(viz.plot_actuation(results), figures / "actuation")
    viz.save(viz.plot_steady_state(results, scenario.metrics), figures / "steady_state")
    viz.save(viz.plot_metrics(metrics, objectives=scales), figures / "metrics")
    if benchmark:
        viz.save(viz.plot_computation(benchmarks), figures / "computation")
        viz.save(viz.plot_tradeoff(
            {n: (1e3 * benchmarks[n]["warm"]["median_s"], objective[n]["J"])
             for n in benchmarks if objective[n]["J"] is not None},
            "Median update latency (ms)", "Tuning objective $J$"), figures / "cost_vs_performance")
    print(f"{scenario.name}: results, tables and figures in {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", default=DEFAULT_SCENARIOS)
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--mppi-seeds", type=int, default=10,
                        help="extra MPPI runs with other controller seeds (0 to skip)")
    args = parser.parse_args()
    for path in args.scenarios:
        run_scenario(path, benchmark=not args.no_benchmark, mppi_seeds=args.mppi_seeds)


if __name__ == "__main__":
    main()
