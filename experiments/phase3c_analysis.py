"""Tables and figures of Phase 3C from the saved datasets (results/phase3c/<name>).

    python experiments/phase3c_analysis.py [--only bench interval horizon iterations
                                                   samples mppi tradeoff outcomes figures]

Nothing is simulated in closed loop. The script evaluates (a) eigenvalues of the sampled
loops, (b) the exact optimum of the MPC and MPPI problems at stored states
(mpc.reference_solution) for the optimality gap, the structural offset and the predicted
trajectories. Timing comes from results/phase3c/benchmark only.
Outputs: results/phase3c/report/{tables,figures}/ and numbers.json (every number quoted
in docs/phase3c_results.md). Methodology: docs/phase3c_methodology.md.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import phase3a_analysis as a3  # noqa: E402  (helpers: tables, figures)
from cubesat_sim import analysis as an  # noqa: E402
from cubesat_sim import stats, tuning  # noqa: E402
from cubesat_sim.config import load_controllers, scenario_from_dict  # noqa: E402
from cubesat_sim.controllers import build_controller, mpc, mppi  # noqa: E402
from cubesat_sim.controllers import horizon as hz  # noqa: E402
from cubesat_sim.viz import STYLE, WIDTH_IN, ieee_style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

BASE = ROOT / "results/phase3c"
a3.BASE = BASE
a3.OUT = BASE / "report"
a3.FORMATS = ["pdf", "svg", "png"]
CONTROLLERS, FAMILIES = a3.CONTROLLERS, a3.FAMILIES
FAMILY_FILES = {"nominal": "config/control/matched.yaml",
                "ensemble": "config/control/ensemble_matched.yaml",
                "multirate": "config/control/multirate.yaml"}
FIXED_FILES = {"nominal": "config/control/phase3c/lqr_fixed_gain_nominal.yaml",
               "ensemble": "config/control/phase3c/lqr_fixed_gain_ensemble.yaml"}
M_NOM, F_MAX, DT = 11.0, 0.1, 0.05
NUMBERS = {}
num, pick, load, write_table, savefig = a3.num, a3.pick, a3.load, a3.write_table, a3.savefig
DASH = (0, (3, 2))
INK, MUTED, GRID = "#222222", "#777777", "#d9d9d9"
METRICS = ("J", "overshoot_fraction", "overshoot_m", "settling_time_s", "ss_mean_error_m",
           "ss_rms_error_m", "ss_std_error_m", "ss_rms_velocity_m_s", "iae_m_s",
           "control_variation_N", "control_energy_N2_s", "impulse_N_s",
           "peak_forward_speed_m_s", "sat_lower_fraction", "sat_upper_fraction",
           "w0_mean_error_m", "w0_rms_error_m", "w0_std_error_m", "w0_thrust_std_N",
           "w0_command_std_N", "w0_thrust_variation_N_per_s", "w0_thrust_lag1_autocorrelation",
           "w0_thrust_nyquist_fraction", "w0_sat_lower_fraction", "w0_sat_upper_fraction",
           "w0_in_band_fraction", "ev_onset_peak_deviation_m", "ev_end_recovery_time_s",
           "opt_iterations_mean", "opt_iterations_first", "opt_cost_ss_mean",
           "opt_cost_decrease_mean", "opt_grad_norm_median", "opt_grad_norm_ss_median",
           "opt_nonfinite_fraction", "opt_cost_increase_fraction", "opt_ess_mean",
           "opt_ess_ss_mean", "opt_ess_min")
OUTCOME_COLUMNS = [("attempted", "Runs"), ("invalid", "Invalid"), ("left_bounds", "Left bounds"),
                   ("bounded_not_settled", "Not settled"),
                   ("settled_not_objectives", "Settled, obj. not met"),
                   ("objectives_met", "Obj. met"), ("J__n", "$J$ defined (units)")]
_CACHE = {}


# --- helpers ----------------------------------------------------------------------------

def objective():
    if "objective" not in _CACHE:
        _CACHE["objective"] = tuning.check_ensemble_objective(
            yaml.safe_load((ROOT / "config/tuning/ensemble_objective.yaml").read_text()))
    return _CACHE["objective"]


def prepared(name):
    """Dataset with the Phase 2A per-run objective J added to every row (historical
    definition, tuning.scenario_objective: defined for a finite run that respects the
    actuator limits and does not diverge; an unsettled run carries the unsettled penalty)."""
    if name in _CACHE:
        return _CACHE[name]
    data = load(name)
    if data is None:
        return None
    scenarios = {}
    for c in data["conditions"]:
        # The objective's reference scales use the scenario's constant force; a pulse
        # (Experiments P and Q; zero in their other scenarios) is not part of the scales.
        definition = json.loads(json.dumps(c["scenario"]))
        definition["disturbance"]["components"] = [
            k for k in definition["disturbance"]["components"] if k["type"] == "constant"]
        scenarios[c["id"]] = scenario_from_dict(definition)
    for row in data["rows"]:
        metrics = {k: (math.nan if v is None else v) for k, v in row.items()}
        try:
            feasible, status, terms = tuning.scenario_objective(
                metrics, scenarios[row["condition"]], objective())
        except (ValueError, KeyError, TypeError) as exc:
            feasible, status, terms = False, f"not evaluated: {exc}", {}
        row["J"] = sum(terms.values()) if feasible else math.nan
        row["J_status"] = status
        row["dataset"] = name
    data["scenarios"] = scenarios
    _CACHE[name] = data
    return data


def summarize(rows, keys, metrics=METRICS):
    """One row per (controller, family, *keys). Failure-aware counts of the runs, then for
    each metric the mean over the environment units (controller seeds averaged within a
    unit first) that have a defined value, with `__n` (units with a value), `__sd`
    (standard deviation across units; for a single unit, across its controller seeds) and
    `__lo`, `__hi` (smallest and largest unit value, or seed value for a single unit)."""
    out = []
    by = ("controller", "family", *keys)
    for key, members in stats.groups(rows, by).items():
        record = dict(zip(by, key))
        counts = stats.outcome_summary(members, "J")
        record.update({k: v for k, v in counts.items() if not isinstance(v, dict)})
        record["J_undefined"] = counts["attempted"] - counts["metric_defined"]
        units = stats.aggregate_replications(
            members, [m for m in metrics if any(m in r for r in members)],
            unit=("controller", "family", "condition", "replicate"))
        record["units"] = len(units)
        record["seeds_per_unit"] = len(members) / max(len(units), 1)
        for metric in metrics:
            if not any(metric in r for r in members):
                continue
            values = np.asarray([num(u.get(metric)) for u in units], dtype=float)
            values = values[np.isfinite(values)]
            record[f"{metric}__n"] = int(values.size)
            record[metric] = float(np.mean(values)) if values.size else math.nan
            if len(units) == 1:
                seeds = np.asarray([num(m.get(metric)) for m in members], dtype=float)
                seeds = seeds[np.isfinite(seeds)]
                spread = seeds
            else:
                spread = values
            record[f"{metric}__sd"] = float(np.std(spread, ddof=1)) if spread.size > 1 else 0.0
            record[f"{metric}__lo"] = float(np.min(spread)) if spread.size else math.nan
            record[f"{metric}__hi"] = float(np.max(spread)) if spread.size else math.nan
        out.append(record)
    return out


def settings_of(family):
    return load_controllers(ROOT / FAMILY_FILES[family])


def scenario():
    if "scenario" not in _CACHE:
        from cubesat_sim.config import load_scenario
        _CACHE["scenario"] = load_scenario(ROOT / "config/scenarios/nominal_matched.yaml")
    return _CACHE["scenario"]


def controller_of(family, name, **changes):
    key = ("controller", family, name, tuple(sorted(changes.items())))
    if key not in _CACHE:
        sc = scenario()
        _CACHE[key] = build_controller(name, sc.nominal_plant, sc.reference,
                                       dict(settings_of(family)[name], **changes))
    return _CACHE[key]


def pd_gains(family):
    """{loop: (K_p, K_v, K_i)} of the 2 Hz PID and LQR designs."""
    pid = controller_of(family, "pid").design
    K = controller_of(family, "lqr").design["K"]
    return {"pid": (pid["Kp_N_per_m"], pid["Kd_N_s_per_m"], pid["Ki_N_per_m_s"]),
            "lqr": (K[0], K[1], 0.0)}


def loop_matrix(kind, family, T, mass):
    """Discrete loop matrix of a PID ("pid"), fixed-gain LQR ("lqr_fixed") or
    frequency-adjusted LQR ("lqr") at update interval T and true mass `mass`."""
    g = pd_gains(family)
    if kind == "pid":
        Kp, Kd, Ki = g["pid"]
        return an.pid_closed_loop(mass, Kp, Ki, Kd, T)[0]
    if kind == "lqr_fixed":
        return an.lqr_closed_loop(mass, g["lqr"][:2], T)[0]
    design = controller_of(family, "lqr").design
    return an.lqr_closed_loop(mass, an.lqr_gain(M_NOM, T, design["Q"], design["R"]), T)[0]


def velocity_gain(kind, family, T):
    g = pd_gains(family)
    if kind == "pid":
        return g["pid"][1]
    if kind == "lqr_fixed":
        return g["lqr"][1]
    design = controller_of(family, "lqr").design
    return an.lqr_gain(M_NOM, T, design["Q"], design["R"])[1]


def trajectory(data, run_id):
    return a3.trajectory(data, run_id)


def update_sequence(arr):
    """(t, u) of the command at the controller updates of a stored trajectory."""
    stride = int(arr["stride"]) if "stride" in arr else 1
    t_update = np.asarray(arr["t_update"], dtype=float)
    index = np.rint(t_update / (DT * stride)).astype(int)
    exact = np.isclose(index * DT * stride, t_update)
    index = index[exact & (index < arr["u_cmd"].size)]
    return t_update[: index.size], np.asarray(arr["u_cmd"], dtype=float)[index]


def fmt_outcome(record):
    return (f"{record['objectives_met']}/{record['attempted']}")


def style_of(controller, family):
    s = dict(STYLE[controller])
    s.pop("label")
    s["linestyle"] = "-" if family == "nominal" else DASH
    s["markerfacecolor"] = s["color"] if family == "nominal" else "white"
    return s


def family_legend(ax, controllers=CONTROLLERS, **kw):
    handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"], markersize=3,
                      linewidth=0.9, label=STYLE[c]["label"]) for c in controllers]
    handles += [Line2D([], [], color=INK, linewidth=0.9, linestyle="-", label="nominal"),
                Line2D([], [], color=INK, linewidth=0.9, linestyle=DASH, label="ensemble")]
    ax.legend(handles=handles, fontsize=5.5, handlelength=2.2, **kw)


def lines(ax, table, x, y, scale=1.0, controllers=CONTROLLERS, where=None, band=False):
    for family in FAMILIES:
        for controller in controllers:
            rows = sorted(pick(table, controller=controller, family=family, **(where or {})),
                          key=lambda r: r[x])
            rows = [r for r in rows if math.isfinite(num(r.get(y)))]
            if not rows:
                continue
            s = style_of(controller, family)
            xs = [r[x] for r in rows]
            ax.plot(xs, [r[y] * scale for r in rows], linewidth=0.9, markersize=2.6, **s)
            if band and f"{y}__lo" in rows[0]:
                ax.fill_between(xs, [r[f"{y}__lo"] * scale for r in rows],
                                [r[f"{y}__hi"] * scale for r in rows], color=s["color"],
                                alpha=0.15, linewidth=0)


def log_ticks(ax, axis, ticks):
    """Plain tick labels at the given values of a logarithmic axis, no minor labels."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks, [f"{t:g}" for t in ticks])
    target.set_minor_formatter(NullFormatter())


def wide_title(ax, text):
    """Left title wider than its axes: kept out of the layout so it does not squeeze the panel."""
    ax.set_title(" ", fontsize=7)
    ax.text(0.0, 1.03, text, transform=ax.transAxes, fontsize=7, ha="left",
            va="bottom").set_in_layout(False)


def panel(ax, label, title):
    ax.set_title(f"({label}) {title}", fontsize=7, loc="left")
    ax.grid(True, color=GRID, linewidth=0.4)
    ax.tick_params(labelsize=6)


# --- Experiment N: timing ----------------------------------------------------------------

def read_csv(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                row[key] = {"True": True, "False": False}.get(value, value)
    return rows


def bench_folder(name="benchmark"):
    folder = BASE / name
    if not (folder / "designs.csv").is_file():
        return None
    return {"designs": read_csv(folder / "designs.csv"),
            "variants": read_csv(folder / "variants.csv") if (folder / "variants.csv").is_file()
            else [],
            "environment": json.loads((folder / "environment.json").read_text()),
            "raw": json.loads((folder / "latencies.json").read_text())}


def steps_of(row):
    """Size coordinate of a variant for the scaling fit."""
    return {"update_interval_s": row.get("horizon_steps") or 1.0 / row["level"],
            "horizon_s": row.get("horizon_steps"), "iterations": row["level"],
            "samples": row["level"]}[row["setting"]]


def bench():
    data = bench_folder()
    if data is None:
        print("  (no benchmark, skipped)")
        return
    env = data["environment"]
    NUMBERS["environment"] = {k: env.get(k) for k in (
        "cpu", "machine", "logical_cpus", "physical_cpus", "memory_bytes", "os", "python", "jax",
        "jaxlib", "numpy", "scipy", "optax", "backend", "devices", "accelerator",
        "float_precision", "threads", "thread_note", "processes", "timer", "load_average_start",
        "load_average_end", "date")}
    overall = [r for r in data["designs"] if str(r["phase"]).startswith("all")]
    columns = [("family", "Family"), ("controller", "Controller"), ("update_interval_s", "$T_c$ (s)"),
               ("synthesis_ms", "Synthesis (ms)"), ("compile_ms", "Compile (ms)"),
               ("cold_update_ms", "Cold update (ms)"), ("updates", "Updates"),
               ("mean_ms", "Mean (ms)"), ("median_ms", "Median (ms)"), ("std_ms", "Std (ms)"),
               ("p95_ms", "p95 (ms)"), ("p99_ms", "p99 (ms)"), ("max_ms", "Max (ms)"),
               ("utilization_median", "$U$ median"), ("utilization_p95", "$U$ p95"),
               ("utilization_p99", "$U$ p99"), ("utilization_max", "$U$ max"),
               ("deadline_exceeded_fraction", "Share $>T_c$"),
               ("simulation_updates", "Sim. updates"), ("simulation_first_s", "Sim. first (s)"),
               ("simulation_second_s", "Sim. second (s)"),
               ("simulation_ms_per_update", "Sim. per update (ms)")]
    formats = {k: ".4g" for k, _ in columns[3:]}
    write_table("N_designs", overall, columns, formats,
                "Timing of the frozen designs on the benchmark host.")
    phases = [r for r in data["designs"] if not str(r["phase"]).startswith("all")]
    write_table("N_phases", phases, [("family", "Family"), ("controller", "Controller"),
                                     ("phase", "Phase"), ("updates", "Updates"),
                                     ("median_ms", "Median (ms)"), ("p95_ms", "p95 (ms)"),
                                     ("p99_ms", "p99 (ms)"), ("max_ms", "Max (ms)"),
                                     ("utilization_p99", "$U$ p99")],
                {k: ".4g" for k in ("median_ms", "p95_ms", "p99_ms", "max_ms", "utilization_p99")},
                "Warm latency by loop phase.")
    ok = [r for r in data["variants"] if r["status"] == "ok"]
    for r in ok:
        r["size"] = steps_of(r)
        r["cpu_per_second"] = r["median_ms"] / 1e3 / r["update_interval_s"]
    write_table("N_variants", data["variants"],
                [("family", "Family"), ("controller", "Controller"), ("setting", "Setting"),
                 ("level", "Level"), ("status", "Status"), ("update_interval_s", "$T_c$ (s)"),
                 ("horizon_steps", "$N$"), ("updates", "Updates"), ("median_ms", "Median (ms)"),
                 ("p95_ms", "p95 (ms)"), ("p99_ms", "p99 (ms)"), ("max_ms", "Max (ms)"),
                 ("utilization_median", "$U$ median"), ("utilization_p99", "$U$ p99"),
                 ("deadline_exceeded_fraction", "Share $>T_c$"), ("compile_ms", "Compile (ms)")],
                {k: ".4g" for k in ("median_ms", "p95_ms", "p99_ms", "max_ms",
                                    "utilization_median", "utilization_p99",
                                    "deadline_exceeded_fraction", "compile_ms")},
                "Warm latency of the sensitivity variants on the benchmark host.")
    scaling = []
    for (family, controller, setting), members in stats.groups(
            ok, ("family", "controller", "setting")).items():
        members = sorted(members, key=lambda r: r["size"])
        x = [r["size"] for r in members]
        y = [r["median_ms"] for r in members]
        half = len(x) // 2
        scaling.append({"family": family, "controller": controller, "setting": setting,
                        "size": "horizon steps $N$" if setting in ("update_interval_s", "horizon_s")
                        else setting, "levels": len(x), "smallest": x[0], "largest": x[-1],
                        "median_smallest_ms": y[0], "median_largest_ms": y[-1],
                        "exponent_all": an.scaling_exponent(x, y),
                        "exponent_upper_half": an.scaling_exponent(x[half:], y[half:]),
                        "ratio_largest_smallest": y[-1] / y[0],
                        "size_ratio": x[-1] / x[0]})
    write_table("N_scaling", scaling,
                [("family", "Family"), ("controller", "Controller"), ("setting", "Setting"),
                 ("size", "Size"), ("smallest", "Smallest"), ("largest", "Largest"),
                 ("median_smallest_ms", "Median at smallest (ms)"),
                 ("median_largest_ms", "Median at largest (ms)"),
                 ("exponent_all", "Exponent (all)"),
                 ("exponent_upper_half", "Exponent (upper half)")],
                {k: ".3g" for k in ("median_smallest_ms", "median_largest_ms", "exponent_all",
                                    "exponent_upper_half")},
                "Log-log slope of the median warm latency against the problem size.")
    NUMBERS["bench"] = {
        "designs": {f"{r['family']}/{r['controller']}": {k: r[k] for k, _ in columns[2:]}
                    for r in overall},
        "phases": {f"{r['family']}/{r['controller']}/{r['phase']}":
                   {"median_ms": r["median_ms"], "p99_ms": r["p99_ms"], "updates": r["updates"]}
                   for r in phases},
        "scaling": scaling,
        "rejected_variants": [f"{r['family']} {r['controller']} {r['setting']}={r['level']}: "
                              f"{r['status']}" for r in data["variants"] if r["status"] != "ok"],
        "exceeding": [{k: r[k] for k in ("family", "controller", "setting", "level",
                                         "median_ms", "utilization_median",
                                         "deadline_exceeded_fraction")}
                      for r in ok if r["deadline_exceeded_fraction"] > 0]}
    # Run-to-run agreement on the same host, and a second host reported separately.
    for other, label in (("benchmark_repeat", "repeat"), ("benchmark_host2", "host2"),
                         ("benchmark_host2_repeat", "host2_repeat")):
        second = bench_folder(other)
        if second is None:
            continue
        first = {(r["family"], r["controller"]): r for r in overall}
        rows = []
        for r in second["designs"]:
            if not str(r["phase"]).startswith("all"):
                continue
            a = first[(r["family"], r["controller"])]
            rows.append({"family": r["family"], "controller": r["controller"],
                         "median_ms": r["median_ms"], "p99_ms": r["p99_ms"],
                         "utilization_p99": r["utilization_p99"], "compile_ms": r["compile_ms"],
                         "deadline_exceeded_fraction": r["deadline_exceeded_fraction"],
                         "primary_median_ms": a["median_ms"],
                         "median_ratio": r["median_ms"] / a["median_ms"],
                         "p99_ratio": r["p99_ms"] / a["p99_ms"]})
        write_table(f"N_{label}", rows,
                    [("family", "Family"), ("controller", "Controller"),
                     ("median_ms", "Median (ms)"), ("p99_ms", "p99 (ms)"),
                     ("utilization_p99", "$U$ p99"), ("compile_ms", "Compile (ms)"),
                     ("primary_median_ms", "Primary run median (ms)"),
                     ("median_ratio", "Median ratio")],
                    {k: ".4g" for k in ("median_ms", "p99_ms", "utilization_p99", "compile_ms",
                                        "primary_median_ms", "median_ratio")},
                    f"Timing of the frozen designs: {label}.")
        variants = {(r["family"], r["controller"], r["setting"], r["level"]): r for r in ok}
        ratios = [r["median_ms"] / variants[k]["median_ms"] for r in second["variants"]
                  if r["status"] == "ok"
                  and (k := (r["family"], r["controller"], r["setting"], r["level"])) in variants]
        second_ok = [dict(r, size=steps_of(r)) for r in second["variants"] if r["status"] == "ok"]
        exps = []
        for key, members in stats.groups(second_ok, ("family", "controller", "setting")).items():
            members = sorted(members, key=lambda r: r["size"])
            half = len(members) // 2
            exps.append({"family": key[0], "controller": key[1], "setting": key[2],
                         "exponent_all": an.scaling_exponent([r["size"] for r in members],
                                                             [r["median_ms"] for r in members]),
                         "exponent_upper_half": an.scaling_exponent(
                             [r["size"] for r in members[half:]],
                             [r["median_ms"] for r in members[half:]])})
        order = lambda rows_: [c for c, _ in sorted(  # noqa: E731
            ((r["controller"], r["median_ms"]) for r in rows_), key=lambda z: z[1])]
        NUMBERS[f"bench_{label}"] = {
            "environment": {k: second["environment"].get(k) for k in
                            ("cpu", "machine", "logical_cpus", "os", "python", "jax",
                             "load_average_start", "load_average_end")},
            "designs": rows,
            "median_ratio_range": [min(r["median_ratio"] for r in rows),
                                   max(r["median_ratio"] for r in rows)],
            "variant_median_ratio_quartiles": [float(np.percentile(ratios, q))
                                               for q in (0, 25, 50, 75, 100)] if ratios else None,
            "same_order": {f: order(pick(rows, family=f)) == order(pick(overall, family=f))
                           for f in FAMILY_FILES},
            "scaling": exps,
            "exceeding": [{k: r[k] for k in ("family", "controller", "setting", "level",
                                             "median_ms", "utilization_median",
                                             "deadline_exceeded_fraction")}
                          for r in second["variants"] if r["status"] == "ok"
                          and r["deadline_exceeded_fraction"] > 0]}
    # Agreement of the two sessions on the second host with each other.
    one, two = NUMBERS.get("bench_host2"), NUMBERS.get("bench_host2_repeat")
    if one and two:
        base = {(r["family"], r["controller"]): r for r in one["designs"]}
        med = [r["median_ms"] / base[(r["family"], r["controller"])]["median_ms"]
               for r in two["designs"]]
        p99 = [r["p99_ms"] / base[(r["family"], r["controller"])]["p99_ms"]
               for r in two["designs"]]
        two["ratio_to_first_host2_session"] = {"median": [min(med), max(med)],
                                               "p99": [min(p99), max(p99)]}


# --- Experiment O: update interval -------------------------------------------------------

INTERVAL_COLUMNS = [("controller", "Controller"), ("family", "Family"),
                    ("x_update_interval", "$T_c$ (s)"), ("x_scenario", "Scenario"),
                    *OUTCOME_COLUMNS, ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
                    ("settling_time_s", "Settling (s)"), ("ss_mean_mm", "SS mean error (mm)"),
                    ("ss_rms_mm", "SS RMS error (mm)"),
                    ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                    ("w0_thrust_lag1_autocorrelation", "Lag-1 autocorr."),
                    ("w0_thrust_nyquist_fraction", "Nyquist share"),
                    ("w0_sat_lower_fraction", "At zero thrust"),
                    ("w0_sat_upper_fraction", "At full thrust")]
SWEEP_FORMATS = {"J": ".3f", "overshoot_pct": ".2f", "settling_time_s": ".1f", "ss_mean_mm": ".2f",
                 "ss_rms_mm": ".2f", "w0_thrust_variation_N_per_s": ".2e",
                 "w0_thrust_lag1_autocorrelation": ".2f", "w0_thrust_nyquist_fraction": ".2f",
                 "w0_sat_lower_fraction": ".2f", "w0_sat_upper_fraction": ".2f",
                 "pulse_peak_mm": ".1f", "ev_end_recovery_time_s": ".1f",
                 "opt_iterations_mean": ".1f", "opt_cost_ss_mean": ".3e",
                 "opt_grad_norm_ss_median": ".1e", "opt_ess_ss_mean": ".1f",
                 "opt_ess_mean": ".1f", "ss_mean_sd_mm": ".2f", "offset_structural_mm": ".2f",
                 "gap_transient_median": ".2e", "gap_steady_median": ".2e"}


def derived(table):
    for r in table:
        r["overshoot_pct"] = 100.0 * num(r.get("overshoot_fraction"))
        r["ss_mean_mm"] = 1e3 * num(r.get("ss_mean_error_m"))
        r["ss_mean_sd_mm"] = 1e3 * num(r.get("ss_mean_error_m__sd"))
        r["ss_rms_mm"] = 1e3 * num(r.get("ss_rms_error_m"))
        r["w0_mean_mm"] = 1e3 * num(r.get("w0_mean_error_m"))
        r["w0_rms_mm"] = 1e3 * num(r.get("w0_rms_error_m"))
        r["pulse_peak_mm"] = 1e3 * num(r.get("ev_onset_peak_deviation_m"))
    return table


ALTERNATION = {"lag1_below": -0.5, "command_std_above_N": 1e-5}


def alternates(row):
    """Period-two command oscillation in 300 to 600 s: lag-one autocorrelation of the
    update sequence below -0.5 with a command standard deviation above 1e-5 N."""
    lag = num(row.get("w0_thrust_lag1_autocorrelation"))
    std = num(row.get("w0_command_std_N"))
    return bool(math.isfinite(lag) and lag < ALTERNATION["lag1_below"]
                and std > ALTERNATION["command_std_above_N"])


def interval():
    o1, o2 = prepared("O1_update_interval"), prepared("O2_update_interval_mppi")
    if o1 is None:
        return
    rows = o1["rows"] + (o2["rows"] if o2 is not None else [])
    table = derived(summarize(rows, ("x_update_interval", "x_scenario")))
    for r in table:
        r["alternates"] = any(alternates(m) for m in pick(
            rows, controller=r["controller"], family=r["family"],
            x_update_interval=r["x_update_interval"], x_scenario=r["x_scenario"]))
    force = {"nominal": -0.01, "weak_force": -0.005, "low_mass": -0.01}
    for r in table:
        T = r["x_update_interval"]
        if r["controller"] in ("mpc", "mppi"):
            # Offset held by the exact optimum of the same cost at this interval.
            key = ("interval offset", r["family"], r["controller"], T, force[r["x_scenario"]])
            if key not in _CACHE:
                _CACHE[key] = 1e3 * an.receding_horizon_offset(
                    controller_of(r["family"], r["controller"], update_interval_s=T),
                    force[r["x_scenario"]])
            r["offset_structural_mm"] = _CACHE[key]
            r["horizon_steps"] = controller_of(r["family"], r["controller"],
                                               update_interval_s=T).design["horizon_steps"]
        elif r["controller"] == "lqr":
            design = controller_of(r["family"], "lqr").design
            kp, kv = an.lqr_gain(M_NOM, T, design["Q"], design["R"])
            r["offset_structural_mm"] = -1e3 * force[r["x_scenario"]] / kp
            r["K_p"], r["K_v"] = kp, kv
        if r["controller"] == "mpc" and r["x_scenario"] == "nominal":
            row = pick(o1["rows"], controller="mpc", family=r["family"],
                       x_update_interval=T, x_scenario="nominal")[0]
            gap = optimality_gap(o1, row, every=max(1, int(round(600.0 / T)) // 40))
            if gap is not None:
                r.update(gap_summary(gap))
    table.sort(key=lambda r: (r["x_scenario"], CONTROLLERS.index(r["controller"]), r["family"],
                              r["x_update_interval"]))
    write_table("O_update_interval", table, INTERVAL_COLUMNS + [
        ("alternates", "Alternates"), ("offset_structural_mm", "Offset of the law (mm)"),
        ("horizon_steps", "$N$"), ("opt_iterations_mean", "Iterations"),
        ("opt_grad_norm_ss_median", "SS gradient norm"),
        ("gap_transient_median", "Gap, transient (median)"),
        ("gap_steady_median", "Gap, steady (median)"), ("opt_ess_ss_mean", "SS ESS")],
                SWEEP_FORMATS, "Update interval, noise-free scenarios (frequency-adjusted "
                "implementation).")
    _CACHE["O_table"] = table
    base = {(r["controller"], r["family"], r["x_scenario"]): r
            for r in pick(table, x_update_interval=0.5)}
    summary = {}
    for r in table:
        b = base[(r["controller"], r["family"], r["x_scenario"])]
        key = f"{r['controller']}/{r['family']}/{r['x_scenario']}"
        summary.setdefault(key, {})[r["x_update_interval"]] = {
            "objectives_met": r["objectives_met"], "attempted": r["attempted"],
            "not_settled": r["bounded_not_settled"], "left_bounds": r["left_bounds"],
            "invalid": r["invalid"], "J": r["J"], "J_ratio_to_2Hz": r["J"] / b["J"],
            "overshoot_pct": r["overshoot_pct"], "settling_time_s": r["settling_time_s"],
            "ss_mean_mm": r["ss_mean_mm"], "ss_rms_mm": r["ss_rms_mm"],
            "thrust_variation_N_per_s": r["w0_thrust_variation_N_per_s"],
            "lag1": r["w0_thrust_lag1_autocorrelation"],
            "nyquist": r["w0_thrust_nyquist_fraction"], "alternates": r["alternates"],
            "sat_lower": r["w0_sat_lower_fraction"], "sat_upper": r["w0_sat_upper_fraction"],
            "settled_not_objectives": r["settled_not_objectives"],
            "offset_structural_mm": r.get("offset_structural_mm"),
            "horizon_steps": r.get("horizon_steps"), "K_p": r.get("K_p"), "K_v": r.get("K_v"),
            "iterations": r.get("opt_iterations_mean"),
            "grad_norm_ss": r.get("opt_grad_norm_ss_median"),
            "gap_transient_median": r.get("gap_transient_median"),
            "gap_steady_median": r.get("gap_steady_median"),
            "gap_steady_max": r.get("gap_steady_max"), "ess_ss": r.get("opt_ess_ss_mean"),
            "ss_mean_sd_mm": r.get("ss_mean_sd_mm"), "J_sd": r.get("J__sd")}
    NUMBERS["interval"] = {"runs": len(rows), "table": summary,
                           "unsupported": ["mppi at 4 s (nominal: 30 s horizon is not a whole "
                                           "number of 4 s steps; ensemble: 5 steps for 8 knots)"]}

    noise = prepared("O5_update_interval_noise")
    if noise is not None:
        tn = derived(summarize(noise["rows"], ("x_update_interval",)))
        tn.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), r["family"],
                               r["x_update_interval"]))
        write_table("O5_update_interval_noise", tn,
                    [("controller", "Controller"), ("family", "Family"),
                     ("x_update_interval", "$T_c$ (s)"), *OUTCOME_COLUMNS, ("J", "$J$"),
                     ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)"),
                     ("w0_mean_mm", "Mean error (mm)"), ("w0_rms_mm", "RMS error (mm)"),
                     ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                     ("w0_thrust_lag1_autocorrelation", "Lag-1 autocorr."),
                     ("w0_sat_lower_fraction", "At zero thrust")],
                    {**SWEEP_FORMATS, "w0_mean_mm": ".2f", "w0_rms_mm": ".2f"},
                    "Update interval with low measurement noise (1 mm, 0.1 mm/s), five "
                    "realizations.")
        _CACHE["O5_table"] = tn
        NUMBERS["interval_noise"] = {
            f"{r['controller']}/{r['family']}/{r['x_update_interval']}":
            {k: r.get(k) for k in ("attempted", "objectives_met", "bounded_not_settled", "J",
                                   "J__n", "overshoot_pct", "settling_time_s", "w0_mean_mm",
                                   "w0_rms_mm", "w0_thrust_variation_N_per_s",
                                   "w0_thrust_lag1_autocorrelation", "w0_sat_lower_fraction")}
            for r in tn}
    multi = prepared("O6_multirate")
    if multi is not None:
        tm = derived(summarize(multi["rows"], ("x_scenario",)))
        write_table("O6_multirate", tm,
                    [("controller", "Controller"), ("x_scenario", "Scenario"), *OUTCOME_COLUMNS,
                     ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
                     ("settling_time_s", "Settling (s)"), ("ss_mean_mm", "SS mean error (mm)"),
                     ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                     ("opt_iterations_mean", "Iterations"), ("opt_ess_mean", "ESS")],
                    SWEEP_FORMATS, "Multirate designs (PID, LQR 20 Hz; MPC 1 Hz; MPPI 2 Hz).")
        NUMBERS["multirate"] = {
            f"{r['controller']}/{r['x_scenario']}":
            {k: r.get(k) for k in ("attempted", "objectives_met", "J", "overshoot_pct",
                                   "settling_time_s", "ss_mean_mm",
                                   "w0_thrust_variation_N_per_s")} for r in tm}
    stability()


SUSTAINED = {"command_std_above_N": 1e-5, "late_to_early_std_ratio_above": 0.5}


def oscillation(arr):
    """Post-hoc description of the command sequence of a stored run in 300 to 600 s (added
    after the runs; the recorded criterion is `alternates`):

      sustained       the command standard deviation over 450-600 s is above 1e-5 N and at
                      least half of that over 300-450 s (the oscillation does not decay)
      period_updates  period of the largest periodogram peak, in controller updates
                      (2 = alternation at the Nyquist frequency)
      sign_flip_fraction  share of successive command differences that change sign"""
    t, u = update_sequence(arr)
    early, late = u[(t >= 300.0) & (t < 450.0)], u[t >= 450.0]
    window = u[t >= 300.0]
    x = window - np.mean(window)
    spectrum = np.abs(np.fft.rfft(x)) ** 2
    frequency = np.fft.rfftfreq(x.size)
    peak = int(np.argmax(spectrum[1:])) + 1
    diff = np.diff(window)
    std_early, std_late = float(np.std(early)), float(np.std(late))
    return {"command_std_early_mN": 1e3 * std_early, "command_std_late_mN": 1e3 * std_late,
            "sustained": bool(std_late > SUSTAINED["command_std_above_N"] and std_late
                              > SUSTAINED["late_to_early_std_ratio_above"] * std_early),
            "period_updates": float(1.0 / frequency[peak]) if spectrum[peak] > 0 else math.nan,
            "sign_flip_fraction": float(np.mean(diff[1:] * diff[:-1] < 0)) if diff.size > 2
            else math.nan}


def stability():
    """Predicted against observed loss of stability on the interval-mass grid."""
    o3, o4 = prepared("O3_stability_map"), prepared("O4_fixed_gain_lqr")
    if o3 is None or o4 is None:
        return
    cells = []
    for data, fixed in ((o3, False), (o4, True)):
        for row in data["rows"]:
            kind = "pid" if row["controller"] == "pid" else ("lqr_fixed" if fixed else "lqr")
            T, ratio = row["x_update_interval"], row["x_mass"]
            mass = ratio * M_NOM
            A = loop_matrix(kind, row["family"], T, mass)
            eig = np.linalg.eigvals(A)
            Kv = velocity_gain(kind, row["family"], T)
            arr = trajectory(data, row["run_id"])
            osc = oscillation(arr) if arr is not None else {}
            cells.append({
                "loop": kind, "family": row["family"], "update_interval_s": T,
                "mass_ratio": ratio, "run_id": row["run_id"], "dataset": row["dataset"],
                "K_v": Kv, "flip_interval_s": 2.0 * mass / Kv,
                "lambda_fast": an.fast_eigenvalue(A),
                "lambda_fast_approx": an.fast_eigenvalue_approx(Kv, T, mass),
                "spectral_radius": float(np.max(np.abs(eig))),
                "predicted_unstable": bool(np.max(np.abs(eig)) > 1.0),
                "outcome": row["outcome"], "objectives_met": bool(row["objectives_met"]),
                "settled": bool(row["settled"]),
                "lag1": num(row.get("w0_thrust_lag1_autocorrelation")),
                "nyquist": num(row.get("w0_thrust_nyquist_fraction")),
                "command_std_mN": 1e3 * num(row.get("w0_command_std_N")),
                "thrust_std_mN": 1e3 * num(row.get("w0_thrust_std_N")),
                "thrust_variation_N_per_s": num(row.get("w0_thrust_variation_N_per_s")),
                "sat_lower": num(row.get("w0_sat_lower_fraction")),
                "sat_upper": num(row.get("w0_sat_upper_fraction")),
                "rms_error_mm": 1e3 * num(row.get("w0_rms_error_m")),
                "mean_error_mm": 1e3 * num(row.get("w0_mean_error_m")),
                "max_error_mm": 1e3 * num(row.get("w0_max_abs_error_m")),
                **osc, "observed_alternation": alternates(row), "J": row["J"]})
    for c in cells:
        c["agree"] = c["predicted_unstable"] == c["observed_alternation"]
        c["agree_sustained"] = c["predicted_unstable"] == c["sustained"]
        # Saturated: the command leaves the thrust range during the oscillation.
        c["saturating"] = bool(c["sat_lower"] + c["sat_upper"] > 0.01)
    cells.sort(key=lambda c: (c["loop"], c["family"], c["mass_ratio"], c["update_interval_s"]))
    write_table("O_stability_map", cells,
                [("loop", "Loop"), ("family", "Family"), ("mass_ratio", "Mass ratio"),
                 ("update_interval_s", "$T_c$ (s)"), ("K_v", "$K_v$"),
                 ("flip_interval_s", "$T^*$ (s)"), ("lambda_fast", "$\\lambda_{fast}$"),
                 ("lambda_fast_approx", "$1-K_vT/m$"), ("spectral_radius", "$\\rho$"),
                 ("predicted_unstable", "Predicted unstable"),
                 ("observed_alternation", "Observed alternation"),
                 ("sustained", "Sustained oscillation"), ("period_updates", "Period (updates)"),
                 ("lag1", "Lag-1"),
                 ("nyquist", "Nyquist share"), ("command_std_mN", "Command std (mN)"),
                 ("sat_lower", "At zero"), ("sat_upper", "At full"),
                 ("rms_error_mm", "RMS error (mm)"), ("max_error_mm", "Max error (mm)"),
                 ("outcome", "Outcome"), ("agree", "Agree (alternation)"),
                 ("agree_sustained", "Agree (sustained)")],
                {"K_v": ".2f", "flip_interval_s": ".3f", "lambda_fast": ".3f",
                 "lambda_fast_approx": ".3f", "spectral_radius": ".3f", "lag1": ".2f",
                 "nyquist": ".2f", "command_std_mN": ".3f", "sat_lower": ".2f", "sat_upper": ".2f",
                 "period_updates": ".1f",
                 "rms_error_mm": ".2f", "max_error_mm": ".2f"},
                "Stability map: prediction of the linear sampled loop against the simulated "
                "command sequence (300 to 600 s).")
    _CACHE["cells"] = cells
    summary = {}
    for (loop, family), members in stats.groups(cells, ("loop", "family")).items():
        unstable = [c for c in members if c["predicted_unstable"]]
        stable = [c for c in members if not c["predicted_unstable"]]
        margins = [abs(c["update_interval_s"] / c["flip_interval_s"] - 1.0) for c in members]
        summary[f"{loop}/{family}"] = {
            "cells": len(members), "predicted_unstable": len(unstable),
            "predicted_unstable_and_alternating": sum(c["observed_alternation"] for c in unstable),
            "predicted_stable_and_alternating": sum(c["observed_alternation"] for c in stable),
            "agree": sum(c["agree"] for c in members),
            "predicted_unstable_and_sustained": sum(c["sustained"] for c in unstable),
            "predicted_stable_and_sustained": sum(c["sustained"] for c in stable),
            "agree_sustained": sum(c["agree_sustained"] for c in members),
            "disagreements_sustained": [
                {k: c[k] for k in ("mass_ratio", "update_interval_s", "flip_interval_s",
                                   "lambda_fast", "lag1", "command_std_early_mN",
                                   "command_std_late_mN", "period_updates", "outcome")}
                for c in members if not c["agree_sustained"]],
            "unstable_period_two": sum(c["sustained"] and abs(c["period_updates"] - 2.0) < 0.05
                                       for c in unstable),
            "unstable_period_two_lambda_range": [
                min((c["lambda_fast"] for c in unstable
                     if c["sustained"] and abs(c["period_updates"] - 2.0) < 0.05), default=math.nan),
                max((c["lambda_fast"] for c in unstable
                     if c["sustained"] and abs(c["period_updates"] - 2.0) < 0.05), default=math.nan)],
            "unstable_longer_period_lambda_range": [
                min((c["lambda_fast"] for c in unstable
                     if c["sustained"] and abs(c["period_updates"] - 2.0) >= 0.05), default=math.nan),
                max((c["lambda_fast"] for c in unstable
                     if c["sustained"] and abs(c["period_updates"] - 2.0) >= 0.05), default=math.nan)],
            "unstable_objectives_met": sum(c["objectives_met"] for c in unstable),
            "unstable_objectives_met_rms_error_mm": [
                min((c["rms_error_mm"] for c in unstable if c["objectives_met"]), default=math.nan),
                max((c["rms_error_mm"] for c in unstable if c["objectives_met"]), default=math.nan)],
            "unstable_objectives_met_command_std_mN": [
                min((c["command_std_mN"] for c in unstable if c["objectives_met"]), default=math.nan),
                max((c["command_std_mN"] for c in unstable if c["objectives_met"]), default=math.nan)],
            "disagreements": [{k: c[k] for k in ("mass_ratio", "update_interval_s",
                                                 "flip_interval_s", "lambda_fast", "lag1",
                                                 "nyquist", "command_std_mN", "outcome",
                                                 "sat_lower", "sat_upper", "rms_error_mm")}
                              for c in members if not c["agree"]],
            "closest_cell_margin": min(margins),
            "unstable_outcomes": {o: sum(c["outcome"] == o for c in unstable)
                                  for o in sorted({c["outcome"] for c in unstable})},
            "stable_outcomes": {o: sum(c["outcome"] == o for c in stable)
                                for o in sorted({c["outcome"] for c in stable})},
            "unstable_saturating": sum(c["saturating"] for c in unstable),
            "unstable_max_error_mm": [min((c["max_error_mm"] for c in unstable), default=math.nan),
                                      max((c["max_error_mm"] for c in unstable), default=math.nan)],
            "unstable_rms_error_mm": [min((c["rms_error_mm"] for c in unstable), default=math.nan),
                                      max((c["rms_error_mm"] for c in unstable), default=math.nan)],
            "unstable_lag1": [min((c["lag1"] for c in unstable), default=math.nan),
                              max((c["lag1"] for c in unstable), default=math.nan)],
            "stable_lag1": [float(np.nanmin([c["lag1"] for c in stable])) if stable else math.nan,
                            float(np.nanmax([c["lag1"] for c in stable])) if stable else math.nan],
            "approx_error_at_cells": float(np.max([abs(c["lambda_fast"] - c["lambda_fast_approx"])
                                                   for c in members if c["lambda_fast"] < 0.5]
                                                  or [math.nan]))}
    # Predicted flip interval of each loop at the nominal mass, exact and first order.
    flips = {}
    for family in FAMILIES:
        for kind in ("pid", "lqr_fixed"):
            Kv = velocity_gain(kind, family, 0.5)
            found = an.flip_interval(lambda T: loop_matrix(kind, family, T, M_NOM), 0.01, 10.0)
            g = pd_gains(family)["pid" if kind == "pid" else "lqr"]
            flips[f"{kind}/{family}"] = {
                "K_p": g[0], "K_v": Kv, "flip_interval_s": found,
                "formula_s": 2 * M_NOM / Kv, "oscillatory_limit_s": 2 * Kv / g[0],
                "critical_mass_ratio_2Hz": Kv * 0.5 / (2 * M_NOM)}
        design = controller_of(family, "lqr").design
        adjusted = {}
        for T in (0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 4.0):
            kp, kv = an.lqr_gain(M_NOM, T, design["Q"], design["R"])
            A = an.lqr_closed_loop(M_NOM, (kp, kv), T)[0]
            adjusted[T] = {"K_p": kp, "K_v": kv, "lambda_fast": an.fast_eigenvalue(A),
                           "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
                           "critical_mass_ratio": kv * T / (2 * M_NOM),
                           "slow_time_constant_s": float(
                               -T / math.log(np.max(np.abs(np.linalg.eigvals(A)))))}
        flips[f"lqr_adjusted/{family}"] = adjusted
    NUMBERS["stability"] = {"criterion": ALTERNATION, "criterion_post_hoc": SUSTAINED,
                            "map": summary, "predictions": flips,
                            "cells": len(cells)}


# --- exact optimum helpers (MPC and MPPI problems) ----------------------------------------

def exact_plan(controller, y, d_prev=0.0):
    plan, cost = mpc.reference_solution(controller, y, d_prev=d_prev)
    return np.asarray(plan), float(cost)


# --- Experiment P: MPC horizon -----------------------------------------------------------

def horizon():
    data = prepared("P1_mpc_horizon")
    if data is None:
        return
    table = derived(summarize(data["rows"], ("x_horizon", "x_scenario")))
    force = {"nominal": -0.01, "weak_force": -0.005, "step_2m": -0.01, "pulse": -0.01}
    law = {}
    for r in table:
        controller = controller_of(r["family"], "mpc", horizon_s=r["x_horizon"])
        key = (r["family"], r["x_horizon"], force[r["x_scenario"]])
        if key not in law:
            law[key] = an.receding_horizon_offset(controller, force[r["x_scenario"]])
        r["offset_structural_mm"] = 1e3 * law[key]
        r["horizon_steps"] = controller.design["horizon_steps"]
    table.sort(key=lambda r: (r["x_scenario"], r["family"], r["x_horizon"]))
    write_table("P_mpc_horizon", table,
                [("family", "Family"), ("x_scenario", "Scenario"), ("x_horizon", "$H$ (s)"),
                 ("horizon_steps", "$N$"), *OUTCOME_COLUMNS, ("J", "$J$"),
                 ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)"),
                 ("ss_mean_mm", "SS mean error (mm)"),
                 ("offset_structural_mm", "Exact-optimum offset (mm)"),
                 ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                 ("pulse_peak_mm", "Pulse peak deviation (mm)"),
                 ("ev_end_recovery_time_s", "Pulse recovery (s)"),
                 ("opt_iterations_mean", "Iterations"), ("opt_cost_ss_mean", "SS plan cost"),
                 ("opt_grad_norm_ss_median", "SS gradient norm")],
                SWEEP_FORMATS, "MPC horizon at 2 Hz (cost weights unchanged).")
    _CACHE["P_table"] = table
    # Effective static law: first move of the exact optimum at rest, as a function of error.
    errors = np.linspace(-0.02, 0.10, 61)
    static = {}
    for family in FAMILIES:
        for H in (5.0, 10.0, 20.0, 40.0, 60.0, 80.0):
            controller = controller_of(family, "mpc", horizon_s=H)
            p_ref = float(controller.params["x_ref"][0])
            hold = 0.1
            u = [F_MAX * exact_plan(controller, [p_ref - e, 0.0], d_prev=hold)[0][0] for e in errors]
            u = np.asarray(u)
            inside = (u > 1e-4 * F_MAX) & (u < (1 - 1e-4) * F_MAX)
            slope = float(np.polyfit(errors[inside], u[inside], 1)[0]) if inside.sum() > 2 \
                else math.nan
            # Velocity sensitivity at the holding point (finite difference, exact optimum).
            e0 = law.get((family, H, -0.01), math.nan)
            if math.isfinite(e0):
                dv = 1e-4
                up = F_MAX * exact_plan(controller, [p_ref - e0, dv], d_prev=hold)[0][0]
                um = F_MAX * exact_plan(controller, [p_ref - e0, -dv], d_prev=hold)[0][0]
                kv = -(up - um) / (2 * dv)
            else:
                kv = math.nan
            static[(family, H)] = {"errors_m": errors.tolist(), "u_N": u.tolist(),
                                   "K_p_static_N_per_m": slope, "K_v_local_N_s_per_m": kv,
                                   "offset_mm_at_10mN": 1e3 * e0,
                                   "predicted_offset_from_slope_mm": 1e3 * 0.01 / slope
                                   if slope and math.isfinite(slope) else math.nan,
                                   "flip_interval_s": 2 * M_NOM / kv if kv and kv > 0 else math.nan}
    _CACHE["P_static"] = static
    # Predicted against actual trajectory from the initial state (exact optimum, nominal case).
    predicted = {}
    for family in FAMILIES:
        for H in (5.0, 10.0, 20.0, 40.0, 60.0, 80.0):
            rows = pick(data["rows"], family=family, x_horizon=H, x_scenario="nominal")
            arr = trajectory(data, rows[0]["run_id"])
            if arr is None:
                continue
            controller = controller_of(family, "mpc", horizon_s=H)
            N = controller.design["horizon_steps"]
            stride = int(arr["stride"])
            t, p, v = (np.asarray(arr[k], dtype=float) for k in ("t", "p", "v"))
            out = {}
            for label, t0 in (("start", 0.0), ("t20", 20.0), ("t40", 40.0)):
                i0 = int(round(t0 / (DT * stride)))
                y = [p[i0], v[i0]]
                plan, cost = exact_plan(controller, y)
                states = np.asarray(hz.predict(controller.params, np.asarray(y), plan))
                times = t0 + 0.5 * np.arange(1, N + 1)
                idx = np.rint(times / (DT * stride)).astype(int)
                keep = idx < p.size
                gap = states[keep, 0] - p[idx[keep]]
                out[label] = {"t0_s": t0, "predicted_p": states[:, 0].tolist(),
                              "predicted_v": states[:, 1].tolist(), "times": times.tolist(),
                              "plan": np.asarray(plan).tolist(),
                              "rms_position_gap_mm": 1e3 * float(np.sqrt(np.mean(gap**2))),
                              "end_position_gap_mm": 1e3 * float(gap[-1]),
                              "predicted_end_error_mm": 1e3 * float(1.0 - states[-1, 0]),
                              "predicted_end_speed_mm_s": 1e3 * float(states[-1, 1]),
                              "full_thrust_steps": int(np.sum(np.asarray(plan) > 0.999)),
                              "zero_thrust_steps": int(np.sum(np.asarray(plan) < 0.001))}
            predicted[(family, H)] = {"t": t.tolist(), "p": p.tolist(), "v": v.tolist(),
                                      "u_t": update_sequence(arr)[0].tolist(),
                                      "u": update_sequence(arr)[1].tolist(), **out}
    _CACHE["P_predicted"] = predicted
    noise = prepared("P2_mpc_horizon_noise")
    tn = []
    if noise is not None:
        tn = derived(summarize(noise["rows"], ("x_horizon",)))
        tn.sort(key=lambda r: (r["family"], r["x_horizon"]))
        write_table("P2_mpc_horizon_noise", tn,
                    [("family", "Family"), ("x_horizon", "$H$ (s)"), *OUTCOME_COLUMNS,
                     ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
                     ("settling_time_s", "Settling (s)"), ("w0_mean_mm", "Mean error (mm)"),
                     ("w0_rms_mm", "RMS error (mm)"),
                     ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                     ("w0_sat_lower_fraction", "At zero thrust")],
                    {**SWEEP_FORMATS, "w0_mean_mm": ".2f", "w0_rms_mm": ".2f"},
                    "MPC horizon with low measurement noise, five realizations.")
    keys = ("attempted", "objectives_met", "bounded_not_settled", "settled_not_objectives",
            "left_bounds", "invalid", "J", "J__n", "overshoot_pct", "settling_time_s",
            "ss_mean_mm", "offset_structural_mm", "w0_thrust_variation_N_per_s",
            "pulse_peak_mm", "ev_end_recovery_time_s", "opt_iterations_mean",
            "opt_cost_ss_mean", "opt_grad_norm_ss_median", "w0_mean_mm", "w0_rms_mm",
            "w0_sat_lower_fraction", "w0_thrust_lag1_autocorrelation")
    NUMBERS["horizon"] = {
        "runs": len(data["rows"]),
        "table": {f"{r['family']}/{r['x_scenario']}/{r['x_horizon']:g}":
                  {k: r.get(k) for k in keys} for r in table},
        "noise": {f"{r['family']}/{r['x_horizon']:g}": {k: r.get(k) for k in keys} for r in tn},
        "static_law": {f"{f}/{H:g}": {k: v for k, v in s.items() if k not in ("errors_m", "u_N")}
                       for (f, H), s in static.items()},
        "prediction": {f"{f}/{H:g}": {label: {k: v for k, v in entry.items()
                                              if k not in ("predicted_p", "predicted_v",
                                                           "times", "plan")}
                                      for label, entry in s.items()
                                      if label in ("start", "t20", "t40")}
                       for (f, H), s in predicted.items()}}


# --- Experiment Q: MPC iterations ---------------------------------------------------------

def optimality_gap(data, row, every=10):
    """Relative gap of the plan cost of stored updates to the exact optimum at the same
    measured state: (cost - cost*) / cost*, for every `every`-th update."""
    arr = trajectory(data, row["run_id"])
    if arr is None or "diag/cost" not in arr:
        return None
    settings = dict(settings_of(row["family"])["mpc"], **json.loads(row["varied_settings"]))
    definition = next(c["scenario"] for c in data["conditions"] if c["id"] == row["condition"])
    key = ("gap controller", row["family"], row["varied_settings"],
           definition["reference"]["position_m"])
    if key not in _CACHE:
        sc = scenario_from_dict(definition)         # the run's own reference and nominal model
        _CACHE[key] = build_controller("mpc", sc.nominal_plant, sc.reference, settings)
    controller = _CACHE[key]
    assert controller.design["r_control_rate"] == 0.0      # previous command not needed
    stride = int(arr["stride"])
    Tc = controller.interval_s
    per = int(round(Tc / (DT * stride)))
    t_update = np.asarray(arr["t_update"], dtype=float)
    cost = np.asarray(arr["diag/cost"], dtype=float)
    out = []
    for k in range(0, t_update.size, every):
        y = [float(arr["p_meas"][k * per]), float(arr["v_meas"][k * per])]
        _, best = exact_plan(controller, y)
        out.append((t_update[k], cost[k], best))
    out = np.asarray(out)
    gap = (out[:, 1] - out[:, 2]) / np.maximum(out[:, 2], 1e-300)
    return {"t": out[:, 0], "gap": gap, "cost": out[:, 1], "optimum": out[:, 2]}


def gap_summary(gap, t_split=100.0, t_steady=300.0):
    early, late = gap["gap"][gap["t"] < t_split], gap["gap"][gap["t"] >= t_steady]
    return {"gap_first_update": float(gap["gap"][0]),
            "gap_transient_median": float(np.median(early)),
            "gap_transient_max": float(np.max(early)),
            "gap_steady_median": float(np.median(late)) if late.size else math.nan,
            "gap_steady_max": float(np.max(late)) if late.size else math.nan,
            "gap_min": float(np.min(gap["gap"]))}


def iterations():
    data = prepared("Q1_mpc_iterations")
    if data is None:
        return
    table = derived(summarize(data["rows"], ("x_iterations", "x_scenario")))
    for r in table:
        row = pick(data["rows"], controller="mpc", family=r["family"],
                   x_iterations=r["x_iterations"], x_scenario=r["x_scenario"])[0]
        gap = optimality_gap(data, row)
        if gap is not None:
            r.update(gap_summary(gap))
            _CACHE[("gap", r["family"], r["x_iterations"], r["x_scenario"])] = gap
    table.sort(key=lambda r: (r["x_scenario"], r["family"], r["x_iterations"]))
    columns = [("family", "Family"), ("x_scenario", "Scenario"), ("x_iterations", "Budget"),
               *OUTCOME_COLUMNS, ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
               ("settling_time_s", "Settling (s)"), ("ss_mean_mm", "SS mean error (mm)"),
               ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
               ("pulse_peak_mm", "Pulse peak deviation (mm)"),
               ("opt_iterations_mean", "Iterations used"),
               ("opt_cost_decrease_mean", "Cost decrease per update"),
               ("opt_grad_norm_median", "Gradient norm"),
               ("opt_grad_norm_ss_median", "SS gradient norm"),
               ("opt_nonfinite_fraction", "Fallback share"),
               ("opt_cost_increase_fraction", "Cost increase share"),
               ("gap_transient_median", "Gap, transient (median)"),
               ("gap_transient_max", "Gap, transient (max)"),
               ("gap_steady_median", "Gap, steady (median)")]
    formats = {**SWEEP_FORMATS, "opt_cost_decrease_mean": ".2e", "opt_grad_norm_median": ".1e",
               "opt_nonfinite_fraction": ".3f", "opt_cost_increase_fraction": ".3f",
               "gap_transient_median": ".2e", "gap_transient_max": ".2e",
               "gap_steady_median": ".2e"}
    write_table("Q_mpc_iterations", table, columns, formats,
                "MPC warm-started iteration budget (first update as designed).")
    _CACHE["Q_table"] = table
    keys = ("attempted", "objectives_met", "bounded_not_settled", "settled_not_objectives",
            "left_bounds", "invalid", "J", "J__n", "overshoot_pct", "settling_time_s",
            "ss_mean_mm", "w0_thrust_variation_N_per_s", "pulse_peak_mm",
            "ev_end_recovery_time_s", "opt_iterations_mean", "opt_iterations_first",
            "opt_cost_decrease_mean", "opt_grad_norm_median", "opt_grad_norm_ss_median",
            "opt_nonfinite_fraction", "opt_cost_increase_fraction", "gap_first_update",
            "gap_transient_median", "gap_transient_max", "gap_steady_median", "gap_steady_max",
            "gap_min", "w0_mean_mm", "w0_rms_mm", "w0_sat_lower_fraction")
    out = {"runs": len(data["rows"]),
           "table": {f"{r['family']}/{r['x_scenario']}/{r['x_iterations']:g}":
                     {k: r.get(k) for k in keys} for r in table}}
    first = prepared("Q2_mpc_first_iterations")
    if first is not None:
        tf = derived(summarize(first["rows"], ("x_first_iterations", "x_scenario")))
        for r in tf:
            row = pick(first["rows"], family=r["family"],
                       x_first_iterations=r["x_first_iterations"],
                       x_scenario=r["x_scenario"])[0]
            gap = optimality_gap(first, row)
            if gap is not None:
                r.update(gap_summary(gap))
        tf.sort(key=lambda r: (r["x_scenario"], r["family"], r["x_first_iterations"]))
        write_table("Q2_mpc_first_iterations", tf,
                    [("family", "Family"), ("x_scenario", "Scenario"),
                     ("x_first_iterations", "First-update budget"), *OUTCOME_COLUMNS,
                     ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
                     ("settling_time_s", "Settling (s)"), ("ss_mean_mm", "SS mean error (mm)"),
                     ("opt_iterations_first", "First-update iterations"),
                     ("gap_first_update", "Gap, first update"),
                     ("gap_transient_median", "Gap, transient (median)")],
                    {**formats, "gap_first_update": ".2e", "opt_iterations_first": ".0f"},
                    "MPC first-update (cold-start) budget, later updates as designed.")
        out["first"] = {f"{r['family']}/{r['x_scenario']}/{r['x_first_iterations']:g}":
                        {k: r.get(k) for k in keys} for r in tf}
    noise = prepared("Q3_mpc_iterations_noise")
    if noise is not None:
        tn = derived(summarize(noise["rows"], ("x_iterations",)))
        tn.sort(key=lambda r: (r["family"], r["x_iterations"]))
        write_table("Q3_mpc_iterations_noise", tn,
                    [("family", "Family"), ("x_iterations", "Budget"), *OUTCOME_COLUMNS,
                     ("J", "$J$"), ("overshoot_pct", "Overshoot (\\%)"),
                     ("settling_time_s", "Settling (s)"), ("w0_mean_mm", "Mean error (mm)"),
                     ("w0_rms_mm", "RMS error (mm)"),
                     ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                     ("opt_iterations_mean", "Iterations used"),
                     ("opt_grad_norm_median", "Gradient norm")],
                    {**formats, "w0_mean_mm": ".2f", "w0_rms_mm": ".2f"},
                    "MPC iteration budget with low measurement noise, five realizations.")
        out["noise"] = {f"{r['family']}/{r['x_iterations']:g}": {k: r.get(k) for k in keys}
                        for r in tn}
    # Cold-start convergence at the initial state: cost against iterations, exact optimum.
    cold = {}
    for family in FAMILIES:
        controller = controller_of(family, "mpc")
        y = [0.0, 0.0]
        trace = np.asarray(mpc.solve_trace(controller, y, iterations=100)["cost"])
        _, best = exact_plan(controller, y)
        gap = (trace - best) / best
        cold[family] = {"gap": gap.tolist(), "optimum": best,
                        **{f"gap_after_{i}": float(gap[i]) for i in (1, 5, 10, 20, 50, 100)}}
    _CACHE["Q_cold"] = cold
    out["cold_start"] = {f: {k: v for k, v in c.items() if k != "gap"} for f, c in cold.items()}
    NUMBERS["iterations"] = out


# --- Experiment R: MPPI samples -----------------------------------------------------------

def mppi_offsets(family, force, **changes):
    controller = controller_of(family, "mppi", **changes)
    return {"exact_mm": 1e3 * an.receding_horizon_offset(controller, force)}


def samples():
    data = prepared("R1_mppi_samples")
    if data is None:
        return
    table = derived(summarize(data["rows"], ("x_samples", "x_scenario")))
    force = {"nominal": -0.01, "weak_force": -0.005, "step_2m": -0.01}
    offsets = {(f, s): mppi_offsets(f, force[s]) for f in FAMILIES for s in force}
    for r in table:
        o = offsets[(r["family"], r["x_scenario"])]
        r["offset_structural_mm"] = o["exact_mm"]
        r["offset_excess_mm"] = r["ss_mean_mm"] - o["exact_mm"]
        r["ss_mean_lo_mm"] = 1e3 * r["ss_mean_error_m__lo"]
        r["ss_mean_hi_mm"] = 1e3 * r["ss_mean_error_m__hi"]
        r["J_sd"] = r["J__sd"]
    table.sort(key=lambda r: (r["x_scenario"], r["family"], r["x_samples"]))
    columns = [("family", "Family"), ("x_scenario", "Scenario"), ("x_samples", "Samples"),
               *OUTCOME_COLUMNS, ("J", "$J$"), ("J_sd", "$J$ seed std"),
               ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)"),
               ("ss_mean_mm", "SS mean error (mm)"), ("ss_mean_sd_mm", "Seed std (mm)"),
               ("offset_structural_mm", "Exact-optimum offset (mm)"),
               ("ss_rms_mm", "SS RMS error (mm)"),
               ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
               ("opt_ess_ss_mean", "SS ESS"), ("opt_cost_ss_mean", "SS plan cost")]
    formats = {**SWEEP_FORMATS, "J_sd": ".3f"}
    write_table("R_mppi_samples", table, columns, formats,
                "MPPI sample count, noise-free scenarios, five controller seeds.")
    _CACHE["R_table"] = table
    keys = ("attempted", "objectives_met", "bounded_not_settled", "settled_not_objectives",
            "left_bounds", "invalid", "J", "J__n", "J_sd", "overshoot_pct", "settling_time_s",
            "ss_mean_mm", "ss_mean_sd_mm", "ss_mean_lo_mm", "ss_mean_hi_mm", "ss_rms_mm",
            "offset_structural_mm", "offset_excess_mm",
            "w0_thrust_variation_N_per_s", "opt_ess_ss_mean", "opt_ess_mean", "opt_ess_min",
            "opt_cost_ss_mean", "w0_mean_mm", "w0_rms_mm", "w0_sat_lower_fraction",
            "w0_thrust_lag1_autocorrelation", "units", "seeds_per_unit")
    out = {"runs": len(data["rows"]),
           "table": {f"{r['family']}/{r['x_scenario']}/{r['x_samples']:g}":
                     {k: r.get(k) for k in keys} for r in table},
           "offsets": {f"{f}/{s}": o for (f, s), o in offsets.items()}}
    # MPC with the same structure, for reference: measured offset against its exact optimum.
    noise = prepared("R2_mppi_samples_noise")
    if noise is not None:
        tn = derived(summarize(noise["rows"], ("x_samples", "x_noise")))
        for r in tn:
            r["J_sd"] = r["J__sd"]
            r["J_seed_sd"] = float(np.nanmean([
                num(u.get("J__seed_std")) for u in stats.aggregate_replications(
                    pick(noise["rows"], family=r["family"], x_samples=r["x_samples"],
                         x_noise=r["x_noise"]), ["J"],
                    unit=("controller", "family", "condition", "replicate"))]))
        tn.sort(key=lambda r: (r["x_noise"], r["family"], r["x_samples"]))
        write_table("R2_mppi_samples_noise", tn,
                    [("family", "Family"), ("x_noise", "Noise"), ("x_samples", "Samples"),
                     *OUTCOME_COLUMNS, ("J", "$J$"), ("J_sd", "$J$ std across realizations"),
                     ("J_seed_sd", "$J$ std across seeds"),
                     ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)"),
                     ("w0_mean_mm", "Mean error (mm)"), ("w0_rms_mm", "RMS error (mm)"),
                     ("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                     ("w0_sat_lower_fraction", "At zero thrust"), ("opt_ess_ss_mean", "SS ESS")],
                    {**formats, "w0_mean_mm": ".2f", "w0_rms_mm": ".2f", "J_seed_sd": ".3f"},
                    "MPPI sample count with measurement noise (low: 1 mm, 0.1 mm/s; moderate: "
                    "5 mm, 0.5 mm/s), ten realizations, two controller seeds.")
        _CACHE["R2_table"] = tn
        out["noise"] = {f"{r['family']}/{r['x_noise']}/{r['x_samples']:g}":
                        {k: r.get(k) for k in (*keys, "J_seed_sd")} for r in tn}
    NUMBERS["samples"] = out


# --- Experiment S: MPPI horizon, rounds, temperature -------------------------------------

def mppi_settings():
    out = {}
    keys = ("attempted", "objectives_met", "bounded_not_settled", "settled_not_objectives",
            "left_bounds", "invalid", "J", "J__n", "J__sd", "overshoot_pct", "settling_time_s",
            "ss_mean_mm", "ss_mean_sd_mm", "ss_rms_mm", "offset_structural_mm", "offset_excess_mm",
            "w0_thrust_variation_N_per_s", "opt_ess_ss_mean", "opt_ess_mean", "opt_ess_min",
            "opt_cost_ss_mean", "w0_mean_mm", "w0_rms_mm", "w0_sat_lower_fraction",
            "sigma_last", "sigma_ratio_per_round", "units")
    specs = (("S1_mppi_horizon", "x_horizon", "horizon_s", "$H$ (s)", "x_scenario"),
             ("S2_mppi_iterations", "x_iterations", "iterations", "Rounds", "x_scenario"),
             ("S3_mppi_temperature", "x_temperature", "temperature", "Temperature ratio",
              "x_scenario"),
             ("S4_mppi_temperature_noise", "x_temperature", "temperature", "Temperature ratio",
              "x_noise"),
             ("S5_mppi_iterations_noise", "x_iterations", "iterations", "Rounds", "x_noise"))
    force = {"nominal": -0.01, "weak_force": -0.005}
    for name, x, setting, header, second in specs:
        data = prepared(name)
        if data is None:
            continue
        table = derived(summarize(data["rows"], (x, second)))
        for r in table:
            base = settings_of(r["family"])["mppi"]
            value = r[x] * base["temperature"] if setting == "temperature" else r[x]
            r["setting_value"] = value
            if second == "x_scenario" and setting != "temperature":
                o = mppi_offsets(r["family"], force[r[second]], **{setting: value})
                r["offset_structural_mm"] = o["exact_mm"]
            elif second == "x_scenario":
                r["offset_structural_mm"] = mppi_offsets(r["family"], force[r[second]])["exact_mm"]
            if "offset_structural_mm" in r:
                r["offset_excess_mm"] = r["ss_mean_mm"] - r["offset_structural_mm"]
            if setting == "iterations":
                n = int(r[x])
                frac = base["final_sigma_fraction"]
                r["sigma_last"] = base["noise_sigma"] * (frac if n > 1 else 1.0)
                r["sigma_ratio_per_round"] = frac ** (1.0 / max(n - 1, 1)) if n > 1 else math.nan
        table.sort(key=lambda r: (str(r[second]), r["family"], r[x]))
        noisy = second == "x_noise"
        columns = [("family", "Family"), (second, "Noise" if noisy else "Scenario"), (x, header),
                   *OUTCOME_COLUMNS, ("J", "$J$"), ("J__sd", "$J$ std"),
                   ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)")]
        columns += ([("w0_mean_mm", "Mean error (mm)"), ("w0_rms_mm", "RMS error (mm)"),
                     ("w0_sat_lower_fraction", "At zero thrust")] if noisy else
                    [("ss_mean_mm", "SS mean error (mm)"), ("ss_mean_sd_mm", "Seed std (mm)"),
                     ("offset_structural_mm", "Exact-optimum offset (mm)")])
        columns += [("w0_thrust_variation_N_per_s", "Thrust variation (N/s)"),
                    ("opt_ess_ss_mean", "SS ESS"), ("opt_ess_min", "Min ESS")]
        if setting == "iterations":
            columns += [("sigma_ratio_per_round", "Sigma ratio per round")]
        write_table(name, table, columns,
                    {**SWEEP_FORMATS, "J__sd": ".3f", "w0_mean_mm": ".2f",
                     "w0_rms_mm": ".2f", "opt_ess_min": ".1f", "sigma_ratio_per_round": ".3f"},
                    f"MPPI sensitivity: {name}.")
        _CACHE[f"{name}_table"] = table
        out[name] = {"runs": len(data["rows"]),
                     "table": {f"{r['family']}/{r[second]}/{r[x]:g}": {k: r.get(k) for k in keys}
                               for r in table}}
    NUMBERS["mppi_settings"] = out


# --- failure-aware summary ---------------------------------------------------------------

DATASETS = ("O1_update_interval", "O2_update_interval_mppi", "O3_stability_map",
            "O4_fixed_gain_lqr", "O5_update_interval_noise", "O6_multirate", "P1_mpc_horizon",
            "P2_mpc_horizon_noise", "Q1_mpc_iterations", "Q2_mpc_first_iterations",
            "Q3_mpc_iterations_noise", "R1_mppi_samples", "R2_mppi_samples_noise",
            "S1_mppi_horizon", "S2_mppi_iterations", "S3_mppi_temperature",
            "S4_mppi_temperature_noise", "S5_mppi_iterations_noise")


def outcomes():
    table, total = [], {}
    for name in DATASETS:
        data = prepared(name)
        if data is None:
            continue
        for (controller, family), members in stats.groups(
                data["rows"], ("controller", "family")).items():
            counts = stats.outcome_summary(members, "J")
            record = {"dataset": name, "controller": controller, "family": family,
                      **{k: v for k, v in counts.items() if not isinstance(v, dict)},
                      "J_undefined": counts["attempted"] - counts["metric_defined"],
                      "failed_status": sum(stats.is_failed(m) for m in members)}
            table.append(record)
            for k, v in record.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    total[k] = total.get(k, 0) + v
    write_table("outcomes", table,
                [("dataset", "Dataset"), ("controller", "Controller"), ("family", "Family"),
                 ("attempted", "Runs"), ("invalid", "Invalid"), ("left_bounds", "Left bounds"),
                 ("bounded_not_settled", "Not settled"),
                 ("settled_not_objectives", "Settled, obj. not met"),
                 ("objectives_met", "Obj. met"), ("metric_defined", "$J$ defined"),
                 ("J_undefined", "$J$ undefined")], {},
                "Outcome of every run of Phase 3C, by dataset and design.")
    NUMBERS["outcomes"] = {"total": total,
                           "by_dataset": {name: {k: sum(r[k] for r in pick(table, dataset=name))
                                                 for k in ("attempted", "invalid", "left_bounds",
                                                           "bounded_not_settled",
                                                           "settled_not_objectives",
                                                           "objectives_met", "metric_defined")}
                                          for name in DATASETS if pick(table, dataset=name)}}


# --- performance against computation -----------------------------------------------------

def tradeoff():
    """Nominal noise-free scenario: closed-loop result of every tested configuration
    against its median warm latency on the benchmark host."""
    data = bench_folder()
    if data is None:
        return
    latency = {(r["family"], r["controller"], r["setting"], float(r["level"])): r
               for r in data["variants"] if r["status"] == "ok"}
    sources = (("O_table", "x_update_interval", "update_interval_s", None),
               ("P_table", "x_horizon", "horizon_s", "mpc"),
               ("Q_table", "x_iterations", "iterations", "mpc"),
               ("R_table", "x_samples", "samples", "mppi"),
               ("S1_mppi_horizon_table", "x_horizon", "horizon_s", "mppi"),
               ("S2_mppi_iterations_table", "x_iterations", "iterations", "mppi"))
    points = []
    for cache, x, setting, only in sources:
        for r in pick(_CACHE.get(cache, []), x_scenario="nominal"):
            if only and r["controller"] != only:
                continue
            lat = latency.get((r["family"], r["controller"], setting, float(r[x])))
            if lat is None:
                continue
            weak = pick(_CACHE.get(cache, []), x_scenario="weak_force", family=r["family"],
                        controller=r["controller"], **{x: r[x]})
            weak = weak[0] if weak else {}
            points.append({
                "family": r["family"], "controller": r["controller"], "setting": setting,
                "level": r[x], "baseline": bool(lat["baseline"]),
                "update_interval_s": lat["update_interval_s"],
                "median_ms": lat["median_ms"], "p99_ms": lat["p99_ms"],
                "utilization_median": lat["utilization_median"],
                "utilization_p99": lat["utilization_p99"],
                "cpu_ms_per_s": lat["median_ms"] / lat["update_interval_s"],
                "deadline_exceeded_fraction": lat["deadline_exceeded_fraction"],
                "attempted": r["attempted"], "objectives_met": r["objectives_met"],
                "all_met": r["objectives_met"] == r["attempted"],
                "all_settled": r["objectives_met"] + r["settled_not_objectives"] == r["attempted"],
                "J": r["J"], "J__n": r["J__n"], "overshoot_pct": r["overshoot_pct"],
                "settling_time_s": r["settling_time_s"], "ss_mean_mm": r["ss_mean_mm"],
                "ss_rms_mm": r["ss_rms_mm"],
                "thrust_variation_N_per_s": r["w0_thrust_variation_N_per_s"],
                # robustness: the same configuration against half the opposing force
                "weak_overshoot_pct": weak.get("overshoot_pct", math.nan),
                "weak_J": weak.get("J", math.nan),
                "weak_settled": (weak.get("objectives_met", 0)
                                 + weak.get("settled_not_objectives", 0)) if weak else math.nan,
                "weak_attempted": weak.get("attempted", math.nan)})
    # A frozen design appears once per sweep that contains it; keep one copy.
    seen, unique = set(), []
    for p in points:
        key = (p["family"], p["controller"], "frozen") if p["baseline"] else \
            (p["family"], p["controller"], p["setting"], p["level"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    points = unique
    for family in FAMILIES:
        mine = [p for p in points if p["family"] == family]
        # A configuration that did not settle in every run, or whose evaluation did not
        # fit in its interval in the benchmark, is not eligible.
        eligible = [p for p in mine if p["all_settled"] and p["deadline_exceeded_fraction"] == 0
                    and math.isfinite(p["J"])]
        for coordinate in ("J", "settling_time_s"):
            keep = an.nondominated([(p["cpu_ms_per_s"], p[coordinate]) for p in eligible])
            for i, p in enumerate(eligible):
                p[f"nondominated_{coordinate}"] = i in keep
        for p in mine:
            p.setdefault("nondominated_J", False)
            p.setdefault("nondominated_settling_time_s", False)
    points.sort(key=lambda p: (p["family"], p["cpu_ms_per_s"]))
    write_table("tradeoff", points,
                [("family", "Family"), ("controller", "Controller"), ("setting", "Setting"),
                 ("level", "Level"), ("baseline", "Frozen design"),
                 ("update_interval_s", "$T_c$ (s)"), ("median_ms", "Median latency (ms)"),
                 ("cpu_ms_per_s", "Compute (ms per s)"), ("utilization_p99", "$U$ p99"),
                 ("deadline_exceeded_fraction", "Share $>T_c$"),
                 ("objectives_met", "Obj. met"), ("attempted", "Runs"), ("J", "$J$"),
                 ("overshoot_pct", "Overshoot (\\%)"), ("settling_time_s", "Settling (s)"),
                 ("ss_mean_mm", "SS mean error (mm)"), ("ss_rms_mm", "SS RMS error (mm)"),
                 ("thrust_variation_N_per_s", "Thrust variation (N/s)"),
                 ("weak_overshoot_pct", "Overshoot at $-5$ mN (\\%)"), ("weak_J", "$J$ at $-5$ mN"),
                 ("nondominated_J", "Nondominated ($J$)"),
                 ("nondominated_settling_time_s", "Nondominated (settling)")],
                {"median_ms": ".4g", "cpu_ms_per_s": ".4g", "utilization_p99": ".3g",
                 "deadline_exceeded_fraction": ".3f", "J": ".3f", "overshoot_pct": ".2f",
                 "settling_time_s": ".1f", "ss_mean_mm": ".2f", "ss_rms_mm": ".2f",
                 "thrust_variation_N_per_s": ".2e", "weak_overshoot_pct": ".2f", "weak_J": ".3f"},
                "Nominal noise-free scenario: closed-loop result against computation on the "
                "benchmark host.")
    _CACHE["tradeoff"] = points
    NUMBERS["tradeoff"] = {
        "points": len(points),
        "nondominated_J": {f: [{k: p[k] for k in ("controller", "setting", "level", "baseline",
                                                  "cpu_ms_per_s", "median_ms", "J",
                                                  "settling_time_s", "overshoot_pct",
                                                  "ss_mean_mm", "objectives_met", "attempted",
                                                  "weak_overshoot_pct", "weak_J")}
                               for p in points if p["family"] == f and p["nondominated_J"]]
                           for f in FAMILIES},
        "nondominated_settling": {f: [{k: p[k] for k in ("controller", "setting", "level",
                                                         "baseline", "cpu_ms_per_s",
                                                         "settling_time_s", "J")}
                                      for p in points
                                      if p["family"] == f and p["nondominated_settling_time_s"]]
                                  for f in FAMILIES},
        "frozen": {f"{p['family']}/{p['controller']}":
                   {k: p[k] for k in ("cpu_ms_per_s", "median_ms", "J", "settling_time_s",
                                      "overshoot_pct", "ss_mean_mm", "utilization_p99",
                                      "nondominated_J")}
                   for p in points if p["baseline"]},
        "excluded": [{k: p[k] for k in ("family", "controller", "setting", "level",
                                        "objectives_met", "attempted",
                                        "deadline_exceeded_fraction", "J")}
                     for p in points if not (p["all_settled"]
                                             and p["deadline_exceeded_fraction"] == 0)]}


# --- figures -----------------------------------------------------------------------------

def figure_resources():
    data = bench_folder()
    if data is None:
        return
    overall = {(r["family"], r["controller"]): r for r in data["designs"]
               if str(r["phase"]).startswith("all")}
    ok = [r for r in data["variants"] if r["status"] == "ok"]
    with ieee_style():
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN["double"], 4.6), constrained_layout=True)
        # (a) latency distribution of the eight designs
        ax = axes[0][0]
        labels, pos = [], 0
        for family in FAMILIES:
            for controller in CONTROLLERS:
                lat = 1e3 * np.asarray(data["raw"][f"{family}/{controller}"]["latency_s"])
                q = np.percentile(lat, [1, 25, 50, 75, 99])
                color = STYLE[controller]["color"]
                face = color if family == "nominal" else "white"
                ax.plot([pos, pos], [q[0], q[4]], color=color, linewidth=0.8)
                ax.plot([pos], [lat.max()], marker="_", color=color, markersize=4)
                ax.add_patch(plt.Rectangle((pos - 0.28, q[1]), 0.56, q[3] - q[1], facecolor=face,
                                           edgecolor=color, linewidth=0.8, zorder=3))
                ax.plot([pos - 0.28, pos + 0.28], [q[2], q[2]], color=INK, linewidth=0.8, zorder=4)
                labels.append(f"{STYLE[controller]['label']}\n{family[:3]}.")
                pos += 1
            pos += 0.5
        ax.axhline(500.0, color=MUTED, linewidth=0.7, linestyle=DASH)
        ax.text(0.0, 560, "update interval $T_c$ = 500 ms", fontsize=5.5, color=MUTED, va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(5e-3, 2e3)
        ticks = [0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5]
        ax.set_xticks(ticks, labels, fontsize=5)
        ax.set_ylabel("Warm update latency (ms)", fontsize=6.5)
        panel(ax, "a", "Latency per update (box: quartiles; whiskers: 1-99 %; tick: max)")
        # (b) one-time against recurring cost
        ax = axes[0][1]
        kinds = (("synthesis_ms", "Synthesis", "v"), ("compile_ms", "JIT compile", "s"),
                 ("cold_update_ms", "Cold update", "o"), ("median_ms", "Warm update (median)", "D"))
        shade = {"synthesis_ms": "#9a9a9a", "compile_ms": "#222222", "cold_update_ms": "#c07a2c",
                 "median_ms": "#2a78d6"}
        pos = 0
        for family in FAMILIES:
            for controller in CONTROLLERS:
                r = overall[(family, controller)]
                values = [r[k] for k, _, _ in kinds]
                ax.plot([pos, pos], [min(values), max(values)], color=GRID, linewidth=0.8, zorder=1)
                for k, _, marker in kinds:
                    ax.plot([pos], [r[k]], marker=marker, color=shade[k], markersize=3.2,
                            linestyle="none", zorder=3)
                pos += 1
            pos += 0.5
        ax.set_yscale("log")
        ax.set_xticks(ticks, labels, fontsize=5)
        ax.set_ylabel("Time (ms)", fontsize=6.5)
        ax.legend(handles=[Line2D([], [], marker=m, color=shade[k], linestyle="none", markersize=3.2,
                                  label=lab) for k, lab, m in kinds], fontsize=5.5, ncol=2,
                  loc="upper left")
        ax.set_ylim(top=3e4)
        panel(ax, "b", "One-time and per-update cost")
        # (c) scaling with problem size
        ax = axes[1][0]
        series = (("mpc", "horizon_s", "horizon steps $N$", "-"),
                  ("mpc", "iterations", "iteration budget", ":"),
                  ("mppi", "samples", "samples $K$", "-"),
                  ("mppi", "horizon_s", "horizon steps $N$", ":"),
                  ("mppi", "iterations", "rounds", "-."))
        for controller, setting, label, ls in series:
            rows = sorted(pick(ok, family="nominal", controller=controller, setting=setting),
                          key=lambda r: steps_of(r))
            x = np.asarray([steps_of(r) for r in rows], dtype=float)
            y = np.asarray([r["median_ms"] for r in rows])
            ax.plot(x / x[0], y / y[0], color=STYLE[controller]["color"], linestyle=ls,
                    marker=STYLE[controller]["marker"], markersize=2.6, linewidth=0.9,
                    label=f"{STYLE[controller]['label']}: {label}")
        ref = np.array([1.0, 32.0])
        ax.plot(ref, ref, color=MUTED, linewidth=0.6, linestyle=DASH)
        ax.text(20, 26, "slope 1", fontsize=5.5, color=MUTED, rotation=38, ha="center")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlabel("Problem size relative to the smallest level", fontsize=6.5)
        ax.set_ylabel("Median latency relative\nto the smallest level", fontsize=6.5)
        ax.legend(fontsize=5.3, loc="upper left")
        panel(ax, "c", "Scaling of the latency (nominal designs)")
        # (d) utilization against update interval
        ax = axes[1][1]
        for family in FAMILIES:
            for controller in CONTROLLERS:
                rows = sorted(pick(ok, family=family, controller=controller,
                                   setting="update_interval_s"), key=lambda r: r["level"])
                s = style_of(controller, family)
                ax.plot([r["level"] for r in rows], [r["utilization_p99"] for r in rows],
                        linewidth=0.9, markersize=2.6, **s)
        ax.axhline(1.0, color=INK, linewidth=0.7)
        ax.text(4.0, 1.25, "$U$ = 1", fontsize=5.5, ha="right")
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "x", [0.05, 0.1, 0.2, 0.5, 1, 2, 4])
        ax.set_xlabel("Update interval $T_c$ (s)", fontsize=6.5)
        ax.set_ylabel("Utilization, 99th percentile", fontsize=6.5)
        family_legend(ax, loc="lower left", ncol=2)
        panel(ax, "d", "Utilization $U = t_{eval}/T_c$ against update interval")
        savefig(fig, "fig1_computational_resources")
        plt.close(fig)


def figure_stability():
    cells = _CACHE.get("cells")
    table = _CACHE.get("O_table")
    if cells is None or table is None:
        return
    o4 = prepared("O4_fixed_gain_lqr")
    with ieee_style():
        fig = plt.figure(figsize=(WIDTH_IN["double"], 5.6), constrained_layout=True)
        grid = fig.add_gridspec(3, 4, height_ratios=[1.0, 0.85, 0.95])
        # (a) fast eigenvalue against the update interval
        ax = fig.add_subplot(grid[0, :2])
        T = np.geomspace(0.05, 4.0, 200)
        loops = (("lqr_fixed", "lqr", "LQR, 2 Hz gain"), ("pid", "pid", "PID"),
                 ("lqr", "lqr", "LQR, adjusted"))
        for kind, controller, label in loops:
            for family in FAMILIES:
                lam = [an.fast_eigenvalue(loop_matrix(kind, family, t, M_NOM)) for t in T]
                ax.plot(T, lam, color=STYLE[controller]["color"],
                        linestyle="-" if family == "nominal" else DASH,
                        linewidth=1.3 if kind == "lqr" else 0.9,
                        alpha=0.45 if kind == "lqr" else 1.0)
        Kv = velocity_gain("lqr_fixed", "nominal", 0.5)
        ax.plot(T, 1.0 - Kv * T / M_NOM, color=INK, linewidth=0.6, linestyle=":")
        ax.axhline(-1.0, color=INK, linewidth=0.7)
        ax.text(3.9, -0.95, "$\\lambda = -1$", fontsize=5.5, va="bottom", ha="right")
        ax.set_xscale("log")
        ax.set_ylim(-2.2, 1.05)
        log_ticks(ax, "x", [0.05, 0.1, 0.2, 0.5, 1, 2, 4])
        ax.set_xlabel("Update interval $T_c$ (s)", fontsize=6.5)
        ax.set_ylabel("Most negative eigenvalue", fontsize=6.5)
        handles = [Line2D([], [], color=STYLE["lqr"]["color"], linewidth=0.9, label="LQR, 2 Hz gain"),
                   Line2D([], [], color=STYLE["pid"]["color"], linewidth=0.9, label="PID"),
                   Line2D([], [], color=STYLE["lqr"]["color"], linewidth=1.3, alpha=0.45,
                          label="LQR, gain re-synthesized"),
                   Line2D([], [], color=INK, linewidth=0.6, linestyle=":",
                          label="$1 - K_vT_c/m$ (nominal LQR)"),
                   Line2D([], [], color=INK, linewidth=0.9, label="nominal"),
                   Line2D([], [], color=INK, linewidth=0.9, linestyle=DASH, label="ensemble")]
        ax.legend(handles=handles, fontsize=5.3, loc="lower left", ncol=1, frameon=True,
                  facecolor="white", framealpha=1.0, edgecolor="none")
        panel(ax, "a", "Fast eigenvalue of the sampled loop, nominal mass")
        # (b) command sequences below and above the limit
        ax = fig.add_subplot(grid[0, 2:])
        shown = []
        for T_c, color, ls, lw in ((0.8, "#2a78d6", "-", 1.6), (1.0, "#222222", DASH, 0.8),
                                   (1.2, "#c0392b", "-", 0.9)):
            row = pick(o4["rows"], family="nominal", x_update_interval=T_c, x_mass=1.0)
            arr = trajectory(o4, row[0]["run_id"]) if row else None
            if arr is None:
                continue
            t, u = update_sequence(arr)
            keep = (t >= 300.0) & (t <= 330.0)
            ax.step(t[keep], 1e3 * u[keep], where="post", color=color, linewidth=lw,
                    linestyle=ls, label=f"$T_c$ = {T_c:g} s")
            shown.append(T_c)
        ax.axhline(0.0, color=MUTED, linewidth=0.5)
        ax.text(300.2, -13.2, "commands below zero are clipped to zero thrust", fontsize=5.3,
                color=MUTED, va="bottom")
        ax.set_ylim(-14, 34)
        ax.set_xlabel("Time (s)", fontsize=6.5)
        ax.set_ylabel("Commanded thrust (mN)", fontsize=6.5)
        ax.legend(fontsize=5.5, loc="upper right", ncol=3)
        panel(ax, "b", "Nominal LQR, 2 Hz gain, predicted limit 1.01 s: command")
        # (c) stability maps
        maps = (("lqr_fixed", "nominal", "LQR, 2 Hz gain, nominal"),
                ("lqr_fixed", "ensemble", "LQR, 2 Hz gain, ensemble"),
                ("pid", "nominal", "PID, nominal"), ("pid", "ensemble", "PID, ensemble"))
        intervals = sorted({c["update_interval_s"] for c in cells})
        ratios = sorted({c["mass_ratio"] for c in cells})
        image = None
        for i, (kind, family, title) in enumerate(maps):
            ax = fig.add_subplot(grid[1, i])
            mine = {(c["update_interval_s"], c["mass_ratio"]): c
                    for c in cells if c["loop"] == kind and c["family"] == family}
            lag = np.array([[mine[(T_c, r)]["lag1"] for T_c in intervals] for r in ratios])
            image = ax.imshow(np.where(np.isfinite(lag), lag, 1.0), origin="lower",
                              cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
            for a, r in enumerate(ratios):
                for b, T_c in enumerate(intervals):
                    c = mine[(T_c, r)]
                    if c["objectives_met"]:
                        ax.plot([b], [a], marker="o", color=INK, markersize=1.8)
                    elif not c["settled"]:
                        ax.plot([b], [a], marker="x", color=INK, markersize=2.6, markeredgewidth=0.6)
            Kv = velocity_gain(kind, family, 0.5)
            # predicted boundary T* = 2 m / K_v in axis coordinates (interpolated on the grids)
            rr = np.linspace(ratios[0], ratios[-1], 50)
            xb = np.interp(np.log(2 * rr * M_NOM / Kv), np.log(intervals),
                           np.arange(len(intervals)), left=np.nan, right=np.nan)
            yb = np.interp(rr, ratios, np.arange(len(ratios)))
            ax.plot(xb, yb, color=INK, linewidth=1.0)
            ax.set_xticks(range(len(intervals)), [f"{v:g}" for v in intervals], fontsize=4.6)
            ax.set_yticks(range(len(ratios)), [f"{v:g}" for v in ratios], fontsize=5)
            ax.set_xlabel("$T_c$ (s)", fontsize=6)
            if i == 0:
                ax.set_ylabel("True / nominal mass", fontsize=6)
            ax.text(0.03, 0.96, title, transform=ax.transAxes, color="white", fontsize=5.6,
                    va="top", fontweight="bold")
            if i == 0:
                wide_title(ax, "(c) Command lag-1 autocorrelation, 300-600 s. Line: predicted "
                               "limit $T^* = 2m/K_v$. Dot: objectives met. Cross: not settled.")
        bar = fig.colorbar(image, ax=fig.axes[2:6], shrink=0.9, pad=0.01, aspect=12)
        bar.set_label("Lag-1 autocorrelation\nof the command", fontsize=5.5)
        bar.ax.tick_params(labelsize=5)
        # (d) closed-loop result against update interval, nominal scenario
        for i, (metric, ylabel, scale, log) in enumerate((
                ("settling_time_s", "Settling time (s)", 1.0, False),
                ("overshoot_pct", "Overshoot (%)", 1.0, False),
                ("ss_mean_mm", "Steady error (mm)", 1.0, False),
                ("w0_thrust_variation_N_per_s", "Thrust variation (mN/s)", 1e3, True))):
            ax = fig.add_subplot(grid[2, i])
            lines(ax, table, "x_update_interval", metric, scale, where={"x_scenario": "nominal"})
            ax.set_xscale("log")
            if log:
                ax.set_yscale("log")
            log_ticks(ax, "x", [0.05, 0.2, 1, 4])
            ax.set_xlabel("$T_c$ (s)", fontsize=6)
            ax.set_ylabel(ylabel, fontsize=6)
            ax.grid(True, color=GRID, linewidth=0.4)
            ax.tick_params(labelsize=5.5)
            if i == 0:
                wide_title(ax, "(d) Nominal maneuver against the update interval (LQR gain "
                               "re-synthesized; missing point: not settled)")
            if i == 1:
                family_legend(ax, loc="upper left", ncol=1)
        savefig(fig, "fig2_update_interval_stability")
        plt.close(fig)
    NUMBERS.setdefault("figures", {})["fig2_command_intervals"] = shown


def figure_predictive():
    P, Q, R = _CACHE.get("P_table"), _CACHE.get("Q_table"), _CACHE.get("R_table")
    points = _CACHE.get("tradeoff")
    if P is None or Q is None or R is None:
        return
    with ieee_style():
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 4.5), constrained_layout=True)
        # (a) MPC horizon: overshoot by scenario
        ax = axes[0][0]
        marks = {"nominal": "o", "weak_force": "s", "step_2m": "^"}
        for scenario_name, marker in marks.items():
            for family in FAMILIES:
                rows = sorted(pick(P, family=family, x_scenario=scenario_name),
                              key=lambda r: r["x_horizon"])
                color = STYLE["mpc"]["color"]
                ax.plot([r["x_horizon"] for r in rows], [r["overshoot_pct"] for r in rows],
                        color=color, linestyle="-" if family == "nominal" else DASH,
                        linewidth=0.8, marker=marker, markersize=2.8,
                        markerfacecolor=color if family == "nominal" else "white")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(-0.25, 2000)
        log_ticks(ax, "x", [5, 10, 20, 40, 80])
        ax.set_yticks([0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
        ax.set_xlabel("MPC horizon (s)", fontsize=6.5)
        ax.set_ylabel("Overshoot (%)", fontsize=6.5)
        handles = [Line2D([], [], color=STYLE["mpc"]["color"], marker=m, linestyle="none",
                          markersize=2.8, label={"nominal": "1 m, $-10$ mN",
                                                 "weak_force": "1 m, $-5$ mN",
                                                 "step_2m": "2 m, $-10$ mN"}[n])
                   for n, m in marks.items()]
        handles += [Line2D([], [], color=INK, linewidth=0.8, label="nominal design"),
                    Line2D([], [], color=INK, linewidth=0.8, linestyle=DASH,
                           label="ensemble design")]
        ax.legend(handles=handles, fontsize=5.2, loc="center left", bbox_to_anchor=(0.0, 0.42))
        panel(ax, "a", "MPC horizon: overshoot")
        # (b) MPC horizon: steady error against the exact-optimum offset
        ax = axes[0][1]
        for family in FAMILIES:
            rows = sorted(pick(P, family=family, x_scenario="nominal"), key=lambda r: r["x_horizon"])
            ls = "-" if family == "nominal" else DASH
            ax.plot([r["x_horizon"] for r in rows], [r["ss_mean_mm"] for r in rows],
                    color=STYLE["mpc"]["color"], linestyle=ls, marker="^", markersize=2.8,
                    linewidth=0.9)
            ax.plot([r["x_horizon"] for r in rows], [r["offset_structural_mm"] for r in rows],
                    color=INK, linestyle=ls, linewidth=0.6, marker="+", markersize=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "x", [5, 10, 20, 40, 80])
        log_ticks(ax, "y", [2, 5, 10, 20, 50])
        ax.set_xlabel("MPC horizon (s)", fontsize=6.5)
        ax.set_ylabel("Steady error against $-10$ mN (mm)", fontsize=6.5)
        ax.legend(handles=[Line2D([], [], color=STYLE["mpc"]["color"], marker="^", markersize=2.8,
                                  linewidth=0.9, label="simulated"),
                           Line2D([], [], color=INK, marker="+", markersize=4, linewidth=0.6,
                                  label="exact optimum of the cost")], fontsize=5.5)
        panel(ax, "b", "MPC horizon: steady offset")
        # (c) MPC iterations: optimality gap and settling time
        ax = axes[0][2]
        for family in FAMILIES:
            rows = sorted(pick(Q, family=family, x_scenario="nominal"),
                          key=lambda r: r["x_iterations"])
            ls = "-" if family == "nominal" else DASH
            ax.plot([r["x_iterations"] for r in rows],
                    [max(r["gap_transient_median"], 1e-12) for r in rows],
                    color=STYLE["mpc"]["color"], linestyle=ls, marker="^", markersize=2.8,
                    linewidth=0.9)
            ax.plot([r["x_iterations"] for r in rows],
                    [max(r["gap_transient_max"], 1e-12) for r in rows],
                    color=MUTED, linestyle=ls, marker="v", markersize=2.4, linewidth=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "x", [1, 5, 10, 20, 50, 100])
        ax.set_xlabel("Warm-started iteration budget", fontsize=6.5)
        ax.set_ylabel("Relative plan-cost gap, 0-100 s\n(values below $10^{-12}$ drawn there)", fontsize=6.2)
        ax.legend(handles=[Line2D([], [], color=STYLE["mpc"]["color"], marker="^", markersize=2.8,
                                  linewidth=0.9, label="median"),
                           Line2D([], [], color=MUTED, marker="v", markersize=2.4, linewidth=0.7,
                                  label="maximum"),
                           Line2D([], [], color=INK, linewidth=0.9, label="nominal design"),
                           Line2D([], [], color=INK, linewidth=0.9, linestyle=DASH,
                                  label="ensemble design")], fontsize=5.2, loc="lower left")
        panel(ax, "c", "MPC iterations: gap to the exact optimum")
        # (d) MPPI samples: steady error with seed range and structural offsets
        ax = axes[1][0]
        for family in FAMILIES:
            rows = sorted(pick(R, family=family, x_scenario="nominal"), key=lambda r: r["x_samples"])
            ls = "-" if family == "nominal" else DASH
            x = [r["x_samples"] for r in rows]
            ax.fill_between(x, [r["ss_mean_lo_mm"] for r in rows],
                            [r["ss_mean_hi_mm"] for r in rows], color=STYLE["mppi"]["color"],
                            alpha=0.18, linewidth=0)
            ax.plot(x, [r["ss_mean_mm"] for r in rows], color=STYLE["mppi"]["color"],
                    linestyle=ls, marker="D", markersize=2.6, linewidth=0.9)
            ax.plot(x, [r["offset_structural_mm"] for r in rows], color=INK, linestyle=ls,
                    linewidth=0.6)
        ax.set_xscale("log", base=2)
        log_ticks(ax, "x", [64, 128, 256, 512, 1024, 2048])
        ax.tick_params(axis="x", labelsize=5)
        ax.set_xlabel("MPPI samples", fontsize=6.5)
        ax.set_ylabel("Steady error against $-10$ mN (mm)", fontsize=6.5)
        ax.legend(handles=[Line2D([], [], color=STYLE["mppi"]["color"], marker="D", markersize=2.6,
                                  linewidth=0.9, label="simulated (band: 5 seeds)"),
                           Line2D([], [], color=INK, linewidth=0.6,
                                  label="exact optimum of the cost")], fontsize=5.3)
        panel(ax, "d", "MPPI samples: steady offset")
        # (e) MPPI rounds and temperature: J
        ax = axes[1][1]
        S2, S3 = _CACHE.get("S2_mppi_iterations_table"), _CACHE.get("S3_mppi_temperature_table")
        if S2 and S3:
            for family in FAMILIES:
                ls = "-" if family == "nominal" else DASH
                base_rounds = settings_of(family)["mppi"]["iterations"]
                rows = sorted(pick(S2, family=family, x_scenario="nominal"),
                              key=lambda r: r["x_iterations"])
                ax.plot([r["x_iterations"] / base_rounds for r in rows], [r["J"] for r in rows],
                        color=STYLE["mppi"]["color"], linestyle=ls, marker="D", markersize=2.6,
                        linewidth=0.9)
                rows = sorted(pick(S3, family=family, x_scenario="nominal"),
                              key=lambda r: r["x_temperature"])
                ax.plot([r["x_temperature"] for r in rows], [r["J"] for r in rows],
                        color="#c07a2c", linestyle=ls, marker="o", markersize=2.4, linewidth=0.9)
                rows = sorted(pick(R, family=family, x_scenario="nominal"),
                              key=lambda r: r["x_samples"])
                ax.plot([r["x_samples"] / 512 for r in rows], [r["J"] for r in rows],
                        color=MUTED, linestyle=ls, marker="s", markersize=2.2, linewidth=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Setting relative to the frozen design", fontsize=6.5)
            ax.set_ylabel("Objective $J$, nominal case", fontsize=6.5)
            ax.legend(handles=[Line2D([], [], color=STYLE["mppi"]["color"], marker="D",
                                      markersize=2.6, linewidth=0.9, label="rounds"),
                               Line2D([], [], color="#c07a2c", marker="o", markersize=2.4,
                                      linewidth=0.9, label="temperature"),
                               Line2D([], [], color=MUTED, marker="s", markersize=2.2,
                                      linewidth=0.8, label="samples")], fontsize=5.5)
        panel(ax, "e", "MPPI: rounds, temperature, samples")
        # (f) performance against computation
        ax = axes[1][2]
        if points:
            for p in points:
                color = STYLE[p["controller"]]["color"]
                eligible = p["all_settled"] and p["deadline_exceeded_fraction"] == 0
                if not math.isfinite(p["J"]):
                    continue
                ax.plot([p["cpu_ms_per_s"]], [p["J"]], linestyle="none",
                        marker=STYLE[p["controller"]]["marker"],
                        markersize=4.2 if p["baseline"] else 2.4, color=color,
                        markerfacecolor=color if p["family"] == "nominal" else "white",
                        markeredgewidth=0.6, alpha=1.0 if eligible else 0.35)
            for family in FAMILIES:
                front = sorted((p for p in points if p["family"] == family and p["nondominated_J"]),
                               key=lambda p: p["cpu_ms_per_s"])
                ax.step([p["cpu_ms_per_s"] for p in front], [p["J"] for p in front], where="post",
                        color=INK, linewidth=0.6, linestyle="-" if family == "nominal" else DASH)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Computation (ms of CPU per s of control)", fontsize=6.5)
            ax.set_ylabel("Objective $J$, nominal case", fontsize=6.5)
            handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"],
                              markersize=3, linestyle="none", label=STYLE[c]["label"])
                       for c in CONTROLLERS]
            handles += [Line2D([], [], color=INK, linewidth=0.6, label="nondominated")]
            ax.legend(handles=handles, fontsize=5.3, loc="upper right", ncol=2)
        panel(ax, "f", "Result against computation (large: frozen)")
        savefig(fig, "fig3_predictive_tradeoffs")
        plt.close(fig)


def figures():
    figure_resources()
    figure_stability()
    figure_predictive()


SECTIONS = {"bench": bench, "interval": interval, "horizon": horizon, "iterations": iterations,
            "samples": samples, "mppi": mppi_settings, "outcomes": outcomes,
            "tradeoff": tradeoff, "figures": figures}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(SECTIONS))
    args = parser.parse_args()
    chosen = args.only or list(SECTIONS)
    # Figures and the trade-off need the tables of the other sections.
    if "figures" in chosen or "tradeoff" in chosen:
        chosen = list(SECTIONS)
    for name in SECTIONS:
        if name in chosen:
            print(name)
            SECTIONS[name]()
    path = a3.OUT / "numbers.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    previous.update(clean(NUMBERS))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(previous, indent=1))
    print(f"wrote {a3.OUT}")


if __name__ == "__main__":
    main()
