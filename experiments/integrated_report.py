"""Tables and figures of the corrected integrated experiments (Recovery 3A, 3B, 3C).

Usage:
    python experiments/integrated_report.py [--root results/integrated]

Reads the datasets written by experiments/run_experiment.py under
<root>/phase3a, phase3b, phase3c (runs.csv, trajectories/) and the timing benchmark
(<root>/phase3c/benchmark/), and writes under <root>/report/:

    tables/*.csv and *.md     nominal comparison, outcomes per experiment, test ensemble,
                              timing, sensitivity tables
    figures/*.pdf, .png, .svg the six prioritized figures (catalog in report.md)
    report.md                 index of the tables and figures with their sources
    summary.json              the numbers quoted in the documents

Nothing is simulated here. A missing dataset is skipped and listed in report.md.
All results are numerical simulation results.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter  # noqa: E402

from cubesat_sim import viz  # noqa: E402
from cubesat_sim.integrated import viz as iviz  # noqa: E402
from cubesat_sim.stats import OUTCOMES, number  # noqa: E402

CONTROLLERS = ("pid", "lqr", "mpc", "mppi")
FAMILIES = ("nominal", "ensemble")
DESIGNS = [(c, f) for c in CONTROLLERS for f in FAMILIES]
ATT_FLOOR = 0.01      # arcsec: plotting floor of attitude errors on logarithmic axes
FORMATS = ("pdf", "png", "svg")
LEVEL = {name: i for i, name in enumerate(OUTCOMES)}
# sequential single-hue ramp for the ordered outcome levels (light = worse)
OUTCOME_COLORS = ["#d9d9d9", "#f1b8a4", "#c9dcf2", "#7fb2e5", "#1f5fae"]
OUTCOME_LABELS = ["invalid", "valid, not bounded", "bounded", "settled", "objectives met"]


def label(controller, family):
    return f"{viz.STYLE[controller]['label']} ({family})"


def read_runs(folder):
    path = Path(folder) / "runs.csv"
    if not path.is_file():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def val(row, key):
    return number(row.get(key))


def select(rows, controller=None, family=None, **where):
    out = []
    for r in rows:
        if controller and r["controller"] != controller:
            continue
        if family and r["family"] != family:
            continue
        if all(str(r.get(k)) == str(v) for k, v in where.items()):
            out.append(r)
    return out


def median(values):
    values = [v for v in values if math.isfinite(v)]
    return float(np.median(values)) if values else math.nan


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, str):
        return x
    return f"{x:.{digits}g}"


def write_table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(stem.with_suffix(f".{ext}"))
    plt.close(fig)


def design_legend(fig, ncol=4):
    handles = [Line2D([], [], color=viz.STYLE[c]["color"], marker=viz.STYLE[c]["marker"],
                      linestyle="-", label=viz.STYLE[c]["label"]) for c in CONTROLLERS]
    handles += [Line2D([], [], color="0.3", linestyle="-", label="nominal design"),
                Line2D([], [], color="0.3", linestyle=iviz.FAMILY_LINESTYLE["ensemble"],
                       marker="o", markerfacecolor="none", label="ensemble design")]
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol)


def curve(ax, rows, x, y, scale=1.0, agg=median, where=None, floor=None):
    """One line per design: aggregate of metric y against factor column x. `floor` is a
    lower plotting limit for logarithmic axes (values below it are drawn at the floor)."""
    for c, f in DESIGNS:
        mine = [r for r in select(rows, c, f) if where is None or where(r)]
        levels = sorted({val(r, x) for r in mine if math.isfinite(val(r, x))})
        ys = [agg([scale * val(r, y) for r in mine if val(r, x) == level]) for level in levels]
        if floor is not None:
            ys = [max(v, floor) if math.isfinite(v) else v for v in ys]
        s = viz.STYLE[c]
        ax.plot(levels, ys, color=s["color"], marker=s["marker"],
                linestyle=iviz.FAMILY_LINESTYLE[f],
                markerfacecolor=s["color"] if f == "nominal" else "none", linewidth=1.0)


def rate(rows, key="settled"):
    ok = [r for r in rows if r.get(key) in ("True", "true", "1", "1.0")]
    return len(ok) / len(rows) if rows else math.nan


def outcome_counts(rows):
    c = Counter(r["outcome"] for r in rows)
    return [c.get(name, 0) for name in OUTCOMES]


# ---------------------------------------------------------------------------------------

def nominal_tables(root, out, summary, missing):
    cols = [("outcome", None, "outcome"), ("settling_time_s", 1, "settling [s]"),
            ("ss_rms_error_m", 1e3, "SS pos. RMS [mm]"), ("overshoot_fraction", 100, "overshoot [%]"),
            ("ss_rms_att_error_arcsec", 1, "SS att. RMS [arcsec]"),
            ("peak_rate_deg_s", 1, "peak rate [deg/s]"),
            ("final_lateral_speed_m_s", 1e3, "lateral speed [mm/s]"),
            ("peak_wheel_momentum_frac", 1, "peak |h|/h_max"),
            ("impulse_N_s", 1, "impulse [N s]")]
    for scen in ("combined", "attitude", "translation", "off_axis"):
        rows = read_runs(root / "phase3a" / f"A0_nominal_{scen}")
        if rows is None:
            missing.append(f"A0_nominal_{scen}")
            continue
        durations = sorted({val(r, "duration_s") for r in rows})
        table = []
        for duration in durations:
            for c, f in DESIGNS:
                mine = [r for r in select(rows, c, f) if val(r, "duration_s") == duration]
                if not mine:
                    continue
                row = [label(c, f), f"{duration:.0f}", len(mine)]
                for key, scale, _ in cols:
                    if key == "outcome":
                        worst = min(mine, key=lambda r: LEVEL[r["outcome"]])["outcome"]
                        row.append(worst)
                    else:
                        row.append(median([scale * val(r, key) for r in mine]))
                table.append(row)
                summary.setdefault("nominal", {}).setdefault(scen, {})[
                    f"{c}/{f}/{duration:.0f}"] = dict(zip([k for k, _, _ in cols], row[3:]))
        write_table(out / "tables" / f"nominal_{scen}",
                    ["design", "duration [s]", "runs", *[name for _, _, name in cols]], table)


def outcome_table(root, out, summary, missing):
    table = []
    for phase in ("phase3a", "phase3b", "phase3c"):
        for folder in sorted((root / phase).glob("*")) if (root / phase).is_dir() else []:
            rows = read_runs(folder)
            if rows is None:
                continue
            for c, f in DESIGNS:
                mine = select(rows, c, f)
                if mine:
                    counts = outcome_counts(mine)
                    table.append([phase, folder.name, label(c, f), len(mine), *counts])
                    summary.setdefault("outcomes", {}).setdefault(folder.name, {})[
                        f"{c}/{f}"] = dict(zip(OUTCOMES, counts))
    if table:
        write_table(out / "tables" / "outcomes",
                    ["set", "experiment", "design", "runs", *OUTCOME_LABELS], table)


def figure_nominal(root, out, catalog, missing):
    folder = root / "phase3a" / "A0_nominal_combined"
    rows = read_runs(folder)
    if rows is None:
        return
    runs = []
    for c, f in DESIGNS:
        mine = [r for r in select(rows, c, f) if r["is_baseline"] == "True" and r["trajectory"]
                and r["controller_seed"] == "0"]
        if mine:
            runs.append({"controller": c, "family": f,
                         "arrays": dict(np.load(folder / mine[0]["trajectory"]))})
    if not runs:
        missing.append("trajectories of A0_nominal_combined")
        return
    spec = json.loads((folder / "conditions.json").read_text())
    scenario = spec[0]["scenario"] if isinstance(spec, list) else None
    settings = {"attitude_tolerance_arcsec": 60.0, "position_tolerance_m": 0.02,
                "wheel_momentum_warning_frac": 0.8}
    if scenario:
        settings.update({k: v for k, v in (scenario.get("metrics") or {}).items()
                         if k in settings})
    fig = iviz.maneuver_figure(runs, settings, {"h_max": 0.015}, t_max=300.0)
    save(fig, out / "figures" / "fig1_nominal_combined")
    catalog.append(("fig1_nominal_combined", "Nominal combined maneuver, all eight designs: "
                    "attitude error, axial position, thrust, largest wheel momentum and "
                    "lateral speed. Dashed lines: settling band (attitude), warning level "
                    "(momentum), 1 mm/s objective (lateral speed).",
                    "phase3a/A0_nominal_combined"))


def figure_disturbance(root, out, catalog, missing):
    force, torque = read_runs(root / "phase3a" / "A1_force"), read_runs(root / "phase3a" / "A2_torque")
    if force is None or torque is None:
        missing.append("A1_force or A2_torque")
        return
    with viz.ieee_style():
        fig, axes = viz.figure(2, 2, width="double", height=4.2)
        curve(axes[0, 0], force, "x_force", "settling_time_s", scale=1.0)
        curve(axes[1, 0], force, "x_force", "ss_rms_error_m", scale=1e3)
        curve(axes[0, 1], torque, "x_torque", "peak_wheel_momentum_frac")
        curve(axes[1, 1], torque, "x_torque", "ss_rms_att_error_arcsec", floor=ATT_FLOOR)
        for ax in axes[:, 0]:
            ax.axvspan(-0.015, -0.005, zorder=0, color="0.93", linewidth=0)
            ax.set_xlabel("External force [N]")
        for ax in axes[:, 1]:
            ax.set_xscale("symlog", linthresh=1e-6)
            ax.axvspan(0.0, 2e-6, zorder=0, color="0.93", linewidth=0)
            ax.set_xlabel("External torque [N m]")
        axes[1, 0].set_yscale("log")
        axes[1, 1].set_yscale("log")
        axes[1, 0].axhline(10.0, **viz.REFERENCE)
        axes[1, 1].axhline(30.0, **viz.REFERENCE)
        axes[0, 1].axhline(1.0, **viz.REFERENCE)
        axes[0, 0].set_ylabel("Settling time [s]")
        axes[1, 0].set_ylabel("SS position RMS [mm]")
        axes[0, 1].set_ylabel(r"Peak $|h_i|/h_{\max}$")
        axes[1, 1].set_ylabel("SS attitude RMS [arcsec]")
        design_legend(fig, ncol=6)
    save(fig, out / "figures" / "fig2_disturbances")
    catalog.append(("fig2_disturbances", "Sensitivity to the constant axial force (left, 400 s "
                    "runs) and to a constant body torque (right, 600 s runs). A missing "
                    "settling-time point means the run did not settle. Gray: tuning range. "
                    "Attitude errors below 0.01 arcsec are drawn at 0.01 arcsec. "
                    "Dashed: objectives (10 mm, 30 arcsec) and the momentum capacity.",
                    "phase3a/A1_force, phase3a/A2_torque"))


def outcome_matrix(ax, rows, conditions, labels):
    """Heat map of the worst outcome of each design (rows) in each condition (columns)."""
    Z = np.full((len(DESIGNS), len(conditions)), np.nan)
    for i, (c, f) in enumerate(DESIGNS):
        for j, cond in enumerate(conditions):
            mine = select(rows, c, f, condition=cond)
            if mine:
                Z[i, j] = min(LEVEL[r["outcome"]] for r in mine)
    cmap = ListedColormap(OUTCOME_COLORS)
    cmap.set_bad("white")
    ax.imshow(np.ma.masked_invalid(Z), cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5.5), 5),
              aspect="auto")
    ax.set_xticks(np.arange(-0.5, len(conditions)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DESIGNS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(len(conditions)), labels, rotation=90)
    ax.set_yticks(range(len(DESIGNS)), [label(c, f) for c, f in DESIGNS])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return Z


def outcome_legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=name)
               for color, name in zip(OUTCOME_COLORS, OUTCOME_LABELS)]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, handlelength=1.0)


def figure_plant(root, out, catalog, missing, summary):
    rows = read_runs(root / "phase3a" / "D_plant")
    if rows is None:
        missing.append("D_plant")
        return
    factors = [("x_mass", "m", "kg"), ("x_inertia", "J×", ""), ("x_inertia_rotation", "rot", "°"),
               ("x_thrust", "ηT", ""), ("x_wheels", "ηw", ""), ("x_offset", "off", "")]
    base = next(r for r in rows if r["is_baseline"] == "True")
    conditions, labels, seen = [], [], set()
    for column, name, unit in factors:
        levels = {}
        for r in rows:
            others = all(r[c] == base[c] for c, _, _ in factors if c != column)
            if others and r["condition"] not in levels.values():
                levels.setdefault(r[column], r["condition"])
        def key(item):
            x = number(item[0])
            return x if math.isfinite(x) else float(str(item[0]).replace("mm", "") or 0)
        for level, cond in sorted(levels.items(), key=key):
            if cond in seen:
                continue
            seen.add(cond)
            conditions.append(cond)
            labels.append("baseline" if level == base[column] else f"{name} {level}{unit}")
    with viz.ieee_style():
        fig, axes = viz.figure(1, 1, width="double", height=3.2)
        Z = outcome_matrix(axes[0, 0], rows, conditions, labels)
        outcome_legend(fig)
    save(fig, out / "figures" / "fig3_plant_robustness")
    summary["plant_matrix"] = {"conditions": labels, "designs": [label(c, f) for c, f in DESIGNS],
                               "levels": np.where(np.isnan(Z), -1, Z).astype(int).tolist()}
    catalog.append(("fig3_plant_robustness", "Outcome of every design when one true-plant "
                    "parameter differs from the nominal model (400 s runs; MPPI: worst of its "
                    "seeds): mass, inertia scale, principal-axis rotation, thrust and wheel "
                    "effectiveness, thrust-line offset.", "phase3a/D_plant"))


def figure_noise(root, out, catalog, missing):
    rows = read_runs(root / "phase3b" / "G_sensor_noise")
    if rows is None:
        missing.append("G_sensor_noise")
        return
    panels = [("x_attitude", "ss_rms_att_error_arcsec", 1.0, "Attitude noise [arcsec]",
               "SS attitude RMS [arcsec]", (0.0, 20.0), 30.0),
              ("x_rate", "ss_rms_att_error_arcsec", 1.0, "Rate noise [deg/s]",
               "SS attitude RMS [arcsec]", (0.0, 0.002), 30.0),
              ("x_position", "ss_rms_error_m", 1e3, "Position noise [m]",
               "SS position RMS [mm]", (0.0, 0.005), 10.0),
              ("x_velocity", "ss_rms_error_m", 1e3, "Velocity noise [m/s]",
               "SS position RMS [mm]", (0.0, 0.0005), 10.0)]
    base = next(r for r in rows if r["is_baseline"] == "True")
    xs = [p[0] for p in panels]
    with viz.ieee_style():
        fig, axes = viz.figure(2, 2, width="double", height=4.2)
        for ax, (x, y, scale, xlabel, ylabel, envelope, objective) in zip(axes.ravel(), panels):
            others = [c for c in xs if c != x]
            curve(ax, rows, x, y, scale=scale, floor=ATT_FLOOR if "att" in y else None,
                  where=lambda r, others=others: all(r[c] == base[c] for c in others))
            ax.axvspan(*envelope, zorder=0, color="0.93", linewidth=0)
            ax.axhline(objective, **viz.REFERENCE)
            levels = sorted({val(r, x) for r in rows})
            ax.set_xscale("symlog", linthresh=levels[1])
            ax.set_xlim(-0.3 * levels[1], 1.3 * levels[-1])
            ax.set_xticks(levels, [f"{v:g}" for v in levels])
            ax.tick_params(axis="x", which="minor", bottom=False)
            ax.tick_params(axis="x", labelrotation=30)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
            ax.set(xlabel=xlabel, ylabel=ylabel)
        design_legend(fig, ncol=6)
    save(fig, out / "figures" / "fig4_sensor_noise")
    catalog.append(("fig4_sensor_noise", "Steady-state error against white sensor noise, one "
                    "sensor at a time (median of three noise realizations, 400 s runs). Gray: "
                    "tuning range. Dashed: objectives.", "phase3b/G_sensor_noise"))


def figure_generalization(root, out, catalog, missing):
    rows = read_runs(root / "phase3b" / "J_generalization")
    if rows is None:
        missing.append("J_generalization")
        return
    base = next(r for r in rows if r["is_baseline"] == "True")
    cols = ["x_angle", "x_step", "x_rate", "x_momentum"]
    def only(x):
        return lambda r: all(r[c] == base[c] for c in cols if c != x)
    with viz.ieee_style():
        fig, axes = viz.figure(2, 2, width="double", height=4.2)
        curve(axes[0, 0], rows, "x_angle", "settling_time_s", where=only("x_angle"))
        curve(axes[1, 0], rows, "x_angle", "final_lateral_speed_m_s", scale=1e3,
              where=only("x_angle"))
        curve(axes[0, 1], rows, "x_step", "settling_time_s", where=only("x_step"))
        curve(axes[1, 1], rows, "x_step", "overshoot_fraction", scale=100.0,
              where=only("x_step"))
        for ax in axes[:, 0]:
            ax.axvspan(0.0, 30.0, zorder=0, color="0.93", linewidth=0)
            ax.set_xlabel("Initial attitude error [deg]")
        for ax in axes[:, 1]:
            ax.axvspan(0.5, 2.0, zorder=0, color="0.93", linewidth=0)
            ax.set_xscale("log")
            ax.set_xlabel("Displacement [m]")
        axes[1, 0].set_yscale("log")
        axes[1, 0].axhline(1.0, **viz.REFERENCE)
        axes[1, 1].axhline(5.0, **viz.REFERENCE)
        axes[0, 0].set_ylabel("Settling time [s]")
        axes[0, 1].set_ylabel("Settling time [s]")
        axes[1, 0].set_ylabel("Final lateral speed [mm/s]")
        axes[1, 1].set_ylabel("Overshoot [%]")
        design_legend(fig, ncol=6)
    save(fig, out / "figures" / "fig5_generalization")
    catalog.append(("fig5_generalization", "Maneuvers other than the nominal one (600 s runs): "
                    "initial attitude error (left) and displacement (right). A missing "
                    "settling-time point means the run did not settle. Gray: tuning range. "
                    "Attitude errors below 0.01 arcsec are drawn at 0.01 arcsec. "
                    "Dashed: objectives.", "phase3b/J_generalization"))


def timing(root, out, catalog, missing, summary):
    bench = root / "phase3c" / "benchmark"
    if not (bench / "designs.csv").is_file():
        missing.append("phase3c/benchmark")
        return None
    with open(bench / "designs.csv", newline="") as f:
        designs = list(csv.DictReader(f))
    table = [[label(r["controller"], r["family"]), 1e3 * float(r["synthesis_s"]),
              float(r["first_call_s"]), 1e3 * float(r["cold_update_s"]),
              1e3 * float(r["median_s"]), 1e3 * float(r["p99_s"]), 1e3 * float(r["max_s"]),
              float(r["utilization_p99"]), float(r["deadline_exceeded_fraction"])]
             for r in designs]
    write_table(out / "tables" / "timing",
                ["design", "synthesis [ms]", "first call incl. JIT [s]", "cold update [ms]",
                 "median [ms]", "p99 [ms]", "max [ms]", "p99 / T_c", "updates over T_c"], table)
    summary["timing"] = {r[0]: dict(zip(["synthesis_ms", "first_call_s", "cold_ms", "median_ms",
                                         "p99_ms", "max_ms", "p99_util", "over_deadline"], r[1:]))
                         for r in table}
    variants = []
    if (bench / "variants.csv").is_file():
        with open(bench / "variants.csv", newline="") as f:
            variants = list(csv.DictReader(f))
        write_table(out / "tables" / "timing_variants",
                    ["controller", "factor", "value", "median [ms]", "p99 [ms]", "max [ms]"],
                    [[r["controller"], r["factor"], r["value"], 1e3 * float(r["median_s"]),
                      1e3 * float(r["p99_s"]), 1e3 * float(r["max_s"])] for r in variants])
    return designs, variants


def figure_computation(root, out, catalog, missing, summary):
    result = timing(root, out, catalog, missing, summary)
    sets = {"mpc iterations": ("Q_mpc_iterations", "x_iterations", "mpc", "iterations"),
            "mpc horizon": ("P_mpc_horizon", "x_horizon", "mpc", "horizon_s"),
            "mppi samples": ("R_mppi_samples", "x_samples", "mppi", "samples"),
            "mppi rounds": ("S_mppi_iterations", "x_iterations", "mppi", "iterations")}
    data = {name: read_runs(root / "phase3c" / s[0]) for name, s in sets.items()}
    update = read_runs(root / "phase3c" / "O_update_interval")
    if result is None or update is None or any(v is None for v in data.values()):
        missing.append("figure 6 inputs (benchmark, O, P, Q, R, S)")
        return
    designs, variants = result
    with viz.ieee_style():
        fig, axes = viz.figure(2, 3, width="double", height=4.4)
        ax = axes[0, 0]
        x = np.arange(len(CONTROLLERS))
        for k, f in enumerate(FAMILIES):
            med = [1e3 * float(next(r for r in designs if r["controller"] == c
                                    and r["family"] == f)["median_s"]) for c in CONTROLLERS]
            p99 = [1e3 * float(next(r for r in designs if r["controller"] == c
                                    and r["family"] == f)["p99_s"]) for c in CONTROLLERS]
            for i, c in enumerate(CONTROLLERS):
                ax.bar(x[i] + (k - 0.5) * 0.38, med[i], width=0.34, color=viz.STYLE[c]["color"],
                       alpha=1.0 if f == "nominal" else 0.45, linewidth=0)
                ax.plot([x[i] + (k - 0.5) * 0.38] * 2, [med[i], p99[i]], color="0.2", linewidth=0.8)
        ax.axhline(500.0, **viz.REFERENCE)
        ax.set_yscale("log")
        ax.set_xticks(x, [viz.STYLE[c]["label"] for c in CONTROLLERS])
        ax.set_ylabel("Update latency [ms]")
        ax.set_title("median, line to p99; pale: ensemble", fontsize=6)
        # update interval
        ax = axes[1, 0]
        curve(ax, update, "x_update_interval", "ss_rms_att_error_arcsec",
              where=lambda r: r["x_scenario"] == "nominal", floor=ATT_FLOOR)
        ax.set(xscale="log", yscale="log", xlabel="Update interval [s]",
               ylabel="SS attitude RMS [arcsec]")
        ax.axhline(30.0, **viz.REFERENCE)
        # performance against computation for the four budget sweeps
        for ax, (name, (folder, column, controller, factor)) in zip(
                [axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]], sets.items()):
            rows = [r for r in data[name] if r["x_scenario"] == "nominal"]
            latency = {float(v["value"]): 1e3 * float(v["median_s"]) for v in variants
                       if v["controller"] == controller and v["factor"] == factor}
            s = viz.STYLE[controller]
            for f in FAMILIES:
                mine = select(rows, controller, f)
                levels = sorted({val(r, column) for r in mine})
                ys = [median([1e3 * val(r, "ss_rms_error_m") for r in mine
                              if val(r, column) == level]) for level in levels]
                ok = [rate([r for r in mine if val(r, column) == level]) for level in levels]
                ax.plot(levels, ys, color=s["color"], marker=s["marker"],
                        linestyle=iviz.FAMILY_LINESTYLE[f],
                        markerfacecolor=s["color"] if f == "nominal" else "none", linewidth=1.0)
                for level, y, r_ok in zip(levels, ys, ok):
                    if r_ok < 1.0 and math.isfinite(y):
                        ax.plot([level], [y], marker="x", color="0.2", markersize=5,
                                linestyle="none")
            ax.axhline(10.0, **viz.REFERENCE)
            ax.set(xscale="log", yscale="log", xlabel=name.split()[1].capitalize() +
                   (" [s]" if "horizon" in name else ""), ylabel="SS position RMS [mm]")
            ax.set_xticks(levels, [f"{v:g}" for v in levels])
            ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
            plain = FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
            ax.set_title(f"{viz.STYLE[controller]['label']}: " + ", ".join(
                f"{k:g}: {v:.2g} ms" for k, v in sorted(latency.items())[::2]), fontsize=5)
        design_legend(fig, ncol=6)
    save(fig, out / "figures" / "fig6_computation")
    catalog.append(("fig6_computation", "Computation. Top left: update latency of the frozen "
                    "designs on the benchmark host (dashed: the 0.5 s update interval). Bottom "
                    "left: steady-state pointing against the update interval. Other panels: "
                    "steady-state position error of the nominal maneuver against one budget "
                    "setting of the MPC or MPPI (titles give the measured median latency of "
                    "the nominal design at some levels; a cross marks levels where not every "
                    "run settled).", "phase3c/benchmark, O, P, Q, R, S"))


def test_ensemble(root, out, summary, missing):
    rows = read_runs(root / "phase3b" / "L_test_ensemble")
    if rows is None:
        missing.append("L_test_ensemble")
        return
    keys = [("settling_time_s", 1, "settling [s]"), ("ss_rms_error_m", 1e3, "SS pos. RMS [mm]"),
            ("ss_rms_att_error_arcsec", 1, "SS att. RMS [arcsec]"),
            ("overshoot_fraction", 100, "overshoot [%]"),
            ("final_lateral_speed_m_s", 1e3, "lateral speed [mm/s]"),
            ("peak_rate_deg_s", 1, "peak rate [deg/s]"),
            ("peak_wheel_momentum_frac", 1, "peak |h|/h_max")]
    table = []
    for c, f in DESIGNS:
        mine = select(rows, c, f)
        if not mine:
            continue
        counts = outcome_counts(mine)
        row = [label(c, f), len(mine), f"{100 * (counts[3] + counts[4]) / len(mine):.0f}",
               f"{100 * counts[4] / len(mine):.0f}"]
        for key, scale, _ in keys:
            values = [scale * val(r, key) for r in mine]
            finite = [v for v in values if math.isfinite(v)]
            row += [median(values), max(finite) if finite else math.nan]
        table.append(row)
        summary.setdefault("test_ensemble", {})[f"{c}/{f}"] = {
            "runs": len(mine), "settled_pct": float(row[2]), "objectives_pct": float(row[3]),
            **{key: {"median": row[4 + 2 * i], "max": row[5 + 2 * i]}
               for i, (key, _, _) in enumerate(keys)}}
    header = ["design", "runs", "settled [%]", "objectives met [%]"]
    for _, _, name in keys:
        header += [f"{name} median", "max"]
    write_table(out / "tables" / "test_ensemble", header, table)


def sensitivity_tables(root, out):
    """Median of the main metrics at every level of every swept factor."""
    keys = [("settling_time_s", 1), ("ss_rms_error_m", 1e3), ("ss_rms_att_error_arcsec", 1),
            ("final_lateral_speed_m_s", 1e3), ("peak_wheel_momentum_frac", 1),
            ("overshoot_fraction", 100)]
    for phase in ("phase3a", "phase3b", "phase3c"):
        for folder in sorted((root / phase).glob("*")) if (root / phase).is_dir() else []:
            rows = read_runs(folder)
            if not rows:
                continue
            factors = [k for k in rows[0] if k.startswith("x_")]
            if not factors:
                continue
            table = []
            groups = defaultdict(list)
            for r in rows:
                groups[(r["condition"], r["controller"], r["family"])].append(r)
            for (cond, c, f), mine in sorted(groups.items()):
                worst = min(mine, key=lambda r: LEVEL[r["outcome"]])["outcome"]
                table.append([cond, *[mine[0][k] for k in factors], label(c, f), len(mine), worst,
                              *[median([s * val(r, k) for r in mine]) for k, s in keys]])
            write_table(out / "tables" / f"levels_{folder.name}",
                        ["condition", *[k[2:] for k in factors], "design", "runs",
                         "worst outcome", "settling [s]", "SS pos. RMS [mm]",
                         "SS att. RMS [arcsec]", "lateral speed [mm/s]", "peak |h|/h_max",
                         "overshoot [%]"], table)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "integrated")
    args = parser.parse_args()
    root, out = args.root, args.root / "report"
    out.mkdir(parents=True, exist_ok=True)
    summary, catalog, missing = {}, [], []
    nominal_tables(root, out, summary, missing)
    outcome_table(root, out, summary, missing)
    test_ensemble(root, out, summary, missing)
    sensitivity_tables(root, out)
    figure_nominal(root, out, catalog, missing)
    figure_disturbance(root, out, catalog, missing)
    figure_plant(root, out, catalog, missing, summary)
    figure_noise(root, out, catalog, missing)
    figure_generalization(root, out, catalog, missing)
    figure_computation(root, out, catalog, missing, summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    lines = ["# Report of the corrected integrated experiments", "",
             "Generated by `experiments/integrated_report.py` from the datasets under "
             "`results/integrated/`. Numerical simulation results only.", "", "## Figures", "",
             "| File (pdf, png, svg) | Content | Source dataset |", "|---|---|---|"]
    lines += [f"| `figures/{name}` | {text} | `{source}` |" for name, text, source in catalog]
    lines += ["", "## Tables", "", "| File (csv, md) | Content |", "|---|---|"]
    for path in sorted((out / "tables").glob("*.md")):
        lines.append(f"| `tables/{path.stem}` | "
                     f"{'per-level medians of one experiment' if path.stem.startswith('levels_') else path.stem.replace('_', ' ')} |")
    if missing:
        lines += ["", "## Missing inputs", "", *[f"- {m}" for m in missing]]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-(len(missing) + 3):] if missing else ["report written"]))


if __name__ == "__main__":
    main()
