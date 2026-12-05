"""Tables, figures and numbers of the Phase 3A report, from the saved datasets only.

    python experiments/phase3a_analysis.py [--only canonical A B C D E F] [--formats pdf svg]

Reads   results/phase3a/<dataset>/ (experiments), results/phase3a/canonical/ and
        results/phase2a/evaluation/ (historical), results/phase3a/consistency/
Writes  results/phase3a/report/tables/*.csv and *.tex
        results/phase3a/report/figures/*.pdf, *.svg, *.png
        results/phase3a/report/numbers.json   (every number quoted in docs/phase3a_results.md)

Nothing here simulates, except the evaluation of the frozen MPC law on a grid of states
(static_law), which is a property of the design and not an experiment.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import analysis as an  # noqa: E402
from cubesat_sim import stats  # noqa: E402
from cubesat_sim.config import load_controllers, load_scenario  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.runner import load_dataset  # noqa: E402
from cubesat_sim.viz import STYLE, WIDTH_IN, ieee_style, save  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after viz selected the backend)

BASE = ROOT / "results/phase3a"
OUT = BASE / "report"
CONTROLLERS = ("pid", "lqr", "mpc", "mppi")
FAMILIES = ("nominal", "ensemble")
FAMILY_FILES = {"nominal": "config/control/matched.yaml",
                "ensemble": "config/control/ensemble_matched.yaml"}
FAMILY_TITLE = {"nominal": "Nominally tuned", "ensemble": "Ensemble tuned"}
M_NOM, F_MAX, T_C, DT, F_NOM = 11.0, 0.1, 0.5, 0.05, -0.01
NUMBERS = {}
FORMATS = ["pdf", "svg", "png"]


# --- helpers ----------------------------------------------------------------------------

def num(value):
    return stats.number(value)


def designs():
    """{family: {controller: settings}} and the LQR gains {family: (K_p, K_v)}."""
    scenario = load_scenario(ROOT / "config/scenarios/nominal_matched.yaml")
    settings = {f: load_controllers(ROOT / p) for f, p in FAMILY_FILES.items()}
    gains = {}
    for family in FAMILIES:
        lqr = build_controller("lqr", scenario.nominal_plant, scenario.reference,
                               settings[family]["lqr"])
        gains[family] = tuple(lqr.design["K"])
    return settings, gains, scenario


def load(name):
    folder = BASE / name
    if not (folder / "runs.csv").is_file():
        print(f"  ({name}: no dataset, skipped)")
        return None
    data = load_dataset(folder)
    data["folder"] = folder
    return data


def units(rows, metrics, extra=()):
    """One row per (controller, family, condition): mean over the controller seeds, with
    `<metric>__lo` and `__hi` (minimum and maximum over the seeds)."""
    out = stats.aggregate_replications(rows, metrics, unit=("controller", "family",
                                                            "condition", "replicate"))
    members = stats.groups(rows, ("controller", "family", "condition", "replicate"))
    for record, group in zip(out, members.values()):
        for metric in metrics:
            values = [num(r.get(metric)) for r in group if not stats.is_failed(r)]
            values = [v for v in values if math.isfinite(v)]
            record[f"{metric}__lo"] = min(values) if values else math.nan
            record[f"{metric}__hi"] = max(values) if values else math.nan
        outcomes = [r["outcome"] for r in group]
        record["outcome_worst"] = min(outcomes, key=stats.OUTCOMES.index)
        record["outcomes"] = "/".join(f"{outcomes.count(o)} {o}" for o in stats.OUTCOMES
                                      if o in outcomes)
    return out


def pick(rows, **where):
    def same(a, b):
        if isinstance(b, float) and isinstance(a, (int, float)):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
        return a == b
    return [r for r in rows if all(same(r.get(k), v) for k, v in where.items())]


def write_table(name, rows, columns, formats=None, caption=""):
    """CSV (full precision) and a LaTeX tabular (formatted). columns: [(key, header)]."""
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    formats = formats or {}
    with open(OUT / "tables" / f"{name}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([key for key, _ in columns])
        for row in rows:
            writer.writerow([row.get(key, "") for key, _ in columns])

    def cell(row, key):
        value = row.get(key, "")
        if isinstance(value, float):
            if not math.isfinite(value):
                return "--"
            return format(value, formats.get(key, ".3g"))
        return str(value).replace("_", r"\_").replace("%", r"\%")

    lines = [f"% {caption}", r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline",
             " & ".join(h for _, h in columns) + r" \\", r"\hline"]
    lines += [" & ".join(cell(row, key) for key, _ in columns) + r" \\" for row in rows]
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def panels(n_rows, width="double", height=None, sharey="row", sharex=True):
    fig, axes = plt.subplots(n_rows, 2, figsize=(WIDTH_IN[width], height or 1.6 * n_rows + 0.5),
                             squeeze=False, constrained_layout=True, sharey=sharey,
                             sharex=sharex)
    for ax, family in zip(axes[0], FAMILIES):
        ax.set_title(FAMILY_TITLE[family])
    return fig, axes


def legend(fig, ax, ncol=4, extra=()):
    handles, labels = ax.get_legend_handles_labels()
    seen, h2, l2 = set(), [], []
    for h, l in zip(list(handles) + [e[0] for e in extra], list(labels) + [e[1] for e in extra]):
        if l not in seen:
            seen.add(l)
            h2.append(h)
            l2.append(l)
    fig.legend(h2, l2, loc="outside upper center", ncol=min(ncol, len(l2)))


def savefig(fig, name):
    save(fig, OUT / "figures" / name, formats=FORMATS)


def curve(ax, x, y, lo, hi, controller, **kw):
    s = dict(STYLE[controller])
    ax.plot(x, y, markersize=3, linewidth=1.0, **{**s, **kw})
    if controller == "mppi" and lo is not None:
        ax.fill_between(x, lo, hi, color=s["color"], alpha=0.2, linewidth=0)


def sweep_figure(table, x, metrics, xlabel, name, x_scale=1.0, envelope=None, marks=(),
                 where=None, log_x=False, references=None):
    """One row of panels per metric, one column per family; x is a factor column.
    metrics: [(column, label, scale, log_y)]. references: {metric: f(ax, family)}."""
    with ieee_style():
        fig, axes = panels(len(metrics))
        for i, (metric, label, scale, log_y) in enumerate(metrics):
            for j, family in enumerate(FAMILIES):
                ax = axes[i][j]
                if envelope:
                    ax.axvspan(envelope[0] * x_scale, envelope[1] * x_scale, color="0.9",
                               linewidth=0)
                for mark in marks:
                    ax.axvline(mark * x_scale, color="0.5", linewidth=0.5, linestyle=":")
                for controller in CONTROLLERS:
                    rows = sorted(pick(table, controller=controller, family=family,
                                       **(where or {})), key=lambda r: r[x])
                    xs = np.array([r[x] * x_scale for r in rows])
                    ys = np.array([r[metric] * scale for r in rows])
                    lo = np.array([r[f"{metric}__lo"] * scale for r in rows])
                    hi = np.array([r[f"{metric}__hi"] * scale for r in rows])
                    curve(ax, xs, ys, lo, hi, controller)
                if references and metric in references:
                    references[metric](ax, family)
                if log_y == "symlog":
                    ax.set_yscale("symlog", linthresh=1.0)
                    ax.set_ylim(bottom=0)
                elif log_y:
                    ax.set_yscale("log")
                if log_x:
                    ax.set_xscale("log")
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(metrics) - 1:
                    ax.set_xlabel(xlabel)
        legend(fig, axes[0][0])
        savefig(fig, name)


def trajectory(data, run_id):
    path = data["folder"] / "trajectories" / f"{run_id}.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def static_law(family, name="mpc", errors=np.linspace(-0.03, 0.08, 45)):
    """Command of a frozen design at rest as a function of the position error (the
    controller is iterated at a fixed state until its warm start has converged)."""
    settings, _, scenario = designs()
    controller = build_controller(name, scenario.nominal_plant, scenario.reference,
                                  settings[family][name])
    import jax
    step = jax.jit(lambda t, y, state: controller(t, y, state))
    out = []
    for e in errors:
        y = np.array([scenario.reference.position - e, 0.0])
        state, u = controller.init_state, 0.0
        for k in range(6):
            u, state = step(k * T_C, y, state)
        out.append(float(u))
    return np.asarray(errors), np.asarray(out)


# --- canonical dataset ------------------------------------------------------------------

def canonical_rows(summary, set_name):
    rows = []
    for family, by_controller in summary["sets"][set_name].items():
        for controller, entry in by_controller.items():
            for run in entry["runs"]:
                m = run["metrics"]
                row = {"controller": controller, "family": family,
                       "condition": run["scenario"], "replicate": 0,
                       "controller_seed": run["seed"], "J": run["objective"],
                       "status": "ok", **{k: v for k, v in m.items()
                                          if not isinstance(v, (list, dict))}}
                for i, window in enumerate(m.get("windows") or []):
                    row.update({f"w{i}_{k}": v for k, v in window.items()})
                row.setdefault("bounded", None)
                row.update(stats.classify(row))
                rows.append(row)
    return rows


def canonical():
    new_path, old_path = BASE / "canonical/summary.json", ROOT / "results/phase2a/evaluation/summary.json"
    if not new_path.is_file():
        print("  (canonical: no dataset, skipped)")
        return
    new, old = json.loads(new_path.read_text()), json.loads(old_path.read_text())
    table, paired_table, numbers = [], [], {}
    for set_name in new["sets"]:
        rows = canonical_rows(new, set_name)
        scen = stats.aggregate_replications(rows, ["J", "ss_rms_error_m", "overshoot_fraction",
                                                   "settling_time_s", "iae_m_s"],
                                            unit=("controller", "family", "condition"))
        for controller in CONTROLLERS:
            for family in FAMILIES:
                mine = pick(rows, controller=controller, family=family)
                units_ = pick(scen, controller=controller, family=family)
                risk = stats.risk_levels(mine, "J", unit=("condition",))
                e_new = new["sets"][set_name][family][controller]
                e_old = old["sets"][set_name][family][controller]
                settled_env = np.mean([u["settled"] for u in units_])
                met_env = np.mean([u["objectives_met"] for u in units_])
                seed_std = [u["J__seed_std"] for u in units_
                            if math.isfinite(u["J__seed_std"])]
                lo, hi = stats.mean_interval([u["J"] for u in units_
                                              if math.isfinite(u["J"])])
                record = {
                    "set": set_name, "controller": controller, "family": family,
                    "scenarios": len(units_), "runs": len(mine),
                    "J_phase2a": e_old["objective"], "J_run": e_new["objective"],
                    "J_run_mean": risk["run"]["mean"], "J_run_cvar": risk["run"]["cvar"],
                    "J_scenario": risk["scenario"]["risk"],
                    "J_scenario_mean": risk["scenario"]["mean"],
                    "J_scenario_cvar": risk["scenario"]["cvar"],
                    "J_mean_ci_low": lo, "J_mean_ci_high": hi,
                    "settled_phase2a": f"{e_old['settled']}/{e_old['n']}",
                    "settled_runs": f"{e_new['settled']}/{e_new['n']}",
                    "settled_rate": settled_env, "objectives_met_rate": met_env,
                    "bounded_rate": np.mean([u["bounded"] for u in units_]),
                    "valid_rate": np.mean([u["valid"] for u in units_]),
                    "J_seed_std_median": float(np.median(seed_std)) if seed_std else math.nan,
                    "J_scenario_std": float(np.std([u["J"] for u in units_
                                                    if math.isfinite(u["J"])], ddof=1))
                    if len(units_) > 1 else math.nan,
                    "ss_rms_median_mm": 1e3 * float(np.nanmedian(
                        [u["ss_rms_error_m"] for u in units_])),
                    "ss_rms_median_mm_phase2a": 1e3 * e_old["metrics"]["ss_rms_error_m"].get(
                        "median", math.nan),
                    "overshoot_median_pct": 1e2 * float(np.nanmedian(
                        [u["overshoot_fraction"] for u in units_])),
                    "settling_median_s": float(np.nanmedian(
                        [u["settling_time_s"] for u in units_])),
                }
                if e_new.get("windows"):
                    for i, w in enumerate(e_new["windows"]):
                        record[f"w{i}_rms_median_mm"] = 1e3 * w["rms_error_m"]["median"]
                        record[f"w{i}_rms_median_mm_phase2a"] = \
                            1e3 * e_old["windows"][i]["rms_error_m"]["median"]
                table.append(record)
            if len(pick(scen, controller=controller, family="nominal")) > 1:
                pd = stats.paired_differences(pick(scen, controller=controller), "J", "family",
                                              "nominal", "ensemble", ("condition",))[0]
                diffs = {}
                for u in pick(scen, controller=controller):
                    diffs.setdefault(u["condition"], {})[u["family"]] = u["J"]
                d = [{"condition": c, "replicate": 0, "d": v["ensemble"] - v["nominal"]}
                     for c, v in diffs.items() if all(math.isfinite(v.get(f, math.nan))
                                                      for f in FAMILIES)]
                _, blo, bhi = stats.cluster_bootstrap(d, "d", cluster=("condition",))
                med = stats.bootstrap_interval([x["d"] for x in d], np.median)
                paired_table.append({
                    "set": set_name, "controller": controller, "pairs": pd["n_pairs"],
                    "incomplete": pd["n_incomplete"], "mean_change": pd["mean"],
                    "ci_low": pd["ci_low"], "ci_high": pd["ci_high"],
                    "boot_low": blo, "boot_high": bhi, "median_change": pd["q50"],
                    "median_low": med[0], "median_high": med[1],
                    "fraction_improved": pd["fraction_b_lower"],
                    "sign_test_p": pd["sign_test_p"]})
    write_table("canonical_families", table, [
        ("set", "Set"), ("controller", "Controller"), ("family", "Family"),
        ("J_phase2a", "$J$ Phase 2A"), ("J_run", "$J$ runs"), ("J_scenario", "$J$ scenarios"),
        ("J_scenario_mean", "mean"), ("J_scenario_cvar", "CVaR"),
        ("settled_phase2a", "settled 2A"), ("settled_runs", "settled"),
        ("settled_rate", "settled rate"), ("objectives_met_rate", "objectives met"),
        ("bounded_rate", "bounded"), ("valid_rate", "valid"),
        ("J_seed_std_median", "seed std"), ("J_scenario_std", "scenario std"),
        ("ss_rms_median_mm", "SS RMS mm"), ("ss_rms_median_mm_phase2a", "SS RMS mm 2A"),
        ("overshoot_median_pct", "overshoot \\%"), ("settling_median_s", "settling s"),
        ("J_run_mean", "run mean"), ("J_run_cvar", "run CVaR"),
        ("J_mean_ci_low", "ci low"), ("J_mean_ci_high", "ci high"),
        ("scenarios", "scenarios"), ("runs", "runs"),
        ("w0_rms_median_mm", "w0"), ("w1_rms_median_mm", "w1"), ("w2_rms_median_mm", "w2"),
        ("w0_rms_median_mm_phase2a", "w0 2A"), ("w1_rms_median_mm_phase2a", "w1 2A"),
        ("w2_rms_median_mm_phase2a", "w2 2A")],
        {k: ".2f" for k in ("J_phase2a", "J_run", "J_scenario", "J_scenario_mean",
                            "J_scenario_cvar", "settled_rate", "objectives_met_rate")},
        "Canonical comparison of the design families")
    write_table("canonical_paired", paired_table, [
        ("set", "Set"), ("controller", "Controller"), ("pairs", "Pairs"),
        ("incomplete", "Incomplete"), ("mean_change", "Mean change"), ("ci_low", "CI low"),
        ("ci_high", "CI high"), ("boot_low", "boot low"), ("boot_high", "boot high"),
        ("median_change", "Median change"), ("median_low", "med low"),
        ("median_high", "med high"), ("fraction_improved", "Improved"),
        ("sign_test_p", "Sign test $p$")], caption="Ensemble minus nominal, per scenario")
    NUMBERS["canonical"] = {"table": table, "paired": paired_table}

    # figure: objective at scenario level and settling rate, test set
    with ieee_style():
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN["double"], 2.2),
                                 constrained_layout=True)
        x = np.arange(len(CONTROLLERS))
        for k, family in enumerate(FAMILIES):
            rows = [pick(table, set="test", controller=c, family=family)[0] for c in CONTROLLERS]
            offset = (k - 0.5) * 0.36
            colors = [STYLE[c]["color"] for c in CONTROLLERS]
            fill = dict(color=colors) if family == "ensemble" else \
                dict(facecolor="white", edgecolor=colors, linewidth=1.0)
            axes[0].bar(x + offset, [r["J_scenario_mean"] for r in rows], 0.32, **fill)
            axes[0].errorbar(x + offset, [r["J_scenario_mean"] for r in rows],
                             yerr=[[r["J_scenario_mean"] - r["J_mean_ci_low"] for r in rows],
                                   [r["J_mean_ci_high"] - r["J_scenario_mean"] for r in rows]],
                             fmt="none", ecolor="0.2", elinewidth=0.6, capsize=1.5)
            axes[1].bar(x + offset, [r["J_scenario_cvar"] for r in rows], 0.32, **fill)
            axes[2].bar(x + offset, [100 * r["settled_rate"] for r in rows], 0.32, **fill)
            axes[2].scatter(x + offset, [100 * r["objectives_met_rate"] for r in rows],
                            marker="_", color="0.1", s=40, zorder=3, linewidth=1.2)
        for ax, label in zip(axes, ("Mean objective over scenarios", "CVaR (worst 20 % of scenarios)",
                                    "Settled (%); bar: objectives met")):
            ax.set_xticks(x, [STYLE[c]["label"] for c in CONTROLLERS])
            ax.set_ylabel(label)
        axes[0].set_yscale("log")
        axes[1].set_yscale("log")
        fig.suptitle("Held-out test set, 64 scenarios. Open: nominally tuned; filled: "
                     "ensemble tuned", fontsize=8)
        savefig(fig, "canonical_test")

    # consistency of code versions
    cons = BASE / "consistency"
    out = {}
    from phase3a_consistency import compare
    for noise in ("off", "on"):
        a, b = cons / f"old_noise_{noise}.json", cons / f"new_noise_{noise}.json"
        if a.is_file() and b.is_file():
            worst, flags = compare(a, b)
            out[noise] = {"largest_relative_difference": {c: {"value": w[0], "metric": w[1],
                                                              "run": w[2]}
                                                          for c, w in worst.items()},
                          "flag_changes": {f"{c}/{m}": n for (c, m), n in flags.items()}}
    NUMBERS["consistency"] = out


# --- one-factor sweeps: A, D, E -----------------------------------------------------------

SWEEP_METRICS = ["settling_time_s", "overshoot_fraction", "ss_mean_error_m", "ss_rms_error_m",
                 "iae_m_s", "peak_speed_m_s", "impulse_N_s", "control_energy_N2_s",
                 "control_variation_N", "sat_upper_fraction", "sat_lower_fraction",
                 "peak_abs_error_m", "ss_rms_velocity_m_s", "final_position_error_m",
                 "time_sat_lower_s", "time_sat_upper_s", "thrust_mean_N"]
SWEEP_COLUMNS = [("controller", "Controller"), ("family", "Family"), ("level", "Level"),
                 ("feasibility", "Feasibility"), ("in_distribution", "In distribution"),
                 ("outcomes", "Outcome"), ("settled", "Settled"),
                 ("settling_time_s", "Settling s"), ("overshoot_pct", "Overshoot \\%"),
                 ("bias_mm", "Bias mm"), ("rms_mm", "RMS mm"), ("iae_m_s", "IAE m s"),
                 ("peak_speed_mm_s", "Peak speed mm/s"), ("impulse_N_s", "Impulse N s"),
                 ("control_variation_N", "Variation N"), ("sat_upper_pct", "Upper \\%"),
                 ("sat_lower_pct", "Zero \\%"), ("predicted_bias_mm", "Predicted bias mm"),
                 ("rms_lo_mm", "RMS min"), ("rms_hi_mm", "RMS max"),
                 ("settling_lo", "Settling min"), ("settling_hi", "Settling max")]
SWEEP_FORMATS = {"settling_time_s": ".1f", "overshoot_pct": ".2f", "bias_mm": ".2f",
                 "rms_mm": ".2f", "iae_m_s": ".1f", "predicted_bias_mm": ".2f",
                 "settled": ".2f", "peak_speed_mm_s": ".1f", "impulse_N_s": ".2f"}


def feasibility(force, mass=M_NOM, cap=F_MAX):
    if -cap < force < 0.0:
        return "interior"
    return "boundary" if force in (0.0, -cap) or math.isclose(force, -cap) else "infeasible"


def sweep_table(table, x, level_scale=1.0, predicted=None, feasible=None):
    out = []
    for u in sorted(table, key=lambda r: (CONTROLLERS.index(r["controller"]),
                                          FAMILIES.index(r["family"]), r[x])):
        out.append({
            "controller": u["controller"], "family": u["family"], "level": u[x] * level_scale,
            "feasibility": feasible(u) if feasible else "interior",
            "in_distribution": u.get("in_distribution"), "outcomes": u["outcomes"],
            "outcome_worst": u["outcome_worst"],
            "settled": u["settled"], "objectives_met": u["objectives_met"],
            "bounded": u["bounded"],
            "settling_time_s": u["settling_time_s"], "overshoot_pct": 100 * u["overshoot_fraction"],
            "bias_mm": 1e3 * u["ss_mean_error_m"], "rms_mm": 1e3 * u["ss_rms_error_m"],
            "iae_m_s": u["iae_m_s"], "peak_speed_mm_s": 1e3 * u["peak_speed_m_s"],
            "impulse_N_s": u["impulse_N_s"], "control_variation_N": u["control_variation_N"],
            "control_energy_N2_s": u["control_energy_N2_s"],
            "sat_upper_pct": 100 * u["sat_upper_fraction"],
            "sat_lower_pct": 100 * u["sat_lower_fraction"],
            "predicted_bias_mm": 1e3 * predicted(u) if predicted else math.nan,
            "rms_lo_mm": 1e3 * u["ss_rms_error_m__lo"], "rms_hi_mm": 1e3 * u["ss_rms_error_m__hi"],
            "settling_lo": u["settling_time_s__lo"], "settling_hi": u["settling_time_s__hi"],
            "n_seeds": u["n_seeds"]})
    return out


def trajectory_figure(data, conditions, name, t_max, titles, reference=None, seed=0):
    """Position, velocity and thrust of every design for a few conditions (columns)."""
    with ieee_style():
        fig, axes = plt.subplots(3, len(conditions) * 2,
                                 figsize=(WIDTH_IN["double"], 4.3), squeeze=False,
                                 constrained_layout=True, sharex=True, sharey="row")
        for c, condition in enumerate(conditions):
            for f, family in enumerate(FAMILIES):
                col = 2 * c + f
                axes[0][col].set_title(f"{titles[c]}\n{FAMILY_TITLE[family].split()[0]}",
                                       fontsize=7)
                for controller in CONTROLLERS:
                    arr = trajectory(data, f"{condition}-r00-{controller}-{family}-s{seed}")
                    if arr is None:
                        continue
                    s = {k: v for k, v in STYLE[controller].items() if k != "marker"}
                    keep = arr["t"] <= t_max
                    n = int(np.sum(keep)) - 1
                    axes[0][col].plot(arr["t"][keep], arr["p"][keep], linewidth=0.9, **s)
                    axes[1][col].plot(arr["t"][keep], 1e3 * arr["v"][keep], linewidth=0.9, **s)
                    axes[2][col].step(arr["t"][:n], 1e3 * arr["F_applied"][:n], where="post",
                                      linewidth=0.7, **s)
                if reference:
                    reference(axes[:, col], condition)
                axes[2][col].set_xlabel("Time (s)")
        for ax, label in zip(axes[:, 0], ("Position (m)", "Velocity (mm/s)", "Thrust (mN)")):
            ax.set_ylabel(label)
        legend(fig, axes[0][0])
        savefig(fig, name)


def experiment_A():
    data = load("A_constant_force")
    if not data:
        return
    settings, gains, _ = designs()
    table = units(data["rows"], SWEEP_METRICS)
    predicted = lambda u: an.lqr_offset(gains[u["family"]][0], u["x_force"]) \
        if u["controller"] == "lqr" and -F_MAX < u["x_force"] < 0 else math.nan  # noqa: E731
    out = sweep_table(table, "x_force", 1e3, predicted,
                      lambda u: feasibility(u["x_force"]))
    write_table("A_constant_force", out, SWEEP_COLUMNS, SWEEP_FORMATS,
                "Experiment A: constant opposing force (level in mN)")
    # the figures show -30 to -2 mN; -50, -80 and -1 mN are in the table and the outcome map
    interior = [u for u in table if -0.031 <= u["x_force"] <= -0.0019]

    def lqr_line(ax, family):
        f = np.linspace(-0.03, -0.002, 50)
        ax.plot(1e3 * f, 1e3 * an.lqr_offset(gains[family][0], f), color="0.2", linewidth=0.6,
                linestyle=(0, (1, 1)), label=r"LQR $-F_d/K_p$")

    def band(ax, family):
        for y in (20, -20):
            ax.axhline(y, color="0.5", linewidth=0.5, linestyle=":")

    sweep_figure(interior, "x_force",
                 [("settling_time_s", "Settling time (s)", 1.0, False),
                  ("overshoot_fraction", "Overshoot (%)", 100.0, "symlog"),
                  ("ss_mean_error_m", "Steady-state bias (mm)", 1e3, False),
                  ("peak_speed_m_s", "Peak speed (mm/s)", 1e3, False)],
                 "Constant external force (mN)", "A_force_sensitivity", x_scale=1e3,
                 envelope=(-0.015, -0.005),
                 references={"ss_mean_error_m": lambda ax, fam: (lqr_line(ax, fam), band(ax, fam))})
    sweep_figure(interior, "x_force",
                 [("sat_lower_fraction", "Time at zero thrust (%)", 100.0, False),
                  ("sat_upper_fraction", "Time at upper limit (%)", 100.0, False),
                  ("control_variation_N", "Thrust variation (N)", 1.0, True),
                  ("impulse_N_s", "Thrust impulse (N s)", 1.0, False)],
                 "Constant external force (mN)", "A_force_actuation", x_scale=1e3,
                 envelope=(-0.015, -0.005))
    outcome_figure(table, "x_force", 1e3, "Constant external force (mN)", "A_force_outcomes")

    def reference(axes, condition):
        force = pick(data["rows"], condition=condition)[0]["x_force"]
        if -F_MAX < force < 0:
            t = np.linspace(0, 600, 3001)
            p, v, t_s, t_total = an.bang_coast(1.0, M_NOM, F_MAX, force, t)
            axes[0].plot(t, p, color="0.3", linewidth=0.6, linestyle=(0, (4, 2)))
            axes[1].plot(t, 1e3 * v, color="0.3", linewidth=0.6, linestyle=(0, (4, 2)))
    ids = {round(1e3 * r["x_force"], 1): r["condition"] for r in data["rows"]}
    trajectory_figure(data, [ids[-30.0], ids[-10.0], ids[-2.0]], "A_force_trajectories", 400.0,
                      ["$F_d$ = -30 mN", "$F_d$ = -10 mN", "$F_d$ = -2 mN"], reference)
    trajectory_figure(data, [ids[0.0], ids[-120.0]], "A_force_infeasible", 600.0,
                      ["$F_d$ = 0 (no braking)", "$F_d$ = -120 mN (beyond full thrust)"])

    # braking analysis: where each design stops thrusting and the unavoidable overshoot
    braking = []
    for condition in sorted({r["condition"] for r in data["rows"]}):
        force = pick(data["rows"], condition=condition)[0]["x_force"]
        if not -F_MAX < force < 0:
            continue
        t = np.linspace(0, 600, 12001)
        _, v_opt, t_s, t_total = an.bang_coast(1.0, M_NOM, F_MAX, force, t)
        for family in FAMILIES:
            for controller in CONTROLLERS:
                arr = trajectory(data, f"{condition}-r00-{controller}-{family}-s0")
                if arr is None:
                    continue
                e, v = 1.0 - arr["p"], arr["v"]
                k = int(np.argmax(v))
                d_stop = M_NOM * v ** 2 / (2 * abs(force))
                # first time the coasting distance exceeds the remaining error
                late = np.flatnonzero((d_stop > e) & (v > 0) & (e > 0))
                run = pick(data["rows"], run_id=f"{condition}-r00-{controller}-{family}-s0")[0]
                braking.append({
                    "force_mN": 1e3 * force, "controller": controller, "family": family,
                    "peak_speed_mm_s": 1e3 * float(v[k]),
                    "optimal_peak_speed_mm_s": 1e3 * float(np.max(v_opt)),
                    "optimal_time_s": t_total, "settling_time_s": num(run["settling_time_s"]),
                    "time_ratio": num(run["settling_time_s"]) / t_total,
                    "error_at_peak_speed_m": float(e[k]),
                    "stopping_distance_at_peak_m": float(d_stop[k]),
                    "committed_overshoot_mm": 1e3 * max(
                        an.coast_overshoot(float(e[i]), float(v[i]), M_NOM, force)
                        for i in range(0, e.size, 5) if e[i] > 0 and v[i] > 0),
                    "overshoot_mm": 1e3 * num(run["overshoot_m"]),
                    "braking_too_late": bool(late.size)})
                # the force for which this peak speed would be the time-optimal one, and
                # the overshoot of a bang-coast profile designed for it (phase3a_analysis.md)
                vp = float(v[k])
                a_b = 1.0 / (2.0 / vp**2 - 1.0 / ((F_MAX + force) / M_NOM))
                braking[-1]["equivalent_design_force_mN"] = -1e3 * a_b * M_NOM
                design = braking[-1]["equivalent_design_force_mN"] * 1e-3
                e_cut = (F_MAX + design) / F_MAX
                braking[-1]["predicted_overshoot_mm"] = 1e3 * max(
                    0.0, e_cut * (design / force - 1.0))
    write_table("A_braking", braking, [
        ("force_mN", "$F_d$ mN"), ("controller", "Controller"), ("family", "Family"),
        ("peak_speed_mm_s", "Peak speed"), ("optimal_peak_speed_mm_s", "Optimal peak speed"),
        ("optimal_time_s", "$T^*$ s"), ("settling_time_s", "Settling s"),
        ("time_ratio", "Settling / $T^*$"), ("stopping_distance_at_peak_m", "$d_{stop}$ m"),
        ("error_at_peak_speed_m", "Error at peak m"),
        ("committed_overshoot_mm", "Committed overshoot mm"), ("overshoot_mm", "Overshoot mm"),
        ("equivalent_design_force_mN", "Equivalent design force mN"),
        ("predicted_overshoot_mm", "Predicted overshoot mm")],
        {"peak_speed_mm_s": ".1f", "optimal_peak_speed_mm_s": ".1f", "optimal_time_s": ".1f",
         "settling_time_s": ".1f", "time_ratio": ".2f", "committed_overshoot_mm": ".1f",
         "overshoot_mm": ".1f"}, "Braking analysis, MPPI seed 0")

    # static law of the MPC designs and the offset it implies
    law = {}
    for family in FAMILIES:
        e, u = static_law(family)
        law[family] = (e, u)
    with ieee_style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN["double"], 2.2), constrained_layout=True)
        for family, ls in zip(FAMILIES, ("--", "-")):
            e, u = law[family]
            axes[0].plot(1e3 * e, 1e3 * u, color=STYLE["mpc"]["color"], linestyle=ls,
                         label=f"MPC, {family}")
            axes[0].plot(1e3 * e, 1e3 * np.clip(gains[family][0] * e, 0, F_MAX),
                         color=STYLE["lqr"]["color"], linestyle=ls, label=f"LQR, {family}")
            forces = np.linspace(-0.03, -0.001, 30)
            inverse = np.interp(-forces, u, e)
            axes[1].plot(1e3 * forces, 1e3 * inverse, color="0.3", linestyle=ls, linewidth=0.7,
                         label=f"static law, {family}")
            rows = sorted(pick(interior, controller="mpc", family=family),
                          key=lambda r: r["x_force"])
            axes[1].plot([1e3 * r["x_force"] for r in rows],
                         [1e3 * r["ss_mean_error_m"] for r in rows], linestyle="none",
                         marker="^" if family == "ensemble" else "v",
                         markerfacecolor=STYLE["mpc"]["color"] if family == "ensemble" else "white",
                         color=STYLE["mpc"]["color"], label=f"MPC simulated, {family}")
            for r in rows:
                r["predicted_static_mm"] = 1e3 * float(np.interp(-r["x_force"], u, e))
        axes[0].set_xlabel("Position error at rest (mm)")
        axes[0].set_ylabel("Command (mN)")
        axes[0].legend(fontsize=6)
        axes[1].set_xlabel("Constant external force (mN)")
        axes[1].set_ylabel("Steady-state bias (mm)")
        axes[1].legend(fontsize=6)
        savefig(fig, "A_static_law")
    NUMBERS["A"] = {"table": out, "braking": braking,
                    "mpc_static": [{"family": r["family"], "force_mN": 1e3 * r["x_force"],
                                    "bias_mm": 1e3 * r["ss_mean_error_m"],
                                    "predicted_mm": r.get("predicted_static_mm")}
                                   for r in interior if r["controller"] == "mpc"]}


def outcome_figure(table, x, scale, xlabel, name, where=None):
    """Outcome class of every design at every level of a factor (categorical x axis)."""
    colors = {"invalid": "#111111", "unbounded": "#c0392b", "bounded": "#e6a23c",
              "settled": "#9ecae1", "objectives_met": "#2e7d32"}
    rows = pick(table, **(where or {}))
    levels = sorted({r[x] for r in rows})
    with ieee_style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN["double"], 1.9),
                                 constrained_layout=True, sharey=True)
        for ax, family in zip(axes, FAMILIES):
            for i, controller in enumerate(CONTROLLERS):
                for j, level in enumerate(levels):
                    cell = pick(rows, controller=controller, family=family, **{x: level})
                    if not cell:
                        continue
                    u = cell[0]
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=0.3,
                                               edgecolor="white",
                                               facecolor=colors[u["outcome_worst"]]))
                    if "/" in u["outcomes"]:        # MPPI seeds disagree
                        ax.text(j, i, f"{u['settled'] * u['n_seeds']:.0f}/{u['n_seeds']}",
                                ha="center", va="center", fontsize=5, color="white")
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_ylim(len(CONTROLLERS) - 0.5, -0.5)
            ax.set_xticks(range(len(levels)), [f"{level * scale:g}" for level in levels],
                          rotation=90)
            ax.set_yticks(range(len(CONTROLLERS)), [STYLE[c]["label"] for c in CONTROLLERS])
            ax.set_title(FAMILY_TITLE[family])
            ax.set_xlabel(xlabel)
            ax.grid(False)
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c) for c in colors.values()]
        labels = ["invalid", "valid, unbounded", "bounded, not settled", "settled",
                  "objectives met"]
        fig.legend(handles, labels, loc="outside upper center", ncol=5)
        savefig(fig, name)


def eigen_figure(settings, gains):
    """Local modes of the PID and LQR loops against the true mass and effectiveness."""
    masses = np.linspace(0.3, 3.0, 136)
    result = {}
    with ieee_style():
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN["double"], 3.4), constrained_layout=True)
        for family, ls in zip(FAMILIES, ("--", "-")):
            pid = settings[family]["pid"]
            rho_pid, tau_pid, rho_lqr, tau_lqr, fast_lqr = [], [], [], [], []
            for s in masses:
                m = an.modes(an.pid_closed_loop(M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0], T_C)
                rho_pid.append(m["spectral_radius"])
                tau_pid.append(m["time_constants_s"])
                m = an.modes(an.lqr_closed_loop(M_NOM * s, gains[family], T_C)[0], T_C)
                rho_lqr.append(m["spectral_radius"])
                tau_lqr.append(m["time_constants_s"][-1])
                fast_lqr.append(np.min(np.real(m["eigenvalues"])))
            tau_pid = np.array(tau_pid)
            axes[0][0].plot(masses, tau_pid[:, 2], color=STYLE["pid"]["color"], linestyle=ls,
                            label=f"PID slow mode, {family}")
            axes[0][0].plot(masses, tau_pid[:, 1], color=STYLE["pid"]["color"], linestyle=ls,
                            linewidth=0.6)
            axes[0][0].plot(masses, tau_lqr, color=STYLE["lqr"]["color"], linestyle=ls,
                            label=f"LQR slow mode, {family}")
            axes[0][1].plot(masses, 1 - np.array(rho_pid), color=STYLE["pid"]["color"],
                            linestyle=ls, label=f"PID, {family}")
            axes[0][1].plot(masses, 1 - np.array(rho_lqr), color=STYLE["lqr"]["color"],
                            linestyle=ls, label=f"LQR, {family}")
            axes[1][0].plot(masses, fast_lqr, color=STYLE["lqr"]["color"], linestyle=ls,
                            label=f"LQR, {family}")
            fast_pid = [np.min(np.real(an.modes(an.pid_closed_loop(
                M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0], T_C)["eigenvalues"]))
                for s in masses]
            axes[1][0].plot(masses, fast_pid, color=STYLE["pid"]["color"], linestyle=ls,
                            label=f"PID, {family}")
            # mass at which the fast real eigenvalue reaches -1 (discrete instability)
            def fast(s, loop):
                return np.min(np.real(np.linalg.eigvals(loop(s))))
            lo_mass = {}
            for label, loop in (("pid", lambda s: an.pid_closed_loop(
                    M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0]),
                    ("lqr", lambda s: an.lqr_closed_loop(M_NOM * s, gains[family], T_C)[0])):
                a, b = 0.01, 1.0
                if fast(a, loop) > -1.0:
                    lo_mass[label] = None
                else:
                    for _ in range(60):
                        mid = 0.5 * (a + b)
                        a, b = (mid, b) if fast(mid, loop) < -1.0 else (a, mid)
                    lo_mass[label] = b
            etas = np.linspace(0.05, 3.0, 119)
            axes[1][1].plot(etas, [an.modes(an.pid_closed_loop(
                M_NOM, pid["Kp"], pid["Ki"], pid["Kd"], T_C, e)[0], T_C)["time_constants_s"][-1]
                for e in etas], color=STYLE["pid"]["color"], linestyle=ls)
            axes[1][1].plot(etas, [an.modes(an.lqr_closed_loop(
                M_NOM, gains[family], T_C, e)[0], T_C)["time_constants_s"][-1] for e in etas],
                color=STYLE["lqr"]["color"], linestyle=ls)
            result[family] = {
                "pid_critical_mass_kg": an.pid_critical_mass(pid["Kp"], pid["Ki"], pid["Kd"]),
                "discrete_instability_mass_ratio": lo_mass,
                "levels": [{
                    "mass_ratio": s,
                    "pid_time_constants_s": list(an.modes(an.pid_closed_loop(
                        M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0], T_C)["time_constants_s"]),
                    "pid_spectral_radius": an.modes(an.pid_closed_loop(
                        M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0], T_C)["spectral_radius"],
                    "lqr_eigenvalues": [complex(z).real for z in an.modes(an.lqr_closed_loop(
                        M_NOM * s, gains[family], T_C)[0], T_C)["eigenvalues"]],
                    "lqr_slow_time_constant_s": an.modes(an.lqr_closed_loop(
                        M_NOM * s, gains[family], T_C)[0], T_C)["time_constants_s"][-1]}
                    for s in (0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0)]}
        for ax in axes[0]:
            ax.axvspan(0.9, 1.1, color="0.9", linewidth=0)
            ax.set_xlabel("True mass / nominal mass")
        axes[1][0].axvspan(0.9, 1.1, color="0.9", linewidth=0)
        axes[1][0].axhline(-1.0, color="0.3", linewidth=0.6, linestyle=":")
        axes[1][0].set_xlabel("True mass / nominal mass")
        axes[1][0].set_ylabel("Most negative eigenvalue")
        axes[1][0].legend(fontsize=6)
        axes[0][0].set_yscale("log")
        axes[0][0].set_ylabel("Time constant (s)")
        axes[0][0].legend(fontsize=6)
        axes[0][1].set_yscale("log")
        axes[0][1].set_ylabel(r"Stability margin $1 - \rho$")
        axes[1][1].axvspan(0.9, 1.1, color="0.9", linewidth=0)
        axes[1][1].set_yscale("log")
        axes[1][1].set_xlabel(r"Thrust effectiveness $\eta$")
        axes[1][1].set_ylabel("Slowest time constant (s)")
        savefig(fig, "D_local_modes")
    return result


def experiment_D():
    data = load("D_mass")
    if not data:
        return
    settings, gains, _ = designs()
    table = units(data["rows"], SWEEP_METRICS)
    out = sweep_table(table, "x_mass", 1.0,
                      lambda u: an.lqr_offset(gains[u["family"]][0], F_NOM)
                      if u["controller"] == "lqr" else math.nan)
    write_table("D_mass", out, SWEEP_COLUMNS, SWEEP_FORMATS, "Experiment D: true mass ratio")
    sweep_figure(table, "x_mass",
                 [("settling_time_s", "Settling time (s)", 1.0, False),
                  ("overshoot_fraction", "Overshoot (%)", 100.0, False),
                  ("ss_mean_error_m", "Steady-state bias (mm)", 1e3, False),
                  ("iae_m_s", "IAE (m s)", 1.0, False)],
                 "True mass / nominal mass", "D_mass_sensitivity", envelope=(0.9, 1.1))
    outcome_figure(table, "x_mass", 1.0, "True mass / nominal mass", "D_mass_outcomes")
    ids = {r["x_mass"]: r["condition"] for r in data["rows"]}
    trajectory_figure(data, [ids[0.7], ids[1.0], ids[1.3]], "D_mass_trajectories", 400.0,
                      ["$m$ = 0.7 $m_{nom}$", "$m$ = $m_{nom}$", "$m$ = 1.3 $m_{nom}$"])
    modes = eigen_figure(settings, gains)
    # minimum-time scaling: T* ~ sqrt(m)
    scaling = []
    for s in sorted(ids):
        t_total = an.bang_coast(1.0, M_NOM * s, F_MAX, F_NOM, np.array([0.0]))[3]
        scaling.append({"mass_ratio": s, "optimal_time_s": t_total})
    NUMBERS["D"] = {"table": out, "modes": modes, "minimum_time": scaling}


def experiment_E():
    data = load("E_thrust")
    if not data:
        return
    settings, gains, _ = designs()
    table = units(data["rows"], SWEEP_METRICS)
    numbers = {}
    for x, other, label, name, env in (
            ("x_effectiveness", "x_thrust_limit", r"Thrust effectiveness $\eta$", "effectiveness",
             (0.9, 1.1)),
            ("x_thrust_limit", "x_effectiveness", "True thrust limit / nominal", "limit", None)):
        rows = pick(table, **{other: 1.0})
        cap = (lambda u: F_MAX * u[x])
        predicted = (lambda u: an.lqr_offset(gains[u["family"]][0], F_NOM,
                                             u["x_effectiveness"])
                     if u["controller"] == "lqr" and cap(u) > -F_NOM else math.nan)
        out = sweep_table(rows, x, 1.0, predicted,
                          lambda u: feasibility(F_NOM, cap=cap(u)))
        write_table(f"E_{name}", out, SWEEP_COLUMNS, SWEEP_FORMATS,
                    f"Experiment E: {name} (level = ratio to nominal)")
        feasible = [u for u in rows if cap(u) > -F_NOM]

        def lqr_ref(ax, family, x=x):
            if x == "x_effectiveness":
                eta = np.linspace(0.15, 1.5, 60)
                ax.plot(eta, 1e3 * an.lqr_offset(gains[family][0], F_NOM, eta), color="0.2",
                        linewidth=0.6, linestyle=(0, (1, 1)))
        sweep_figure(feasible, x,
                     [("settling_time_s", "Settling time (s)", 1.0, False),
                      ("overshoot_fraction", "Overshoot (%)", 100.0, False),
                      ("ss_mean_error_m", "Steady-state bias (mm)", 1e3, False),
                      ("sat_upper_fraction", "Time at upper limit (%)", 100.0, False)],
                     label, f"E_{name}_sensitivity", envelope=env,
                     references={"ss_mean_error_m": lqr_ref})
        outcome_figure(rows, x, 1.0, label, f"E_{name}_outcomes")
        numbers[name] = out
    data2 = load("E2_thrust_force")
    if data2:
        t2 = units(data2["rows"], SWEEP_METRICS)
        inter = []
        for u in sorted(t2, key=lambda r: (CONTROLLERS.index(r["controller"]), r["family"],
                                           r["x_thrust_limit"], r["x_force"],
                                           r["x_effectiveness"])):
            inter.append({
                "controller": u["controller"], "family": u["family"],
                "thrust_limit": u["x_thrust_limit"], "force_mN": 1e3 * u["x_force"],
                "effectiveness": u["x_effectiveness"], "outcomes": u["outcomes"],
                "settled": u["settled"], "settling_time_s": u["settling_time_s"],
                "overshoot_pct": 100 * u["overshoot_fraction"],
                "bias_mm": 1e3 * u["ss_mean_error_m"],
                "predicted_bias_mm": 1e3 * an.lqr_offset(gains[u["family"]][0], u["x_force"],
                                                         u["x_effectiveness"])
                if u["controller"] == "lqr" else math.nan})
        write_table("E2_thrust_force", inter, [
            ("controller", "Controller"), ("family", "Family"), ("thrust_limit", "Limit"),
            ("force_mN", "$F_d$ mN"), ("effectiveness", "$\\eta$"), ("outcomes", "Outcome"),
            ("settled", "Settled"), ("settling_time_s", "Settling s"),
            ("overshoot_pct", "Overshoot \\%"), ("bias_mm", "Bias mm"),
            ("predicted_bias_mm", "Predicted bias mm")],
            {"settling_time_s": ".1f", "overshoot_pct": ".2f", "bias_mm": ".2f",
             "predicted_bias_mm": ".2f"}, "Experiment E2: effectiveness, limit and force")
        with ieee_style():
            fig, axes = panels(2, height=3.4)
            for j, family in enumerate(FAMILIES):
                for controller in CONTROLLERS:
                    for force, alpha in ((-0.02, 1.0), (-0.01, 0.65), (-0.005, 0.35)):
                        rows = sorted(pick(t2, controller=controller, family=family,
                                           x_thrust_limit=1.0, x_force=force),
                                      key=lambda r: r["x_effectiveness"])
                        s = dict(STYLE[controller])
                        s.pop("label")
                        for i, (metric, scale) in enumerate((("overshoot_fraction", 100.0),
                                                             ("ss_mean_error_m", 1e3))):
                            axes[i][j].plot([r["x_effectiveness"] for r in rows],
                                            [scale * r[metric] for r in rows], alpha=alpha,
                                            markersize=3, linewidth=1.0, **s,
                                            label=STYLE[controller]["label"]
                                            if force == -0.02 else None)
                axes[1][j].set_xlabel(r"Thrust effectiveness $\eta$")
            axes[0][0].set_ylabel("Overshoot (%)")
            axes[1][0].set_ylabel("Steady-state bias (mm)")
            legend(fig, axes[0][0])
            fig.supxlabel("Line opacity: $F_d$ = -20 mN (dark), -10 mN, -5 mN (light)", fontsize=7)
            savefig(fig, "E2_interaction")
        numbers["interaction"] = inter
    NUMBERS["E"] = numbers


# --- B: sinusoidal force ----------------------------------------------------------------

H_METRICS = ["h_error_amplitude_m", "h_gain_m_per_N", "h_fit_r2", "h_fit_residual_rms_m",
             "h_amplitude_change", "h_error_bias_m", "h_error_rms_m", "h_sat_upper_fraction",
             "h_sat_lower_fraction", "h_no_braking_fraction", "w0_mean_error_m",
             "peak_abs_error_m", "h_window_periods", "h_window_start_s"]
STEADY_LIMIT = 0.05          # methodology: relative change of A_e between window halves


def predicted_response(settings, gains, controller, family, frequency):
    if controller == "pid":
        g = settings[family]["pid"]
        A = an.pid_closed_loop(M_NOM, g["Kp"], g["Ki"], g["Kd"], T_C)[0]
    elif controller == "lqr":
        A = an.lqr_closed_loop(M_NOM, gains[family], T_C)[0]
    else:
        return None
    return an.disturbance_response(A, M_NOM, T_C, frequency, dt=DT)


def circular_mean(values):
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return math.nan
    return float(np.angle(np.mean(np.exp(1j * np.asarray(values)))))


def harmonic_table(data, settings, gains):
    table = units(data["rows"], H_METRICS)
    members = stats.groups(data["rows"], ("controller", "family", "condition", "replicate"))
    out = []
    for u, group in zip(table, members.values()):
        if u.get("x_frequency") in (None, ""):
            continue
        phase = circular_mean([num(r.get("h_phase_lag_rad")) for r in group])
        X = predicted_response(settings, gains, u["controller"], u["family"], u["x_frequency"])
        amp = u.get("x_amplitude", 0.005)
        steady = u["h_amplitude_change"] < STEADY_LIMIT
        out.append({
            "controller": u["controller"], "family": u["family"], "amplitude_mN": 1e3 * amp,
            "frequency_hz": u["x_frequency"], "outcomes": u["outcomes"],
            "bounded": u["bounded"],
            "error_amplitude_mm": 1e3 * u["h_error_amplitude_m"],
            "gain_m_per_N": u["h_gain_m_per_N"], "phase_deg": math.degrees(phase),
            "fit_r2": u["h_fit_r2"], "residual_rms_mm": 1e3 * u["h_fit_residual_rms_m"],
            "amplitude_change": u["h_amplitude_change"],
            "response": "periodic steady state" if steady else "finite window",
            "bias_mm": 1e3 * u["h_error_bias_m"], "rms_mm": 1e3 * u["h_error_rms_m"],
            "sat_lower_pct": 100 * u["h_sat_lower_fraction"],
            "sat_upper_pct": 100 * u["h_sat_upper_fraction"],
            "no_braking_pct": 100 * u["h_no_braking_fraction"],
            "error_before_onset_mm": 1e3 * u.get("w0_mean_error_m", math.nan),
            "window_periods": u["h_window_periods"],
            "predicted_gain_m_per_N": abs(X) if X is not None else math.nan,
            "predicted_phase_deg": math.degrees(np.angle(X)) if X is not None else math.nan,
            "gain_ratio": u["h_gain_m_per_N"] / abs(X) if X is not None else math.nan,
            "gain_lo": u["h_gain_m_per_N__lo"], "gain_hi": u["h_gain_m_per_N__hi"],
            "peak_abs_error_m": u["peak_abs_error_m"]})
    return out


H_COLUMNS = [("controller", "Controller"), ("family", "Family"), ("amplitude_mN", "$A_d$ mN"),
             ("frequency_hz", "$f$ Hz"), ("outcomes", "Outcome"),
             ("error_amplitude_mm", "$A_e$ mm"), ("gain_m_per_N", "$G_d$ m/N"),
             ("predicted_gain_m_per_N", "Predicted"), ("gain_ratio", "Ratio"),
             ("phase_deg", "Phase deg"), ("predicted_phase_deg", "Predicted phase"),
             ("fit_r2", "$R^2$"), ("residual_rms_mm", "Residual mm"),
             ("amplitude_change", "Change"), ("response", "Response"), ("bias_mm", "Bias mm"),
             ("rms_mm", "RMS mm"), ("sat_lower_pct", "Zero thrust \\%"),
             ("sat_upper_pct", "Upper \\%"), ("no_braking_pct", "No braking \\%"),
             ("error_before_onset_mm", "Before onset mm"), ("window_periods", "Periods"),
             ("gain_lo", "gain min"), ("gain_hi", "gain max"), ("peak_abs_error_m", "peak m")]
H_FORMATS = {"error_amplitude_mm": ".3f", "gain_m_per_N": ".3f", "predicted_gain_m_per_N": ".3f",
             "gain_ratio": ".3f", "phase_deg": ".1f", "predicted_phase_deg": ".1f",
             "fit_r2": ".4f", "bias_mm": ".2f", "rms_mm": ".2f"}


def grid_maps(table, key, label, name, log=True, cmap="viridis", vmin=None, vmax=None,
              mark=None):
    """Controllers (columns) by families (rows): one map per design over frequency and
    amplitude, all on the same colour scale. mark(row) -> None | 'x' | '/' ."""
    import matplotlib.colors as mcolors
    freqs = sorted({r["frequency_hz"] for r in table})
    amps = sorted({r["amplitude_mN"] for r in table})
    values = [r[key] for r in table if math.isfinite(r[key]) and (r[key] > 0 or not log)]
    vmin = vmin if vmin is not None else min(values)
    vmax = vmax if vmax is not None else max(values)
    norm = mcolors.LogNorm(vmin, vmax) if log else mcolors.Normalize(vmin, vmax)
    with ieee_style():
        fig, axes = plt.subplots(2, 4, figsize=(WIDTH_IN["double"], 3.3), sharex=True,
                                 sharey=True, constrained_layout=True)
        for i, family in enumerate(FAMILIES):
            for j, controller in enumerate(CONTROLLERS):
                ax = axes[i][j]
                Z = np.full((len(amps), len(freqs)), np.nan)
                for r in pick(table, controller=controller, family=family):
                    a, f = amps.index(r["amplitude_mN"]), freqs.index(r["frequency_hz"])
                    Z[a, f] = r[key] if (r[key] > 0 or not log) else vmin
                    kind = mark(r) if mark else None
                    if kind == "x":
                        ax.plot(f, a, marker="x", color="white", markersize=5, mew=1.0)
                    elif kind == "/":
                        ax.add_patch(plt.Rectangle((f - 0.5, a - 0.5), 1, 1, fill=False,
                                                   hatch="////", edgecolor="white",
                                                   linewidth=0))
                image = ax.imshow(Z, origin="lower", aspect="auto", norm=norm, cmap=cmap)
                ax.grid(False)
                ax.set_xticks(range(len(freqs)), [f"{f:g}" for f in freqs], rotation=90)
                ax.set_yticks(range(len(amps)), [f"{a:g}" for a in amps])
                if i == 0:
                    ax.set_title(STYLE[controller]["label"])
                if j == 0:
                    ax.set_ylabel(f"{FAMILY_TITLE[family].split()[0]}\n$A_d$ (mN)")
                if i == 1:
                    ax.set_xlabel("$f$ (Hz)")
        fig.colorbar(image, ax=axes, label=label, shrink=0.9, pad=0.01)
        savefig(fig, name)


def gain_figure(table, settings, gains, name, phase=False, extra=None):
    """G_d (or phase) against frequency: controllers in columns, families in rows, one
    curve per amplitude; linear small-signal prediction for PID and LQR."""
    amps = sorted({r["amplitude_mN"] for r in table})
    shades = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(amps)))
    with ieee_style():
        fig, axes = plt.subplots(2, 4, figsize=(WIDTH_IN["double"], 3.4), sharex=True,
                                 sharey=True, constrained_layout=True)
        for i, family in enumerate(FAMILIES):
            for j, controller in enumerate(CONTROLLERS):
                ax = axes[i][j]
                for amp, color in zip(amps, shades):
                    rows = sorted(pick(table, controller=controller, family=family,
                                       amplitude_mN=amp), key=lambda r: r["frequency_hz"])
                    if phase:
                        rows = [r for r in rows if r["fit_r2"] >= 0.9]
                    ax.plot([r["frequency_hz"] for r in rows],
                            [r["phase_deg"] % 360.0 if phase else r["gain_m_per_N"]
                             for r in rows], color=color, marker="o", markersize=2.5,
                            linewidth=0.9, label=f"{amp:g} mN")
                    weak = [r for r in rows if r["response"] != "periodic steady state"]
                    ax.plot([r["frequency_hz"] for r in weak],
                            [r["phase_deg"] % 360.0 if phase else r["gain_m_per_N"]
                             for r in weak], linestyle="none", marker="o", markersize=5,
                            markerfacecolor="none", markeredgecolor="0.3", mew=0.5)
                if extra:
                    rows = sorted(pick(extra, controller=controller, family=family),
                                  key=lambda r: r["frequency_hz"])
                    ax.plot([r["frequency_hz"] for r in rows],
                            [r["phase_deg"] % 360.0 if phase else r["gain_m_per_N"]
                             for r in rows], color=shades[amps.index(5.0)] if 5.0 in amps
                            else "0.4", marker="s", markersize=2.5, linewidth=0.9)
                f = np.logspace(-4 if extra else np.log10(0.002), np.log10(0.5), 80)
                X = [predicted_response(settings, gains, controller, family, x) for x in f]
                if X[0] is not None:
                    ax.plot(f, [math.degrees(np.angle(x)) % 360.0 if phase else abs(x)
                                for x in X], color="k", linewidth=0.7, linestyle=(0, (4, 2)),
                            label="linear prediction")
                ax.set_xscale("log")
                if not phase:
                    ax.set_yscale("log")
                if i == 0:
                    ax.set_title(STYLE[controller]["label"])
                if j == 0:
                    ax.set_ylabel(f"{FAMILY_TITLE[family].split()[0]}\n"
                                  + ("Phase (deg)" if phase else "$G_d$ (m/N)"))
                if i == 1:
                    ax.set_xlabel("$f$ (Hz)")
        legend(fig, axes[0][0], ncol=6)
        savefig(fig, name)


def response_figure(data, cases, name, seed=0):
    """Error and thrust over the last periods for a few conditions (columns)."""
    with ieee_style():
        fig, axes = plt.subplots(3, len(cases), figsize=(WIDTH_IN["double"], 4.0),
                                 squeeze=False, constrained_layout=True, sharex="col")
        for c, (condition, title, span) in enumerate(cases):
            for controller in CONTROLLERS:
                for family, ls, row in (("nominal", "-", 0), ("ensemble", "-", 1)):
                    arr = trajectory(data, f"{condition}-r00-{controller}-{family}-s{seed}")
                    if arr is None:
                        continue
                    keep = (arr["t"] >= span[0]) & (arr["t"] <= span[1])
                    axes[row][c].plot(arr["t"][keep], 1e3 * (1.0 - arr["p"][keep]),
                                      color=STYLE[controller]["color"], linewidth=0.8,
                                      label=STYLE[controller]["label"])
                    if family == "nominal":
                        k = keep[:-1]
                        axes[2][c].plot(arr["t"][:-1][k], 1e3 * arr["F_applied"][k],
                                        color=STYLE[controller]["color"], linewidth=0.7)
                        if controller == "pid":
                            axes[2][c].plot(arr["t"][:-1][k], -1e3 * arr["F_dist"][k],
                                            color="0.2", linewidth=0.6, linestyle=(0, (4, 2)),
                                            label="$-F_d$")
            axes[0][c].set_title(title, fontsize=7)
            axes[2][c].set_xlabel("Time (s)")
        axes[0][0].set_ylabel("Error (mm)\nnominally tuned")
        axes[1][0].set_ylabel("Error (mm)\nensemble tuned")
        axes[2][0].set_ylabel("Thrust (mN)\nnominally tuned")
        legend(fig, axes[0][0])
        savefig(fig, name)


def experiment_B():
    settings, gains, _ = designs()
    numbers = {}
    data = load("B_sinusoid_regulation")
    low = load("B3_sinusoid_low_frequency")
    low_table = harmonic_table(low, settings, gains) if low else None
    if low_table:
        write_table("B3_low_frequency", low_table, H_COLUMNS, H_FORMATS,
                    "Experiment B3: 5 mN at 0.1 to 1 mHz")
        numbers["low_frequency"] = low_table
    if data:
        table = harmonic_table(data, settings, gains)
        write_table("B_sinusoid_regulation", table, H_COLUMNS, H_FORMATS,
                    "Experiment B: sinusoidal force during regulation")
        mark = lambda r: "x" if r["bounded"] < 1.0 else \
            ("/" if r["response"] != "periodic steady state" else None)  # noqa: E731
        grid_maps(table, "error_amplitude_mm", "Error amplitude $A_e$ (mm)", "B_amplitude_map",
                  mark=mark)
        grid_maps(table, "rms_mm", "RMS error over the window (mm)", "B_rms_map", mark=mark)
        import matplotlib.colors as mcolors  # noqa: F401
        grid_maps(table, "bias_mm", "Mean error over the window (mm)", "B_bias_map", log=False,
                  cmap="RdBu_r", vmin=-max(abs(r["bias_mm"]) for r in table),
                  vmax=max(abs(r["bias_mm"]) for r in table), mark=mark)
        grid_maps(table, "sat_lower_pct", "Time at zero thrust (%)", "B_zero_thrust_map",
                  log=False, cmap="magma", vmin=0, vmax=100)
        gain_figure(table, settings, gains, "B_gain", extra=low_table)
        gain_figure(table, settings, gains, "B_phase", phase=True)
        ids = {(round(1e3 * r["x_amplitude"], 1), r["x_frequency"]): r["condition"]
               for r in data["rows"] if r.get("x_frequency") not in (None, "")}
        response_figure(data, [
            (ids[(5.0, 0.005)], "$A_d$ = 5 mN, $f$ = 5 mHz", (3200.0, 4000.0)),
            (ids[(5.0, 0.05)], "$A_d$ = 5 mN, $f$ = 50 mHz", (3900.0, 4000.0)),
            (ids[(20.0, 0.01)], "$A_d$ = 20 mN, $f$ = 10 mHz", (3600.0, 4000.0))],
            "B_responses")
        # summary: ratio to the linear prediction by amplitude; family ratio
        summary = []
        for controller in CONTROLLERS:
            for amp in sorted({r["amplitude_mN"] for r in table}):
                for family in FAMILIES:
                    rows = pick(table, controller=controller, family=family, amplitude_mN=amp)
                    ratios = [r["gain_ratio"] for r in rows if math.isfinite(r["gain_ratio"])]
                    summary.append({
                        "controller": controller, "family": family, "amplitude_mN": amp,
                        "cells": len(rows),
                        "periodic_steady_state": sum(r["response"] == "periodic steady state"
                                                     for r in rows),
                        "bounded_cells": sum(r["bounded"] == 1.0 for r in rows),
                        "gain_ratio_min": min(ratios) if ratios else math.nan,
                        "gain_ratio_max": max(ratios) if ratios else math.nan,
                        "max_error_amplitude_mm": max(r["error_amplitude_mm"] for r in rows),
                        "max_rms_mm": max(r["rms_mm"] for r in rows),
                        "max_zero_thrust_pct": max(r["sat_lower_pct"] for r in rows),
                        "min_r2": min(r["fit_r2"] for r in rows),
                        "max_peak_error_m": max(r["peak_abs_error_m"] for r in rows)})
        write_table("B_summary", summary, [
            ("controller", "Controller"), ("family", "Family"), ("amplitude_mN", "$A_d$ mN"),
            ("cells", "Cells"), ("periodic_steady_state", "Periodic"),
            ("bounded_cells", "Bounded"), ("gain_ratio_min", "Ratio min"),
            ("gain_ratio_max", "Ratio max"), ("max_error_amplitude_mm", "Max $A_e$ mm"),
            ("max_rms_mm", "Max RMS mm"), ("max_zero_thrust_pct", "Max zero thrust \\%"),
            ("min_r2", "Min $R^2$"), ("max_peak_error_m", "Max peak m")],
            {"gain_ratio_min": ".3f", "gain_ratio_max": ".3f"}, "Experiment B summary")
        base = units(pick(data["rows"], is_baseline=True),
                     ["w0_mean_error_m", "ss_mean_error_m", "ss_rms_error_m"])
        numbers.update(table=table, summary=summary, baseline=[
            {"controller": u["controller"], "family": u["family"],
             "error_540_600_mm": 1e3 * u["w0_mean_error_m"],
             "final_bias_mm": 1e3 * u["ss_mean_error_m"]} for u in base])
    data2 = load("B2_sinusoid_maneuver")
    if data2:
        t2 = units(data2["rows"], SWEEP_METRICS)
        man = []
        for u in t2:
            man.append({"controller": u["controller"], "family": u["family"],
                        "amplitude_mN": 1e3 * u["x_amplitude"],
                        "frequency_hz": u["x_frequency"] if u["x_frequency"] not in (None, "")
                        else 0.0, "outcomes": u["outcomes"], "settled": u["settled"],
                        "bounded": u["bounded"], "objectives_met": u["objectives_met"],
                        "settling_time_s": u["settling_time_s"],
                        "overshoot_pct": 100 * u["overshoot_fraction"],
                        "rms_mm": 1e3 * u["ss_rms_error_m"], "response": "periodic steady state"})
        man.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), r["family"],
                                r["amplitude_mN"], r["frequency_hz"]))
        write_table("B2_sinusoid_maneuver", man, [
            ("controller", "Controller"), ("family", "Family"), ("amplitude_mN", "$A_d$ mN"),
            ("frequency_hz", "$f$ Hz"), ("outcomes", "Outcome"), ("settled", "Settled"),
            ("settling_time_s", "Settling s"), ("overshoot_pct", "Overshoot \\%"),
            ("rms_mm", "RMS mm")], {"settling_time_s": ".1f", "overshoot_pct": ".2f",
                                    "rms_mm": ".2f"}, "Experiment B2: sinusoid from t = 0")
        grid = [r for r in man if r["amplitude_mN"] > 0]
        grid_maps(grid, "settled", "Settled (fraction of runs)", "B2_settled_map", log=False,
                  cmap="cividis", vmin=0, vmax=1)
        grid_maps(grid, "overshoot_pct", "Overshoot (%), values below 1 % shown as 1 %",
                  "B2_overshoot_map", log=True, cmap="magma_r", vmin=1.0)
        numbers["maneuver"] = man
        numbers["maneuver_counts"] = [
            {"controller": c, "family": f,
             "settled_cells": sum(r["settled"] == 1.0 for r in pick(grid, controller=c, family=f)),
             "objectives_cells": sum(r["objectives_met"] == 1.0
                                     for r in pick(grid, controller=c, family=f)),
             "cells": len(pick(grid, controller=c, family=f))}
            for c in CONTROLLERS for f in FAMILIES]
    NUMBERS["B"] = numbers


# --- C: pulse ---------------------------------------------------------------------------

C_METRICS = ["ev_onset_error_before_m", "ev_onset_peak_deviation_m",
             "ev_onset_peak_velocity_deviation_m_s", "ev_end_recovery_time_s",
             "ev_end_return_time_s", "ev_onset_rms_error_after_m", "ev_onset_residual_offset_m",
             "ev_onset_time_sat_upper_after_s", "ev_onset_time_sat_lower_after_s",
             "ev_onset_control_energy_after_N2_s", "ev_onset_control_variation_after_N",
             "ev_onset_peak_abs_error_after_m"]


def experiment_C():
    data = load("C_pulse_recovery")
    if not data:
        return
    rows = data["rows"]
    for r in rows:      # event flags as rates
        r["returned_flag"] = stats._true(r.get("ev_end_returned"))
        r["recovered_flag"] = stats._true(r.get("ev_end_recovered"))
    table = units(rows, C_METRICS)
    settings, gains, _ = designs()

    def pd_peak(controller, family, force, tau):
        """Peak deviation of the unsaturated PD part of the loop: first-order approach to
        the quasi-static deflection F / K_p with time constant K_d / K_p (docs)."""
        if controller == "pid":
            kp, kd = settings[family]["pid"]["Kp"], settings[family]["pid"]["Kd"]
        elif controller == "lqr":
            kp, kd = gains[family]
        else:
            return math.nan
        return 1e3 * abs(force) / kp * (1.0 - math.exp(-tau * kp / kd))

    members = stats.groups(rows, ("controller", "family", "condition", "replicate"))
    base = {(u["controller"], u["family"]): u for u in table if u["is_baseline"]}
    out = []
    for u, group in zip(table, members.values()):
        b = base[(u["controller"], u["family"])]
        force, tau = u["x_pulse_force"], u["x_pulse_duration"]
        net = F_NOM + force
        out.append({
            "controller": u["controller"], "family": u["family"], "pulse_mN": 1e3 * force,
            "duration_s": tau, "net_force_mN": 1e3 * net,
            "authority": ("no forward authority" if net <= -F_MAX else
                          "no braking authority" if net >= 0 else "interior"),
            "impulse_mN_s": 1e3 * force * tau,
            "free_velocity_change_mm_s": 1e3 * an.pulse_velocity_change(force, tau, M_NOM),
            "outcomes": u["outcomes"], "bounded": u["bounded"],
            "predicted_peak_mm": pd_peak(u["controller"], u["family"], force, tau)
            if -F_MAX < net < 0 else math.nan,
            "error_before_mm": 1e3 * u["ev_onset_error_before_m"],
            "peak_deviation_mm": 1e3 * u["ev_onset_peak_deviation_m"],
            "peak_velocity_mm_s": 1e3 * u["ev_onset_peak_velocity_deviation_m_s"],
            "returned": float(np.mean([r["returned_flag"] for r in group])),
            "recovered": float(np.mean([r["recovered_flag"] for r in group])),
            "return_time_s": u["ev_end_return_time_s"],
            "recovery_time_s": u["ev_end_recovery_time_s"],
            "rms_after_mm": 1e3 * u["ev_onset_rms_error_after_m"],
            "residual_offset_mm": 1e3 * u["ev_onset_residual_offset_m"],
            "sat_upper_s": u["ev_onset_time_sat_upper_after_s"]
            - b["ev_onset_time_sat_upper_after_s"],
            "sat_lower_s": u["ev_onset_time_sat_lower_after_s"]
            - b["ev_onset_time_sat_lower_after_s"],
            "extra_energy_N2_s": u["ev_onset_control_energy_after_N2_s"]
            - b["ev_onset_control_energy_after_N2_s"],
            "extra_variation_N": u["ev_onset_control_variation_after_N"]
            - b["ev_onset_control_variation_after_N"],
            "return_lo": u["ev_end_return_time_s__lo"], "return_hi": u["ev_end_return_time_s__hi"]})
    out.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), r["family"], r["pulse_mN"],
                            r["duration_s"]))
    write_table("C_pulse_recovery", out, [
        ("controller", "Controller"), ("family", "Family"), ("pulse_mN", "Pulse mN"),
        ("duration_s", "Duration s"), ("net_force_mN", "Net force mN"),
        ("authority", "Authority"), ("outcomes", "Outcome"),
        ("error_before_mm", "Bias before mm"), ("peak_deviation_mm", "Peak deviation mm"),
        ("predicted_peak_mm", "Predicted peak mm"),
        ("peak_velocity_mm_s", "Peak velocity mm/s"),
        ("free_velocity_change_mm_s", "$F\\tau/m$ mm/s"), ("returned", "Returned"),
        ("return_time_s", "Return s"), ("recovered", "Recovered"),
        ("recovery_time_s", "Recovery s"), ("rms_after_mm", "RMS after mm"),
        ("residual_offset_mm", "Residual mm"), ("sat_upper_s", "Upper s"),
        ("sat_lower_s", "Zero s"), ("extra_energy_N2_s", "Energy N2 s"),
        ("extra_variation_N", "Variation N"), ("impulse_mN_s", "Impulse mN s"),
        ("return_lo", "return min"), ("return_hi", "return max"), ("bounded", "bounded")],
        {"peak_deviation_mm": ".2f", "peak_velocity_mm_s": ".2f", "return_time_s": ".1f",
         "recovery_time_s": ".1f", "error_before_mm": ".2f", "rms_after_mm": ".2f",
         "residual_offset_mm": ".2f", "free_velocity_change_mm_s": ".2f"},
        "Experiment C: force pulse at 600 s")
    active = [r for r in out if r["pulse_mN"] != 0.0]
    forces = sorted({r["pulse_mN"] for r in active})
    with ieee_style():
        fig, axes = panels(3, height=5.0, sharey="row")
        for j, family in enumerate(FAMILIES):
            for controller in CONTROLLERS:
                for tau, alpha in ((10.0, 0.45), (30.0, 1.0)):
                    rows_ = sorted(pick(active, controller=controller, family=family,
                                        duration_s=tau), key=lambda r: r["pulse_mN"])
                    x = [forces.index(r["pulse_mN"]) for r in rows_]
                    s = dict(STYLE[controller])
                    label = s.pop("label")
                    for i, key in enumerate(("peak_deviation_mm", "return_time_s",
                                             "recovery_time_s")):
                        axes[i][j].plot(x, [r[key] for r in rows_], alpha=alpha, markersize=3,
                                        linewidth=1.0, label=label if tau == 30.0 else None, **s)
            for i in range(3):
                axes[i][j].axvspan(forces.index(10.0) - 0.5, len(forces) - 0.5, color="0.92",
                                   linewidth=0)
                axes[i][j].axvspan(-0.5, 0.5, color="0.92", linewidth=0)
            axes[2][j].set_xticks(range(len(forces)), [f"{f:g}" for f in forces])
            axes[2][j].set_xlabel("Pulse force (mN)")
        axes[0][0].set_yscale("log")
        axes[0][0].set_ylabel("Peak deviation (mm)")
        axes[1][0].set_ylabel("Return time (s)")
        axes[2][0].set_ylabel("Recovery time (s)")
        legend(fig, axes[0][0])
        fig.supxlabel("Dark: 30 s pulse; light: 10 s pulse. Shaded: no forward (left) or no "
                      "braking (right) authority during the pulse", fontsize=7)
        savefig(fig, "C_recovery_curves")
        # peak deviation against the impulse
        fig, axes = panels(1, height=2.3)
        for j, family in enumerate(FAMILIES):
            for controller in CONTROLLERS:
                for sign, fill in ((-1, True), (1, False)):
                    rows_ = [r for r in pick(active, controller=controller, family=family)
                             if np.sign(r["pulse_mN"]) == sign]
                    axes[0][j].plot([abs(r["impulse_mN_s"]) for r in rows_],
                                    [r["peak_deviation_mm"] for r in rows_], linestyle="none",
                                    marker=STYLE[controller]["marker"], markersize=3,
                                    color=STYLE[controller]["color"],
                                    markerfacecolor=STYLE[controller]["color"] if fill
                                    else "white", label=STYLE[controller]["label"]
                                    if fill else None)
            axes[0][j].set_xscale("log")
            axes[0][j].set_yscale("log")
            axes[0][j].set_xlabel(r"Pulse impulse $|F\tau|$ (mN s)")
        axes[0][0].set_ylabel("Peak deviation (mm)")
        legend(fig, axes[0][0])
        fig.supxlabel("Filled: opposing pulse; open: pulse in the thrust direction", fontsize=7)
        savefig(fig, "C_peak_vs_impulse")
    ids = {(round(1e3 * r["x_pulse_force"], 1), r["x_pulse_duration"]): r["condition"]
           for r in rows}
    cases = [(ids[(-20.0, 30.0)], "-20 mN for 30 s (net -30 mN)", (580.0, 800.0)),
             (ids[(10.0, 30.0)], "+10 mN for 30 s (net 0)", (580.0, 800.0)),
             (ids[(20.0, 30.0)], "+20 mN for 30 s (net +10 mN)", (580.0, 1000.0))]
    response_figure(data, cases, "C_responses")
    NUMBERS["C"] = {"table": out}


# --- F: long duration -------------------------------------------------------------------

F_WINDOWS = [(240, 300), (540, 600), (1200, 1500), (2700, 3000), (5700, 6000), (6300, 6600),
             (8700, 9000), (11700, 12000)]


def experiment_F():
    data = load("F_long_duration")
    if not data:
        return
    settings, gains, _ = designs()
    metrics = [f"w{i}_{k}" for i in range(8) for k in ("mean_error_m", "rms_error_m",
                                                      "rms_velocity_m_s")] + \
        ["ss_drift_m_s", "impulse_N_s", "ev_step_peak_deviation_m", "ev_step_recovery_time_s",
         "ev_step_return_time_s", "ss_mean_error_m", "ss_rms_error_m"]
    table = units(data["rows"], metrics)
    out, fits = [], []
    for u in sorted(table, key=lambda r: (CONTROLLERS.index(r["controller"]), r["family"],
                                          r["condition"])):
        force, step, mass = u["x_force"], u["x_force_step"], u["x_mass"]
        record = {"controller": u["controller"], "family": u["family"],
                  "condition": u["condition"], "force_mN": 1e3 * force, "mass_ratio": mass,
                  "step_mN": 1e3 * step, "outcomes": u["outcomes"],
                  "drift_um_s": 1e6 * u["ss_drift_m_s"],
                  "rms_velocity_end_mm_s": 1e3 * u["w7_rms_velocity_m_s"],
                  "step_peak_deviation_mm": 1e3 * u["ev_step_peak_deviation_m"],
                  "step_recovery_s": u["ev_step_recovery_time_s"],
                  "impulse_N_s": u["impulse_N_s"]}
        for i in range(8):
            record[f"mean_w{i}_mm"] = 1e3 * u[f"w{i}_mean_error_m"]
            record[f"mean_w{i}_lo"] = 1e3 * u[f"w{i}_mean_error_m__lo"]
            record[f"mean_w{i}_hi"] = 1e3 * u[f"w{i}_mean_error_m__hi"]
            record[f"fluct_w{i}_mm"] = 1e3 * math.sqrt(max(
                u[f"w{i}_rms_error_m"] ** 2 - u[f"w{i}_mean_error_m"] ** 2, 0.0))
        if u["controller"] == "lqr":
            record["predicted_before_mm"] = 1e3 * an.lqr_offset(gains[u["family"]][0], force)
            record["predicted_after_mm"] = 1e3 * an.lqr_offset(gains[u["family"]][0],
                                                                 force + step)
        if u["controller"] == "pid":
            g = settings[u["family"]]["pid"]
            m = an.modes(an.pid_closed_loop(M_NOM * mass, g["Kp"], g["Ki"], g["Kd"], T_C)[0], T_C)
            record["predicted_time_constant_s"] = m["slowest_time_constant_s"]
            arr = trajectory(data, f"{u['condition']}-r00-pid-{u['family']}-s0")
            if arr is not None:
                e, t = 1.0 - arr["p"], arr["t"]
                for label, (a, b) in (("before", (2000.0, 5500.0)), ("after", (7500.0, 11000.0))):
                    if label == "after" and step == 0.0:
                        continue
                    keep = (t >= a) & (t <= b) & (np.abs(e) > 1e-9)
                    if np.sum(keep) > 10 and np.all(np.sign(e[keep]) == np.sign(e[keep][0])):
                        slope = np.polyfit(t[keep], np.log(np.abs(e[keep])), 1)[0]
                        record[f"fitted_time_constant_{label}_s"] = -1.0 / slope
                integral = arr.get("diag/integral")
                if integral is not None:
                    record["integral_force_end_mN"] = 1e3 * g["Ki"] * float(integral[-1])
                    record["integral_force_6000_mN"] = 1e3 * g["Ki"] * float(
                        integral[np.searchsorted(arr["t_update"], 6000.0) - 1])
                    record["required_force_end_mN"] = -1e3 * (force + step)
        out.append(record)
    columns = [("controller", "Controller"), ("family", "Family"), ("force_mN", "$F_d$ mN"),
               ("mass_ratio", "Mass"), ("step_mN", "Step mN"), ("outcomes", "Outcome")] + \
        [(f"mean_w{i}_mm", f"{a}-{b} s") for i, (a, b) in enumerate(F_WINDOWS)] + \
        [("fluct_w7_mm", "Fluctuation mm"), ("rms_velocity_end_mm_s", "RMS velocity mm/s"),
         ("drift_um_s", "Drift um/s"), ("predicted_before_mm", "Predicted mm"),
         ("predicted_after_mm", "Predicted after mm"),
         ("predicted_time_constant_s", "Predicted tau s"),
         ("fitted_time_constant_before_s", "Fitted tau s"),
         ("fitted_time_constant_after_s", "Fitted tau after s"),
         ("integral_force_6000_mN", "Ki I at 6000 s mN"),
         ("integral_force_end_mN", "Ki I at end mN"), ("required_force_end_mN", "Required mN"),
         ("step_peak_deviation_mm", "Step peak mm"), ("step_recovery_s", "Step recovery s"),
         ("mean_w7_lo", "w7 min"), ("mean_w7_hi", "w7 max"), ("fluct_w4_mm", "fluct w4"),
         ("condition", "condition")]
    write_table("F_long_duration", out, columns,
                {f"mean_w{i}_mm": ".2f" for i in range(8)} | {
                    "fluct_w7_mm": ".3f", "predicted_before_mm": ".2f",
                    "predicted_after_mm": ".2f", "predicted_time_constant_s": ".0f",
                    "fitted_time_constant_before_s": ".0f",
                    "fitted_time_constant_after_s": ".0f", "drift_um_s": ".4f"},
                "Experiment F: mean error (mm) in time windows of 12 000 s runs")
    ids = {}
    for r in data["rows"]:
        ids[(round(1e3 * r["x_force"], 1), r["x_mass"], round(1e3 * r["x_force_step"], 1))] = \
            r["condition"]
    cases = [(ids[(-10.0, 1.0, 0.0)], "Nominal (-10 mN)"),
             (ids[(-20.0, 1.0, 0.0)], "$F_d$ = -20 mN"),
             (ids[(-10.0, 1.0, -5.0)], "-10 to -15 mN at 6000 s")]
    with ieee_style():
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 3.6), sharex=True,
                                 sharey=True, constrained_layout=True)
        for c, (condition, title) in enumerate(cases):
            for i, family in enumerate(FAMILIES):
                ax = axes[i][c]
                for controller in CONTROLLERS:
                    arr = trajectory(data, f"{condition}-r00-{controller}-{family}-s0")
                    if arr is None:
                        continue
                    ax.plot(arr["t"][1:], 1e3 * np.abs(1.0 - arr["p"][1:]),
                            color=STYLE[controller]["color"], linewidth=0.8,
                            label=STYLE[controller]["label"])
                ax.axhline(20.0, color="0.5", linewidth=0.5, linestyle=":")
                ax.set_yscale("log")
                ax.set_ylim(1e-3, 2e3)
                if i == 0:
                    ax.set_title(title, fontsize=7)
                if c == 0:
                    ax.set_ylabel(f"{FAMILY_TITLE[family].split()[0]}\n$|e|$ (mm)")
                if i == 1:
                    ax.set_xlabel("Time (s)")
        legend(fig, axes[0][0])
        savefig(fig, "F_error_time")
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN["double"], 2.1), sharex=True,
                                 constrained_layout=True)
        for c, (condition, title) in enumerate(cases):
            for family, ls in zip(FAMILIES, ("--", "-")):
                arr = trajectory(data, f"{condition}-r00-pid-{family}-s0")
                if arr is None or "diag/integral" not in arr:
                    continue
                Ki = settings[family]["pid"]["Ki"]
                axes[c].plot(arr["t_update"], 1e3 * Ki * arr["diag/integral"],
                             color=STYLE["pid"]["color"], linestyle=ls,
                             label=f"$K_i I$, {family}")
                axes[c].plot(arr["t"][:-1], -1e3 * arr["F_dist"], color="0.2", linewidth=0.6,
                             linestyle=(0, (1, 1)), label="$-F_d$")
            axes[c].set_title(title, fontsize=7)
            axes[c].set_xlabel("Time (s)")
        axes[0].set_ylabel("Integral term (mN)")
        legend(fig, axes[0])
        savefig(fig, "F_pid_integral")
    NUMBERS["F"] = {"table": out}


# --- registry ---------------------------------------------------------------------------

# --- exploratory X1: low-mass thrust alternation ------------------------------------------

def local_gain(family, name="mpc", force=F_NOM, step_e=2e-3, step_v=1e-4):
    """Finite-difference gain (K_p, K_v) of a frozen design around its own rest
    equilibrium against a constant force (u = -force), from its converged command.
    The velocity step is small so that the command stays inside the thrust limits
    (K_v ~ 22 N s/m: 0.1 mm/s moves the command by about 2 mN); the position step is
    larger because the ensemble MPC's command is not smooth at the 1 mN level."""
    import jax
    settings, _, scenario = designs()
    controller = build_controller(name, scenario.nominal_plant, scenario.reference,
                                  settings[family][name])
    call = jax.jit(lambda t, y, state: controller(t, y, state))

    def command(e, v):
        y = np.array([scenario.reference.position - e, v])
        state, u = controller.init_state, 0.0
        for k in range(8):
            u, state = call(k * T_C, y, state)
        return float(u)

    lo, hi = 0.0, 0.05                       # error at which the design holds -force
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if command(mid, 0.0) < -force else (lo, mid)
    e0 = 0.5 * (lo + hi)
    kp = (command(e0 + step_e, 0.0) - command(e0 - step_e, 0.0)) / (2 * step_e)
    kv = -(command(e0, step_v) - command(e0, -step_v)) / (2 * step_v)
    return kp, kv, e0


def flip_mass_ratio(loop):
    """Mass ratio below which the most negative eigenvalue of loop(ratio) is below -1."""
    return an.flip_mass(loop, 0.01, 1.0)


def experiment_X1():
    data = load("X1_low_mass_chatter")
    if not data:
        return
    settings, gains, _ = designs()
    metrics = SWEEP_METRICS + [m for m in ("ss_rms_velocity_m_s", "thrust_std_N")
                               if m not in SWEEP_METRICS]
    table = units(data["rows"], metrics)
    predicted = {}
    for family in FAMILIES:
        pid = settings[family]["pid"]
        kp, kv, e0 = local_gain(family)
        predicted[family] = {
            "pid": flip_mass_ratio(lambda s: an.pid_closed_loop(
                M_NOM * s, pid["Kp"], pid["Ki"], pid["Kd"], T_C)[0]),
            "lqr": flip_mass_ratio(lambda s: an.lqr_closed_loop(M_NOM * s, gains[family], T_C)[0]),
            "mpc": flip_mass_ratio(lambda s: an.lqr_closed_loop(M_NOM * s, (kp, kv), T_C)[0]),
            "mpc_local_gain": {"K_p": kp, "K_v": kv, "rest_error_m": e0}}
    # alternation measured on the stored trajectories: mean |u[k+1] - u[k]| over the last 100 s
    out = []
    for u in sorted(table, key=lambda r: (CONTROLLERS.index(r["controller"]),
                                          FAMILIES.index(r["family"]), r["x_mass"])):
        late = math.nan
        arr = trajectory(data, f"{u['condition']}-r00-{u['controller']}-{u['family']}-s0")
        if arr is not None:
            keep = arr["t"][:len(arr["F_applied"])] >= arr["t"][-1] - 100.0
            late = float(np.mean(np.abs(np.diff(arr["F_applied"][keep][::int(round(T_C / DT))]))))
        limit = predicted[u["family"]].get(u["controller"])
        out.append({"controller": u["controller"], "family": u["family"],
                    "mass_ratio": u["x_mass"], "outcomes": u["outcomes"],
                    "outcome_worst": u["outcome_worst"], "settled": u["settled"],
                    "control_variation_N": u["control_variation_N"],
                    "variation_lo": u["control_variation_N__lo"],
                    "variation_hi": u["control_variation_N__hi"],
                    "thrust_std_mN": 1e3 * u["thrust_std_N"],
                    "ss_rms_error_mm": 1e3 * u["ss_rms_error_m"],
                    "ss_rms_velocity_mm_s": 1e3 * u["ss_rms_velocity_m_s"],
                    "bias_mm": 1e3 * u["ss_mean_error_m"],
                    "settling_time_s": u["settling_time_s"],
                    "overshoot_pct": 100 * u["overshoot_fraction"],
                    "late_step_mN": 1e3 * late,
                    "predicted_flip_ratio": limit if limit is not None else math.nan,
                    "below_predicted": (limit is not None and u["x_mass"] < limit)})
    write_table("X1_low_mass", out,
                [("controller", "Controller"), ("family", "Family"), ("mass_ratio", "$m/m_{nom}$"),
                 ("outcomes", "Outcome"), ("control_variation_N", "Variation (N)"),
                 ("thrust_std_mN", "Thrust std (mN)"), ("ss_rms_error_mm", "RMS error (mm)"),
                 ("ss_rms_velocity_mm_s", "RMS velocity (mm/s)"),
                 ("late_step_mN", "Late step (mN)"),
                 ("predicted_flip_ratio", "Predicted onset")],
                {"control_variation_N": ".3g", "thrust_std_mN": ".2f", "ss_rms_error_mm": ".2f",
                 "ss_rms_velocity_mm_s": ".3f", "late_step_mN": ".2f",
                 "predicted_flip_ratio": ".3f", "mass_ratio": ".2f"},
                "Exploratory X1: low true mass")
    with ieee_style():
        fig, axes = panels(3, sharey="row")
        for i, (metric, label, scale) in enumerate((
                ("control_variation_N", "Thrust variation (N)", 1.0),
                ("ss_rms_velocity_m_s", "Late RMS velocity (mm/s)", 1e3),
                ("ss_rms_error_m", "Late RMS error (mm)", 1e3))):
            for j, family in enumerate(FAMILIES):
                ax = axes[i][j]
                for controller in CONTROLLERS:
                    rows = sorted(pick(table, controller=controller, family=family),
                                  key=lambda r: r["x_mass"])
                    xs = np.array([r["x_mass"] for r in rows])
                    curve(ax, xs, np.array([r[metric] * scale for r in rows]),
                          np.array([r[f"{metric}__lo"] * scale for r in rows]),
                          np.array([r[f"{metric}__hi"] * scale for r in rows]), controller)
                    limit = predicted[family].get(controller)
                    if limit:
                        ax.axvline(limit, color=STYLE[controller]["color"], linewidth=0.6,
                                   linestyle=":")
                ax.set_yscale("log")
                if j == 0:
                    ax.set_ylabel(label)
                if i == 2:
                    ax.set_xlabel("True mass / nominal mass")
        legend(fig, axes[0][0])
        savefig(fig, "X1_low_mass_sensitivity")
    # thrust over the last 20 s at the stored conditions
    ids = {r["x_mass"]: r["condition"] for r in data["rows"]}
    stored = sorted(s for s, c in ids.items()
                    if trajectory(data, f"{c}-r00-lqr-nominal-s0") is not None)
    if stored:
        with ieee_style():
            fig, axes = plt.subplots(len(stored), 2, figsize=(WIDTH_IN["double"],
                                                              1.3 * len(stored) + 0.6),
                                     squeeze=False, constrained_layout=True, sharex=True,
                                     sharey=True)
            for i, s in enumerate(stored):
                for j, family in enumerate(FAMILIES):
                    ax = axes[i][j]
                    for controller in CONTROLLERS:
                        arr = trajectory(data, f"{ids[s]}-r00-{controller}-{family}-s0")
                        if arr is None:
                            continue
                        n = len(arr["F_applied"])
                        keep = arr["t"][:n] >= arr["t"][-1] - 20.0
                        style = {k: v for k, v in STYLE[controller].items() if k != "marker"}
                        ax.step(arr["t"][:n][keep], 1e3 * arr["F_applied"][keep], where="post",
                                linewidth=0.8, **style)
                    ax.set_title(f"{FAMILY_TITLE[family]}, $m$ = {s:g} $m_{{nom}}$", fontsize=7)
                    if j == 0:
                        ax.set_ylabel("Thrust (mN)")
                    if i == len(stored) - 1:
                        ax.set_xlabel("Time (s)")
            legend(fig, axes[0][0])
            savefig(fig, "X1_low_mass_thrust")
    NUMBERS["X1"] = {"table": out, "predicted_flip_mass_ratio": predicted}


# --- composite report figure ----------------------------------------------------------------

def composite():
    """Six-panel summary drawn from the tables of the other sections (numbers.json)."""
    need = ("A", "B", "C", "D", "E")
    if any(k not in NUMBERS for k in need) or "table" not in NUMBERS["B"]:
        print("  (composite: run sections A to E first)")
        return
    A = [r for r in NUMBERS["A"]["table"] if -30.0 <= r["level"] <= -2.0]
    B = [r for r in NUMBERS["B"]["table"] if r["amplitude_mN"] == 2.0]
    C = [r for r in NUMBERS["C"]["table"] if r["duration_s"] == 30.0 and r["pulse_mN"] != 0.0]
    D = NUMBERS["D"]["table"]
    E = [r for r in NUMBERS["E"]["effectiveness"] if r["level"] >= 0.3]
    forces = sorted({r["pulse_mN"] for r in C})

    def lines(ax, rows, x, y, xf=lambda v: v):
        for family in FAMILIES:
            for controller in CONTROLLERS:
                sel = sorted(pick(rows, controller=controller, family=family), key=lambda r: r[x])
                style = dict(STYLE[controller])
                style.pop("label")
                style["linestyle"] = "-" if family == "ensemble" else (0, (3, 2))
                ax.plot([xf(r[x]) for r in sel], [r[y] for r in sel], linewidth=0.9,
                        markersize=2.5, markerfacecolor=style["color"] if family == "ensemble"
                        else "white", **style)

    with ieee_style():
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 4.2), constrained_layout=True)
        ax = axes[0][0]
        lines(ax, A, "level", "bias_mm")
        ax.axhline(20.0, color="0.4", linewidth=0.5, linestyle=":")
        ax.axvspan(-15, -5, color="0.92", linewidth=0)
        ax.set_xlabel("Constant force $F_d$ (mN)")
        ax.set_ylabel("Steady bias at 600 s (mm)")
        ax.set_title("(a) Constant force: offset", fontsize=7)
        ax = axes[0][1]
        lines(ax, A, "level", "overshoot_pct")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(bottom=0)
        ax.axvspan(-15, -5, color="0.92", linewidth=0)
        ax.set_xlabel("Constant force $F_d$ (mN)")
        ax.set_ylabel("Overshoot (%)")
        ax.set_title("(b) Constant force: overshoot", fontsize=7)
        ax = axes[0][2]
        lines(ax, B, "frequency_hz", "gain_m_per_N")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Force frequency $f$ (Hz)")
        ax.set_ylabel("$G_d = A_e / A_d$ (m/N)")
        ax.set_title("(c) Sinusoidal force, $A_d$ = 2 mN", fontsize=7)
        ax = axes[1][0]
        lines(ax, C, "pulse_mN", "peak_deviation_mm", xf=forces.index)
        ax.set_yscale("log")
        ax.set_xticks(range(len(forces)), [f"{f:g}" for f in forces], rotation=90)
        ax.axvspan(forces.index(10.0) - 0.5, len(forces) - 0.5, color="0.92", linewidth=0)
        ax.axvspan(-0.5, 0.5, color="0.92", linewidth=0)
        ax.set_xlabel("Pulse force, 30 s (mN)")
        ax.set_ylabel("Peak deviation (mm)")
        ax.set_title("(d) Pulse (shaded: authority lost)", fontsize=7)
        ax = axes[1][1]
        lines(ax, D, "level", "overshoot_pct")
        ax.axvspan(0.9, 1.1, color="0.92", linewidth=0)
        ax.set_xlabel("True mass / nominal mass")
        ax.set_ylabel("Overshoot (%)")
        ax.set_title("(e) Mass", fontsize=7)
        ax = axes[1][2]
        lines(ax, E, "level", "bias_mm")
        ax.axhline(20.0, color="0.4", linewidth=0.5, linestyle=":")
        ax.axvspan(0.9, 1.1, color="0.92", linewidth=0)
        ax.set_xlabel(r"Thrust effectiveness $\eta$")
        ax.set_ylabel("Steady bias at 600 s (mm)")
        ax.set_title("(f) Thrust effectiveness", fontsize=7)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"],
                          markersize=3, linewidth=0.9) for c in CONTROLLERS]
        handles += [Line2D([], [], color="0.2", linestyle=(0, (3, 2)), linewidth=0.9),
                    Line2D([], [], color="0.2", linestyle="-", linewidth=0.9),
                    plt.Rectangle((0, 0), 1, 1, facecolor="0.92")]
        labels = [STYLE[c]["label"] for c in CONTROLLERS] + [
            "nominally tuned", "ensemble tuned", "ensemble training range (a, b, e, f)"]
        fig.legend(handles, labels, loc="outside upper center", ncol=7, fontsize=6)
        savefig(fig, "summary_composite")


SECTIONS = {"canonical": canonical, "A": experiment_A, "B": experiment_B, "C": experiment_C,
            "D": experiment_D, "E": experiment_E, "F": experiment_F, "X1": experiment_X1, "composite": composite}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--formats", nargs="+", default=FORMATS)
    args = parser.parse_args()
    FORMATS[:] = args.formats
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "numbers.json"
    if path.is_file():
        NUMBERS.update(json.loads(path.read_text()))
    for name, function in SECTIONS.items():
        if args.only is None or name in args.only:
            print(f"section {name}")
            function()
    from cubesat_sim.results import to_jsonable
    path.write_text(json.dumps(to_jsonable(NUMBERS), indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
