"""Tables and figures of Phase 3B from the saved datasets (results/phase3b/<name>).

    python experiments/phase3b_analysis.py [--only noise joint N1 N2 J J2 K L M composite]

Nothing is simulated except (a) the frozen MPC and MPPI designs evaluated at a few states
for their local gains and (b) four PID and LQR runs of representative scenarios of
Experiment M, repeated from their recorded definitions for a trajectory figure.
Outputs: results/phase3b/report/{tables,figures}/ and numbers.json (every number quoted
in docs/phase3b_results.md). Methodology: docs/phase3b_methodology.md.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import phase3a_analysis as a3  # noqa: E402  (helpers: tables, figures, designs, gains)
from cubesat_sim import analysis as an  # noqa: E402
from cubesat_sim import ensembles, stats, tuning  # noqa: E402
from cubesat_sim.config import scenario_from_dict  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.viz import STYLE, WIDTH_IN, ieee_style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

a3.BASE = ROOT / "results/phase3b"
a3.OUT = a3.BASE / "report"
CONTROLLERS, FAMILIES, FAMILY_TITLE = a3.CONTROLLERS, a3.FAMILIES, a3.FAMILY_TITLE
M_NOM, F_MAX, T_C, DT, F_NOM = a3.M_NOM, a3.F_MAX, a3.T_C, a3.DT, a3.F_NOM
NUMBERS = {}
num, pick, load, write_table, savefig = a3.num, a3.pick, a3.load, a3.write_table, a3.savefig
DASH = (0, (3, 2))
REG = ("w0_mean_error_m", "w0_std_error_m", "w0_rms_error_m", "w0_rms_velocity_m_s",
       "w0_in_band_fraction", "w0_thrust_std_N", "w0_command_std_N", "w0_thrust_mean_N",
       "w0_thrust_variation_N_per_s", "w0_sat_lower_fraction", "w0_sat_upper_fraction",
       "w0_control_energy_N2_s", "w0_thrust_lag1_autocorrelation", "w0_thrust_nyquist_fraction",
       "ss_rms_error_m", "ss_mean_error_m", "ss_in_band_fraction", "settling_time_s",
       "overshoot_fraction")
_CACHE = {}


# --- helpers ----------------------------------------------------------------------------

def gains():
    """{family: {controller: (K_p, K_v, kind)}}: the PID and LQR gains, and the local
    finite-difference gains of MPC and MPPI around their own equilibrium."""
    if "gains" in _CACHE:
        return _CACHE["gains"]
    settings, lqr, _ = a3.designs()
    out = {}
    for family in FAMILIES:
        pid = settings[family]["pid"]
        out[family] = {"pid": (pid["Kp"], pid["Kd"], "gain"),
                       "lqr": (float(lqr[family][0]), float(lqr[family][1]), "gain")}
        for name in ("mpc", "mppi"):
            kp, kv, _ = a3.local_gain(family, name)
            out[family][name] = (kp, kv, "local finite difference")
    _CACHE["gains"] = out
    NUMBERS["gains"] = {f: {c: {"Kp": v[0], "Kv": v[1], "kind": v[2]} for c, v in g.items()}
                        for f, g in out.items()}
    return out


def noise_model(controller, family, mass=M_NOM):
    settings, _, _ = a3.designs()
    kp, kv, _ = gains()[family][controller]
    if controller == "pid":
        pid = settings[family]["pid"]
        return an.pid_noise_model(mass, pid["Kp"], pid["Ki"], pid["Kd"], T_C)
    return an.lqr_noise_model(mass, (kp, kv), T_C)


def predict(controller, family, sigma_p, sigma_v, mass=M_NOM):
    """Unsaturated stationary prediction, or None (unstable loop, unusable local gain)."""
    kp, kv, _ = gains()[family][controller]
    if not (kp > 0.0 and kv > 0.0):
        return None
    try:
        return an.noise_response(noise_model(controller, family, mass), sigma_p, sigma_v,
                                 mass, T_C, dt=DT)
    except ValueError:
        return None


def environments(rows, metrics=REG):
    """One row per (design, condition, noise realization): MPPI seeds averaged."""
    return stats.aggregate_replications(rows, list(metrics))


def across(units, metrics, keys):
    """Statistics across noise realizations (or scenarios) per design and `keys`."""
    out = []
    by = ("controller", "family", *keys)
    for key, members in stats.groups(units, by).items():
        record = dict(zip(by, key))
        record["n"] = len(members)
        for metric in metrics:
            values = np.asarray([num(m.get(metric)) for m in members], dtype=float)
            values = values[np.isfinite(values)]
            mean = float(np.mean(values)) if values.size else math.nan
            lo, hi = stats.mean_interval(values) if values.size > 1 else (mean, mean)
            record[metric] = mean
            record[f"{metric}__lo"] = lo if math.isfinite(lo) else mean
            record[f"{metric}__hi"] = hi if math.isfinite(hi) else mean
            record[f"{metric}__sd"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            seed_sd = np.asarray([num(m.get(f"{metric}__seed_std")) for m in members])
            seed_sd = seed_sd[np.isfinite(seed_sd)]
            record[f"{metric}__seed_sd"] = float(np.mean(seed_sd)) if seed_sd.size else math.nan
        for rate in ("bounded", "settled", "objectives_met"):
            p = float(np.mean([num(m.get(rate)) for m in members]))
            lo, hi = stats.rate_interval(p * len(members), len(members))
            record[f"{rate}_rate"], record[f"{rate}_rate__lo"], record[f"{rate}_rate__hi"] = p, lo, hi
        out.append(record)
    return out


def family_lines(ax, table, x, y, scale=1.0, band=True, xf=lambda v: v, controllers=CONTROLLERS):
    """Both families on one axis: colour = controller, solid = ensemble, dashed = nominal."""
    for family in FAMILIES:
        for controller in controllers:
            rows = sorted(pick(table, controller=controller, family=family), key=lambda r: r[x])
            if not rows:
                continue
            style = dict(STYLE[controller])
            style.pop("label")
            style["linestyle"] = "-" if family == "ensemble" else DASH
            xs = [xf(r[x]) for r in rows]
            ax.plot(xs, [r[y] * scale for r in rows], linewidth=0.9, markersize=2.5,
                    markerfacecolor=style["color"] if family == "ensemble" else "white", **style)
            if band and f"{y}__lo" in rows[0]:
                ax.fill_between(xs, [r[f"{y}__lo"] * scale for r in rows],
                                [r[f"{y}__hi"] * scale for r in rows], color=style["color"],
                                alpha=0.12, linewidth=0)


def family_legend(fig, extra=(), ncol=7, controllers=CONTROLLERS):
    handles = [Line2D([], [], color=STYLE[c]["color"], marker=STYLE[c]["marker"], markersize=3,
                      linewidth=0.9) for c in controllers]
    handles += [Line2D([], [], color="0.2", linestyle=DASH, linewidth=0.9),
                Line2D([], [], color="0.2", linestyle="-", linewidth=0.9)]
    labels = [STYLE[c]["label"] for c in controllers] + ["nominally tuned", "ensemble tuned"]
    for handle, label in extra:
        handles.append(handle)
        labels.append(label)
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol, fontsize=6)


def zero_log(ax, levels, axis="x"):
    """Symmetric-log axis that shows a zero level next to a logarithmic range."""
    positive = sorted(v for v in levels if v > 0)
    getattr(ax, f"set_{axis}scale")("symlog", linthresh=positive[0], linscale=0.5)
    getattr(ax, f"set_{axis}ticks")([0.0, *positive], ["0", *[f"{v:g}" for v in positive]],
                                    **({"rotation": 90} if axis == "x" else {}))
    getattr(ax, f"set_{axis}lim")(-0.3 * positive[0], positive[-1] * 1.3)
    ax.minorticks_off()


# --- G and H: one noise channel ------------------------------------------------------------

CHANNELS = {
    "G": dict(dataset="G_position_noise", factor="x_position_noise", scale=1e3, unit="mm",
              label="Position noise SD $\\sigma_p$ (mm)", envelope=5.0, sigma=lambda s: (s, 0.0),
              traj=[("c0003", "5 mm"), ("c0005", "20 mm")]),
    "H": dict(dataset="H_velocity_noise", factor="x_velocity_noise", scale=1e3, unit="mm/s",
              label="Velocity noise SD $\\sigma_v$ (mm/s)", envelope=0.5,
              sigma=lambda s: (0.0, s), traj=[("c0005", "0.5 mm/s"), ("c0007", "2 mm/s")]),
}
NOISE_COLUMNS = [
    ("controller", "Controller"), ("family", "Family"), ("level", "Noise SD"),
    ("bias_mm", "Bias mm"), ("bias_lo_mm", "lo"), ("bias_hi_mm", "hi"),
    ("std_mm", "Std mm"), ("rms_mm", "RMS mm"), ("rms_lo_mm", "lo"), ("rms_hi_mm", "hi"),
    ("rms_delta_mm", "RMS change mm"), ("rms_ratio", "RMS ratio"),
    ("rms_velocity_mm_s", "RMS vel mm/s"), ("in_band", "In band"),
    ("settled_rate", "Settled"), ("settled_lo", "lo"), ("settled_hi", "hi"),
    ("objectives_rate", "Objectives"), ("bounded_rate", "Bounded"),
    ("thrust_std_mN", "Thrust std mN"), ("command_std_mN", "Command std mN"),
    ("variation_mN_s", "Variation mN/s"), ("sat_lower_pct", "Zero thrust \\%"),
    ("sat_upper_pct", "Upper \\%"), ("rms_thrust_mN", "RMS thrust mN"),
    ("mean_thrust_mN", "Mean thrust mN"),
    ("lag1", "Lag-1"), ("nyquist", "Nyquist share"),
    ("pred_std_mm", "Pred. std mm"), ("std_ratio", "std / pred."),
    ("pred_command_std_mN", "Pred. cmd std mN"), ("command_ratio", "cmd / pred."),
    ("direct_std_mN", "Direct mN"), ("pred_variation_mN_s", "Pred. var. mN/s"),
    ("variation_ratio", "var / pred."), ("pred_lag1", "Pred. lag-1"),
    ("rms_sd_realizations_mm", "SD realizations mm"), ("rms_sd_seeds_mm", "SD seeds mm")]
NOISE_FORMATS = {k: ".3f" for k, _ in NOISE_COLUMNS[3:]}


def noise_table(data, channel):
    cfg = CHANNELS[channel]
    units = environments(data["rows"])
    table = across(units, REG, (cfg["factor"],))
    base = {(u["controller"], u["family"], u["replicate"]): u for u in units
            if u[cfg["factor"]] == 0.0}
    out = []
    for r in table:
        level = r[cfg["factor"]]
        members = [u for u in units if u["controller"] == r["controller"]
                   and u["family"] == r["family"] and u[cfg["factor"]] == level]
        delta = [u["w0_rms_error_m"] - base[(u["controller"], u["family"], u["replicate"])]
                 ["w0_rms_error_m"] for u in members]
        zero = np.mean([base[(u["controller"], u["family"], u["replicate"])]["w0_rms_error_m"]
                        for u in members])
        prediction = predict(r["controller"], r["family"], *cfg["sigma"](level)) if level else None
        row = {"controller": r["controller"], "family": r["family"],
               "level": level * cfg["scale"],
               "bias_mm": 1e3 * r["w0_mean_error_m"], "bias_lo_mm": 1e3 * r["w0_mean_error_m__lo"],
               "bias_hi_mm": 1e3 * r["w0_mean_error_m__hi"],
               "std_mm": 1e3 * r["w0_std_error_m"], "rms_mm": 1e3 * r["w0_rms_error_m"],
               "rms_lo_mm": 1e3 * r["w0_rms_error_m__lo"], "rms_hi_mm": 1e3 * r["w0_rms_error_m__hi"],
               "rms_delta_mm": 1e3 * float(np.mean(delta)),
               "rms_ratio": r["w0_rms_error_m"] / zero if zero > 0 else math.nan,
               "rms_velocity_mm_s": 1e3 * r["w0_rms_velocity_m_s"],
               "in_band": r["w0_in_band_fraction"], "in_band_lo": r["w0_in_band_fraction__lo"],
               "in_band_hi": r["w0_in_band_fraction__hi"],
               "settled_rate": r["settled_rate"], "settled_lo": r["settled_rate__lo"],
               "settled_hi": r["settled_rate__hi"], "objectives_rate": r["objectives_met_rate"],
               "bounded_rate": r["bounded_rate"],
               "thrust_std_mN": 1e3 * r["w0_thrust_std_N"],
               "command_std_mN": 1e3 * r["w0_command_std_N"],
               "variation_mN_s": 1e3 * r["w0_thrust_variation_N_per_s"],
               "variation_lo": 1e3 * r["w0_thrust_variation_N_per_s__lo"],
               "variation_hi": 1e3 * r["w0_thrust_variation_N_per_s__hi"],
               "sat_lower_pct": 100 * r["w0_sat_lower_fraction"],
               "sat_lower_lo": 100 * r["w0_sat_lower_fraction__lo"],
               "sat_lower_hi": 100 * r["w0_sat_lower_fraction__hi"],
               "sat_upper_pct": 100 * r["w0_sat_upper_fraction"],
               "rms_thrust_mN": 1e3 * math.sqrt(r["w0_control_energy_N2_s"] / 300.0),
               "mean_thrust_mN": 1e3 * r["w0_thrust_mean_N"],
               "lag1": r["w0_thrust_lag1_autocorrelation"],
               "nyquist": r["w0_thrust_nyquist_fraction"],
               "rms_sd_realizations_mm": 1e3 * r["w0_rms_error_m__sd"],
               "rms_sd_seeds_mm": 1e3 * r["w0_rms_error_m__seed_sd"]}
        for key in ("pred_std_mm", "std_ratio", "pred_command_std_mN", "command_ratio",
                    "direct_std_mN", "pred_variation_mN_s", "variation_ratio", "pred_lag1"):
            row[key] = math.nan
        if prediction:
            row.update(pred_std_mm=1e3 * prediction["std_error_sampled_m"],
                       pred_command_std_mN=1e3 * prediction["std_command_N"],
                       direct_std_mN=1e3 * prediction["direct_std_N"],
                       pred_variation_mN_s=1e3 * prediction["variation_N_per_s"],
                       pred_lag1=prediction["lag1_autocorrelation"])
            row["std_ratio"] = row["std_mm"] / row["pred_std_mm"]
            row["command_ratio"] = row["command_std_mN"] / row["pred_command_std_mN"]
            row["variation_ratio"] = row["variation_mN_s"] / row["pred_variation_mN_s"]
        out.append(row)
    return sorted(out, key=lambda r: (CONTROLLERS.index(r["controller"]),
                                      FAMILIES.index(r["family"]), r["level"]))


def clipping_bias(controller, family, sigma_p, sigma_v):
    """Mean error a fixed-gain law must hold so that its clipped command still averages
    the equilibrium thrust: E[max(0, mu + sigma_u xi)] = -F_d, bias = mu / K_p. sigma_u is
    the unsaturated prediction (an approximation once the thrust is clipped often)."""
    prediction = predict(controller, family, sigma_p, sigma_v)
    kp = gains()[family][controller][0]
    if prediction is None:
        return math.nan
    sigma_u, lo, hi = prediction["std_command_N"], -1.0, -F_NOM
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if an.clipped_gaussian_mean(mid, sigma_u) < -F_NOM else (lo, mid)
    return 0.5 * (lo + hi) / kp


def detail_figure(table, cfg, name):
    rows = [("rms_mm", "rms_lo_mm", "rms_hi_mm", "RMS error (mm)", True),
            ("bias_mm", "bias_lo_mm", "bias_hi_mm", "Bias (mm)", False),
            ("std_mm", None, None, "Fluctuation (mm)", True),
            ("settled_rate", "settled_lo", "settled_hi", "Settled (rate)", False),
            ("in_band", "in_band_lo", "in_band_hi", "Time in band", False),
            ("variation_mN_s", "variation_lo", "variation_hi", "Thrust variation (mN/s)", True),
            ("sat_lower_pct", "sat_lower_lo", "sat_lower_hi", "Zero thrust (% of time)", False)]
    levels = sorted({r["level"] for r in table})
    with ieee_style():
        fig, axes = plt.subplots(len(rows), 2, figsize=(WIDTH_IN["double"], 1.35 * len(rows) + 0.5),
                                 sharex=True, sharey="row", constrained_layout=True, squeeze=False)
        for j, family in enumerate(FAMILIES):
            axes[0][j].set_title(FAMILY_TITLE[family])
            for i, (key, lo, hi, label, log) in enumerate(rows):
                ax = axes[i][j]
                ax.axvspan(0.0, cfg["envelope"], color="0.92", linewidth=0)
                for controller in CONTROLLERS:
                    sel = sorted(pick(table, controller=controller, family=family),
                                 key=lambda r: r["level"])
                    s = dict(STYLE[controller])
                    xs = [r["level"] for r in sel]
                    ax.plot(xs, [r[key] for r in sel], markersize=2.5, linewidth=0.9, **s)
                    if lo:
                        ax.fill_between(xs, [r[lo] for r in sel], [r[hi] for r in sel],
                                        color=s["color"], alpha=0.15, linewidth=0)
                    if key == "std_mm" and controller in ("pid", "lqr"):
                        ax.plot(xs[1:], [r["pred_std_mm"] for r in sel[1:]], color=s["color"],
                                linewidth=0.5, linestyle=":")
                    if key == "variation_mN_s" and controller in ("pid", "lqr"):
                        ax.plot(xs[1:], [r["pred_variation_mN_s"] for r in sel[1:]],
                                color=s["color"], linewidth=0.5, linestyle=":")
                if key == "bias_mm":
                    ax.axhline(20.0, color="0.4", linewidth=0.5, linestyle=":")
                    ax.axhline(-20.0, color="0.4", linewidth=0.5, linestyle=":")
                if log:
                    ax.set_yscale("log")
                zero_log(ax, levels)
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(rows) - 1:
                    ax.set_xlabel(cfg["label"])
        a3.legend(fig, axes[0][0], extra=[
            (Line2D([], [], color="0.3", linewidth=0.5, linestyle=":"),
             "unsaturated prediction (PID, LQR)"),
            (plt.Rectangle((0, 0), 1, 1, facecolor="0.92"), "training range")], ncol=6)
        savefig(fig, name)


def history_figure(data, cases, name, t_error=(250.0, 600.0), t_thrust=(560.0, 600.0)):
    """Error and thrust of the first realization: one column per controller, one pair of
    rows per noise level, both families."""
    with ieee_style():
        fig, axes = plt.subplots(2 * len(cases), 4, constrained_layout=True, squeeze=False,
                                 figsize=(WIDTH_IN["double"], 2.3 * len(cases) + 0.5),
                                 sharey="row")
        for c, (condition, label) in enumerate(cases):
            for j, controller in enumerate(CONTROLLERS):
                top, bottom = axes[2 * c][j], axes[2 * c + 1][j]
                for family in FAMILIES:
                    z = a3.trajectory(data, f"{condition}-r00-{controller}-{family}-s0")
                    if z is None:
                        continue
                    kw = dict(color=STYLE[controller]["color"], linewidth=0.6,
                              linestyle="-" if family == "ensemble" else DASH)
                    t = z["t"]
                    m = (t >= t_error[0]) & (t <= t_error[1])
                    top.plot(t[m], 1e3 * (z["p_ref"] - z["p"])[m], **kw)
                    n = min(t.size - 1, z["F_applied"].size)
                    m = (t[:n] >= t_thrust[0]) & (t[:n] <= t_thrust[1])
                    bottom.step(t[:n][m], 1e3 * z["F_applied"][:n][m], where="post", **kw)
                for level in (-20.0, 20.0):
                    top.axhline(level, color="0.4", linewidth=0.5, linestyle=":")
                if c == 0:
                    top.set_title(STYLE[controller]["label"])
                if j == 0:
                    top.set_ylabel(f"{label}\nerror (mm)")
                    bottom.set_ylabel("thrust (mN)")
                bottom.set_xlabel("Time (s)")
        fig.legend([Line2D([], [], color="0.2", linestyle=DASH, linewidth=0.8),
                    Line2D([], [], color="0.2", linestyle="-", linewidth=0.8),
                    Line2D([], [], color="0.4", linestyle=":", linewidth=0.5)],
                   ["nominally tuned", "ensemble tuned", "settling band"],
                   loc="outside upper center", ncol=3, fontsize=6)
        savefig(fig, name)


def experiment_noise():
    for channel, cfg in CHANNELS.items():
        data = load(cfg["dataset"])
        if not data:
            continue
        table = noise_table(data, channel)
        for r in table:
            sigma = cfg["sigma"](r["level"] / cfg["scale"])
            r["pred_clip_bias_mm"] = 1e3 * clipping_bias(r["controller"], r["family"], *sigma) \
                if r["controller"] != "pid" and r["level"] > 0 else math.nan
        write_table(cfg["dataset"], table, NOISE_COLUMNS + [("pred_clip_bias_mm", "Pred. bias mm")],
                    {**NOISE_FORMATS, "pred_clip_bias_mm": ".2f"},
                    f"Experiment {channel}: {cfg['dataset']}, regulation window 300-600 s, mean "
                    "over 20 noise realizations (MPPI: two seeds averaged within a realization)")
        detail_figure(table, cfg, f"{channel}_sensitivity")
        history_figure(data, cfg["traj"], f"{channel}_time_histories")
        outcomes = {}
        for row in data["rows"]:
            outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        NUMBERS[channel] = {"table": table, "runs": len(data["rows"]), "outcomes": outcomes,
                            "failed": sum(stats.is_failed(r) for r in data["rows"])}
    return


# --- I: both channels --------------------------------------------------------------------

P_LEVELS = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05)
V_LEVELS = (0.0, 0.0001, 0.0002, 0.0005, 0.0008, 0.002)


def joint_rows():
    """Runs of the 6 x 6 grid: Experiment I, and the edges from G and H (MPPI seed 0)."""
    G, H, grid = load("G_position_noise"), load("H_velocity_noise"), load("I_joint_noise")
    if not (G and H and grid):
        return None, None
    rows = []
    for row in G["rows"]:
        if row["controller_seed"] == 0 and any(math.isclose(row["x_position_noise"], p)
                                               for p in P_LEVELS):
            rows.append({**row, "x_velocity_noise": 0.0, "source": "G",
                         "condition": "G:" + row["condition"]})
    for row in H["rows"]:
        if row["controller_seed"] == 0 and row["x_velocity_noise"] > 0 and any(
                math.isclose(row["x_velocity_noise"], v) for v in V_LEVELS):
            rows.append({**row, "x_position_noise": 0.0, "source": "H",
                         "condition": "H:" + row["condition"]})
    rows += [{**row, "source": "I", "condition": "I:" + row["condition"]} for row in grid["rows"]]
    # the noise-free runs of G and H are the same simulations: report how far they agree
    g0 = {(r["controller"], r["family"], r["replicate"]): r for r in G["rows"]
          if r["x_position_noise"] == 0.0 and r["controller_seed"] == 0}
    h0 = {(r["controller"], r["family"], r["replicate"]): r for r in H["rows"]
          if r["x_velocity_noise"] == 0.0 and r["controller_seed"] == 0}
    worst = {}
    for key, a in g0.items():
        d = abs(a["w0_rms_error_m"] - h0[key]["w0_rms_error_m"])
        worst[key[0]] = max(worst.get(key[0], 0.0), d)
    same_keys = sum(g0[k]["key"] == h0[k]["key"] for k in g0)
    return rows, {"baseline_rms_difference_m": worst, "baseline_pairs": len(g0),
                  "baseline_same_run_key": same_keys}


def joint_maps(table, key, label, name, log=False, cmap="cividis", vmin=None, vmax=None,
               fmt=None):
    import matplotlib.colors as mcolors
    values = [r[key] for r in table if math.isfinite(r[key]) and (r[key] > 0 or not log)]
    vmin = min(values) if vmin is None else vmin
    vmax = max(values) if vmax is None else vmax
    norm = mcolors.LogNorm(vmin, vmax) if log else mcolors.Normalize(vmin, vmax)
    with ieee_style():
        fig, axes = plt.subplots(2, 4, figsize=(WIDTH_IN["double"], 3.5), sharex=True,
                                 sharey=True, constrained_layout=True)
        for i, family in enumerate(FAMILIES):
            for j, controller in enumerate(CONTROLLERS):
                ax = axes[i][j]
                Z = np.full((len(V_LEVELS), len(P_LEVELS)), np.nan)
                for r in pick(table, controller=controller, family=family):
                    a = min(range(6), key=lambda k: abs(V_LEVELS[k] - r["x_velocity_noise"]))
                    b = min(range(6), key=lambda k: abs(P_LEVELS[k] - r["x_position_noise"]))
                    Z[a, b] = max(r[key], vmin) if log else r[key]
                    if fmt:
                        shade = norm(Z[a, b])
                        ax.text(b, a, format(r[key], fmt), ha="center", va="center", fontsize=4.5,
                                color="white" if shade < 0.55 else "black")
                image = ax.imshow(Z, origin="lower", aspect="auto", norm=norm, cmap=cmap)
                ax.grid(False)
                ax.add_patch(plt.Rectangle((-0.5, -0.5), 3, 4, fill=False, edgecolor="white",
                                           linewidth=0.8, linestyle="--"))
                ax.set_xticks(range(6), [f"{1e3 * p:g}" for p in P_LEVELS])
                ax.set_yticks(range(6), [f"{1e3 * v:g}" for v in V_LEVELS])
                if i == 0:
                    ax.set_title(STYLE[controller]["label"])
                if j == 0:
                    ax.set_ylabel(f"{FAMILY_TITLE[family].split()[0]}\n$\\sigma_v$ (mm/s)")
                if i == 1:
                    ax.set_xlabel("$\\sigma_p$ (mm)")
        fig.colorbar(image, ax=axes, label=label, shrink=0.9, pad=0.01)
        savefig(fig, name)


def experiment_joint():
    rows, check = joint_rows()
    if rows is None:
        return
    units = environments(rows)
    table = across(units, REG, ("x_position_noise", "x_velocity_noise"))
    cell = {(r["controller"], r["family"], round(r["x_position_noise"], 9),
             round(r["x_velocity_noise"], 9)): r for r in table}
    out = []
    for r in table:
        c, f = r["controller"], r["family"]
        p, v = round(r["x_position_noise"], 9), round(r["x_velocity_noise"], 9)
        zero, only_p, only_v = cell[(c, f, 0.0, 0.0)], cell[(c, f, p, 0.0)], cell[(c, f, 0.0, v)]
        var = lambda x, k: x[k] ** 2  # noqa: E731
        row = {"controller": c, "family": f, "x_position_noise": p, "x_velocity_noise": v,
               "position_mm": 1e3 * p, "velocity_mm_s": 1e3 * v,
               "rms_mm": 1e3 * r["w0_rms_error_m"], "bias_mm": 1e3 * r["w0_mean_error_m"],
               "std_mm": 1e3 * r["w0_std_error_m"], "settled_rate": r["settled_rate"],
               "objectives_rate": r["objectives_met_rate"], "bounded_rate": r["bounded_rate"],
               "in_band": r["w0_in_band_fraction"],
               "variation_mN_s": 1e3 * r["w0_thrust_variation_N_per_s"],
               "thrust_std_mN": 1e3 * r["w0_thrust_std_N"],
               "sat_lower_pct": 100 * r["w0_sat_lower_fraction"],
               "rms_velocity_mm_s": 1e3 * r["w0_rms_velocity_m_s"]}
        for key in ("variance_ratio", "thrust_variance_ratio", "bias_interaction_mm",
                    "pred_std_mm", "std_ratio"):
            row[key] = math.nan
        if p > 0 and v > 0:
            additive = var(only_p, "w0_std_error_m") + var(only_v, "w0_std_error_m") \
                - var(zero, "w0_std_error_m")
            row["variance_ratio"] = var(r, "w0_std_error_m") / additive
            row["thrust_variance_ratio"] = var(r, "w0_thrust_std_N") / (
                var(only_p, "w0_thrust_std_N") + var(only_v, "w0_thrust_std_N")
                - var(zero, "w0_thrust_std_N"))
            row["bias_interaction_mm"] = 1e3 * (r["w0_mean_error_m"] - only_p["w0_mean_error_m"]
                                               - only_v["w0_mean_error_m"]
                                               + zero["w0_mean_error_m"])
        prediction = predict(c, f, p, v) if (p > 0 or v > 0) else None
        if prediction:
            row["pred_std_mm"] = 1e3 * prediction["std_error_sampled_m"]
            row["std_ratio"] = row["std_mm"] / row["pred_std_mm"]
        out.append(row)
    out.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                            r["x_position_noise"], r["x_velocity_noise"]))
    columns = [("controller", "Controller"), ("family", "Family"), ("position_mm", "sigma_p mm"),
               ("velocity_mm_s", "sigma_v mm/s"), ("rms_mm", "RMS mm"), ("bias_mm", "Bias mm"),
               ("std_mm", "Std mm"), ("pred_std_mm", "Pred. std mm"), ("std_ratio", "std/pred."),
               ("settled_rate", "Settled"), ("objectives_rate", "Objectives"),
               ("bounded_rate", "Bounded"), ("in_band", "In band"),
               ("variation_mN_s", "Variation mN/s"), ("thrust_std_mN", "Thrust std mN"),
               ("sat_lower_pct", "Zero thrust \\%"), ("variance_ratio", "Var ratio"),
               ("thrust_variance_ratio", "Thrust var ratio"),
               ("bias_interaction_mm", "Bias interaction mm")]
    write_table("I_joint_noise", out, columns, {k: ".3f" for k, _ in columns[2:]},
                "Experiment I: 6 x 6 grid, 20 realizations per cell; edges from G and H. "
                "Var ratio: fluctuation variance / sum of the single-channel variances")
    joint_maps(out, "rms_mm", "RMS tracking error, 300-600 s (mm)", "I_map_rms_error", log=True,
               fmt=".1f")
    joint_maps(out, "settled_rate", "Settled (fraction of 20 realizations)", "I_map_settled",
               vmin=0.0, vmax=1.0, fmt=".2f")
    joint_maps(out, "variation_mN_s", "Thrust variation (mN/s)", "I_map_thrust_variation",
               fmt=".0f")
    joint_maps(out, "bias_mm", "Mean tracking error (mm)", "I_map_bias", cmap="RdBu_r",
               vmin=-max(abs(r["bias_mm"]) for r in out), vmax=max(abs(r["bias_mm"]) for r in out),
               fmt=".0f")
    grid = load("I_joint_noise")
    outcomes = {}
    for row in grid["rows"]:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    NUMBERS["I"] = {"table": out, "check": check, "runs": len(grid["rows"]),
                    "outcomes": outcomes, "failed": sum(stats.is_failed(r) for r in grid["rows"])}


# --- N1: low mass with noise ---------------------------------------------------------------

def experiment_N1():
    data = load("N1_low_mass_noise")
    if not data:
        return
    units = environments(data["rows"])
    table = across(units, REG, ("x_mass", "x_noise"))
    settings, lqr, _ = a3.designs()
    out = []
    for r in table:
        c, f, ratio = r["controller"], r["family"], r["x_mass"]
        noisy = r["x_noise"] != "none"
        prediction = predict(c, f, 0.005, 0.0005, mass=ratio * M_NOM)
        kp, kv, _ = gains()[f][c]
        if c == "pid":
            pid = settings[f]["pid"]
            A, _ = an.pid_closed_loop(ratio * M_NOM, pid["Kp"], pid["Ki"], pid["Kd"], T_C)
        else:
            A, _ = an.lqr_closed_loop(ratio * M_NOM, (kp, kv), T_C)
        out.append({"controller": c, "family": f, "mass_ratio": ratio,
                    "noise": "5 mm, 0.5 mm/s" if noisy else "none",
                    "fast_eigenvalue": float(np.min(np.real(np.linalg.eigvals(A)))),
                    "lag1": r["w0_thrust_lag1_autocorrelation"],
                    "pred_lag1": prediction["lag1_autocorrelation"] if prediction and noisy
                    else math.nan,
                    "nyquist": r["w0_thrust_nyquist_fraction"],
                    "thrust_std_mN": 1e3 * r["w0_thrust_std_N"],
                    "pred_command_std_mN": 1e3 * prediction["std_command_N"]
                    if prediction and noisy else math.nan,
                    "variation_mN_s": 1e3 * r["w0_thrust_variation_N_per_s"],
                    "sat_lower_pct": 100 * r["w0_sat_lower_fraction"],
                    "std_mm": 1e3 * r["w0_std_error_m"], "bias_mm": 1e3 * r["w0_mean_error_m"],
                    "rms_mm": 1e3 * r["w0_rms_error_m"],
                    "rms_velocity_mm_s": 1e3 * r["w0_rms_velocity_m_s"],
                    "settled_rate": r["settled_rate"], "in_band": r["w0_in_band_fraction"],
                    "bounded_rate": r["bounded_rate"]})
    out.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                            r["mass_ratio"], r["noise"] != "none"))
    columns = [("controller", "Controller"), ("family", "Family"), ("mass_ratio", "Mass ratio"),
               ("noise", "Noise"), ("fast_eigenvalue", "Fast eigenvalue"), ("lag1", "Lag-1"),
               ("pred_lag1", "Pred. lag-1"), ("nyquist", "Nyquist share"),
               ("thrust_std_mN", "Thrust std mN"), ("pred_command_std_mN", "Pred. cmd std mN"),
               ("variation_mN_s", "Variation mN/s"), ("sat_lower_pct", "Zero thrust \\%"),
               ("std_mm", "Std mm"), ("bias_mm", "Bias mm"), ("rms_mm", "RMS mm"),
               ("rms_velocity_mm_s", "RMS vel mm/s"), ("settled_rate", "Settled"),
               ("in_band", "In band"), ("bounded_rate", "Bounded")]
    write_table("N1_low_mass_noise", out, columns, {k: ".3f" for k, _ in columns[4:]},
                "Diagnostic N1: thrust sequence over 300-600 s at reduced mass, without and "
                "with noise (10 realizations)")
    ratios = sorted({r["mass_ratio"] for r in out})
    with ieee_style():
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 3.6), constrained_layout=True)
        for i, (key, label) in enumerate((("lag1", "Lag-one autocorrelation of thrust"),
                                          ("nyquist", "Power share near 1 Hz"))):
            for j, noise in enumerate(("none", "5 mm, 0.5 mm/s")):
                ax = axes[i][j]
                family_lines(ax, [r for r in out if r["noise"] == noise], "mass_ratio", key,
                             band=False)
                ax.set_xticks(ratios)
                ax.set_xlabel("True mass / nominal mass")
                ax.set_ylabel(label)
                ax.set_title(f"Noise: {noise}", fontsize=7)
                ax.axhline(-1.0 if key == "lag1" else 1.0, color="0.4", linewidth=0.5,
                           linestyle=":")
        for i, ratio in enumerate((0.6, 0.5)):
            ax = axes[i][2]
            condition = {0.6: ("c0002", "c0003"), 0.5: ("c0000", "c0001")}[ratio]
            for cond, kw in zip(condition, (dict(color="0.55", linewidth=0.7),
                                            dict(color=STYLE["lqr"]["color"], linewidth=0.7))):
                z = a3.trajectory(data, f"{cond}-r00-lqr-nominal-s0")
                if z is not None:
                    n = min(z["t"].size - 1, z["F_applied"].size)
                    m = (z["t"][:n] >= 580.0)
                    ax.step(z["t"][:n][m], 1e3 * z["F_applied"][:n][m], where="post", **kw)
            ax.set_title(f"LQR nominal, mass ratio {ratio:g}", fontsize=7)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Thrust (mN)")
        family_legend(fig, extra=[(Line2D([], [], color="0.55", linewidth=0.7),
                                   "right: no noise")], ncol=7)
        savefig(fig, "N1_low_mass_noise")
    NUMBERS["N1"] = {"table": out, "runs": len(data["rows"]),
                     "failed": sum(stats.is_failed(r) for r in data["rows"])}


# --- N2: long low-noise runs against the stationary covariance ----------------------------

def experiment_N2():
    data = load("N2_noise_long")
    if not data:
        return
    metrics = ("w0_std_error_m", "w0_mean_error_m", "w0_rms_velocity_m_s", "w0_command_std_N",
               "w0_thrust_std_N", "w0_thrust_variation_N_per_s", "w0_thrust_lag1_autocorrelation",
               "w0_sat_lower_fraction", "w1_std_error_m")
    table = across(environments(data["rows"], metrics), metrics,
                   ("x_position_noise", "x_velocity_noise"))
    out = []
    for r in table:
        p = predict(r["controller"], r["family"], r["x_position_noise"], r["x_velocity_noise"])
        out.append({"controller": r["controller"], "family": r["family"],
                    "position_mm": 1e3 * r["x_position_noise"],
                    "velocity_mm_s": 1e3 * r["x_velocity_noise"],
                    "std_mm": 1e3 * r["w0_std_error_m"], "pred_std_mm": 1e3 * p["std_error_sampled_m"],
                    "std_ratio": r["w0_std_error_m"] / p["std_error_sampled_m"],
                    "std_lo": r["w0_std_error_m__lo"] / p["std_error_sampled_m"],
                    "std_hi": r["w0_std_error_m__hi"] / p["std_error_sampled_m"],
                    "std_300_600_mm": 1e3 * r["w1_std_error_m"],
                    "short_window_ratio": r["w1_std_error_m"] / p["std_error_sampled_m"],
                    "rms_velocity_mm_s": 1e3 * r["w0_rms_velocity_m_s"],
                    "pred_velocity_mm_s": 1e3 * p["std_velocity_sampled_m_s"],
                    "velocity_ratio": r["w0_rms_velocity_m_s"] / p["std_velocity_sampled_m_s"],
                    "command_std_mN": 1e3 * r["w0_command_std_N"],
                    "pred_command_std_mN": 1e3 * p["std_command_N"],
                    "command_ratio": r["w0_command_std_N"] / p["std_command_N"],
                    "direct_std_mN": 1e3 * p["direct_std_N"],
                    "variation_mN_s": 1e3 * r["w0_thrust_variation_N_per_s"],
                    "pred_variation_mN_s": 1e3 * p["variation_N_per_s"],
                    "variation_ratio": r["w0_thrust_variation_N_per_s"] / p["variation_N_per_s"],
                    "lag1": r["w0_thrust_lag1_autocorrelation"],
                    "pred_lag1": p["lag1_autocorrelation"],
                    "sat_lower_pct": 100 * r["w0_sat_lower_fraction"],
                    "bias_mm": 1e3 * r["w0_mean_error_m"]})
    out.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                            r["velocity_mm_s"], r["position_mm"]))
    columns = [(k, k) for k in out[0]]
    write_table("N2_noise_long", out, columns, {k: ".3f" for k, _ in columns[2:]},
                "Diagnostic N2: PID and LQR over 6000-12000 s (20 realizations) against the "
                "stationary covariance of the unsaturated sampled-data loop")
    NUMBERS["N2"] = {"table": out, "runs": len(data["rows"]),
                     "failed": sum(stats.is_failed(r) for r in data["rows"])}


# --- J, J2, K: maneuvers -------------------------------------------------------------------

MANEUVER = ("rise_time_s", "settling_time_s", "overshoot_m", "overshoot_fraction",
            "peak_speed_m_s", "peak_forward_speed_m_s", "error_at_peak_forward_speed_m",
            "time_at_peak_forward_speed_s", "ss_mean_error_m", "ss_rms_error_m", "impulse_N_s",
            "control_energy_N2_s", "control_variation_N", "sat_upper_fraction",
            "sat_lower_fraction", "time_sat_upper_s", "iae_m_s", "peak_abs_error_m")


def minimum_time_peak(distance, force, mass=M_NOM, v0=0.0):
    a_f, a_b = (F_MAX + force) / mass, -force / mass
    return math.sqrt((2.0 * distance + v0**2 / a_f) / (1.0 / a_f + 1.0 / a_b))


def maneuver_rows(table, displacement, force, initial_velocity=0.0):
    """Columns shared by J, J2 and K for one condition row of a3.units."""
    out = []
    for r in table:
        d = r[displacement] if isinstance(displacement, str) else displacement
        F = r[force] if isinstance(force, str) else force
        v0 = r[initial_velocity] if isinstance(initial_velocity, str) else initial_velocity
        v_peak = r["peak_forward_speed_m_s"]
        stop = an.stopping_distance(v_peak, M_NOM, F)
        left = r["error_at_peak_forward_speed_m"]
        v_min = minimum_time_peak(d, F, v0=v0) if an.stopping_distance(v0, M_NOM, F) <= d \
            else math.nan
        kp, kv, _ = gains()[r["family"]][r["controller"]]
        out.append({
            "controller": r["controller"], "family": r["family"], "displacement_m": d,
            "force_mN": 1e3 * F, "initial_velocity_mm_s": 1e3 * v0,
            "outcome": r["outcomes"], "outcome_worst": r["outcome_worst"],
            "settled": r["settled"], "objectives_met": r["objectives_met"],
            "overshoot_mm": 1e3 * r["overshoot_m"], "overshoot_pct": 100 * r["overshoot_fraction"],
            "overshoot_pct__lo": 100 * r["overshoot_fraction__lo"],
            "overshoot_pct__hi": 100 * r["overshoot_fraction__hi"],
            "rise_time_s": r["rise_time_s"], "settling_time_s": r["settling_time_s"],
            "settling_time_s__lo": r["settling_time_s__lo"],
            "settling_time_s__hi": r["settling_time_s__hi"],
            "peak_speed_mm_s": 1e3 * v_peak, "peak_speed_mm_s__lo": 1e3 * r["peak_forward_speed_m_s__lo"],
            "peak_speed_mm_s__hi": 1e3 * r["peak_forward_speed_m_s__hi"],
            "min_time_peak_mm_s": 1e3 * v_min, "speed_ratio": v_peak / v_min,
            "beta": stop / d, "left_at_peak_m": left, "stop_distance_m": stop,
            "committed_overshoot_mm": 1e3 * max(0.0, stop - left),
            "law_brake_distance_m": kv / kp * v_peak,
            "bias_mm": 1e3 * r["ss_mean_error_m"], "ss_rms_mm": 1e3 * r["ss_rms_error_m"],
            "impulse_N_s": r["impulse_N_s"], "control_energy_N2_s": r["control_energy_N2_s"],
            "control_variation_N": r["control_variation_N"],
            "full_thrust_s": r["time_sat_upper_s"], "zero_thrust_pct": 100 * r["sat_lower_fraction"],
            "peak_abs_error_m": r["peak_abs_error_m"], "iae_m_s": r["iae_m_s"]})
    return out


MAN_COLUMNS = [("controller", "Controller"), ("family", "Family"), ("displacement_m", "Step m"),
               ("force_mN", "Force mN"), ("initial_velocity_mm_s", "v0 mm/s"),
               ("outcome", "Outcome"), ("overshoot_mm", "Overshoot mm"),
               ("overshoot_pct", "Overshoot \\%"), ("rise_time_s", "Rise s"),
               ("settling_time_s", "Settling s"), ("peak_speed_mm_s", "Peak speed mm/s"),
               ("min_time_peak_mm_s", "Min-time peak mm/s"), ("speed_ratio", "Speed ratio"),
               ("beta", "beta"), ("left_at_peak_m", "Left at peak m"),
               ("stop_distance_m", "Stop distance m"),
               ("committed_overshoot_mm", "Committed overshoot mm"),
               ("law_brake_distance_m", "Kv/Kp v m"), ("bias_mm", "Bias mm"),
               ("ss_rms_mm", "SS RMS mm"), ("impulse_N_s", "Impulse N s"),
               ("control_energy_N2_s", "Energy N2 s"), ("control_variation_N", "Variation N"),
               ("full_thrust_s", "Full thrust s"), ("zero_thrust_pct", "Zero thrust \\%"),
               ("peak_abs_error_m", "Peak error m"), ("iae_m_s", "IAE m s")]
MAN_FORMATS = {"overshoot_mm": ".1f", "overshoot_pct": ".2f", "rise_time_s": ".1f",
               "settling_time_s": ".1f", "peak_speed_mm_s": ".1f", "min_time_peak_mm_s": ".1f",
               "speed_ratio": ".3f", "beta": ".3f", "left_at_peak_m": ".3f",
               "stop_distance_m": ".3f", "committed_overshoot_mm": ".1f", "bias_mm": ".2f",
               "ss_rms_mm": ".2f", "impulse_N_s": ".2f", "full_thrust_s": ".1f",
               "law_brake_distance_m": ".3f", "zero_thrust_pct": ".1f"}


def experiment_J():
    data = load("J_displacement")
    if not data:
        return
    table = maneuver_rows(a3.units(data["rows"], MANEUVER), "x_displacement", F_NOM)
    table.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                              r["displacement_m"]))
    write_table("J_displacement", table, MAN_COLUMNS, MAN_FORMATS,
                "Experiment J: reference displacement, -10 mN, 900 s (MPPI: mean of 3 seeds)")
    steps = sorted({r["displacement_m"] for r in table})
    panels = [("overshoot_pct", "Overshoot (% of step)", "symlog"),
              ("settling_time_s", "Settling time (s)", "log"),
              ("peak_speed_mm_s", "Peak speed (mm/s)", "log"),
              ("beta", "$\\beta = m v_\\mathrm{peak}^2 / (2|F_d|\\Delta p)$", None),
              ("bias_mm", "Steady bias (mm)", None), ("impulse_N_s", "Impulse (N s)", None)]
    with ieee_style():
        fig, axes = plt.subplots(len(panels), 2, figsize=(WIDTH_IN["double"], 1.4 * len(panels) + 0.5),
                                 sharex=True, sharey="row", constrained_layout=True)
        for j, family in enumerate(FAMILIES):
            axes[0][j].set_title(FAMILY_TITLE[family])
            for i, (key, label, scale) in enumerate(panels):
                ax = axes[i][j]
                ax.axvspan(0.5, 2.0, color="0.92", linewidth=0)
                for controller in CONTROLLERS:
                    sel = sorted(pick(table, controller=controller, family=family),
                                 key=lambda r: r["displacement_m"])
                    a3.curve(ax, [r["displacement_m"] for r in sel], [r[key] for r in sel],
                             [r.get(f"{key}__lo", r[key]) for r in sel],
                             [r.get(f"{key}__hi", r[key]) for r in sel], controller)
                if key == "peak_speed_mm_s":
                    ax.plot(steps, [1e3 * minimum_time_peak(d, F_NOM) for d in steps], color="0.3",
                            linewidth=0.6, linestyle=":", label="minimum time")
                if key == "beta":
                    ax.axhline(0.9, color="0.3", linewidth=0.6, linestyle=":")
                if key == "bias_mm":
                    ax.axhline(20.0, color="0.4", linewidth=0.5, linestyle=":")
                ax.set_xscale("log")
                if scale == "symlog":
                    ax.set_yscale("symlog", linthresh=1.0)
                    ax.set_ylim(bottom=0)
                elif scale:
                    ax.set_yscale(scale)
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(panels) - 1:
                    ax.set_xlabel("Displacement $\\Delta p$ (m)")
                    ax.set_xticks(steps, [f"{d:g}" for d in steps], rotation=90)
                    ax.minorticks_off()
        a3.legend(fig, axes[0][0], extra=[
            (Line2D([], [], color="0.3", linewidth=0.6, linestyle=":"), "minimum-time maneuver"),
            (plt.Rectangle((0, 0), 1, 1, facecolor="0.92"), "training range")], ncol=6)
        savefig(fig, "J_sensitivity")
    # trajectories: normalized position for three displacements
    cases = [("c0002", 0.25), ("c0000", 1.0), ("c0008", 5.0)]
    with ieee_style():
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 3.4), sharex="col",
                                 constrained_layout=True)
        for j, (condition, step) in enumerate(cases):
            for family in FAMILIES:
                for controller in CONTROLLERS:
                    z = a3.trajectory(data, f"{condition}-r00-{controller}-{family}-s0")
                    if z is None:
                        continue
                    kw = dict(color=STYLE[controller]["color"], linewidth=0.8,
                              linestyle="-" if family == "ensemble" else DASH)
                    t_max = {0.25: 150.0, 1.0: 300.0, 5.0: 700.0}[step]
                    m = z["t"] <= t_max
                    axes[0][j].plot(z["t"][m], z["p"][m] / step, **kw)
                    axes[1][j].plot(z["t"][m], 1e3 * z["v"][m], **kw)
            axes[0][j].axhline(1.0, color="0.4", linewidth=0.5, linestyle=":")
            axes[0][j].set_title(f"$\\Delta p$ = {step:g} m", fontsize=7)
            axes[1][j].set_xlabel("Time (s)")
        axes[0][0].set_ylabel("Position / displacement")
        axes[1][0].set_ylabel("Velocity (mm/s)")
        family_legend(fig)
        savefig(fig, "J_trajectories")
    NUMBERS["J"] = {"table": table, "runs": len(data["rows"]),
                    "failed": sum(stats.is_failed(r) for r in data["rows"]),
                    "brake_limit_speed_mm_s": {
                        f: {c: 1e3 * 2 * abs(F_NOM) * gains()[f][c][1] / (M_NOM * gains()[f][c][0])
                            for c in CONTROLLERS} for f in FAMILIES}}


def experiment_J2():
    data = load("J2_displacement_force")
    if not data:
        return
    table = maneuver_rows(a3.units(data["rows"], MANEUVER), "x_displacement", "x_force")
    table.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                              r["displacement_m"], r["force_mN"]))
    for r in table:
        r["overshoot_m"] = r["overshoot_mm"] / 1e3
        r["committed_m"] = r["committed_overshoot_mm"] / 1e3
        r["committed_ratio"] = r["overshoot_m"] / r["committed_m"] if r["committed_m"] > 1e-3 \
            else math.nan
        r["time_optimal_overshoot_pct"] = 100 * max(0.0, 0.9 * (10.0 / abs(r["force_mN"]) - 1.0))
    write_table("J2_displacement_force", table,
                MAN_COLUMNS + [("committed_ratio", "Overshoot / committed"),
                               ("time_optimal_overshoot_pct", "0.9(10/|F|-1) \\%")],
                {**MAN_FORMATS, "committed_ratio": ".3f", "time_optimal_overshoot_pct": ".1f"},
                "Experiment J2: displacement x force, 1200 s. Committed overshoot: stopping "
                "distance from the peak speed minus the distance left at that instant")
    steps = sorted({r["displacement_m"] for r in table})
    shades = dict(zip(steps, plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(steps)))))
    with ieee_style():
        fig, axes = plt.subplots(2, 4, figsize=(WIDTH_IN["double"], 3.6), sharex=True, sharey=True,
                                 constrained_layout=True)
        for i, family in enumerate(FAMILIES):
            for j, controller in enumerate(CONTROLLERS):
                ax = axes[i][j]
                for step in steps:
                    sel = sorted(pick(table, controller=controller, family=family,
                                      displacement_m=step), key=lambda r: r["beta"])
                    ax.plot([r["beta"] for r in sel], [r["overshoot_pct"] for r in sel],
                            marker="o", markersize=2.5, linewidth=0.7, color=shades[step],
                            label=f"{step:g} m")
                b = np.linspace(0.3, 30, 200)
                ax.plot(b, 100 * np.maximum(0.0, b - 1.0), color="0.3", linewidth=0.6,
                        linestyle=":", label="$\\beta - 1$")
                ax.set_xscale("log")
                ax.set_yscale("symlog", linthresh=1.0)
                ax.set_ylim(0, 3000)
                if i == 0:
                    ax.set_title(STYLE[controller]["label"])
                if j == 0:
                    ax.set_ylabel(f"{FAMILY_TITLE[family].split()[0]}\novershoot (%)")
                if i == 1:
                    ax.set_xlabel("$\\beta$")
        a3.legend(fig, axes[0][0], ncol=5)
        savefig(fig, "J2_overshoot_beta")
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN["double"], 2.6), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, family in zip(axes, FAMILIES):
            for controller in CONTROLLERS:
                sel = pick(table, controller=controller, family=family)
                s = dict(STYLE[controller])
                ax.plot([max(r["committed_m"], 1e-4) for r in sel],
                        [max(r["overshoot_m"], 1e-4) for r in sel], linestyle="none",
                        marker=s["marker"], color=s["color"], markersize=3,
                        markerfacecolor="none", label=s["label"])
            ax.plot([1e-4, 100], [1e-4, 100], color="0.3", linewidth=0.6, linestyle=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(FAMILY_TITLE[family])
            ax.set_xlabel("Stopping distance $-$ distance left at peak speed (m)")
        axes[0].set_ylabel("Measured overshoot (m)")
        a3.legend(fig, axes[0])
        savefig(fig, "J2_committed_overshoot")
    NUMBERS["J2"] = {"table": table, "runs": len(data["rows"]),
                     "failed": sum(stats.is_failed(r) for r in data["rows"])}


def experiment_K():
    data = load("K_initial_velocity")
    if not data:
        return
    units = a3.units(data["rows"], MANEUVER)
    table = maneuver_rows(units, "x_displacement", F_NOM, "x_initial_velocity")
    for r, u in zip(table, units):
        r["translation"] = u["x_translation"]
        v0 = r["initial_velocity_mm_s"] / 1e3
        r["lower_bound_mm"] = 1e3 * an.minimum_overshoot(r["displacement_m"], v0, M_NOM, F_NOM)
        r["excess_mm"] = r["overshoot_mm"] - r["lower_bound_mm"]
        r["stop_fraction"] = an.stopping_distance(v0, M_NOM, F_NOM) / r["displacement_m"]
    table.sort(key=lambda r: (CONTROLLERS.index(r["controller"]), FAMILIES.index(r["family"]),
                              r["translation"] != "none", -r["displacement_m"],
                              r["initial_velocity_mm_s"]))
    columns = MAN_COLUMNS[:5] + [("translation", "Translation"),
                                 ("stop_fraction", "Stop distance / step"),
                                 ("lower_bound_mm", "Unavoidable mm"),
                                 ("excess_mm", "Excess mm")] + MAN_COLUMNS[5:]
    write_table("K_initial_velocity", table, columns,
                {**MAN_FORMATS, "stop_fraction": ".3f", "lower_bound_mm": ".1f", "excess_mm": ".1f"},
                "Experiment K: initial velocity, -10 mN, 900 s (MPPI: mean of 3 seeds)")
    # translation invariance: largest difference of the metrics between the pairs
    compare = ("overshoot_m", "settling_time_s", "peak_forward_speed_m_s", "ss_mean_error_m",
               "impulse_N_s", "iae_m_s")
    worst = {}
    for row in data["rows"]:
        if row["x_translation"] == "none" or row["x_displacement"] != 1.0:
            continue
        twin = next(r for r in data["rows"] if r["x_translation"] == "none"
                    and r["x_displacement"] == 1.0
                    and r["x_initial_velocity"] == row["x_initial_velocity"]
                    and all(r[k] == row[k] for k in ("controller", "family", "controller_seed")))
        for key in compare:
            a, b = num(row[key]), num(twin[key])
            if math.isfinite(a) and math.isfinite(b):
                d = abs(a - b) / max(abs(b), 1e-12)
                worst.setdefault(row["controller"], {})
                worst[row["controller"]][key] = max(worst[row["controller"]].get(key, 0.0), d)
    main = [r for r in table if r["translation"] == "none" and r["displacement_m"] == 1.0]
    levels = sorted({r["initial_velocity_mm_s"] for r in main})
    panels = [("overshoot_mm", "Overshoot (mm)", "symlog"), ("settling_time_s", "Settling time (s)", None),
              ("peak_abs_error_m", "Peak $|e|$ (m)", None), ("impulse_N_s", "Impulse (N s)", None)]
    with ieee_style():
        fig, axes = plt.subplots(len(panels), 2, figsize=(WIDTH_IN["double"], 1.4 * len(panels) + 0.5),
                                 sharex=True, sharey="row", constrained_layout=True)
        for j, family in enumerate(FAMILIES):
            axes[0][j].set_title(FAMILY_TITLE[family])
            for i, (key, label, scale) in enumerate(panels):
                ax = axes[i][j]
                ax.axvspan(-10, 10, color="0.92", linewidth=0)
                for controller in CONTROLLERS:
                    sel = sorted(pick(main, controller=controller, family=family),
                                 key=lambda r: r["initial_velocity_mm_s"])
                    a3.curve(ax, [r["initial_velocity_mm_s"] for r in sel],
                             [r[key] for r in sel], None, None, controller)
                if scale == "symlog":
                    ax.set_yscale("symlog", linthresh=1.0)
                    ax.set_ylim(bottom=0)
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(panels) - 1:
                    ax.set_xlabel("Initial velocity $v_0$ (mm/s)")
                    ax.set_xticks(levels)
        a3.legend(fig, axes[0][0], extra=[(plt.Rectangle((0, 0), 1, 1, facecolor="0.92"),
                                           "training range")], ncol=5)
        savefig(fig, "K_sensitivity")
    NUMBERS["K"] = {"table": table, "translation_relative_difference": worst,
                    "runs": len(data["rows"]),
                    "failed": sum(stats.is_failed(r) for r in data["rows"])}


# --- L and M: combined uncertainty ---------------------------------------------------------

TRAINING = {"mass_kg": (9.9, 12.1), "force_N": (-0.015, -0.005), "step_m": (0.5, 2.0),
            "effectiveness": (0.9, 1.1), "initial_velocity_m_s": (-0.01, 0.01),
            "position_noise_std_m": (0.0, 0.005), "velocity_noise_std_m_s": (0.0, 0.0005)}
COMBINED = ("J", "iae_m_s", "ss_rms_error_m", "ss_mean_error_m", "ss_std_error_m",
            "ss_rms_velocity_m_s", "overshoot_fraction", "overshoot_m", "settling_time_s",
            "ss_in_band_fraction", "control_variation_N", "impulse_N_s", "peak_abs_error_m",
            "peak_forward_speed_m_s", "error_at_peak_forward_speed_m", "w0_sat_lower_fraction",
            "w0_thrust_lag1_autocorrelation", "w0_thrust_std_N",
            "J_tracking", "J_steady", "J_velocity", "J_overshoot", "J_settling", "J_actuation")


def combined_units(data, ensemble_file):
    """Scenario-level rows with the Phase 2A per-run objective J and the scenario's
    parameters; MPPI seeds averaged within the scenario."""
    objective = tuning.check_ensemble_objective(
        yaml.safe_load((ROOT / "config/tuning/ensemble_objective.yaml").read_text()))
    ensemble = ensembles.load_ensemble(ROOT / ensemble_file)
    params, scenarios = {}, {}
    for condition, row in zip(data["conditions"], ensemble["scenarios"]):
        assert condition["scenario"]["name"] == row["id"]
        params[condition["id"]] = row
        scenarios[condition["id"]] = scenario_from_dict(condition["scenario"])
    statuses = {}
    for row in data["rows"]:
        metrics = {k: (math.nan if v is None else v) for k, v in row.items()}
        try:
            feasible, status, terms = tuning.scenario_objective(
                metrics, scenarios[row["condition"]], objective)
        except ValueError:
            feasible, status, terms = False, "no minimum time", {}
        row["J"] = sum(terms.values()) if feasible else math.nan
        row["J_status"] = status
        for name in ("tracking", "steady", "velocity", "overshoot", "settling", "actuation"):
            row[f"J_{name}"] = terms.get(name, math.nan)
        key = (row["controller"], row["family"], status)
        statuses[key] = statuses.get(key, 0) + 1
    units = stats.aggregate_replications(data["rows"], list(COMBINED),
                                         unit=("controller", "family", "condition"))
    for u in units:
        p = params[u["condition"]]
        u.update({f"s_{k}": p[k] for k in TRAINING})
        u["scenario"] = p["id"]
        u["outside"] = [k for k, (lo, hi) in TRAINING.items() if not lo <= p[k] <= hi]
        u["n_outside"] = len(u["outside"])
        u["stop_fraction"] = an.stopping_distance(p["initial_velocity_m_s"], p["mass_kg"],
                                                  p["force_N"]) / p["step_m"]
        u["beta"] = an.braking_ratio(u["peak_forward_speed_m_s"], p["mass_kg"], p["force_N"],
                                     p["step_m"]) if math.isfinite(u["peak_forward_speed_m_s"]) \
            else math.nan
        kp = gains()[u["family"]][u["controller"]][0]
        u["offset_predicted_m"] = 0.0 if u["controller"] == "pid" else \
            -p["force_N"] / (p["effectiveness"] * kp)
    return units, statuses, objective


def design_summary(units, objective):
    risk = objective["risk"]
    out = []
    for (controller, family), members in stats.groups(units, ("controller", "family")).items():
        J = np.asarray([m["J"] for m in members], dtype=float)
        defined = J[np.isfinite(J)]
        row = {"controller": controller, "family": family, "scenarios": len(members),
               "J_defined": int(defined.size)}
        if defined.size:
            agg = tuning.aggregate(defined, risk)
            q = np.quantile(defined, [0.05, 0.25, 0.5, 0.75, 0.95])
            row.update(J_mean=agg["mean"], J_median=float(q[2]), J_q05=float(q[0]),
                       J_q25=float(q[1]), J_q75=float(q[3]), J_q95=float(q[4]),
                       J_cvar=agg["cvar"], J_risk=agg["objective"], J_worst=agg["worst"])
        for rate in ("valid", "bounded", "settled", "objectives_met"):
            p = float(np.mean([m[rate] for m in members]))
            lo, hi = stats.rate_interval(p * len(members), len(members))
            row[f"{rate}_rate"], row[f"{rate}_lo"], row[f"{rate}_hi"] = p, lo, hi
        for key, scale, name in (("ss_rms_error_m", 1e3, "ss_rms_mm"),
                                 ("overshoot_fraction", 100, "overshoot_pct"),
                                 ("settling_time_s", 1, "settling_s"),
                                 ("ss_in_band_fraction", 1, "in_band"),
                                 ("control_variation_N", 1, "variation_N"),
                                 ("peak_abs_error_m", 1, "peak_error_m")):
            values = np.asarray([m[key] for m in members], dtype=float) * scale
            values = values[np.isfinite(values)]
            for stat, f in (("median", np.median), ("q95", lambda v: np.quantile(v, 0.95)),
                            ("mean", np.mean), ("max", np.max)):
                row[f"{name}_{stat}"] = float(f(values)) if values.size else math.nan
        for term in ("tracking", "steady", "velocity", "overshoot", "settling", "actuation"):
            values = np.asarray([m[f"J_{term}"] for m in members], dtype=float)
            row[f"term_{term}"] = float(np.nanmean(values)) if np.isfinite(values).any() else math.nan
        out.append(row)
    return sorted(out, key=lambda r: (CONTROLLERS.index(r["controller"]),
                                      FAMILIES.index(r["family"])))


def paired_family(units, metric="J", where=None):
    """Per architecture: ensemble - nominal on the same scenario."""
    out = []
    for controller in CONTROLLERS:
        a = {u["condition"]: u for u in units if u["controller"] == controller
             and u["family"] == "nominal" and (where is None or where(u))}
        b = {u["condition"]: u for u in units if u["controller"] == controller
             and u["family"] == "ensemble" and (where is None or where(u))}
        d = np.asarray([b[k][metric] - a[k][metric] for k in a if k in b], dtype=float)
        d = d[np.isfinite(d)]
        row = {"controller": controller, "metric": metric, "scenarios": len(a),
               "pairs": int(d.size)}
        if d.size:
            lo, hi = stats.bootstrap_interval(d, np.mean) if d.size > 1 else (math.nan, math.nan)
            mlo, mhi = stats.bootstrap_interval(d, np.median) if d.size > 1 else (math.nan, math.nan)
            row.update(mean=float(np.mean(d)), mean_lo=lo, mean_hi=hi, median=float(np.median(d)),
                       median_lo=mlo, median_hi=mhi, improved=float(np.mean(d < 0)),
                       worse=float(np.mean(d > 0)),
                       improvement_median=float(np.median(-d[d < 0])) if np.any(d < 0) else math.nan,
                       worsening_median=float(np.median(d[d > 0])) if np.any(d > 0) else math.nan,
                       q05=float(np.quantile(d, 0.05)), q95=float(np.quantile(d, 0.95)))
        out.append(row)
    return out


SUMMARY_COLUMNS = [("controller", "Controller"), ("family", "Family"), ("scenarios", "Scenarios"),
                   ("J_defined", "J defined"), ("J_mean", "J mean"), ("J_median", "J median"),
                   ("J_q05", "q05"), ("J_q25", "q25"), ("J_q75", "q75"), ("J_q95", "q95"),
                   ("J_cvar", "CVaR"), ("J_risk", "0.7 mean + 0.3 CVaR"), ("J_worst", "worst"),
                   ("bounded_rate", "Bounded"), ("settled_rate", "Settled"),
                   ("settled_lo", "lo"), ("settled_hi", "hi"),
                   ("objectives_met_rate", "Objectives"), ("ss_rms_mm_median", "SS RMS median mm"),
                   ("ss_rms_mm_q95", "SS RMS q95 mm"), ("overshoot_pct_median", "Overshoot median \\%"),
                   ("overshoot_pct_q95", "Overshoot q95 \\%"), ("overshoot_pct_max", "Overshoot max \\%"),
                   ("settling_s_median", "Settling median s"), ("in_band_mean", "In band mean"),
                   ("variation_N_median", "Variation median N"),
                   ("peak_error_m_max", "Peak error max m"),
                   ("term_tracking", "tracking"), ("term_steady", "steady"),
                   ("term_velocity", "velocity"), ("term_overshoot", "overshoot"),
                   ("term_settling", "settling"), ("term_actuation", "actuation")]
PAIR_COLUMNS = [("controller", "Controller"), ("metric", "Metric"), ("scenarios", "Scenarios"),
                ("pairs", "Pairs"), ("mean", "Mean"), ("mean_lo", "lo"), ("mean_hi", "hi"),
                ("median", "Median"), ("median_lo", "lo"), ("median_hi", "hi"),
                ("improved", "Improved"), ("worse", "Worse"),
                ("improvement_median", "Median gain"), ("worsening_median", "Median loss"),
                ("q05", "q05"), ("q95", "q95")]


def distribution_figure(units, name, title):
    with ieee_style():
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN["double"], 2.5), constrained_layout=True)
        for ax, (key, scale, label, log) in zip(axes, (
                ("J", 1.0, "Per-scenario objective $J$", True),
                ("ss_rms_error_m", 1e3, "Steady-state RMS error (mm)", True),
                ("overshoot_fraction", 100.0, "Overshoot (% of step)", "symlog"))):
            positions, colors, data_, hatches = [], [], [], []
            for i, controller in enumerate(CONTROLLERS):
                for j, family in enumerate(FAMILIES):
                    v = np.asarray([u[key] for u in units if u["controller"] == controller
                                    and u["family"] == family], dtype=float) * scale
                    data_.append(v[np.isfinite(v)])
                    positions.append(i + (j - 0.5) * 0.36)
                    colors.append(STYLE[controller]["color"])
                    hatches.append(family == "nominal")
            box = ax.boxplot(data_, positions=positions, widths=0.3, whis=(5, 95), patch_artist=True,
                             showfliers=True, flierprops=dict(markersize=1.5, marker="."),
                             medianprops=dict(color="black", linewidth=0.8))
            for patch, color, nominal in zip(box["boxes"], colors, hatches):
                patch.set(facecolor="white" if nominal else color, edgecolor=color, linewidth=0.8)
            ax.set_xticks(range(4), [STYLE[c]["label"] for c in CONTROLLERS])
            ax.set_ylabel(label)
            if log == "symlog":
                ax.set_yscale("symlog", linthresh=1.0)
                ax.set_ylim(bottom=0)
            elif log:
                ax.set_yscale("log")
        fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3"),
                    plt.Rectangle((0, 0), 1, 1, facecolor="0.3", edgecolor="0.3")],
                   ["nominally tuned", "ensemble tuned"], loc="outside upper center", ncol=2,
                   fontsize=6, title=title, title_fontsize=6)
        savefig(fig, name)


def paired_figure(units, name):
    with ieee_style():
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH_IN["double"], 2.1), sharex=True, sharey=True,
                                 constrained_layout=True)
        for ax, controller in zip(axes, CONTROLLERS):
            a = {u["condition"]: u for u in units if u["controller"] == controller
                 and u["family"] == "nominal"}
            b = {u["condition"]: u for u in units if u["controller"] == controller
                 and u["family"] == "ensemble"}
            keys = [k for k in a if math.isfinite(a[k]["J"]) and math.isfinite(b[k]["J"])]
            n_out = [a[k]["n_outside"] for k in keys]
            sc = ax.scatter([a[k]["J"] for k in keys], [b[k]["J"] for k in keys], c=n_out, s=4,
                            cmap="viridis", vmin=0, vmax=7, linewidths=0)
            lim = (2, 3000)
            ax.plot(lim, lim, color="0.3", linewidth=0.6, linestyle=":")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(STYLE[controller]["label"])
            ax.set_xlabel("$J$, nominally tuned")
        axes[0].set_ylabel("$J$, ensemble tuned")
        fig.colorbar(sc, ax=axes, label="Variables outside training range", shrink=0.9, pad=0.01)
        savefig(fig, name)


def experiment_L():
    data = load("L_combined_envelope")
    if not data:
        return
    units, statuses, objective = combined_units(data, "config/ensembles/phase3b/envelope.yaml")
    summary = design_summary(units, objective)
    pairs = paired_family(units) + paired_family(units, "ss_rms_error_m") \
        + paired_family(units, "overshoot_fraction") + paired_family(units, "settled")
    write_table("L_summary", summary, SUMMARY_COLUMNS, {k: ".3f" for k, _ in SUMMARY_COLUMNS[4:]},
                "Experiment L: 128 new scenarios inside the training ranges, 300 s")
    write_table("L_paired", pairs, PAIR_COLUMNS, {k: ".4g" for k, _ in PAIR_COLUMNS[4:]},
                "Experiment L: ensemble - nominal on the same scenario")
    distribution_figure(units, "L_distributions", "Experiment L (128 scenarios; whiskers 5-95 %)")
    canonical = None
    path = ROOT / "results/phase3a/report/numbers.json"
    if path.is_file():
        canonical = json.loads(path.read_text()).get("canonical")
    NUMBERS["L"] = {"summary": summary, "paired": pairs, "runs": len(data["rows"]),
                    "failed": sum(stats.is_failed(r) for r in data["rows"]),
                    "statuses": {"/".join(k): v for k, v in statuses.items()},
                    "units": [{k: u[k] for k in ("controller", "family", "scenario", "J", "settled",
                                                 "objectives_met", "ss_rms_error_m",
                                                 "overshoot_fraction", "n_outside")}
                              for u in units]}
    if canonical:
        NUMBERS["L"]["phase3a_canonical_keys"] = sorted(canonical)[:20]


def mechanism(u):
    """Heuristic label of a scenario-design unit that did not settle in every seed."""
    if u["bounded"] < 1.0:
        return "left the bounds"
    if u["stop_fraction"] > 1.0:
        return "unavoidable overshoot"
    if u["controller"] != "pid" and u["offset_predicted_m"] > 0.02:
        return "structural offset beyond the band"
    if u["ss_in_band_fraction"] >= 0.5:
        return "noise: band left intermittently"
    if abs(u["ss_mean_error_m"]) > 0.02:
        return "bias beyond the band"
    return "noise: mostly outside the band"


def simulate_scenario(definition, controller, family, seed=0):
    from cubesat_sim.config import load_controllers
    from cubesat_sim.sim import simulate
    scenario = scenario_from_dict(definition)
    settings = load_controllers(ROOT / a3.FAMILY_FILES[family])[controller]
    return simulate(scenario, build_controller(controller, scenario.nominal_plant,
                                               scenario.reference, settings, seed=seed)).arrays


def experiment_M():
    data = load("M_combined_expanded")
    if not data:
        return
    units, statuses, objective = combined_units(data, "config/ensembles/phase3b/expanded.yaml")
    summary = design_summary(units, objective)
    pairs = paired_family(units) + paired_family(units, "ss_rms_error_m") \
        + paired_family(units, "overshoot_fraction") + paired_family(units, "settled") \
        + paired_family(units, "bounded")
    write_table("M_summary", summary, SUMMARY_COLUMNS, {k: ".3f" for k, _ in SUMMARY_COLUMNS[4:]},
                "Experiment M: 256 scenarios over the expanded ranges, 900 s")
    write_table("M_paired", pairs, PAIR_COLUMNS, {k: ".4g" for k, _ in PAIR_COLUMNS[4:]},
                "Experiment M: ensemble - nominal on the same scenario")
    # by distance from the training ranges
    bins = [("0-2", lambda n: n <= 2), ("3", lambda n: n == 3), ("4", lambda n: n == 4),
            ("5-7", lambda n: n >= 5)]
    by_outside = []
    for label, test in bins:
        sub = [u for u in units if test(u["n_outside"])]
        for row in design_summary(sub, objective):
            by_outside.append({"outside": label, **row})
    columns = [("outside", "Variables outside")] + SUMMARY_COLUMNS[:6] + [
        ("J_cvar", "CVaR"), ("bounded_rate", "Bounded"), ("settled_rate", "Settled"),
        ("objectives_met_rate", "Objectives"), ("overshoot_pct_median", "Overshoot median \\%"),
        ("ss_rms_mm_median", "SS RMS median mm")]
    write_table("M_by_outside", by_outside, columns, {k: ".3f" for k, _ in columns[5:]},
                "Experiment M by the number of variables outside the training ranges")
    # settling against the single variables that the mechanisms point to
    splits = []
    tests = {"force/effectiveness <= 13.2 mN": lambda u: -u["s_force_N"] / u["s_effectiveness"] <= 0.0132,
             "13.2 to 19.3 mN": lambda u: 0.0132 < -u["s_force_N"] / u["s_effectiveness"] <= 0.0193,
             "> 19.3 mN": lambda u: -u["s_force_N"] / u["s_effectiveness"] > 0.0193,
             "step <= 2 m": lambda u: u["s_step_m"] <= 2.0, "step > 2 m": lambda u: u["s_step_m"] > 2.0,
             "force weaker than -5 mN": lambda u: u["s_force_N"] > -0.005,
             "velocity noise <= 0.5 mm/s": lambda u: u["s_velocity_noise_std_m_s"] <= 0.0005,
             "velocity noise > 1 mm/s": lambda u: u["s_velocity_noise_std_m_s"] > 0.001,
             "mass ratio < 0.8": lambda u: u["s_mass_kg"] < 0.8 * M_NOM}
    for label, test in tests.items():
        sub = [u for u in units if test(u)]
        for (controller, family), members in stats.groups(sub, ("controller", "family")).items():
            over = np.asarray([m["overshoot_fraction"] for m in members], dtype=float)
            splits.append({"subset": label, "controller": controller, "family": family,
                           "scenarios": len(members),
                           "settled_rate": float(np.mean([m["settled"] for m in members])),
                           "bounded_rate": float(np.mean([m["bounded"] for m in members])),
                           "overshoot_pct_median": 100 * float(np.nanmedian(over)),
                           "ss_rms_mm_median": 1e3 * float(np.nanmedian(
                               [m["ss_rms_error_m"] for m in members])),
                           "lag1_median": float(np.nanmedian(
                               [m["w0_thrust_lag1_autocorrelation"] for m in members])),
                           "J_mean": float(np.nanmean([m["J"] for m in members]))})
    columns = [(k, k) for k in splits[0]]
    write_table("M_subsets", splits, columns, {k: ".3f" for k, _ in columns[4:]},
                "Experiment M: outcome rates on subsets of the scenarios")
    # heuristic mechanism of the units that did not settle
    tally = {}
    for u in units:
        if u["settled"] < 1.0:
            key = (u["controller"], u["family"], mechanism(u))
            tally[key] = tally.get(key, 0) + 1
    mech = [{"controller": c, "family": f, "mechanism": m, "scenarios": n}
            for (c, f, m), n in sorted(tally.items(), key=lambda kv: (
                CONTROLLERS.index(kv[0][0]), FAMILIES.index(kv[0][1]), -kv[1]))]
    write_table("M_unsettled_mechanisms", mech, [(k, k) for k in mech[0]], {},
                "Experiment M: scenarios not settled (in at least one seed), by a heuristic rule")
    distribution_figure(units, "M_distributions", "Experiment M (256 scenarios; whiskers 5-95 %)")
    paired_figure(units, "M_paired_objective")

    # representative poor scenarios
    by_scenario = stats.groups(units, ("condition",))
    def mean_J(cond, family):
        v = [u["J"] for u in by_scenario[(cond,)] if u["family"] == family]
        return float(np.mean(v)) if all(math.isfinite(x) for x in v) else math.nan
    conds = [c for (c,) in by_scenario]
    finite = [c for c in conds if math.isfinite(mean_J(c, "nominal"))
              and math.isfinite(mean_J(c, "ensemble"))]
    chosen = {
        "largest gain of ensemble tuning": min(finite, key=lambda c: mean_J(c, "ensemble") - mean_J(c, "nominal")),
        "largest loss of ensemble tuning": max(finite, key=lambda c: mean_J(c, "ensemble") - mean_J(c, "nominal")),
    }
    rest = [c for c in finite if c not in chosen.values()]
    chosen["worst remaining for both families"] = max(
        rest, key=lambda c: min(mean_J(c, "nominal"), mean_J(c, "ensemble")))
    unstoppable = [c for c in conds if by_scenario[(c,)][0]["stop_fraction"] > 1.0]
    if unstoppable:
        chosen["unavoidable overshoot"] = unstoppable[0]
    definitions = {c["id"]: c["scenario"] for c in data["conditions"]}
    poor = []
    with ieee_style():
        fig, axes = plt.subplots(2, len(chosen), figsize=(WIDTH_IN["double"], 3.4),
                                 constrained_layout=True, squeeze=False)
        for j, (label, cond) in enumerate(chosen.items()):
            members = by_scenario[(cond,)]
            first = members[0]
            for u in members:
                poor.append({"case": label, "scenario": u["scenario"], "controller": u["controller"],
                             "family": u["family"], "J": u["J"], "settled": u["settled"],
                             "bounded": u["bounded"], "overshoot_pct": 100 * u["overshoot_fraction"],
                             "ss_rms_mm": 1e3 * u["ss_rms_error_m"], "bias_mm": 1e3 * u["ss_mean_error_m"],
                             "beta": u["beta"], "offset_predicted_mm": 1e3 * u["offset_predicted_m"],
                             "in_band": u["ss_in_band_fraction"],
                             "lag1": u["w0_thrust_lag1_autocorrelation"],
                             "mass_kg": u["s_mass_kg"], "force_mN": 1e3 * u["s_force_N"],
                             "step_m": u["s_step_m"], "effectiveness": u["s_effectiveness"],
                             "v0_mm_s": 1e3 * u["s_initial_velocity_m_s"],
                             "sigma_p_mm": 1e3 * u["s_position_noise_std_m"],
                             "sigma_v_mm_s": 1e3 * u["s_velocity_noise_std_m_s"],
                             "stop_fraction": u["stop_fraction"], "n_outside": u["n_outside"]})
            for controller in ("pid", "lqr"):
                for family in FAMILIES:
                    z = simulate_scenario(definitions[cond], controller, family)
                    kw = dict(color=STYLE[controller]["color"], linewidth=0.7,
                              linestyle="-" if family == "ensemble" else DASH)
                    t = np.asarray(z["t"])
                    axes[0][j].plot(t, np.asarray(z["p"]), **kw)
                    axes[1][j].plot(t[:-1][::10], 1e3 * np.asarray(z["F_applied"])[::10], **kw)
            axes[0][j].axhline(first["s_step_m"], color="0.4", linewidth=0.5, linestyle=":")
            axes[0][j].set_title(
                f"{label}\n{first['s_step_m']:.2f} m, {1e3 * first['s_force_N']:.1f} mN, "
                f"{first['s_mass_kg']:.1f} kg, $\\eta$ {first['s_effectiveness']:.2f}, "
                f"$v_0$ {1e3 * first['s_initial_velocity_m_s']:.0f} mm/s,\n$\\sigma_p$ "
                f"{1e3 * first['s_position_noise_std_m']:.1f} mm, $\\sigma_v$ "
                f"{1e3 * first['s_velocity_noise_std_m_s']:.2f} mm/s", fontsize=5.5)
            axes[1][j].set_xlabel("Time (s)")
        axes[0][0].set_ylabel("Position (m)")
        axes[1][0].set_ylabel("Thrust (mN)")
        family_legend(fig, controllers=("pid", "lqr"), ncol=4)
        savefig(fig, "M_poor_scenarios")
    write_table("M_poor_scenarios", poor, [(k, k) for k in poor[0]],
                {k: ".3g" for k in poor[0] if k not in ("case", "scenario", "controller", "family")},
                "Experiment M: four representative scenarios")
    outside_counts = {}
    for (c,), members in by_scenario.items():
        n = members[0]["n_outside"]
        outside_counts[n] = outside_counts.get(n, 0) + 1
    NUMBERS["M"] = {"summary": summary, "paired": pairs, "by_outside": by_outside,
                    "subsets": splits, "mechanisms": mech, "poor": poor,
                    "runs": len(data["rows"]),
                    "failed": sum(stats.is_failed(r) for r in data["rows"]),
                    "statuses": {"/".join(k): v for k, v in statuses.items()},
                    "outside_counts": outside_counts,
                    "units": [{k: u[k] for k in ("controller", "family", "scenario", "J", "settled",
                                                 "bounded", "objectives_met", "ss_rms_error_m",
                                                 "overshoot_fraction", "n_outside")}
                              for u in units]}


# --- curated composite figures -------------------------------------------------------------

def composite():
    need = ("G", "H", "J", "J2", "K", "L", "M")
    if any(k not in NUMBERS for k in need):
        print("  (composite: run the other sections first)")
        return
    G, H = NUMBERS["G"]["table"], NUMBERS["H"]["table"]
    pl = sorted({r["level"] for r in G})
    vl = sorted({r["level"] for r in H})
    shade = plt.Rectangle((0, 0), 1, 1, facecolor="0.92")

    # 1. measurement noise sensitivity
    with ieee_style():
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN["double"], 4.0), constrained_layout=True,
                                 sharey="row")
        for j, (table, levels, label, limit) in enumerate((
                (G, pl, "Position noise SD $\\sigma_p$ (mm)", 5.0),
                (H, vl, "Velocity noise SD $\\sigma_v$ (mm/s)", 0.5))):
            for i, (key, ylabel) in enumerate((("rms_mm", "RMS tracking error (mm)"),
                                               ("settled_rate", "Settled (fraction of 20)"))):
                ax = axes[i][j]
                ax.axvspan(0.0, limit, color="0.92", linewidth=0)
                rows = [{**r, "rms_mm__lo": r["rms_lo_mm"], "rms_mm__hi": r["rms_hi_mm"]}
                        for r in table]
                family_lines(ax, rows, "level", key, band=(key == "rms_mm"))
                zero_log(ax, levels)
                if key == "rms_mm":
                    ax.set_yscale("log")
                    ax.axhline(20.0, color="0.4", linewidth=0.5, linestyle=":")
                    ax.axhline(10.0, color="0.4", linewidth=0.5, linestyle=":")
                    ax.set_title(f"({'ab'[j]}) RMS error over 300-600 s", fontsize=7)
                else:
                    ax.set_ylim(-0.05, 1.05)
                    ax.set_title(f"({'cd'[j]}) Settling", fontsize=7)
                if j == 0:
                    ax.set_ylabel(ylabel)
                ax.set_xlabel(label)
        family_legend(fig, extra=[(shade, "training range")], ncol=7)
        savefig(fig, "report_1_noise_sensitivity")

        # 2. control activity
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN["double"], 4.0), constrained_layout=True)
        for j, (table, levels, label, limit) in enumerate((
                (G, pl, "$\\sigma_p$ (mm)", 5.0), (H, vl, "$\\sigma_v$ (mm/s)", 0.5))):
            ax = axes[0][j]
            ax.axvspan(0.0, limit, color="0.92", linewidth=0)
            family_lines(ax, table, "level", "variation_mN_s", band=False)
            for family in FAMILIES:
                sel = sorted(pick(table, controller="lqr", family=family), key=lambda r: r["level"])
                ax.plot([r["level"] for r in sel[1:]], [r["pred_variation_mN_s"] for r in sel[1:]],
                        color="0.3", linewidth=0.5, linestyle=":")
            zero_log(ax, levels)
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylim(bottom=0)
            ax.set_xlabel(label)
            ax.set_ylabel("Thrust variation (mN/s)")
            ax.set_title(f"({'ab'[j]}) Thrust variation", fontsize=7)
            ax = axes[1][j]
            ax.axvspan(0.0, limit, color="0.92", linewidth=0)
            family_lines(ax, table, "level", "sat_lower_pct", band=False)
            zero_log(ax, levels)
            ax.set_xlabel(label)
            ax.set_ylabel("Command at zero thrust (% of time)")
            ax.set_title(f"({'de'[j]}) Lower saturation", fontsize=7)
        data = load("H_velocity_noise")
        for i, (controller, tag) in enumerate((("lqr", "c"), ("pid", "f"))):
            ax = axes[i][2]
            for family in FAMILIES:
                z = a3.trajectory(data, f"c0005-r00-{controller}-{family}-s0")
                if z is None:
                    continue
                n = min(z["t"].size - 1, z["F_applied"].size)
                m = (z["t"][:n] >= 570.0)
                ax.step(z["t"][:n][m], 1e3 * z["F_applied"][:n][m], where="post",
                        color=STYLE[controller]["color"], linewidth=0.7,
                        linestyle="-" if family == "ensemble" else DASH)
            ax.axhline(10.0, color="0.4", linewidth=0.5, linestyle=":")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Thrust (mN)")
            ax.set_title(f"({tag}) {STYLE[controller]['label']}, $\\sigma_v$ = 0.5 mm/s", fontsize=7)
        family_legend(fig, extra=[(shade, "training range"),
                                  (Line2D([], [], color="0.3", linewidth=0.5, linestyle=":"),
                                   "LQR, unsaturated prediction")], ncol=8)
        savefig(fig, "report_2_control_activity")

        # 3. maneuver generalization
        J, J2, K = NUMBERS["J"]["table"], NUMBERS["J2"]["table"], NUMBERS["K"]["table"]
        steps = sorted({r["displacement_m"] for r in J})
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN["double"], 4.2), constrained_layout=True)
        ax = axes[0][0]
        ax.axvspan(0.5, 2.0, color="0.92", linewidth=0)
        family_lines(ax, J, "displacement_m", "overshoot_pct", band=False)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(bottom=0)
        ax.set_xticks(steps, [f"{d:g}" for d in steps], rotation=90)
        ax.minorticks_off()
        ax.set_xlabel("Displacement $\\Delta p$ (m)")
        ax.set_ylabel("Overshoot (% of step)")
        ax.set_title("(a) Displacement: overshoot", fontsize=7)
        ax = axes[0][1]
        ax.axvspan(0.5, 2.0, color="0.92", linewidth=0)
        family_lines(ax, J, "displacement_m", "peak_speed_mm_s", band=False)
        ax.plot(steps, [1e3 * minimum_time_peak(d, F_NOM) for d in steps], color="0.3",
                linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(steps, [f"{d:g}" for d in steps], rotation=90)
        ax.minorticks_off()
        ax.set_xlabel("Displacement $\\Delta p$ (m)")
        ax.set_ylabel("Peak speed (mm/s)")
        ax.set_title("(b) Displacement: peak speed", fontsize=7)
        ax = axes[1][0]
        main = [r for r in K if r["translation"] == "none" and r["displacement_m"] == 1.0]
        ax.axvspan(-10, 10, color="0.92", linewidth=0)
        family_lines(ax, main, "initial_velocity_mm_s", "overshoot_pct", band=False)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Initial velocity $v_0$ (mm/s)")
        ax.set_ylabel("Overshoot (% of step)")
        ax.set_title("(c) Initial velocity, 1 m step", fontsize=7)
        ax = axes[1][1]
        for family in FAMILIES:
            for controller in CONTROLLERS:
                sel = pick(J2, controller=controller, family=family)
                s = STYLE[controller]
                ax.plot([max(r["committed_m"], 1e-3) for r in sel],
                        [max(r["overshoot_m"], 1e-3) for r in sel], linestyle="none",
                        marker=s["marker"], color=s["color"], markersize=3,
                        markerfacecolor=s["color"] if family == "ensemble" else "white",
                        markeredgewidth=0.6)
        ax.plot([1e-3, 100], [1e-3, 100], color="0.3", linewidth=0.6, linestyle=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("$m v_\\mathrm{peak}^2 / (2|F_d|)$ $-$ distance left at peak speed (m)")
        ax.set_ylabel("Measured overshoot (m)")
        ax.set_title("(d) Displacement $\\times$ force: stopping-distance prediction", fontsize=7)
        family_legend(fig, extra=[(shade, "training range"),
                                  (Line2D([], [], color="0.3", linewidth=0.6, linestyle=":"),
                                   "minimum time (b), equality (d)")], ncol=8)
        savefig(fig, "report_3_maneuver_generalization")

        # 4. combined uncertainty
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN["double"], 4.4), constrained_layout=True)
        for j, key in enumerate(("L", "M")):
            units = NUMBERS[key]["units"]
            ax = axes[0][j]
            positions, colors, data_, nominal = [], [], [], []
            for i, controller in enumerate(CONTROLLERS):
                for k, family in enumerate(FAMILIES):
                    v = np.asarray([num(u["J"]) for u in units if u["controller"] == controller
                                    and u["family"] == family], dtype=float)
                    data_.append(v[np.isfinite(v)])
                    positions.append(i + (k - 0.5) * 0.36)
                    colors.append(STYLE[controller]["color"])
                    nominal.append(family == "nominal")
            box = ax.boxplot(data_, positions=positions, widths=0.3, whis=(5, 95), patch_artist=True,
                             flierprops=dict(markersize=1.5, marker="."),
                             medianprops=dict(color="black", linewidth=0.8))
            for patch, color, is_nominal in zip(box["boxes"], colors, nominal):
                patch.set(facecolor="white" if is_nominal else color, edgecolor=color, linewidth=0.8)
            for row, x in zip(NUMBERS[key]["summary"], positions):
                ax.plot(x, row["J_cvar"], marker="_", color="black", markersize=6)
            ax.set_yscale("log")
            ax.set_xticks(range(4), [STYLE[c]["label"] for c in CONTROLLERS])
            ax.set_ylabel("Per-scenario objective $J$")
            ax.set_title(f"({'ab'[j]}) " + ("New scenarios inside the training ranges (128)"
                                           if key == "L" else "Expanded ranges (256)"), fontsize=7)
            ax = axes[1][j]
            for i, controller in enumerate(CONTROLLERS):
                for k, family in enumerate(FAMILIES):
                    row = next(r for r in NUMBERS[key]["summary"] if r["controller"] == controller
                               and r["family"] == family)
                    x = i + (k - 0.5) * 0.36
                    color = STYLE[controller]["color"]
                    ax.bar(x, row["settled_rate"], width=0.3, edgecolor=color, linewidth=0.8,
                           facecolor="white" if family == "nominal" else color)
                    ax.errorbar(x, row["settled_rate"],
                                yerr=[[row["settled_rate"] - row["settled_lo"]],
                                      [row["settled_hi"] - row["settled_rate"]]],
                                color="black", linewidth=0.6, capsize=1.5)
                    ax.plot(x, row["objectives_met_rate"], marker="D", color="black", markersize=2.5,
                            markerfacecolor="white")
            ax.set_ylim(0, 1.05)
            ax.set_xticks(range(4), [STYLE[c]["label"] for c in CONTROLLERS])
            ax.set_ylabel("Settled (fraction of scenarios)")
            ax.set_title(f"({'cd'[j]}) Settling (bars) and objectives met (diamonds)", fontsize=7)
        fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3"),
                    plt.Rectangle((0, 0), 1, 1, facecolor="0.3", edgecolor="0.3"),
                    Line2D([], [], marker="_", color="black", linestyle="none", markersize=6)],
                   ["nominally tuned", "ensemble tuned", "CVaR (worst 20 %)"],
                   loc="outside upper center", ncol=3, fontsize=6)
        savefig(fig, "report_4_combined_uncertainty")


SECTIONS = {"noise": experiment_noise, "joint": experiment_joint, "N1": experiment_N1,
            "N2": experiment_N2, "J": experiment_J, "J2": experiment_J2, "K": experiment_K,
            "L": experiment_L, "M": experiment_M, "composite": composite}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--formats", nargs="+", default=a3.FORMATS)
    args = parser.parse_args()
    a3.FORMATS[:] = args.formats
    a3.OUT.mkdir(parents=True, exist_ok=True)
    path = a3.OUT / "numbers.json"
    if path.is_file():
        NUMBERS.update(json.loads(path.read_text()))
    for name, function in SECTIONS.items():
        if args.only is None or name in args.only:
            print(f"section {name}", flush=True)
            function()
    from cubesat_sim.results import to_jsonable
    path.write_text(json.dumps(to_jsonable(NUMBERS), indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
