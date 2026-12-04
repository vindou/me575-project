"""Static, publication-quality figures (matplotlib) for the IEEE two-column report.

Every function takes standardized inputs only: SimResult objects (results.py), metric
dicts (metrics.py) or benchmark dicts (benchmarking.py), or plain arrays for the generic
experiment figures. Nothing here runs a simulation or a controller.

Style: ieee_style() sets fonts and sizes; figure() gives single-column (3.5 in) or
double-column (7.16 in) figures; save() writes vector PDF and 300 dpi PNG. Each
controller has one fixed color AND one fixed line style / marker (STYLE), so curves
stay distinguishable in grayscale and for color-vision deficiencies. The four colors
pass the dataviz palette validator (adjacent CVD separation and normal-vision floor).

Nominal comparison:  plot_response, plot_actuation, plot_steady_state, plot_metrics,
                     plot_computation
Later experiments:   plot_heatmap, plot_sensitivity, plot_tradeoff, plot_distribution
"""
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WIDTH_IN = {"single": 3.5, "double": 7.16}
STYLE = {
    "pid": dict(color="#2a78d6", linestyle="-", marker="o", label="PID"),
    "lqr": dict(color="#eb6834", linestyle="--", marker="s", label="LQR"),
    "mpc": dict(color="#1baf7a", linestyle="-.", marker="^", label="MPC"),
    "mppi": dict(color="#8a5cd6", linestyle=":", marker="D", label="MPPI"),
}
FALLBACK_COLORS = ("#666666", "#b8860b", "#444444", "#999999")
REFERENCE = dict(color="0.25", linewidth=0.7, linestyle=(0, (4, 2)))
BAND = dict(color="0.85", linewidth=0)

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.color": "0.88", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.handlelength": 2.6,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


@contextmanager
def ieee_style():
    with matplotlib.rc_context(RC):
        yield


def style(name, index=0):
    """Line style of a controller; unknown names get a gray fallback."""
    if name in STYLE:
        return dict(STYLE[name])
    return dict(color=FALLBACK_COLORS[index % len(FALLBACK_COLORS)], linestyle="-",
                marker="x", label=str(name))


def line_style(name, index=0):
    s = style(name, index)
    s.pop("marker")
    return s


def figure(rows=1, cols=1, width="single", height=None, **kwargs):
    """A figure of IEEE column width with a grid of axes (always a 2D array)."""
    w = WIDTH_IN[width]
    height = height or (1.55 * rows + 0.35)
    fig, axes = plt.subplots(rows, cols, figsize=(w, height), squeeze=False,
                             constrained_layout=True, **kwargs)
    return fig, axes


def save(fig, stem, formats=("pdf", "png")):
    """Write the figure as <stem>.<format> for each format; returns the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(f".{fmt}") for fmt in formats]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths


def _legend(fig, ax, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol)


def _interval_time(result):
    """Time and values for a step plot of an interval quantity."""
    return result["t"][:-1]


# --- nominal comparison ---------------------------------------------------------------------

def plot_response(results, settings=None, width="double", t_max=None):
    """Position, position error and velocity of every controller on common axes.

    results  : {name: SimResult}
    settings : metric settings; draws the settling tolerance bands if given.
    """
    with ieee_style():
        fig, axes = figure(3, 1, width, sharex=True)
        ax_p, ax_e, ax_v = axes[:, 0]
        first = next(iter(results.values()))
        t = first["t"]
        ax_p.plot(t, first["p_ref"], label="Reference", **REFERENCE)
        ax_v.plot(t, 1e3 * first["v_ref"], **REFERENCE)
        ax_e.axhline(0.0, **REFERENCE)
        if settings:
            tol_p, tol_v = settings["position_tolerance_m"], settings["velocity_tolerance_m_s"]
            ax_p.fill_between(t, first["p_ref"] - tol_p, first["p_ref"] + tol_p,
                              label="Settling band", **BAND)
            ax_e.axhspan(-tol_p, tol_p, **BAND)
            ax_v.fill_between(t, 1e3 * (first["v_ref"] - tol_v), 1e3 * (first["v_ref"] + tol_v),
                              **BAND)
        for i, (name, r) in enumerate(results.items()):
            ls = line_style(name, i)
            ax_p.plot(r["t"], r["p"], **ls)
            ax_e.plot(r["t"], r["p_ref"] - r["p"], **ls)
            ax_v.plot(r["t"], 1e3 * r["v"], **ls)
        ax_p.set_ylabel("Position $p$ (m)")
        ax_e.set_ylabel("Error $p_{ref}-p$ (m)")
        ax_v.set_ylabel("Velocity $v$ (mm/s)")
        ax_v.set_xlabel("Time (s)")
        ax_v.set_xlim(0.0, t_max or t[-1])
        _legend(fig, ax_p, ncol=6)
    return fig


def plot_actuation(results, width="double", t_max=None, zoom_s=20.0):
    """Requested and applied thrust per controller (one panel each), duty cycle with
    saturation marks, the first `zoom_s` seconds with controller update markers, and the
    external force."""
    names = list(results)
    with ieee_style():
        n = len(names)
        fig = plt.figure(figsize=(WIDTH_IN[width], 1.35 * (n + 3) + 0.3),
                         constrained_layout=True)
        grid = fig.add_gridspec(n + 3, 1)
        axes = [fig.add_subplot(grid[0])]
        axes += [fig.add_subplot(grid[i], sharex=axes[0]) for i in range(1, n + 1)]
        ax_zoom, ax_dist = fig.add_subplot(grid[n + 1]), fig.add_subplot(grid[n + 2])
        for i, name in enumerate(names):
            r, ax, s = results[name], axes[i], style(name, i)
            t = _interval_time(r)
            F_max = r.meta["true_plant"]["F_max_N"]
            ax.step(t, 1e3 * r["u_cmd"], where="post", color="0.6", linewidth=0.8)
            ax.step(t, 1e3 * r["F_applied"], where="post", color=s["color"], linewidth=1.0)
            ax.axhline(1e3 * F_max, **REFERENCE)
            ax.axhline(0.0, **REFERENCE)
            ax.set_ylim(-0.25e3 * F_max, 1.35e3 * F_max)
            ax.set_ylabel(f"{s['label']}\nthrust (mN)")
            ax.tick_params(labelbottom=False)
        ax_duty = axes[n]
        for i, name in enumerate(names):
            r = results[name]
            t = _interval_time(r)
            ax_duty.step(t, r["duty"], where="post", **line_style(name, i))
            saturated = r["sat_upper"] | r["sat_lower"]
            ax_duty.plot(t[saturated], np.full(saturated.sum(), -0.12 - 0.07 * i), "|",
                         color=style(name, i)["color"], markersize=3, markeredgewidth=0.4)
            window = t <= zoom_s
            ax_zoom.step(t[window], r["duty"][window], where="post", **line_style(name, i))
            updates = window & r["update"]
            ax_zoom.plot(t[updates], r["duty"][updates], linestyle="none",
                         marker=style(name, i)["marker"], color=style(name, i)["color"],
                         markersize=2.2)
            ax_dist.step(t, 1e3 * r["F_dist"], where="post", **line_style(name, i))
        ax_duty.set_ylabel("Duty cycle $D$")
        ax_duty.set_ylim(-0.45, 1.08)
        ax_duty.text(0.995, 0.03, "ticks below 0: intervals at an actuator limit",
                     transform=ax_duty.transAxes, ha="right", va="bottom", fontsize=6)
        ax_duty.set_xlabel("Time (s)")
        ax_duty.set_xlim(0.0, t_max or results[names[0]]["t"][-1])
        ax_zoom.set_ylabel("Duty cycle $D$")
        ax_zoom.set_xlabel(f"Time (s), first {zoom_s:g} s; markers = controller updates")
        ax_zoom.set_xlim(0.0, zoom_s)
        ax_dist.set_ylabel("External\nforce (mN)")
        ax_dist.set_xlabel("Time (s)")
        ax_dist.set_xlim(0.0, results[names[0]]["t"][-1])
        handles, labels = ax_duty.get_legend_handles_labels()
        proxies = [plt.Line2D([], [], color="0.6", linewidth=0.8),
                   plt.Line2D([], [], color="0.15", linewidth=1.0)]
        fig.legend(proxies + handles, ["Requested (thrust panels)", "Applied (thrust panels)"]
                   + labels, loc="outside upper center", ncol=3)
    return fig


def plot_steady_state(results, settings, width="single"):
    """Position error (mm) and velocity (mm/s) over the steady-state window."""
    with ieee_style():
        fig, axes = figure(2, 1, width, sharex=True)
        ax_e, ax_v = axes[:, 0]
        for i, (name, r) in enumerate(results.items()):
            t = r["t"]
            window = t >= t[-1] - settings["steady_window_s"]
            ax_e.plot(t[window], 1e3 * (r["p_ref"] - r["p"])[window], **line_style(name, i))
            ax_v.plot(t[window], 1e3 * (r["v"] - r["v_ref"])[window], **line_style(name, i))
        for ax in (ax_e, ax_v):
            ax.axhline(0.0, **REFERENCE)
        ax_e.set_ylabel("Error $p_{ref}-p$ (mm)")
        ax_v.set_ylabel("Velocity $v$ (mm/s)")
        ax_v.set_xlabel("Time (s)")
        _legend(fig, ax_e, ncol=4)
    return fig


METRIC_PANELS = (
    ("settling_time_s", "Settling time (s)", 1.0, "settling_time_s"),
    ("overshoot_fraction", "Overshoot (%)", 100.0, "overshoot_fraction"),
    ("ss_rms_error_m", "SS RMS error (mm)", 1e3, "ss_rms_error_m"),
    ("ss_rms_velocity_m_s", "SS RMS velocity (mm/s)", 1e3, "ss_rms_velocity_m_s"),
    ("iae_m_s", "IAE (m s)", 1.0, None),
    ("control_variation_N", "Thrust variation (N)", 1.0, None),
)


def plot_metrics(metrics, objectives=None, width="double", panels=METRIC_PANELS):
    """Small multiples, one bar per controller and one panel per metric.

    metrics    : {name: metric dict}
    objectives : {metric key: objective value}; drawn as a dashed line.
    A metric that is undefined (for example the settling time of a run that never
    settles) is shown as a hatched placeholder labelled "n/a".
    """
    names = list(metrics)
    with ieee_style():
        cols = 3 if width == "double" else 2
        rows = -(-len(panels) // cols)
        fig, axes = figure(rows, cols, width, height=1.5 * rows + 0.2)
        for ax, (key, label, scale, objective_key) in zip(axes.flat, panels):
            values = np.array([metrics[n][key] for n in names], dtype=float) * scale
            top = np.nanmax(values) if np.any(np.isfinite(values)) else 1.0
            objective = (objectives or {}).get(objective_key)
            if objective is not None:
                ax.axhline(objective * scale, **REFERENCE)
                top = max(top, objective * scale)
            for i, (name, value) in enumerate(zip(names, values)):
                s = style(name, i)
                if np.isfinite(value):
                    ax.bar(i, value, width=0.62, color=s["color"])
                    ax.annotate(f"{value:.3g}", (i, value), ha="center", va="bottom",
                                fontsize=6, xytext=(0, 1), textcoords="offset points")
                else:
                    ax.bar(i, top, width=0.62, facecolor="none", edgecolor="0.6",
                           hatch="////", linewidth=0.5)
                    ax.annotate("n/a", (i, top / 2), ha="center", va="center", fontsize=6)
            ax.set_xticks(range(len(names)), [style(n, i)["label"] for i, n in enumerate(names)])
            ax.set_ylim(0.0, 1.22 * top if top > 0 else 1.0)
            ax.set_title(label)
            ax.grid(axis="x", visible=False)
        for ax in axes.flat[len(panels):]:
            ax.set_visible(False)
    return fig


def plot_computation(benchmarks, width="single"):
    """Controller update latency (log scale): median as a marker, 5th-95th percentile as
    a bar, the cold-start update as a hollow marker, and each controller's update
    interval (its real-time deadline) as a horizontal tick.

    benchmarks : {name: dict from benchmarking.benchmark_controller}
    """
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        for i, (name, b) in enumerate(benchmarks.items()):
            s = style(name, i)
            lat = 1e3 * np.asarray(b["latencies_s"])
            lo, med, hi = np.percentile(lat, [5, 50, 95])
            ax.plot([i, i], [lo, hi], color=s["color"], linewidth=3, solid_capstyle="round")
            ax.plot(i, med, marker=s["marker"], color="white", markeredgecolor=s["color"],
                    markersize=5, label="Median, 5-95 %" if i == 0 else None)
            ax.plot(i + 0.22, 1e3 * b["cold_update_s"], marker="o", markerfacecolor="none",
                    markeredgecolor="0.3", markersize=4, linestyle="none",
                    label="Cold-start update" if i == 0 else None)
            ax.plot([i - 0.3, i + 0.3], [1e3 * b["warm"]["update_interval_s"]] * 2,
                    label="Update interval $T_c$" if i == 0 else None, **REFERENCE)
        ax.set_yscale("log")
        ax.set_xticks(range(len(benchmarks)),
                      [style(n, i)["label"] for i, n in enumerate(benchmarks)])
        ax.set_ylabel("Update latency (ms)")
        ax.grid(axis="x", visible=False)
        fig.legend(loc="outside upper center", ncol=2, fontsize=6)
    return fig


# --- generic figures for later experiments ----------------------------------------------------

def plot_heatmap(x, y, Z, xlabel, ylabel, zlabel, width="single", log_x=False, log_y=False,
                 diverging=False, mask=None, ax=None):
    """Z[i, j] at (y[i], x[j]): e.g. a metric over disturbance amplitude and frequency, or
    an actuator feasibility map. `mask` (bool, same shape) hatches infeasible cells.
    Sequential data use one hue; `diverging=True` uses two hues around zero."""
    with ieee_style():
        fig = None
        if ax is None:
            fig, axes = figure(1, 1, width, height=2.6)
            ax = axes[0, 0]
        Z = np.asarray(Z, dtype=float)
        if diverging:
            limit = np.nanmax(np.abs(Z))
            mesh = ax.pcolormesh(x, y, Z, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="nearest")
        else:
            mesh = ax.pcolormesh(x, y, Z, cmap="Blues", shading="nearest")
        if mask is not None:
            ax.contourf(x, y, np.asarray(mask, dtype=float), levels=[0.5, 1.5], colors="none",
                        hatches=["////"])
        ax.set_xscale("log" if log_x else "linear")
        ax.set_yscale("log" if log_y else "linear")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(False)
        ax.figure.colorbar(mesh, ax=ax, label=zlabel)
    return fig or ax.figure


def plot_sensitivity(x, series, xlabel, ylabel, width="single", log_x=False, log_y=False,
                     band=(5.0, 95.0)):
    """A metric against a swept parameter, one curve per controller.

    series : {name: array}. A 1D array (len(x),) is one curve. A 2D array
             (len(x), runs) is a Monte Carlo set: the curve is the median and the shaded
             band the `band` percentiles. Use for noise, plant-uncertainty, horizon and
             sample-count sweeps.
    """
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        for i, (name, values) in enumerate(series.items()):
            values = np.asarray(values, dtype=float)
            s = style(name, i)
            if values.ndim == 2:
                lo, hi = np.nanpercentile(values, band, axis=1)
                ax.fill_between(x, lo, hi, color=s["color"], alpha=0.18, linewidth=0)
                values = np.nanmedian(values, axis=1)
            ax.plot(x, values, markersize=3, **s)
        ax.set_xscale("log" if log_x else "linear")
        ax.set_yscale("log" if log_y else "linear")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _legend(fig, ax, ncol=4)
    return fig


def plot_tradeoff(points, xlabel, ylabel, width="single", log_x=True, log_y=False):
    """Scatter of one quantity against another, e.g. update latency against tracking
    error. points : {name: (x, y)} or {name: (x array, y array)}; each controller is
    labelled directly."""
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        for i, (name, (px, py)) in enumerate(points.items()):
            s = style(name, i)
            px, py = np.atleast_1d(px), np.atleast_1d(py)
            ax.plot(px, py, linestyle="none", marker=s["marker"], color=s["color"], markersize=5)
            ax.annotate(s["label"], (px[-1], py[-1]), xytext=(4, 3), textcoords="offset points",
                        fontsize=7)
        ax.set_xscale("log" if log_x else "linear")
        ax.set_yscale("log" if log_y else "linear")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    return fig


def plot_distribution(samples, ylabel, width="single", log_y=False):
    """Box plots of a metric over repeated runs (Monte Carlo, seeds), one per controller.
    samples : {name: 1D array}. Individual runs are drawn as small points."""
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        rng = np.random.default_rng(0)
        for i, (name, values) in enumerate(samples.items()):
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            s = style(name, i)
            ax.boxplot(values, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color=s["color"], linewidth=1.4),
                       boxprops=dict(color=s["color"]), whiskerprops=dict(color=s["color"]),
                       capprops=dict(color=s["color"]))
            ax.plot(i + rng.uniform(-0.15, 0.15, values.size), values, linestyle="none",
                    marker=".", color=s["color"], markersize=2.5, alpha=0.6)
        ax.set_xticks(range(len(samples)), [style(n, i)["label"] for i, n in enumerate(samples)])
        ax.set_yscale("log" if log_y else "linear")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    return fig


# --- design families (e.g. nominally tuned and ensemble-tuned designs) ----------------------
#
# The controller keeps its color; the family is encoded by the fill: the first family is
# drawn open (outline only), the second filled. Use the same family order everywhere.

def _family_legend(fig, families, ncol=None):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="none" if i == 0 else "0.45", edgecolor="0.25",
                     hatch="////" if i == 0 else None, linewidth=0.6, label=label)
               for i, label in enumerate(families)]
    fig.legend(handles=handles, loc="outside upper center", ncol=ncol or len(families))


def plot_family_bars(values, ylabel, families, width="single", log_y=False, annotate=True):
    """Grouped bars: one group per controller, one bar per design family.

    values   : {controller: {family: number}}
    families : family names in drawing order (first open, second filled).
    """
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        bar = 0.8 / len(families)
        for i, (name, by_family) in enumerate(values.items()):
            s = style(name, i)
            for j, family in enumerate(families):
                value = by_family.get(family, np.nan)
                x = i - 0.4 + (j + 0.5) * bar
                if not np.isfinite(value):
                    ax.annotate("n/a", (x, 0), ha="center", va="bottom", fontsize=6)
                    continue
                ax.bar(x, value, width=0.9 * bar, edgecolor=s["color"], linewidth=0.8,
                       facecolor="none" if j == 0 else s["color"],
                       hatch="////" if j == 0 else None)
                if annotate:
                    ax.annotate(f"{value:.3g}", (x, value), ha="center", va="bottom",
                                fontsize=6, xytext=(0, 1), textcoords="offset points")
        ax.set_xticks(range(len(values)), [style(n, i)["label"] for i, n in enumerate(values)])
        ax.set_yscale("log" if log_y else "linear")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        _family_legend(fig, families)
    return fig


def plot_family_distribution(samples, ylabel, families, width="double", log_y=False):
    """Box plots of a per-run quantity: one group per controller, one box per family.

    samples : {controller: {family: 1D array}}; runs are drawn as small points.
    """
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.4)
        ax = axes[0, 0]
        rng = np.random.default_rng(0)
        box = 0.8 / len(families)
        for i, (name, by_family) in enumerate(samples.items()):
            s = style(name, i)
            for j, family in enumerate(families):
                values = np.asarray(by_family.get(family, []), dtype=float)
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                x = i - 0.4 + (j + 0.5) * box
                parts = ax.boxplot(values, positions=[x], widths=0.8 * box, showfliers=False,
                                   patch_artist=True,
                                   medianprops=dict(color="0.1" if j else s["color"],
                                                    linewidth=1.3),
                                   boxprops=dict(edgecolor=s["color"], linewidth=0.8,
                                                 facecolor=s["color"] if j else "none",
                                                 alpha=0.55 if j else 1.0),
                                   whiskerprops=dict(color=s["color"]),
                                   capprops=dict(color=s["color"]))
                if j == 0:
                    parts["boxes"][0].set_hatch("////")
                ax.plot(x + rng.uniform(-0.25, 0.25, values.size) * box, values,
                        linestyle="none", marker=".", color=s["color"], markersize=2.2,
                        alpha=0.7)
        ax.set_xticks(range(len(samples)), [style(n, i)["label"] for i, n in enumerate(samples)])
        ax.set_yscale("log" if log_y else "linear")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        _family_legend(fig, families)
    return fig


def plot_convergence(histories, xlabel, ylabel, width="single", log_x=True, log_y=False):
    """Best objective found so far against the search effort, one step curve per
    controller. histories : {controller: (effort array, best-so-far array)}."""
    with ieee_style():
        fig, axes = figure(1, 1, width, height=2.3)
        ax = axes[0, 0]
        for i, (name, (effort, best)) in enumerate(histories.items()):
            s = style(name, i)
            ax.step(effort, best, where="post", color=s["color"], linestyle=s["linestyle"],
                    label=s["label"])
            ax.plot(effort[-1], best[-1], marker=s["marker"], color=s["color"], markersize=4)
        ax.set_xscale("log" if log_x else "linear")
        ax.set_yscale("log" if log_y else "linear")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _legend(fig, ax, ncol=4)
    return fig


def plot_family_trajectories(results, families, settings=None, width="double", t_max=None,
                             log_t=False, error_limit_mm=None):
    """Position error and applied thrust of every controller on one scenario, one column
    per design family.

    results : {family: {controller: SimResult}}
    """
    with ieee_style():
        fig, axes = figure(2, len(families), width, height=3.6, sharex=True, sharey="row")
        for col, family in enumerate(families):
            ax_e, ax_f = axes[0, col], axes[1, col]
            ax_e.axhline(0.0, **REFERENCE)
            if settings:
                tol = 1e3 * settings["position_tolerance_m"]
                ax_e.axhspan(-tol, tol, **BAND)
            for i, (name, r) in enumerate(results[family].items()):
                ls = line_style(name, i)
                ax_e.plot(r["t"], 1e3 * (r["p_ref"] - r["p"]), **ls)
                ls.pop("label")
                ax_f.step(r["t"][:-1], 1e3 * r["F_applied"], where="post", linewidth=0.8, **ls)
            ax_e.set_title(family)
            ax_f.set_xlabel("Time (s)")
            if log_t:
                ax_f.set_xscale("log")
            ax_f.set_xlim((1.0 if log_t else 0.0), t_max or r["t"][-1])
            if error_limit_mm:
                ax_e.set_ylim(-error_limit_mm, error_limit_mm)
        axes[0, 0].set_ylabel("Error $p_{ref}-p$ (mm)")
        axes[1, 0].set_ylabel("Applied thrust (mN)")
        _legend(fig, axes[0, 0], ncol=4)
    return fig
