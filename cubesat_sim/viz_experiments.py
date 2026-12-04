"""Figures made from experiment datasets (runner.load_dataset). Nothing here simulates.

Every function takes run rows (and the specification for labels) and returns a
matplotlib figure in the style of viz.py: one colour, line style and marker per
controller, IEEE column widths. Design families are separated by panels (one column per
family) so that a panel never holds more than one curve per controller.

    make_figures(folder)        draws the figures listed under `plots` in the experiment
                                specification and writes them to <folder>/figures

Plot types (the `type` of a `plots` entry) and their arguments:

    sensitivity         x (factor), y (metric)        mean curve with a band over the
                        band: quantile | ci | none    replications or sampled conditions
    success             x, rate (settled | bounded)   success rate with Wilson interval
    heatmap             x, y (factors), z (metric)    mean of z per cell
    success_map         x, y, rate                    success rate per cell
    frequency_response  x (frequency factor),         gain G_d and phase lag of the error
                        group (amplitude factor)      against the disturbance frequency
    families            y                             bars: mean per controller and family
    distribution        y                             box plots of all runs
    paired              y, a, b (families)            family b against family a, run by run
    tradeoff            x (latency_median_s | wall_s), y     cost against performance
    saturation          x (factor)                    saturation fractions and loss of
                                                      braking or forward authority
    timeseries          condition, replicate, t_max   error and thrust of retained runs

Common arguments: name (file name), log_x, log_y, where ({column: value} filter).
Failed runs are left out of metric statistics; every figure that does so reports the
number left out in its title.
"""
import math
from pathlib import Path

import numpy as np

from . import stats
from .metrics import UNITS
from .viz import (BAND, REFERENCE, _legend, figure, ieee_style, line_style, plot_family_bars,
                  plot_family_distribution, save, style)

# metric: (axis label, factor applied to the stored SI value)
LABELS = {
    "iae_m_s": ("IAE (m s)", 1.0),
    "ise_m2_s": (r"ISE (m$^2$ s)", 1.0),
    "ss_mean_error_m": ("Steady-state error (mm)", 1e3),
    "ss_mean_error_m": ("Steady-state bias (mm)", 1e3),
    "ss_rms_error_m": ("Steady-state RMS error (mm)", 1e3),
    "ss_max_abs_error_m": ("Largest steady-state error (mm)", 1e3),
    "ss_rms_velocity_m_s": ("Steady-state RMS velocity (mm/s)", 1e3),
    "ss_drift_m_s": (r"Residual drift ($\mu$m/s)", 1e6),
    "rms_error_m": ("RMS error (mm)", 1e3),
    "final_position_error_m": ("Final error (mm)", 1e3),
    "peak_abs_error_m": ("Peak error (m)", 1.0),
    "settling_time_s": ("Settling time (s)", 1.0),
    "rise_time_s": ("Rise time (s)", 1.0),
    "overshoot_fraction": ("Overshoot (%)", 1e2),
    "impulse_N_s": ("Impulse (N s)", 1.0),
    "control_variation_N": ("Thrust variation (N)", 1.0),
    "sat_upper_fraction": ("Time at upper limit (%)", 1e2),
    "sat_lower_fraction": ("Time at zero thrust (%)", 1e2),
    "h_error_amplitude_m": ("Error amplitude (mm)", 1e3),
    "h_gain_m_per_N": ("Gain $G_d$ (m/N)", 1.0),
    "h_phase_lag_rad": ("Phase (deg)", 180.0 / math.pi),
    "wall_s": ("Simulation wall time (s)", 1.0),
    "latency_median_s": ("Median update latency (ms)", 1e3),
    "latency_p95_s": ("95th percentile update latency (ms)", 1e3),
}


def metric_label(metric, entry=None):
    """(label, scale) of a metric; a plots entry may override with ylabel and scale."""
    entry = entry or {}
    label, scale = LABELS.get(metric, (None, 1.0))
    if label is None:
        base = metric.split("__")[0]
        unit = UNITS.get(base)
        label = f"{metric} ({unit})" if unit and unit not in ("-", "bool") else metric
    return entry.get("label", label), float(entry.get("scale", scale))


def _mean_label(label):
    lower = label[:1].lower() + label[1:] if label[1:2].islower() else label
    return f"Mean {lower}"


def check_columns(rows, kind, entry):
    """Fail on a metric or factor that no run has (a misspelt name would otherwise give an
    empty figure)."""
    maps = kind in ("heatmap", "success_map")
    metrics = [entry.get("z" if maps else "y"), entry.get("rate")]
    factors = [entry.get("group"), entry.get("y") if maps else None,
               None if kind == "tradeoff" else entry.get("x")]
    for column in [m for m in metrics if m] + [f"x_{f}" for f in factors if f]:
        if not any(column in row for row in rows):
            raise ValueError(f"plot {kind}: the dataset has no column {column!r}")


def factor_label(spec, name):
    factor = (spec.get("factors") or {}).get(name, {})
    label = factor.get("label", name)
    if "relative" in factor and "unit" not in factor:
        return f"{label} (relative)"
    return f"{label} ({factor['unit']})" if factor.get("unit") not in (None, "", "-") else label


def _select(rows, where=None):
    if not where:
        return list(rows)
    return [row for row in rows if all(row.get(k) == v for k, v in where.items())]


def _ordered(rows, column):
    """Distinct values of a column, sorted numerically where possible."""
    values = {row.get(column) for row in rows} - {None}
    try:
        return sorted(values, key=float)
    except (TypeError, ValueError):
        return sorted(values, key=str)


def _named(rows, column, spec):
    """Controllers or families present in the rows, in the order of the specification."""
    declared = list(spec.get("controllers" if column == "controller" else "families") or [])
    present = _ordered(rows, column)
    return [v for v in declared if v in present] + [v for v in present if v not in declared]


def _positions(levels):
    """x coordinates of factor levels: the numbers themselves, or 0..n-1 for labels."""
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in levels):
        return [float(v) for v in levels], None
    return list(range(len(levels))), [str(v) for v in levels]


def _values(rows, metric, scale=1.0):
    """Defined values of a metric over the runs that did not fail, and the number of runs
    left out (failed or undefined)."""
    values = np.array([stats.number(row.get(metric)) for row in rows
                       if not stats.is_failed(row)], dtype=float)
    kept = values[np.isfinite(values)]
    return scale * kept, len(rows) - kept.size


def _left_out(fig, count):
    if count:
        fig.supxlabel(f"{count} failed or undefined run(s) not shown", fontsize=6, color="0.3",
                      x=0.99, ha="right")


def _panels(rows, spec, width, height=2.3, **kwargs):
    families = _named(rows, "family", spec)
    fig, axes = figure(1, len(families), width, height=height, sharey=True, **kwargs)
    for ax, family in zip(axes[0], families):
        ax.set_title(str(family))
    return fig, axes[0], families


def _envelope(ax, spec, factor):
    bounds = ((spec.get("analysis") or {}).get("envelope") or {}).get(factor)
    if bounds:
        ax.axvspan(float(bounds[0]), float(bounds[1]), zorder=0, color="0.93", linewidth=0)


# --- curves against one factor ------------------------------------------------------------

def plot_sensitivity(rows, spec, x, y, band="quantile", log_x=False, log_y=False,
                     width="double", entry=None):
    """Mean of metric y against factor x, one curve per controller, one panel per family.
    band: "quantile" (5 % to 95 % of the runs), "ci" (95 % interval of the mean) or
    "none". The training envelope of the factor (analysis.envelope) is shaded."""
    label, scale = metric_label(y, entry)
    column, left_out = f"x_{x}", 0
    with ieee_style():
        fig, axes, families = _panels(rows, spec, width)
        for ax, family in zip(axes, families):
            _envelope(ax, spec, x)
            for i, controller in enumerate(_named(rows, "controller", spec)):
                mine = [r for r in rows if r["family"] == family
                        and r["controller"] == controller]
                levels = _ordered(mine, column)
                xs, ticks = _positions(levels)
                mean, low, high = [], [], []
                for level in levels:
                    values, out = _values([r for r in mine if r[column] == level], y, scale)
                    left_out += out
                    summary = stats.describe(values)
                    mean.append(summary["mean"])
                    low.append(summary["q05" if band == "quantile" else "ci_low"])
                    high.append(summary["q95" if band == "quantile" else "ci_high"])
                s = style(controller, i)
                ax.plot(xs, mean, color=s["color"], linestyle=s["linestyle"],
                        marker=s["marker"], label=s["label"])
                if band != "none" and np.any(np.isfinite(low)):
                    ax.fill_between(xs, low, high, color=s["color"], alpha=0.15, linewidth=0)
            if ticks:
                ax.set_xticks(xs, ticks)
            ax.set_xscale("log" if log_x else "linear")
            ax.set_yscale("log" if log_y else "linear")
            ax.set_xlabel(factor_label(spec, x))
        axes[0].set_ylabel(label)
        _legend(fig, axes[0])
        _left_out(fig, left_out)
    return fig


def plot_success(rows, spec, x, rate="settled", log_x=False, width="double"):
    """Fraction of runs with `rate` true against factor x, with Wilson 95 % intervals.
    Failed runs count as unsuccessful."""
    column = f"x_{x}"
    with ieee_style():
        fig, axes, families = _panels(rows, spec, width)
        for ax, family in zip(axes, families):
            _envelope(ax, spec, x)
            for i, controller in enumerate(_named(rows, "controller", spec)):
                mine = [r for r in rows if r["family"] == family
                        and r["controller"] == controller]
                levels = _ordered(mine, column)
                xs, ticks = _positions(levels)
                p, lo, hi = [], [], []
                for level in levels:
                    group = [r for r in mine if r[column] == level]
                    k = sum(bool(r.get(rate)) and not stats.is_failed(r) for r in group)
                    a, b = stats.rate_interval(k, len(group))
                    p.append(k / len(group)), lo.append(a), hi.append(b)
                s = style(controller, i)
                ax.errorbar(xs, p, yerr=[np.subtract(p, lo), np.subtract(hi, p)],
                            color=s["color"], linestyle=s["linestyle"], marker=s["marker"],
                            label=s["label"], capsize=1.5, elinewidth=0.6)
            if ticks:
                ax.set_xticks(xs, ticks)
            ax.set_xscale("log" if log_x else "linear")
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel(factor_label(spec, x))
        axes[0].set_ylabel(f"Fraction {rate}")
        _legend(fig, axes[0])
    return fig


def plot_saturation(rows, spec, x, log_x=False, width="double"):
    """Actuator use against factor x: mean fraction of the run at the upper limit and at
    zero thrust (top) and mean fraction of the run in which the external force leaves no
    braking or no forward authority (bottom). One column per family."""
    column = f"x_{x}"
    with ieee_style():
        families = _named(rows, "family", spec)
        fig, axes = figure(2, len(families), width, height=3.6, sharex=True, sharey="row")
        for col, family in enumerate(families):
            axes[0, col].set_title(str(family))
            for i, controller in enumerate(_named(rows, "controller", spec)):
                mine = [r for r in rows if r["family"] == family
                        and r["controller"] == controller and not stats.is_failed(r)]
                levels = _ordered(mine, column)
                xs, ticks = _positions(levels)

                def mean(metric):
                    return [100.0 * np.nanmean([stats.number(r.get(metric)) for r in mine
                                                if r[column] == level]) for level in levels]

                s = style(controller, i)
                axes[0, col].plot(xs, mean("sat_upper_fraction"), color=s["color"],
                                  linestyle="-", marker=s["marker"], label=s["label"])
                axes[0, col].plot(xs, mean("sat_lower_fraction"), color=s["color"],
                                  linestyle=":", marker=s["marker"], markerfacecolor="none")
                axes[1, col].plot(xs, mean("authority_lost_fraction"), color=s["color"],
                                  linestyle="-", marker=s["marker"])
            if ticks:
                axes[1, col].set_xticks(xs, ticks)
            axes[1, col].set_xscale("log" if log_x else "linear")
            axes[1, col].set_xlabel(factor_label(spec, x))
        axes[0, 0].set_ylabel("At a limit (% of run)\nsolid: upper, dotted: zero")
        axes[1, 0].set_ylabel("No braking or no forward\nauthority (% of run)")
        _legend(fig, axes[0, 0])
    return fig


# --- two factors --------------------------------------------------------------------------

def _grid(rows, x, y, value):
    xs, ys = _ordered(rows, f"x_{x}"), _ordered(rows, f"x_{y}")
    Z = np.full((len(ys), len(xs)), math.nan)
    for i, yv in enumerate(ys):
        for j, xv in enumerate(xs):
            cell = [r for r in rows if r[f"x_{x}"] == xv and r[f"x_{y}"] == yv]
            if cell:
                Z[i, j] = value(cell)
    return xs, ys, Z


def plot_heatmap(rows, spec, x, y, z=None, rate=None, log_color=False, width="double",
                 entry=None):
    """A grid of maps over factors x and y: rows are families, columns controllers.
    With z: mean of metric z over the runs of a cell that did not fail (cells whose runs
    all failed are hatched). With rate: fraction of the cell's runs with `rate` true
    (failed runs count as unsuccessful). Cells are drawn at equal size and labelled with
    the factor levels, so the axes are categorical."""
    from matplotlib.colors import LogNorm

    label, scale = metric_label(z, entry) if z else (f"Fraction {rate}", 1.0)

    def value(cell):
        if rate:
            return sum(bool(r.get(rate)) and not stats.is_failed(r) for r in cell) / len(cell)
        values, _ = _values(cell, z, scale)
        return float(np.mean(values)) if values.size else math.nan

    families, controllers = _named(rows, "family", spec), _named(rows, "controller", spec)
    grids = {(f, c): _grid([r for r in rows if r["family"] == f and r["controller"] == c],
                           x, y, value) for f in families for c in controllers}
    finite = np.concatenate([g[2][np.isfinite(g[2])] for g in grids.values()])
    if rate:
        limits = dict(vmin=0.0, vmax=1.0)
    elif finite.size and log_color and finite.min() > 0:
        limits = dict(norm=LogNorm(finite.min(), finite.max()))
    else:
        limits = dict(vmin=finite.min(), vmax=finite.max()) if finite.size else {}
    with ieee_style():
        fig, axes = figure(len(families), len(controllers), width,
                           height=1.6 * len(families) + 0.7, sharex=True, sharey=True)
        mesh = None
        for i, family in enumerate(families):
            for j, controller in enumerate(controllers):
                ax = axes[i, j]
                xs, ys, Z = grids[(family, controller)]
                mesh = ax.pcolormesh(np.arange(len(xs)), np.arange(len(ys)), Z,
                                     cmap="Blues", shading="nearest", **limits)
                for a, b in zip(*np.nonzero(~np.isfinite(Z))):
                    ax.add_patch(__import__("matplotlib").patches.Rectangle(
                        (b - 0.5, a - 0.5), 1, 1, fill=False, hatch="xxxx",
                        edgecolor="0.5", linewidth=0))
                ax.set_xticks(range(len(xs)), [f"{v:g}" if isinstance(v, float) else str(v)
                                               for v in xs], rotation=45, ha="right")
                ax.set_yticks(range(len(ys)), [f"{v:g}" if isinstance(v, float) else str(v)
                                               for v in ys])
                ax.grid(False)
                ax.set_title(f"{style(controller, j)['label']}, {family}")
        fig.supxlabel(factor_label(spec, x), fontsize=8)
        fig.supylabel(factor_label(spec, y), fontsize=8)
        if mesh is not None:
            fig.colorbar(mesh, ax=axes, label=label, shrink=0.8)
    return fig


def plot_frequency_response(rows, spec, x, group=None, width="double"):
    """Empirical response of the tracking error to a sinusoidal force: gain
    G_d = A_e / A_d (top) and phase of the error relative to the force (bottom) against
    the frequency factor x. One column per family, one curve per controller; with `group`
    (the amplitude factor) the curves of the amplitudes differ in marker fill and are
    listed in the title, because the gain of this nonlinear loop depends on the amplitude."""
    column = f"x_{x}"
    amplitudes = [a for a in (_ordered(rows, f"x_{group}") if group else [None])
                  if a is None or stats.number(a) != 0.0]
    with ieee_style():
        families = _named(rows, "family", spec)
        fig, axes = figure(2, len(families), width, height=3.6, sharex=True, sharey="row")
        for col, family in enumerate(families):
            for i, controller in enumerate(_named(rows, "controller", spec)):
                s = style(controller, i)
                for k, amplitude in enumerate(amplitudes):
                    mine = [r for r in rows if r["family"] == family
                            and r["controller"] == controller and not stats.is_failed(r)
                            and (amplitude is None or r[f"x_{group}"] == amplitude)]
                    levels = _ordered(mine, column)
                    gain = [np.nanmean([stats.number(r.get("h_gain_m_per_N")) for r in mine
                                        if r[column] == v]) for v in levels]
                    phase = [np.degrees(_circular_mean(
                        [stats.number(r.get("h_phase_lag_rad")) for r in mine
                         if r[column] == v])) for v in levels]
                    shade = dict(alpha=1.0 - 0.6 * k / max(1, len(amplitudes) - 1))
                    axes[0, col].plot(levels, gain, color=s["color"], linestyle=s["linestyle"],
                                      marker=s["marker"], label=s["label"] if k == 0 else None,
                                      **shade)
                    axes[1, col].plot(levels, phase, color=s["color"],
                                      linestyle=s["linestyle"], marker=s["marker"], **shade)
            title = str(family)
            if group and len(amplitudes) > 1:
                title += f" ({group}: {', '.join(f'{a:g}' for a in amplitudes)}, dark to light)"
            axes[0, col].set_title(title)
            axes[0, col].set_xscale("log")
            axes[0, col].set_yscale("log")
            axes[1, col].set_xlabel(factor_label(spec, x))
        axes[0, 0].set_ylabel("Gain $G_d$ (m/N)")
        axes[1, 0].set_ylabel("Phase of error\nrelative to force (deg)")
        _legend(fig, axes[0, 0])
    return fig


def _circular_mean(angles):
    angles = np.asarray(angles, dtype=float)
    angles = angles[np.isfinite(angles)]
    if angles.size == 0:
        return math.nan
    return math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))


# --- families and distributions -----------------------------------------------------------

def _by_controller_family(rows, spec, metric, scale):
    out, left_out = {}, 0
    for controller in _named(rows, "controller", spec):
        out[controller] = {}
        for family in _named(rows, "family", spec):
            values, missing = _values([r for r in rows if r["controller"] == controller
                                       and r["family"] == family], metric, scale)
            out[controller][family] = values
            left_out += missing
    return out, left_out


def plot_families(rows, spec, y, log_y=False, width="single", entry=None):
    """Mean of metric y per controller and design family (bars)."""
    label, scale = metric_label(y, entry)
    samples, left_out = _by_controller_family(rows, spec, y, scale)
    means = {c: {f: float(np.mean(v)) if v.size else math.nan for f, v in by.items()}
             for c, by in samples.items()}
    fig = plot_family_bars(means, _mean_label(label),
                           _named(rows, "family", spec), width=width, log_y=log_y)
    return fig


def plot_distribution(rows, spec, y, log_y=False, width="double", entry=None):
    """Box plots of metric y over all runs, per controller and design family."""
    label, scale = metric_label(y, entry)
    samples, _ = _by_controller_family(rows, spec, y, scale)
    return plot_family_distribution(samples, label, _named(rows, "family", spec), width=width,
                                    log_y=log_y)


def plot_paired(rows, spec, y, a, b, log=False, width="single", entry=None):
    """Metric y of family b against family a for the same condition, replicate and
    controller seed: points below the diagonal are runs where b is lower."""
    label, scale = metric_label(y, entry)
    pair_by = ("condition", "replicate", "controller_seed")
    with ieee_style():
        fig, axes = figure(1, 1, width, height=3.0)
        ax = axes[0, 0]
        lo, hi, incomplete = math.inf, -math.inf, 0
        for i, controller in enumerate(_named(rows, "controller", spec)):
            pairs = {}
            for r in rows:
                if r["controller"] == controller and r["family"] in (a, b):
                    pairs.setdefault(tuple(r[k] for k in pair_by), {})[r["family"]] = r
            xs, ys = [], []
            for pair in pairs.values():
                values = [scale * stats.number(pair[f].get(y))
                          if f in pair and not stats.is_failed(pair[f]) else math.nan
                          for f in (a, b)]
                if all(map(math.isfinite, values)):
                    xs.append(values[0]), ys.append(values[1])
                else:
                    incomplete += 1
            s = style(controller, i)
            ax.plot(xs, ys, linestyle="none", marker=s["marker"], color=s["color"],
                    markerfacecolor="none", markersize=3, label=s["label"])
            if xs:
                lo, hi = min(lo, *xs, *ys), max(hi, *xs, *ys)
        if math.isfinite(lo):
            ax.plot([lo, hi], [lo, hi], **REFERENCE)
        if log:
            ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel(f"{label}, {a}")
        ax.set_ylabel(f"{label}, {b}")
        _legend(fig, ax)
        _left_out(fig, incomplete)
    return fig


def plot_tradeoff(rows, spec, x, y, latency=(), log_x=True, log_y=False, width="double",
                  entry=None):
    """Computational cost x against mean performance y, one point per controller design
    (controller, family, varied settings). x is a column of latency.csv (e.g.
    latency_median_s) or wall_s of the runs. Points of one controller are joined in the
    order of the varied setting."""
    label, scale = metric_label(y, entry)
    xlabel, xscale = metric_label(x)
    with ieee_style():
        fig, axes, families = _panels(rows, spec, width)
        for ax, family in zip(axes, families):
            for i, controller in enumerate(_named(rows, "controller", spec)):
                mine = [r for r in rows if r["family"] == family
                        and r["controller"] == controller]
                points = []
                for varied in sorted({r.get("varied_settings") or "" for r in mine}):
                    group = [r for r in mine if (r.get("varied_settings") or "") == varied]
                    values, _ = _values(group, y, scale)
                    if x.startswith("latency_"):
                        cost = [stats.number(l.get(x)) for l in latency
                                if l["family"] == family and l["controller"] == controller
                                and (l.get("varied_settings") or "{}") == (varied or "{}")]
                    else:
                        cost = list(_values(group, x)[0])
                    if values.size and cost:
                        points.append((xscale * float(np.mean(cost)), float(np.mean(values))))
                points.sort()
                s = style(controller, i)
                if points:
                    ax.plot(*zip(*points), color=s["color"], linestyle=s["linestyle"],
                            marker=s["marker"], label=s["label"])
            ax.set_xscale("log" if log_x else "linear")
            ax.set_yscale("log" if log_y else "linear")
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel(_mean_label(label))
        _legend(fig, axes[0])
    return fig


def plot_timeseries(rows, spec, folder, condition=None, replicate=0, t_max=None,
                    width="double"):
    """Position error, applied thrust and external force of the retained runs of one
    condition (default: the baseline, else the first with trajectories), one column per
    family. Intervals without braking authority (external force >= 0) are shaded."""
    kept = [r for r in rows if r.get("trajectory") and r["replicate"] == replicate]
    if condition is None:
        base = [r for r in kept if r.get("is_baseline")]
        condition = (base or kept or [{}])[0].get("condition")
    kept = [r for r in kept if r["condition"] == condition]
    if not kept:
        raise ValueError("the dataset holds no trajectories for this condition; set "
                         "execution.trajectories in the specification")
    settings = (spec.get("metrics") or {})
    with ieee_style():
        families = _named(kept, "family", spec)
        fig, axes = figure(3, len(families), width, height=4.6, sharex=True, sharey="row")
        for col, family in enumerate(families):
            axes[0, col].set_title(f"{family}, {condition}")
            axes[0, col].axhline(0.0, **REFERENCE)
            drawn = False
            for i, controller in enumerate(_named(kept, "controller", spec)):
                run = next((r for r in kept if r["family"] == family
                            and r["controller"] == controller), None)
                if run is None:
                    continue
                with np.load(Path(folder) / run["trajectory"]) as data:
                    t, e = data["t"], 1e3 * (data["p_ref"] - data["p"])
                    F, F_d = data["F_applied"], data["F_dist"]
                ls = line_style(controller, i)
                axes[0, col].plot(t, e, **ls)
                axes[1, col].step(t[:-1], 1e3 * F, where="post", **{**ls, "label": None})
                if not drawn:
                    axes[2, col].step(t[:-1], 1e3 * F_d, where="post", color="0.2",
                                      linewidth=0.8)
                    lost = F_d >= 0.0
                    if lost.any():
                        edges = np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0]))
                        for a, b in zip(edges[::2], edges[1::2]):
                            axes[2, col].axvspan(t[a], t[min(b, t.size - 1)], **BAND)
                    drawn = True
            axes[2, col].set_xlabel("Time (s)")
            if t_max:
                axes[2, col].set_xlim(0.0, t_max)
        tolerance = settings.get("position_tolerance_m")
        if tolerance:
            for ax in axes[0]:
                ax.axhspan(-1e3 * tolerance, 1e3 * tolerance, zorder=0, **BAND)
        axes[0, 0].set_ylabel("Position error (mm)")
        axes[1, 0].set_ylabel("Applied thrust (mN)")
        axes[2, 0].set_ylabel("External force (mN)")
        _legend(fig, axes[0, 0])
    return fig


# --- figures of a specification -----------------------------------------------------------

def _derived(rows):
    """Columns computed from stored ones for plotting."""
    for row in rows:
        lost = [stats.number(row.get(k)) for k in ("time_no_braking_s", "time_no_forward_s")]
        duration = stats.number(row.get("duration_s"))
        row["authority_lost_fraction"] = float(np.nansum(lost)) / duration \
            if duration > 0 and np.any(np.isfinite(lost)) else math.nan
    return rows


def draw(dataset, entry):
    """The figure of one `plots` entry."""
    entry = dict(entry)
    kind = entry.pop("type")
    entry.pop("name", None)
    spec = dataset["spec"]
    rows = _derived(_select(dataset["rows"], entry.pop("where", None)))
    label = {k: entry.pop(k) for k in ("label", "scale") if k in entry}
    check_columns(rows, kind, entry)
    if kind == "sensitivity":
        return plot_sensitivity(rows, spec, entry=label, **entry)
    if kind == "success":
        return plot_success(rows, spec, **entry)
    if kind == "saturation":
        return plot_saturation(rows, spec, **entry)
    if kind in ("heatmap", "success_map"):
        return plot_heatmap(rows, spec, entry=label, **entry)
    if kind == "frequency_response":
        return plot_frequency_response(rows, spec, **entry)
    if kind == "families":
        return plot_families(rows, spec, entry=label, **entry)
    if kind == "distribution":
        return plot_distribution(rows, spec, entry=label, **entry)
    if kind == "paired":
        return plot_paired(rows, spec, entry=label, **entry)
    if kind == "tradeoff":
        return plot_tradeoff(rows, spec, latency=dataset["latency"], entry=label, **entry)
    if kind == "timeseries":
        return plot_timeseries(rows, {**spec, "metrics": _metric_settings(dataset)},
                               dataset["folder"], **entry)
    raise ValueError(f"unknown plot type {kind!r}")


def _metric_settings(dataset):
    conditions = dataset.get("conditions") or []
    return (conditions[0]["scenario"].get("metrics") or {}) if conditions else {}


def make_figures(folder, formats=("pdf", "png"), dataset=None):
    """Draw every figure of the dataset's specification into <folder>/figures. Returns
    the written paths."""
    from .runner import load_dataset

    dataset = dataset or load_dataset(folder)
    paths = []
    for i, entry in enumerate(dataset["spec"].get("plots") or []):
        name = entry.get("name") or "_".join(
            str(entry[k]) for k in ("type", "y", "z", "rate", "x") if k in entry)
        paths += save(draw(dataset, entry), Path(dataset["folder"]) / "figures" / name,
                      formats)
    return paths
