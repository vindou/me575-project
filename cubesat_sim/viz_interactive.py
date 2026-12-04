"""Interactive Plotly figures for exploring results (notebooks). The report figures are
made by viz.py; both use the same controller colors and take SimResult objects."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .viz import STYLE, FALLBACK_COLORS

DASH = {"-": "solid", "--": "dash", "-.": "dashdot", ":": "dot"}
MAX_POINTS = 20000


def _line(name, index):
    s = STYLE.get(name)
    if s is None:
        return str(name), dict(color=FALLBACK_COLORS[index % len(FALLBACK_COLORS)], width=1.6)
    return s["label"], dict(color=s["color"], dash=DASH[s["linestyle"]], width=1.8)


def time_series(results, settings=None, height=950):
    """Linked position, error, velocity, thrust (requested: thin, applied: thick) and duty
    cycle of one or several runs. results: {name: SimResult}."""
    titles = ("Position p [m]", "Error p_ref - p [m]", "Velocity v [mm/s]",
              "Thrust [mN] (thin: requested, thick: applied)", "Duty cycle D")
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.045,
                        subplot_titles=titles)
    for i, (name, r) in enumerate(results.items()):
        label, line = _line(name, i)
        stride = max(1, len(r["t"]) // MAX_POINTS)
        t, ti = r["t"][::stride], r["t"][:-1][::stride]

        def add(row, x, y, show=False, **kw):
            fig.add_trace(go.Scatter(x=x, y=y[::stride], name=label, legendgroup=label,
                                     showlegend=show, mode="lines", **kw), row=row, col=1)

        add(1, t, r["p"], show=True, line=line)
        add(2, t, r["p_ref"] - r["p"], line=line)
        add(3, t, 1e3 * r["v"], line=line)
        add(4, ti, 1e3 * r["u_cmd"], line=dict(color=line["color"], width=0.7, shape="hv"),
            opacity=0.5)
        add(4, ti, 1e3 * r["F_applied"], line=dict(color=line["color"], width=1.8, shape="hv"))
        add(5, ti, r["duty"], line={**line, "shape": "hv"})
    first = next(iter(results.values()))
    p_ref = float(first["p_ref"][0])
    limit = dict(color="rgba(0,0,0,0.5)", dash="dash", width=1)
    fig.add_hline(y=p_ref, row=1, col=1, line=limit)
    fig.add_hline(y=0.0, row=2, col=1, line=limit)
    if settings:
        tol = settings["position_tolerance_m"]
        fig.add_hrect(y0=p_ref - tol, y1=p_ref + tol, row=1, col=1, line_width=0,
                      fillcolor="rgba(0,0,0,0.08)")
        fig.add_hrect(y0=-tol, y1=tol, row=2, col=1, line_width=0, fillcolor="rgba(0,0,0,0.08)")
        tol_v = 1e3 * settings["velocity_tolerance_m_s"]
        fig.add_hrect(y0=-tol_v, y1=tol_v, row=3, col=1, line_width=0,
                      fillcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(range=[-0.05, 1.05], row=5, col=1)
    fig.update_xaxes(title_text="Time [s]", row=5, col=1)
    fig.update_layout(height=height, template="plotly_white", hovermode="x unified",
                      margin=dict(l=60, r=20, t=40, b=40))
    return fig


def metrics_rows(metrics):
    """Table rows (one per controller) of the main metrics, for a notebook table."""
    def fmt(value, scale=1.0, digits=3):
        return "n/a" if value is None or not np.isfinite(value) else round(value * scale, digits)

    return [{
        "controller": STYLE.get(name, {}).get("label", name),
        "settling time [s]": fmt(m["settling_time_s"], 1, 2),
        "overshoot [%]": fmt(m["overshoot_fraction"], 100, 2),
        "SS RMS error [mm]": fmt(m["ss_rms_error_m"], 1e3),
        "SS mean error [mm]": fmt(m["ss_mean_error_m"], 1e3),
        "SS RMS velocity [mm/s]": fmt(m["ss_rms_velocity_m_s"], 1e3, 4),
        "rise time [s]": fmt(m["rise_time_s"], 1, 2),
        "IAE [m s]": fmt(m["iae_m_s"], 1, 2),
        "peak speed [mm/s]": fmt(m["peak_speed_m_s"], 1e3, 2),
        "impulse [N s]": fmt(m["impulse_N_s"]),
        "thrust variation [N]": fmt(m["control_variation_N"]),
        "time at D=1 [s]": fmt(m["time_sat_upper_s"], 1, 2),
        "time at D=0 [s]": fmt(m["time_sat_lower_s"], 1, 2),
        "updates": m["controller_evaluations"],
    } for name, m in metrics.items()]


# --- experiment datasets (runner.load_dataset) ----------------------------------------------

def experiment_curves(rows, x, y, scale=1.0, log_x=False, log_y=False, height=480):
    """Metric y against column x of an experiment dataset: one panel per design family,
    one mean curve per controller, every run as a point (hover shows the run id). Failed
    runs and undefined values are left out; their number is in the title."""
    from . import stats

    families = list(dict.fromkeys(row["family"] for row in rows))
    controllers = list(dict.fromkeys(row["controller"] for row in rows))
    fig = make_subplots(rows=1, cols=max(1, len(families)), shared_yaxes=True,
                        subplot_titles=[str(f) for f in families])
    left_out = 0
    for col, family in enumerate(families, start=1):
        for i, controller in enumerate(controllers):
            mine = [r for r in rows if r["family"] == family and r["controller"] == controller]
            points = [(r[x], scale * stats.number(r.get(y)), r["run_id"]) for r in mine
                      if not stats.is_failed(r) and r.get(x) is not None
                      and np.isfinite(stats.number(r.get(y)))]
            left_out += len(mine) - len(points)
            if not points:
                continue
            label, line = _line(controller, i)
            numeric = all(isinstance(p[0], (int, float)) and not isinstance(p[0], bool)
                          for p in points)
            levels = sorted({p[0] for p in points}, key=float if numeric else str)
            means = [float(np.mean([p[1] for p in points if p[0] == level]))
                     for level in levels]
            fig.add_trace(go.Scatter(
                x=levels, y=means, mode="lines+markers", name=label,
                legendgroup=controller, showlegend=col == 1,
                line=line),
                row=1, col=col)
            fig.add_trace(go.Scatter(
                x=[p[0] for p in points], y=[p[1] for p in points], mode="markers",
                text=[p[2] for p in points], hovertemplate="%{text}<br>%{y:.4g}<extra></extra>",
                marker=dict(color=line["color"], size=4, opacity=0.45),
                legendgroup=controller, showlegend=False), row=1, col=col)
        fig.update_xaxes(title_text=x, type="log" if log_x else "linear", row=1, col=col)
    fig.update_yaxes(title_text=y, type="log" if log_y else "linear", row=1, col=1)
    fig.update_layout(height=height, template="plotly_white", margin=dict(t=60),
                      title=f"{left_out} failed or undefined run(s) not shown"
                      if left_out else None)
    return fig
