"""Figures and animation of runs of the integrated model.

maneuver_figure  static time histories of one or more runs (IEEE style of viz.py)
animation        the recovered 3D attitude animation (cubesat_sim/attitude/viz.py) for an
                 integrated run: body box, body axes, the four wheels colored by stored
                 momentum, and a trail of the body z axis, which is the thrust axis
"""
from types import SimpleNamespace

import numpy as np

from .. import viz
from .sensors import ARCSEC, DEG

FAMILY_LINESTYLE = {"nominal": "-", "ensemble": (0, (4, 1.5))}


def maneuver_figure(runs, settings, plant, t_max=None, width="double", columns=None):
    """Time histories of several runs.

    runs     : list of {"controller", "family", "arrays"}; arrays as stored by the
               experiment runner (t, att_err_rad, p, p_ref, F_applied, h, lat_speed, w).
    settings : metric settings (tolerances drawn as bands or lines).
    plant    : {"h_max", "F_max"} of the true plant.
    columns  : list of family labels, one column of panels each (default: those present).

    Rows: attitude error (log), axial position, thrust, largest wheel momentum, lateral
    speed.
    """
    columns = columns or [f for f in FAMILY_LINESTYLE if any(r["family"] == f for r in runs)]
    with viz.ieee_style():
        fig, axes = viz.figure(5, len(columns), width=width, height=6.4, sharex=True)
        for col, family in enumerate(columns):
            ax = axes[:, col]
            for run in (r for r in runs if r["family"] == family):
                a, s = run["arrays"], viz.line_style(run["controller"])
                s["linewidth"] = 1.0
                t = np.asarray(a["t"])
                n = min(len(t) - 1, len(np.asarray(a["F_applied"])))
                ax[0].semilogy(t, np.maximum(np.asarray(a["att_err_rad"]) / ARCSEC, 1e-2), **s)
                ax[1].plot(t, a["p"], **s)
                ax[2].plot(t[:n], 1e3 * np.asarray(a["F_applied"])[:n], **s)
                ax[3].plot(t, np.abs(np.asarray(a["h"])).max(axis=1) / plant["h_max"], **s)
                ax[4].plot(t, 1e3 * np.asarray(a["lat_speed"]), **s)
            ax[0].axhline(settings["attitude_tolerance_arcsec"], **viz.REFERENCE)
            p_ref = float(np.asarray(runs[0]["arrays"]["p_ref"]).ravel()[-1])
            ax[1].axhspan(p_ref - settings["position_tolerance_m"],
                          p_ref + settings["position_tolerance_m"], **viz.BAND)
            ax[3].axhline(settings["wheel_momentum_warning_frac"], **viz.REFERENCE)
            ax[4].axhline(1.0, **viz.REFERENCE)
            ax[0].set_title(f"{family} designs")
            ax[4].set_xlabel("Time [s]")
            if t_max:
                ax[4].set_xlim(0.0, t_max)
        labels = ["Attitude error [arcsec]", "Axial position [m]", "Thrust [mN]",
                  r"Largest $|h_i|/h_{\max}$", "Lateral speed [mm/s]"]
        for row, label in enumerate(labels):
            axes[row, 0].set_ylabel(label)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncol=4)
    return fig


def animation(arrays, plant, q_ref=None, body_size_m=(0.1, 0.2, 0.3), **options):
    """Plotly 3D animation of an integrated run (see the module docstring).

    arrays : arrays of a SimResult or a stored trajectory (t, q, w, h).
    plant  : SpacecraftParams of the run.
    q_ref  : reference attitude, drawn as dotted axes.
    """
    from ..attitude import viz as attitude_viz
    cfg = SimpleNamespace(
        visualization={"body_size_m": tuple(body_size_m), "playback_speed": 10.0,
                       "wheel_cluster_center_m": (0.0, 0.0, -0.08), **options},
        requirements={"wheel_momentum_warning_frac": 0.8},
        wheels=SimpleNamespace(h_max=float(plant.h_max), A=np.asarray(plant.A)))
    res = {k: np.asarray(arrays[k]) for k in ("t", "q", "w", "h")}
    return attitude_viz.attitude_animation(res, cfg, q_target=q_ref)
