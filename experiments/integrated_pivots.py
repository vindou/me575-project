"""Compact level-by-design tables of the integrated experiments.

Reads the ``runs.csv`` of every experiment under ``results/integrated/phase3*/`` and
writes ``results/integrated/report/pivots.md``: one table per experiment and metric,
one row per level, one column per frozen design. Each cell holds the worst outcome
among the runs of the cell (a letter) and the median of the metric.

The long-format tables ``results/integrated/report/tables/levels_*.md`` written by
``integrated_report.py`` hold the same information; this layout is the one quoted in
``docs/recovery_results.md``.

Usage:  python experiments/integrated_pivots.py
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "integrated"
DESIGNS = [(c, f) for c in ("pid", "lqr", "mpc", "mppi") for f in ("nominal", "ensemble")]
HEAD = ["PID nom", "PID ens", "LQR nom", "LQR ens", "MPC nom", "MPC ens", "MPPI nom", "MPPI ens"]
ORDER = ["invalid", "unbounded", "bounded", "settled", "objectives_met"]
LETTER = {"invalid": "X", "unbounded": "U", "bounded": "b", "settled": "S", "objectives_met": "M"}

POS = ("ss_rms_error_m", 1e3, "steady-state position error RMS [mm]")
ATT = ("ss_rms_att_error_arcsec", 1.0, "steady-state attitude error RMS [arcsec]")
OVS = ("overshoot_fraction", 100.0, "overshoot [% of the step]")
SET = ("settling_time_s", 1.0, "settling time [s] (median of the runs that settled)")
LAT = ("final_lateral_speed_m_s", 1e3, "final lateral speed [mm/s]")
RATE = ("peak_rate_deg_s", 1.0, "peak body rate [deg/s]")
MOM = ("peak_wheel_momentum_frac", 1.0, "peak wheel momentum / h_max")
TLIM = ("time_wheel_at_limit_s", 1.0, "time with a wheel at its momentum limit [s]")

# experiment -> (factor columns, baseline level for one-at-a-time designs or None, metrics)
EXPERIMENTS = {
    "phase3a/A1_force": (["x_force"], None, [POS, OVS, SET]),
    "phase3a/A2_torque": (["x_torque"], None, [ATT, POS, MOM]),
    "phase3a/A3_force_torque": (["x_force", "x_torque"], None, [POS, ATT]),
    "phase3a/A4_sinusoid_torque": (["x_frequency"], None, [ATT]),
    "phase3a/F_long": (["x_torque"], None, [ATT, TLIM]),
    "phase3a/D_plant": (
        ["x_mass", "x_inertia", "x_inertia_rotation", "x_thrust", "x_wheels", "x_offset"],
        ("11.0", "1.0", "0", "1.0", "1.0", "0"),
        [POS, ATT, RATE],
    ),
    "phase3b/G_sensor_noise": (
        ["x_attitude", "x_rate", "x_position", "x_velocity"],
        ("0.0", "0.0", "0.0", "0.0"),
        [ATT, POS],
    ),
    "phase3b/H_combined_noise": (["x_noise"], None, [ATT, POS]),
    "phase3b/J_generalization": (
        ["x_angle", "x_step", "x_rate", "x_momentum"],
        ("20.0", "1.0", "1", "1"),
        [SET, OVS, LAT],
    ),
    "phase3c/O_update_interval": (["x_scenario", "x_update_interval"], None, [POS, ATT]),
    "phase3c/P_mpc_horizon": (["x_scenario", "x_horizon"], None, [POS, ATT]),
    "phase3c/Q_mpc_iterations": (["x_scenario", "x_iterations"], None, [POS, ATT]),
    "phase3c/R_mppi_samples": (["x_scenario", "x_samples"], None, [POS, ATT]),
    "phase3c/S_mppi_iterations": (["x_scenario", "x_iterations"], None, [POS, ATT]),
    "phase3c/T_mppi_horizon": (["x_scenario", "x_horizon"], None, [POS, ATT]),
}


def number(text: str) -> float:
    try:
        return float(text.replace("mm", ""))
    except ValueError:
        return float("nan")


def sort_key(level: tuple[str, ...]) -> tuple:
    return tuple((0, number(x)) if math.isfinite(number(x)) else (1, x) for x in level)


def label(level: tuple[str, ...], columns: list[str], baseline: tuple[str, ...] | None) -> tuple:
    """Row label and ordering key of one level."""
    names = [c[2:] for c in columns]
    if baseline is None:
        return " / ".join(level), sort_key(level)
    changed = [i for i, (a, b) in enumerate(zip(level, baseline)) if a != b]
    if not changed:
        return "baseline", (-1, 0.0)
    i = changed[0]
    return f"{names[i]} = {level[i]}", (i, number(level[i]))


def cell(runs: list[dict], metric: str, scale: float) -> str:
    if not runs:
        return "–"
    worst = min(runs, key=lambda r: ORDER.index(r["outcome"]))["outcome"]
    values = [scale * number(r[metric]) for r in runs]
    values = [v for v in values if math.isfinite(v)]
    return LETTER[worst] + " " + (f"{statistics.median(values):.3g}" if values else "–")


def tables(name: str) -> list[str]:
    columns, baseline, metrics = EXPERIMENTS[name]
    with open(ROOT / name / "runs.csv", newline="") as handle:
        runs = list(csv.DictReader(handle))
    levels = {tuple(r[c] for c in columns) for r in runs}
    labelled = sorted((label(lv, columns, baseline) + (lv,) for lv in levels), key=lambda t: t[1])
    out = [f"## {name}", "", f"{len(runs)} runs. Factors: " + ", ".join(c[2:] for c in columns) + ".", ""]
    for metric, scale, title in metrics:
        active = [
            d for d in DESIGNS if any(r["controller"] == d[0] and r["family"] == d[1] for r in runs)
        ]
        head = [HEAD[DESIGNS.index(d)] for d in active]
        out += [f"**{title}**", "", "| level | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        for text, _, level in labelled:
            cells = [
                cell(
                    [
                        r
                        for r in runs
                        if r["controller"] == c
                        and r["family"] == f
                        and tuple(r[x] for x in columns) == level
                    ],
                    metric,
                    scale,
                )
                for c, f in active
            ]
            out.append(f"| {text} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def main() -> None:
    lines = [
        "# Level-by-design tables of the integrated experiments",
        "",
        "Generated by `experiments/integrated_pivots.py` from the `runs.csv` files under "
        "`results/integrated/`. Numerical simulation results only.",
        "",
        "Each cell: the worst outcome among the runs of the cell, then the median of the metric. "
        "M = objectives met, S = settled, b = bounded but not settled, U = valid but not bounded, "
        "X = invalid. Units of the factors: force N, torque N·m, frequency Hz, mass kg, "
        "rotation deg, attitude noise arcsec, rate noise deg/s, position noise m, velocity "
        "noise m/s, angle deg, step m, update interval and horizon s; other factors are "
        "multipliers of the nominal value.",
        "",
    ]
    for name in EXPERIMENTS:
        lines += tables(name)
    target = ROOT / "report" / "pivots.md"
    target.write_text("\n".join(lines) + "\n")
    print(f"written {target.relative_to(ROOT.parents[1])}")


if __name__ == "__main__":
    main()
