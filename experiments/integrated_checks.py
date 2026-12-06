"""Explanatory checks of the integrated study: short simulations that test one explanation
each. They use the frozen designs and change nothing.

    python experiments/integrated_checks.py

Output: results/integrated/analysis/checks.json and checks.md.

1. Axial loop beyond its sampled-data limit. The linear analysis
   (experiments/integrated_analysis.py) gives a largest stable update interval for the
   axial PID loop. Simulated at intervals on both sides of it, the PID designs show what
   the instability becomes in the real loop: the thrust cannot go below zero, so the
   growing oscillation turns into a bounded thrust limit cycle.
2. Push-back during the slew. With the thruster gated off, the external force moves the
   spacecraft backwards by F_d t^2 / (2 m). Compared with the simulated lowest position of
   the PID and LQR designs in the nominal and the off-axis maneuvers.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim.config import scenario_from_dict  # noqa: E402
from cubesat_sim.integrated.sim import simulate  # noqa: E402

OUT = ROOT / "results" / "integrated" / "analysis"
FAMILIES = ("nominal", "ensemble")


def scenario(path, family, duration=None):
    raw = yaml.safe_load((ROOT / path).read_text())
    raw["controllers"] = f"config/integrated/control/{family}.yaml"
    if duration:
        raw["simulation"]["duration_s"] = duration
    return scenario_from_dict(copy.deepcopy(raw), base_dir=ROOT, name=Path(path).stem)


def limit_cycle():
    analysis = json.loads((OUT / "analysis.json").read_text())
    rows = []
    for family in FAMILIES:
        limit = analysis["designs"][f"{family}/pid"]["axial_max_update_interval_s"]
        for T in (0.5, 1.0, 2.0):
            s = scenario("config/integrated/scenarios/nominal_combined.yaml", family, 400.0)
            a = simulate(s, s.controller("pid", update_interval_s=T)).arrays
            n = int(round(60.0 / s.dt))
            F, p = np.asarray(a["F_applied"])[-n:], np.asarray(a["p"])[-n:]
            att = float(np.degrees(np.asarray(a["att_err_rad"])[-n:].max()))
            rows.append({"family": family, "update_interval_s": T,
                         "linear_axial_limit_s": limit, "beyond_axial_limit": bool(T > limit),
                         "thrust_min_mN": float(1e3 * F.min()), "thrust_max_mN": float(1e3 * F.max()),
                         "fraction_thrust_off": float(np.mean(F <= 0.0)),
                         "position_peak_to_peak_mm": float(1e3 * (p.max() - p.min())),
                         "mean_error_mm": float(1e3 * (s.reference.position - p.mean())),
                         "max_attitude_error_deg_last_60_s": att})
    return rows


def pushback():
    rows = []
    for path in ("config/integrated/scenarios/nominal_combined.yaml",
                 "config/integrated/scenarios/off_axis.yaml"):
        for family in FAMILIES:
            for name in ("pid", "lqr"):
                s = scenario(path, family)
                a = simulate(s, s.controller(name)).arrays
                t, F, p = (np.asarray(a[k]) for k in ("t", "F_applied", "p"))
                t = t[:len(F)]
                first = float(t[np.argmax(F > 0.0)])
                force = float(np.asarray(a["F_ext"]).reshape(len(F), -1)[0] @ np.asarray(s.reference.axis))
                rows.append({"scenario": Path(path).stem, "family": family, "controller": name,
                             "first_thrust_s": first,
                             "predicted_position_at_first_thrust_m":
                                 float(0.5 * force / float(s.true_plant.mass) * first ** 2),
                             "simulated_position_at_first_thrust_m": float(p[np.argmax(F > 0.0)]),
                             "simulated_lowest_position_m": float(p.min()),
                             "simulated_highest_position_m": float(p.max())})
    return rows


def table(rows):
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v)
                                       for v in r.values()) + " |")
    return lines


def main():
    out = {"limit_cycle": limit_cycle(), "pushback": pushback()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = ["# Explanatory checks (experiments/integrated_checks.py)", "",
             "Short simulations with the frozen designs. Numerical results only.", "",
             "## 1. PID axial loop on both sides of its linear sampled-data limit", "",
             "Nominal combined maneuver, 400 s, last 60 s.", "", *table(out["limit_cycle"]), "",
             "## 2. Push-back while the thruster waits for alignment", "",
             "Prediction: F_d t^2 / (2 m) at the time of the first thrust.", "",
             *table(out["pushback"])]
    (OUT / "checks.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
