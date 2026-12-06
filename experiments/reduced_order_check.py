"""Reduced-order check: the integrated closed loop reproduces the translational-only
results when the attitude starts aligned and at rest.

Usage:
    python experiments/reduced_order_check.py

For the PID and LQR designs of the translational-only study (config/control/matched.yaml
and ensemble_matched.yaml) the same axial gains are placed in the integrated PID and LQR
controllers (any attitude gains; the attitude never leaves the reference) and the
integrated plant is simulated on config/integrated/scenarios/nominal_translation.yaml.
The axial trajectory is compared with
  (a) the 1D model simulated now with the same gains, and
  (b) the metrics stored by the translational-only study (results/nominal_matched/).

MPC and MPPI are not part of this check: the integrated versions are different
controllers (five actuators, another cost), so there is nothing to reproduce.

Writes results/integrated/reduced_order_check.json and .md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cubesat_sim  # noqa: E402,F401
from cubesat_sim.config import load_controllers, load_scenario  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.metrics import result_metrics  # noqa: E402
from cubesat_sim.sim import simulate  # noqa: E402

OUT = ROOT / "results" / "integrated"
FAMILIES = {"nominal": "config/control/matched.yaml",
            "ensemble": "config/control/ensemble_matched.yaml"}
ATTITUDE = {"pid": {"att_wn_rad_s": 0.2, "att_zeta": 1.0, "att_integral_rad_s": 0.02,
                    "max_rate_deg_s": 0.5},
            "lqr": {"att_Q": 0.1, "att_R": 100.0, "max_rate_deg_s": 0.5}}
KEYS = ("settling_time_s", "overshoot_fraction", "ss_rms_error_m", "ss_mean_error_m",
        "iae_m_s", "impulse_N_s")


def main():
    one = load_scenario(ROOT / "config/scenarios/nominal_matched.yaml")
    full = load_scenario(ROOT / "config/integrated/scenarios/nominal_translation.yaml")
    stored = json.loads((ROOT / "results/nominal_matched/metrics.json").read_text())["metrics"]
    report, lines = {}, [
        "# Reduced-order check (experiments/reduced_order_check.py)", "",
        "The integrated closed loop with the axial gains of the translational-only study, "
        "started aligned and at rest, against the 1D model with the same gains. Numerical "
        "simulation.", "",
        "| design | max abs position difference [m] | max abs thrust difference [N] | "
        "largest attitude error in the integrated run [arcsec] | settling time 1D / "
        "integrated / stored [s] | SS RMS error 1D / integrated / stored [mm] |",
        "|---|---|---|---|---|---|"]
    for family, path in FAMILIES.items():
        settings = load_controllers(ROOT / path)
        for name in ("pid", "lqr"):
            r1 = simulate(one, build_controller(name, one.nominal_plant, one.reference,
                                                settings[name], seed=0))
            both = {**settings[name], **ATTITUDE[name], "thrust_gate_deg": 5.0}
            r2 = simulate(full, build_controller(name, full.nominal_plant, full.reference,
                                                 both, seed=0))
            a1, a2 = r1.arrays, r2.arrays
            m1, m2 = result_metrics(r1), result_metrics(r2)
            entry = {
                "max_abs_position_difference_m": float(np.abs(a1["p"] - a2["p"]).max()),
                "max_abs_thrust_difference_N": float(np.abs(a1["F_applied"]
                                                            - a2["F_applied"]).max()),
                "max_attitude_error_arcsec": float(np.degrees(a2["att_err_rad"].max()) * 3600),
                "metrics_1d": {k: float(m1[k]) for k in KEYS},
                "metrics_integrated": {k: float(m2[k]) for k in KEYS}}
            if family == "nominal" and name in stored:
                entry["metrics_stored"] = {k: stored[name].get(k) for k in KEYS}
            report[f"{family}/{name}"] = entry
            s = entry.get("metrics_stored") or {}
            fmt = lambda x, scale=1.0: "–" if x is None else f"{scale * x:.4g}"
            lines.append(
                f"| {name.upper()} ({family}) | {entry['max_abs_position_difference_m']:.2e} | "
                f"{entry['max_abs_thrust_difference_N']:.2e} | "
                f"{entry['max_attitude_error_arcsec']:.2e} | "
                f"{fmt(m1['settling_time_s'])} / {fmt(m2['settling_time_s'])} / "
                f"{fmt(s.get('settling_time_s'))} | {fmt(m1['ss_rms_error_m'], 1e3)} / "
                f"{fmt(m2['ss_rms_error_m'], 1e3)} / {fmt(s.get('ss_rms_error_m'), 1e3)} |")
    (OUT / "reduced_order_check.json").write_text(json.dumps(report, indent=1) + "\n")
    (OUT / "reduced_order_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
