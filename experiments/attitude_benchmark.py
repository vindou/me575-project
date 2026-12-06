"""Recovered attitude-only benchmark: the Navabi and Hosseini maneuver with the restored
attitude model and Albert's feedback-linearization LQR.

Usage:
    python experiments/attitude_benchmark.py

Case (config/attitude/navabi_benchmark.yaml, the paper's Section VI as recorded in that
file): 60 kg spacecraft, J = diag(4, 4, 3) kg m^2, four-wheel pyramid, wheels at rest, no
torque or momentum limit, target Euler angles [10, -30, 40] deg, 60 s, continuous-time
law evaluated at every 0.01 s integration step.

Writes results/attitude_benchmark/navabi.json (gains, response measures, checks) and
results/attitude_benchmark/figures/navabi_response.{pdf,png}. This is a reproduction of
the benchmark case with this project's code. The response measures are this project's
numbers; no curve of the paper was digitized, so agreement with the paper's figures is
not claimed beyond the gains.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cubesat_sim.attitude import load_config, run  # noqa: E402
from cubesat_sim.attitude.controller import lqr_double_integrator  # noqa: E402
from cubesat_sim.attitude.runner import build_command  # noqa: E402

OUT = ROOT / "results" / "attitude_benchmark"
PLANT = ROOT / "config/attitude/navabi_benchmark.yaml"
CONTROL = ROOT / "config/attitude/control/navabi_benchmark.yaml"


def angle_deg(q, q_target):
    return np.degrees(2.0 * np.arccos(np.clip(np.abs(q @ q_target), 0.0, 1.0)))


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    cfg = load_config(PLANT)
    report = {"plant": PLANT.relative_to(ROOT).as_posix(),
              "control": CONTROL.relative_to(ROOT).as_posix(), "controllers": {}}
    K1, K2, _, _ = lqr_double_integrator(0.1, 100.0)
    report["lqr_gains"] = {"K1": float(K1[0, 0]), "K2": float(K2[0, 0]),
                           "paper_K1": 0.0316, "paper_K2": 0.2535,
                           "match_to_4_decimals": bool(abs(K1[0, 0] - 0.0316) < 5e-5
                                                       and abs(K2[0, 0] - 0.2535) < 5e-5)}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), constrained_layout=True)
    for name, style in (("fl_lqr", "-"), ("pd", "--")):
        command, q_target, _ = build_command(cfg, name, CONTROL)
        res = {k: np.asarray(v) for k, v in run(cfg, command=command).items()}
        t, q = res["t"], res["q"]
        q_target = np.asarray(q_target)
        err = angle_deg(q, q_target)
        inside = err <= 0.02 * err[0]
        settle = None
        if inside[-1]:
            last_out = np.nonzero(~inside)[0]
            settle = float(t[last_out[-1] + 1]) if last_out.size else 0.0
        drift = float(np.linalg.norm(res["H_inertial"] - res["H_inertial"][0], axis=1).max())
        report["controllers"][name] = {
            "initial_error_deg": float(err[0]), "final_error_deg": float(err[-1]),
            "settling_time_2pct_s": settle,
            "peak_rate_deg_s": float(np.degrees(np.linalg.norm(res["w"], axis=1).max())),
            "peak_wheel_torque_Nm": float(np.abs(res["u"]).max()) if "u" in res else None,
            "peak_wheel_momentum_Nms": float(np.abs(res["h"]).max()),
            "angular_momentum_drift_Nms": drift}
        label = {"fl_lqr": "FL-LQR", "pd": "PD"}[name]
        axes[0].plot(t, err, style, label=label)
        for i in range(3):
            axes[1].plot(t, q[:, i], style, color=f"C{i}",
                         label=f"$q_{i + 1}$ {label}")
        axes[2].plot(t, np.degrees(np.linalg.norm(res["w"], axis=1)), style, label=label)
    for i in range(3):
        axes[1].axhline(q_target[i], color=f"C{i}", lw=0.5, alpha=0.5)
    axes[0].set(xlabel="Time [s]", ylabel="Attitude error [deg]")
    axes[1].set(xlabel="Time [s]", ylabel="Quaternion vector part")
    axes[2].set(xlabel="Time [s]", ylabel="Body rate [deg/s]")
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, fontsize=6, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"navabi_response.{ext}", dpi=200)
    (OUT / "navabi.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
