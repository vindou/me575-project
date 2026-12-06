"""Supporting mathematical analysis of the integrated model and of the frozen PID and LQR
designs: actuator structure, local controllability, sampled-data stability of the
linearized loops, and tolerance to plant mismatch.

Usage:
    python experiments/integrated_analysis.py

Writes results/integrated/analysis/analysis.json and analysis.md.

Everything here is a LOCAL, LINEAR statement about the nominal model at an aligned rest
state (or a stated variation of it). It says nothing about large slews, saturation, the
thrust gate, the one-sided thruster or noise, and it is not a proof of stability of the
simulated closed loop. MPC and MPPI are not analysed: their feedback is the solution of
an optimization and has no fixed gain.
"""
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cubesat_sim  # noqa: E402,F401
from cubesat_sim.config import load_scenario  # noqa: E402
from cubesat_sim.controllers import build_controller  # noqa: E402
from cubesat_sim.integrated import plant as pl  # noqa: E402

OUT = ROOT / "results" / "integrated" / "analysis"
SCENARIO = "config/integrated/scenarios/nominal_combined.yaml"
DESIGNS = {"nominal": "config/integrated/control/nominal.yaml",
           "ensemble": "config/integrated/control/ensemble.yaml"}
DEG = math.pi / 180.0


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)


def zoh(A, B, T):
    """Exact discretization of x_dot = A x + B u with u held for T."""
    n, m = B.shape
    M = expm(np.block([[A, B], [np.zeros((m, n + m))]]) * T)
    return M[:n, :n], M[:n, n:]


def ctrb_rank(A, B):
    n = A.shape[0]
    blocks, P = [B], B
    for _ in range(n - 1):
        P = A @ P
        blocks.append(P)
    C = np.hstack(blocks)
    scale = np.abs(C).max(axis=1, keepdims=True)        # row scaling: units differ widely
    return int(np.linalg.matrix_rank(C / np.where(scale > 0, scale, 1.0), tol=1e-9))


def full_linearization(plant, F0):
    """Aligned rest state with constant thrust F0; x = [dr, dv, theta, w] (12), inputs
    [body torque (3), dF]. Thrust direction R_ref (b + theta x b)."""
    m, b = float(plant.mass), np.asarray(plant.thrust_axis, dtype=float)
    Jinv = np.linalg.inv(np.asarray(plant.J, dtype=float))
    A = np.zeros((12, 12))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 6:9] = -(F0 / m) * skew(b)            # theta x b = -[b]x theta
    A[6:9, 9:12] = np.eye(3)
    B = np.zeros((12, 4))
    B[9:12, 0:3] = Jinv
    B[3:6, 3] = b / m
    return A, B


def structure(plant):
    A = np.asarray(plant.A, dtype=float)
    alloc = pl.allocation(plant.A)
    auth = pl.torque_authority(plant)
    cap = pl.momentum_capacity(plant)
    out = {"rank_A": int(np.linalg.matrix_rank(A)),
           "A_AT": (A @ A.T).tolist(),
           "null_vector": np.asarray(alloc["null"]).tolist(),
           "torque_authority": json.loads(json.dumps(auth, default=float)),
           "momentum_capacity": json.loads(json.dumps(cap, default=float))}
    ranks = {}
    for F0 in (0.0, 0.01):
        Ac, Bc = full_linearization(plant, F0)
        ranks[f"F0={F0}"] = {"states": 12, "rank": ctrb_rank(Ac, Bc)}
    Aa, Ba = pl.attitude_linearization(plant)
    out["controllability"] = {"attitude_only": {"states": 6, "rank": ctrb_rank(Aa, Ba)},
                              "integrated": ranks}
    for tau in (1e-6, 2e-6, 1e-5):
        t = pl.saturation_time(plant, np.array([tau, 0.0, 0.0]))
        out.setdefault("saturation_time_s", {})[f"{tau:g} N m about body x"] = float(t)
    return out


def attitude_loop(plant_true, J_nom, gains, T, h0=None, eta=1.0, cancel_gyro=False):
    """Sampled closed loop of the linearized 3-axis attitude dynamics.

    gains = (kp, ki, kd) per unit nominal inertia. State [theta, w, z], z the running sum
    of T * theta (absent if ki = 0). Returns the eigenvalues of the one-interval map.
    """
    kp, ki, kd = gains
    Ac, Bc = pl.attitude_linearization(plant_true, h0)
    Ad, Bd = zoh(Ac, Bc, T)
    hb = np.asarray(plant_true.A) @ (np.zeros(4) if h0 is None else np.asarray(h0))
    K = np.hstack([kp * J_nom, kd * J_nom])                 # tau = -K [theta, w]
    if cancel_gyro:                                          # FL: tau += w x (A h)
        K = K + np.hstack([np.zeros((3, 3)), skew(hb)])
    K = eta * K
    if ki == 0.0:
        return np.linalg.eigvals(Ad - Bd @ K)
    M = np.zeros((9, 9))
    M[:6, :6] = Ad - Bd @ K
    M[:6, 6:] = -Bd @ (eta * ki * J_nom)
    M[6:, 0:3] = T * np.eye(3)
    M[6:, 6:] = np.eye(3)
    return np.linalg.eigvals(M)


def axial_loop(m_true, gains, T, eta=1.0):
    """Sampled closed loop of the axial double integrator m p_ddot = eta u (deviation from
    the hold thrust), u = -(Kp p + Kd v + Ki z)."""
    Kp, Ki, Kd = gains
    Ad, Bd = zoh(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [eta / m_true]]), T)
    K = np.array([[Kp, Kd]])
    if Ki == 0.0:
        return np.linalg.eigvals(Ad - Bd @ K)
    M = np.zeros((3, 3))
    M[:2, :2] = Ad - Bd @ K
    M[:2, 2:] = -Bd * Ki
    M[2, 0], M[2, 2] = T, 1.0
    return np.linalg.eigvals(M)


def stable_interval(radius, grid):
    """Largest contiguous interval of `grid` around its nominal point (value 1 or the
    first entry) where radius(x) < 1."""
    ok = np.array([radius(x) < 1.0 for x in grid])
    return ok


def gain_margins(radius_of_gain):
    grid = np.exp(np.linspace(math.log(1e-3), math.log(1e3), 1201))
    ok = np.array([radius_of_gain(g) < 1.0 - 1e-12 for g in grid])
    i0 = int(np.argmin(np.abs(np.log(grid))))
    lo = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(grid) - 1 and ok[hi + 1]:
        hi += 1
    return {"stable_at_nominal": bool(ok[i0]),
            "gain_factor_low": None if lo == 0 else float(grid[lo]),
            "gain_factor_high": None if hi == len(grid) - 1 else float(grid[hi])}


def max_interval(radius_of_T, T0):
    grid = T0 * np.exp(np.linspace(0.0, math.log(200.0), 801))
    last = None
    for T in grid:
        if radius_of_T(T) >= 1.0 - 1e-12:
            break
        last = T
    return None if last is None else float(last)


def design_analysis(name, design, plant, T):
    J = np.asarray(plant.J, dtype=float)
    out = {}
    if name == "pid":
        a, tr = design["attitude"], design["translation"]
        att = (a["kp_per_s2"], a["ki_per_s3"], a["kd_per_s"])
        axial = (tr["Kp_N_per_m"], tr["Ki_N_per_m_s"], tr["Kd_N_s_per_m"])
        cancel = False
    else:
        a, tr = design["attitude"], design["translation"]
        att = (a["K1"][0][0], 0.0, a["K2"][0][0])
        axial = (tr["K_position_N_per_m"], 0.0, tr["K_velocity_N_s_per_m"])
        cancel = True
    rho = lambda e: float(np.abs(e).max())
    out["attitude_gains_per_unit_inertia"] = dict(zip(("kp", "ki", "kd"), att))
    out["axial_gains"] = dict(zip(("Kp", "Ki", "Kd"), axial))
    eig = attitude_loop(plant, J, att, T, cancel_gyro=cancel)
    out["attitude_spectral_radius"] = rho(eig)
    out["attitude_slowest_time_constant_s"] = float(-T / math.log(rho(eig))) if rho(eig) < 1 else None
    out["attitude_gain_margin"] = gain_margins(
        lambda g: rho(attitude_loop(plant, J, att, T, eta=g, cancel_gyro=cancel)))
    out["attitude_max_update_interval_s"] = max_interval(
        lambda Tx: rho(attitude_loop(plant, J, att, Tx, cancel_gyro=cancel)), T)
    # stored wheel momentum (gyroscopic coupling), worst of a few patterns at 0.8 h_max
    h = 0.8 * float(plant.h_max)
    worst = 0.0
    for pattern in ([1, 1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1], [1, 0, 0, 0], [1, -1, 1, -1]):
        e = attitude_loop(plant, J, att, T, h0=h * np.array(pattern, dtype=float),
                          cancel_gyro=cancel)
        worst = max(worst, rho(e))
    out["attitude_spectral_radius_at_0.8_h_max"] = worst
    # inertia mismatch: every corner of +/-10 % and +/-30 % principal moments, and a
    # rotation of the principal axes by 20 deg, with the wheel momentum of the nominal case
    from cubesat_sim.integrated.scenario import true_inertia
    for label, spread in (("10pct", 0.1), ("30pct", 0.3)):
        worst = 0.0
        for sx in (1 - spread, 1 + spread):
            for sy in (1 - spread, 1 + spread):
                for sz in (1 - spread, 1 + spread):
                    for rot in (None, [20.0, -20.0, 20.0]):
                        Jt = true_inertia(J, [sx, sy, sz], rot)
                        pt = dataclasses.replace(plant, J=Jt, J_inv=np.linalg.inv(Jt))
                        for eta in (1 - spread, 1 + spread):
                            e = attitude_loop(pt, J, att, T, h0=[0.002, -0.001, 0.0015, -0.0005],
                                              eta=eta, cancel_gyro=cancel)
                            worst = max(worst, rho(e))
        out[f"attitude_worst_spectral_radius_inertia_{label}"] = worst
    m = float(plant.mass)
    eig = axial_loop(m, axial, T)
    out["axial_spectral_radius"] = rho(eig)
    out["axial_gain_margin"] = gain_margins(lambda g: rho(axial_loop(m, axial, T, eta=g)))
    out["axial_max_update_interval_s"] = max_interval(lambda Tx: rho(axial_loop(m, axial, Tx)), T)
    out["axial_steady_offset_m_at_10mN"] = None if axial[1] > 0 else 0.01 / axial[0]
    return out


def fmt(value, missing):
    return missing if value is None else f"{value:.3g}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scenario = load_scenario(ROOT / SCENARIO)
    plant = scenario.nominal_plant
    report = {"scenario": SCENARIO, "structure": structure(plant), "designs": {}}
    for label, path in DESIGNS.items():
        if not (ROOT / path).is_file():
            continue
        settings = yaml.safe_load((ROOT / path).read_text())["controllers"]
        for name in ("pid", "lqr"):
            if name not in settings:
                continue
            controller = build_controller(name, plant, scenario.reference, settings[name], seed=0)
            T = settings[name]["update_interval_s"]
            report["designs"][f"{label}/{name}"] = design_analysis(name, controller.design,
                                                                   plant, T)
    (OUT / "analysis.json").write_text(json.dumps(report, indent=1))

    s = report["structure"]
    lines = ["# Supporting analysis of the integrated model (experiments/integrated_analysis.py)",
             "", "Local, linear statements about the nominal model at an aligned rest state. "
             "Not a proof of stability of the simulated closed loop.", "",
             "## Actuator structure", "",
             f"- rank of the wheel matrix: {s['rank_A']}; null vector {np.round(s['null_vector'], 3).tolist()}",
             f"- torque authority: `{json.dumps(s['torque_authority'])}`",
             f"- momentum capacity: `{json.dumps(s['momentum_capacity'])}`",
             f"- time for a constant torque to fill the wheels from empty: `{json.dumps(s['saturation_time_s'])}`",
             "", "## Local controllability (rank of the controllability matrix)", "",
             f"- attitude (6 states, 3 torques): rank {s['controllability']['attitude_only']['rank']}",
             f"- integrated, 12 states [r, v, theta, w], without thrust: rank "
             f"{s['controllability']['integrated']['F0=0.0']['rank']}",
             f"- integrated, with a constant 10 mN thrust: rank "
             f"{s['controllability']['integrated']['F0=0.01']['rank']}", "",
             "Without thrust only the axial position and velocity and the attitude are "
             "controllable (2 + 6); the four lateral states are not. With thrust on, tilting "
             "the thrust axis reaches the lateral states, at an acceleration of F sin(theta) / m. "
             "The rank test ignores that the thrust is one-sided and bounded.", "",
             "## Sampled-data loops of the frozen PID and LQR designs", "",
             "| design | loop | spectral radius | gain factor range (stable) | largest stable "
             "update interval [s] | radius at 0.8 h_max | worst radius, inertia and wheel "
             "effectiveness +/-10 % | +/-30 % |", "|---|---|---|---|---|---|---|---|"]
    for key, d in report["designs"].items():
        g = d["attitude_gain_margin"]
        lines.append(f"| {key} | attitude | {d['attitude_spectral_radius']:.4f} | "
                     f"{fmt(g['gain_factor_low'], '<0.001')} to {fmt(g['gain_factor_high'], '>1000')} | "
                     f"{fmt(d['attitude_max_update_interval_s'], '>100')} | "
                     f"{d['attitude_spectral_radius_at_0.8_h_max']:.4f} | "
                     f"{d['attitude_worst_spectral_radius_inertia_10pct']:.4f} | "
                     f"{d['attitude_worst_spectral_radius_inertia_30pct']:.4f} |")
        g = d["axial_gain_margin"]
        lines.append(f"| {key} | axial | {d['axial_spectral_radius']:.4f} | "
                     f"{fmt(g['gain_factor_low'], '<0.001')} to {fmt(g['gain_factor_high'], '>1000')} | "
                     f"{fmt(d['axial_max_update_interval_s'], '>100')} | | | |")
    (OUT / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
