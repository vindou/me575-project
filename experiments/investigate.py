"""Short investigations of controller behaviour on the nominal scenario (fixed designs).

Usage:  python experiments/investigate.py [scenario file]

Writes results/investigations/<scenario>/report.md and data.json:
  1. LQR steady-state offset against the constant force: -F_d / K_p versus simulation.
  2. MPC bounded parameterization: accuracy against the exact optimum, residual thrust.
  3. MPC and MPPI steady-state offset: the "hold gain" of the disturbance-free plan.
  4. MPC prediction horizon: closed-loop effect with the tuned weights.
  5. MPPI: clipping bias at zero thrust and seed-to-seed spread.
  6. Representative perturbations of the true plant and the disturbance (no retuning).
These are infrastructure checks and explanations, not the robustness study.
"""
import dataclasses
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import disturbances, load_scenario, make_plant, result_metrics, simulate  # noqa: E402
from cubesat_sim.controllers import horizon as hz, mpc, mppi  # noqa: E402
from cubesat_sim.results import to_jsonable  # noqa: E402


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def fmt(value, scale=1.0, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    return f"{value * scale:.{digits}f}"


def with_force(scenario, F_d):
    return dataclasses.replace(scenario, disturbance=disturbances.constant(F_d))


def lqr_offset(scenario):
    c = scenario.controller("lqr")
    Kp = c.design["K_position_N_per_m"]
    long = dataclasses.replace(scenario, duration_s=1500.0)
    rows, data = [], []
    for F_d in (-0.002, -0.005, -0.01, -0.02, -0.05, -0.09):
        r = simulate(with_force(long, F_d), c)
        simulated, predicted = float(1.0 - r["p"][-1]), -F_d / Kp
        data.append({"F_d_N": F_d, "predicted_m": predicted, "simulated_m": simulated})
        rows.append([fmt(F_d, 1e3, 0), fmt(predicted, 1e3, 4), fmt(simulated, 1e3, 4),
                     f"{abs(simulated / predicted - 1):.1e}"])
    lines = [f"K_p = {Kp:.4f} N/m, K_v = {c.design['K_velocity_N_s_per_m']:.3f} N s/m, "
             f"closed-loop eigenvalue moduli "
             f"{', '.join(f'{np.hypot(*z):.4f}' for z in c.design['closed_loop_eigenvalues'])}.", ""]
    lines += table(["F_d [mN]", "predicted -F_d/K_p [mm]", "simulated offset at 1500 s [mm]",
                    "relative difference"], rows)
    return lines, data


def mpc_parameterization(scenario):
    """Closed-loop solver accuracy: at every 6th update of a run, compare the cost and
    the first duty cycle of the L-BFGS plan with the exact optimum (lsq_linear) for the
    same measured state and previous duty cycle."""
    tuned = scenario.controller("mpc")
    budgets = sorted({tuned.design["iterations"], 100})
    rows, data = [], []
    for eps in (0.0, 0.02, 0.1):
        for budget in budgets:
            c = scenario.controller("mpc", squash_margin=eps, iterations=budget)
            r = simulate(scenario, c)
            m = result_metrics(r)
            hold = round(c.interval_s / scenario.dt)
            p, v = np.asarray(r["p_meas"])[::hold], np.asarray(r["v_meas"])[::hold]
            plan, cost = np.asarray(r.diagnostics["plan"]), np.asarray(r.diagnostics["cost"])
            gap, first = [], []
            for k in range(0, len(cost), 6):
                d_prev = plan[k - 1][0] if k else 0.0
                exact, best = mpc.reference_solution(c, [p[k], v[k]], d_prev)
                gap.append((cost[k] - best) / best)
                first.append(plan[k][0] - exact[0])
            first = np.abs(first)
            data.append({"squash_margin": eps, "iterations": budget,
                         "relative_cost_gap_median": float(np.median(gap)),
                         "relative_cost_gap_max": float(np.max(gap)),
                         "first_duty_error_mean_abs": float(first.mean()),
                         "first_duty_error_max_abs": float(first.max()),
                         "min_duty": float(r["duty"].min()),
                         "zero_thrust_intervals": int(np.count_nonzero(r["duty"] == 0.0)),
                         "mean_iterations_used": float(np.mean(r.diagnostics["iterations"])),
                         "metrics": m})
            rows.append([eps, budget, f"{np.median(gap):.1e}", f"{np.max(gap):.1e}",
                         f"{first.mean():.4f}", f"{first.max():.4f}", f"{r['duty'].min():.1e}",
                         fmt(m["ss_mean_error_m"], 1e3, 2), fmt(m["settling_time_s"], 1, 1),
                         fmt(m["overshoot_fraction"], 100, 2)])
    lines = table(["eps", "iterations per update", "relative cost gap, median", "max",
                   "first duty error, mean abs", "max abs", "min duty in the run",
                   "SS mean error [mm]", "settling [s]", "overshoot [%]"], rows)
    lines += ["", f"The tuned design uses eps = {tuned.design['squash_margin']} and "
              f"{tuned.design['iterations']} iterations per warm-started update. "
              "The exact optimum does not depend on eps.", ""]
    return lines, data


def hold_gain(controller, p_rest, d_prev, dp=1e-4):
    """First planned thrust of the exact optimum at rest at p_rest, and its slope with
    respect to the position error (N/m)."""
    def u0(p):
        return float(controller.params["F_max"]) * mpc.reference_solution(
            controller, [p, 0.0], d_prev)[0][0]
    return u0(p_rest), (u0(p_rest - dp) - u0(p_rest + dp)) / (2 * dp)


def predictive_offset(scenario):
    """At rest the loop holds where the first planned thrust equals -F_d."""
    rows, data = [], []
    F_d = float(scenario.disturbance.force)
    for name in ("mpc", "mppi"):
        c = scenario.controller(name)
        r = simulate(scenario, c)
        m = result_metrics(r)
        # the exact optimum of the shared cost, evaluated with this controller's weights
        ref = scenario.controller("mpc", **{k: v for k, v in scenario.controllers[name].items()
                                            if k in hz.COST_DEFAULTS or k in ("update_interval_s", "horizon_s")})
        d_hold = -F_d / float(c.params["F_max"])
        # position at rest where the exact plan's first thrust equals -F_d (bisection)
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if hold_gain(ref, mid, d_hold)[0] > -F_d:
                lo = mid
            else:
                hi = mid
        predicted = 1.0 - 0.5 * (lo + hi)
        _, gain = hold_gain(ref, 0.5 * (lo + hi), d_hold)
        data.append({"controller": name, "predicted_offset_m": predicted,
                     "simulated_ss_mean_error_m": m["ss_mean_error_m"], "local_gain_N_per_m": gain})
        rows.append([name.upper(), fmt(predicted, 1e3, 2), fmt(m["ss_mean_error_m"], 1e3, 2),
                     fmt(gain, 1, 3), fmt(-F_d / gain if gain > 0 else None, 1e3, 2)])
    lines = table(["controller", "offset where the exact plan's first thrust = -F_d [mm]",
                   "simulated SS mean error [mm]", "local gain du0/de [N/m]",
                   "-F_d / local gain [mm]"], rows)
    return lines, data


def mpc_horizon(scenario):
    Tc = scenario.controllers["mpc"]["update_interval_s"]
    rows, data = [], []
    for horizon in (5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 90.0):
        if horizon / Tc < 2:
            continue
        c = scenario.controller("mpc", horizon_s=horizon)
        m = result_metrics(simulate(scenario, c))
        free = dataclasses.replace(scenario, disturbance=disturbances.none())
        mf = result_metrics(simulate(free, c))
        data.append({"horizon_s": horizon, "metrics": m, "metrics_no_force": mf})
        rows.append([fmt(horizon, 1, 0), fmt(m["settling_time_s"], 1, 1),
                     fmt(m["overshoot_fraction"], 100, 2), fmt(m["ss_mean_error_m"], 1e3, 2),
                     fmt(m["iae_m_s"], 1, 1), fmt(mf["overshoot_fraction"], 100, 1),
                     fmt(mf["final_position_error_m"], 1e3, 1)])
    lines = table(["horizon [s]", "settling [s]", "overshoot [%]", "SS mean error [mm]",
                   "IAE [m s]", "F_d = 0: overshoot [%]", "F_d = 0: final error [mm]"], rows)
    return lines, data


def mppi_bias(scenario, seeds=20):
    c = scenario.controller("mppi")
    # first duty cycle at the reference, at rest, from a zero plan: exact optimum is 0
    first = []
    for seed in range(200):
        state = c.reset(seed)
        u, _, _ = c.update(c.spec, c.params, 0.0, jnp.array([1.0, 0.0]),
                           (state[0], state[1], state[2], jnp.ones((), dtype=jnp.int32)))
        first.append(float(u) / float(c.params["F_max"]))
    runs = []
    for seed in range(seeds):
        variant = dataclasses.replace(scenario, seeds={**scenario.seeds, "controller": seed})
        runs.append(result_metrics(simulate(variant, variant.controller("mppi"))))
    stat = lambda key, scale=1.0: (np.nanmean([m[key] for m in runs]) * scale,
                                   np.nanstd([m[key] for m in runs]) * scale,
                                   np.nanmin([m[key] for m in runs]) * scale,
                                   np.nanmax([m[key] for m in runs]) * scale)
    rows = [[title] + [f"{v:.3f}" for v in stat(key, scale)] for key, title, scale in (
        ("ss_mean_error_m", "SS mean error [mm]", 1e3), ("ss_rms_error_m", "SS RMS error [mm]", 1e3),
        ("ss_rms_velocity_m_s", "SS RMS velocity [mm/s]", 1e3),
        ("settling_time_s", "settling time [s] (settled runs)", 1.0),
        ("overshoot_fraction", "overshoot [%]", 100.0),
        ("control_variation_N", "thrust variation [N]", 1.0))]
    lines = [f"First duty cycle of a warm update at the reference at rest (plan = 0, exact optimum "
             f"0): mean {np.mean(first):.2e}, max {np.max(first):.2e} over 200 seeds "
             f"(final sampling sigma {c.design['noise_sigma'] * c.design['final_sigma_fraction']:.2e}).",
             "", f"Closed loop over {seeds} controller seeds "
             f"(settled in {sum(m['settled'] for m in runs)} of {seeds}):", ""]
    lines += table(["metric", "mean", "std", "min", "max"], rows)
    return lines, {"first_duty_at_reference": first, "runs": runs}


def perturbations(scenario):
    cases = {
        "nominal": scenario,
        "F_d = -5 mN": with_force(scenario, -0.005),
        "F_d = -20 mN": with_force(scenario, -0.020),
        "F_d = -40 mN": with_force(scenario, -0.040),
        "true mass 8 kg": dataclasses.replace(scenario, true_plant=make_plant(8.0, 0.1)),
        "true mass 14 kg": dataclasses.replace(scenario, true_plant=make_plant(14.0, 0.1)),
        "true F_max 50 mN": dataclasses.replace(scenario, true_plant=make_plant(11.0, 0.05)),
        "effectiveness 0.8": dataclasses.replace(scenario, true_plant=make_plant(11.0, 0.1, 0.8)),
        "0.5 m step": dataclasses.replace(scenario, x0=(0.5, 0.0)),
        "2 m step": dataclasses.replace(scenario, x0=(-1.0, 0.0)),
    }
    names = list(scenario.controllers)
    data, rows_error, rows_settle, rows_over = {}, [], [], []
    for label, case in cases.items():
        data[label] = {}
        for name in names:
            data[label][name] = result_metrics(simulate(case, scenario.controller(name)))
        rows_error.append([label] + [fmt(data[label][n]["ss_mean_error_m"], 1e3, 2) for n in names])
        rows_settle.append([label] + [fmt(data[label][n]["settling_time_s"], 1, 1) for n in names])
        rows_over.append([label] + [fmt(data[label][n]["overshoot_fraction"], 100, 1) for n in names])
    header = ["case"] + [n.upper() for n in names]
    lines = ["Steady-state mean position error [mm] (last 60 s of 300 s):", ""]
    lines += table(header, rows_error)
    lines += ["Settling time [s] (`n/a`: not settled within the run):", ""] + table(header, rows_settle)
    lines += ["Overshoot [% of the step]:", ""] + table(header, rows_over)
    pid = scenario.controller("pid").design
    if pid["Ki_N_per_m_s"] > 0:
        lines += [f"PID: K_p / K_i = {pid['Kp_N_per_m'] / pid['Ki_N_per_m_s']:.0f} s; roots of "
                  f"m s^3 + K_d s^2 + K_p s + K_i: "
                  + ", ".join(f"{z.real:.4g}{z.imag:+.4g}j" for z in
                              np.roots(pid["characteristic_polynomial"])) + " rad/s.", ""]
    return lines, data


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "config/scenarios/nominal_matched.yaml"
    scenario = load_scenario(path)
    out_dir = ROOT / "results" / "investigations" / scenario.name
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = (("1. LQR steady-state offset", lqr_offset),
                ("2. MPC bounded parameterization (squash_margin eps)", mpc_parameterization),
                ("3. Steady-state offset of the predictive controllers", predictive_offset),
                ("4. MPC prediction horizon (tuned weights)", mpc_horizon),
                ("5. MPPI sampling bias and seed spread", mppi_bias),
                ("6. Representative perturbations (fixed designs, no retuning)", perturbations))
    report, data = [f"# Investigations: {scenario.name}", "",
                    "Generated by `experiments/investigate.py`. Interpretation: "
                    "docs/controller_derivations.md and docs/nominal_results.md.", ""], {}
    for title, function in sections:
        lines, data[title] = function(scenario)
        report += [f"## {title}", ""] + lines
        print(f"done: {title}")
    (out_dir / "report.md").write_text("\n".join(report))
    (out_dir / "data.json").write_text(json.dumps(to_jsonable(data), indent=1))
    print(f"wrote {out_dir}/report.md")


if __name__ == "__main__":
    main()
