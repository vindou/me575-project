"""Generate and record the scenario ensembles of an ensemble specification.

Usage:  python experiments/make_ensembles.py [config/ensembles/phase2a.yaml]

Writes one definition file per split into the specification's output folder, plus
summary.md with the ranges of the derived quantities. Generation is deterministic: the
files in the repository are reproduced exactly.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim import ensembles  # noqa: E402
from cubesat_sim.thruster1d import equilibrium, minimum_time_maneuver, stopping_distance  # noqa: E402


def main():
    spec_path = Path(sys.argv[1] if len(sys.argv) > 1 else "config/ensembles/phase2a.yaml")
    spec = yaml.safe_load((ROOT / spec_path).read_text())
    out = ROOT / spec["output"]
    made = {}
    for name, split in spec["splits"].items():
        made[name] = ensembles.sample_ensemble(
            name, spec["base"], split.get("ranges", spec.get("ranges")), split["n"],
            split["seed"],
            method=spec.get("method", "sobol"), anchor=split.get("anchor", False),
            duration_s=split.get("duration_s"), metrics=split.get("metrics"))
        ensembles.save_ensemble(made[name], out / f"{name}.yaml")
    # a specification may give ranges per split, and name recorded sets that the new
    # ones must be separate from (no shared seed, id, operating point or noise seed)
    others = [ensembles.load_ensemble(path) for path in spec.get("separate_from", ())]
    if spec.get("separate", True):        # one-scenario nominal sets share the anchor
        ensembles.check_separate(*others, *made.values())

    if next(iter(made.values())).get("model") == "cubesat":
        from cubesat_sim.integrated.objective import characteristic_times
        lines = [f"# Scenario ensembles ({spec_path.as_posix()})", "",
                 "Derived quantities of every scenario (true plant and force): the time "
                 "T_char = T_slew + T_trans of the strategy 'slew at the rate limit, then "
                 "translate in minimum time' (cubesat_sim/integrated/objective.py), the "
                 "initial attitude error and the largest initial wheel momentum.", "",
                 "| split | scenarios | duration [s] | T_char min [s] | T_char median [s] | "
                 "T_char max [s] | attitude error max [deg] | wheel momentum max [h_max] |",
                 "|---|---|---|---|---|---|---|---|"]
        for name, ensemble in made.items():
            t = [characteristic_times(s)["characteristic_time_s"]
                 for s in ensembles.scenarios_of(ensemble)]
            rows = ensemble["scenarios"]
            lines.append(f"| {name} | {len(t)} | {ensemble['duration_s']:.0f} | {min(t):.1f} | "
                         f"{np.median(t):.1f} | {max(t):.1f} | "
                         f"{max(r['attitude_error_deg'] for r in rows):.1f} | "
                         f"{max(r['wheel_momentum_frac'] for r in rows):.2f} |")
        (out / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return

    lines = [f"# Scenario ensembles ({spec_path.as_posix()})", "",
             "Derived quantities of every scenario (true plant and force): minimum time "
             "T* of the maneuver, duty cycle of the hold thrust, and the distance needed "
             "to stop from the initial velocity as a fraction of the displacement. T* is "
             "over the scenarios in which the mass can stop within the step; the last "
             "column counts the others.", "",
             "| split | scenarios | duration [s] | T* min [s] | T* median [s] | T* max [s] | "
             "hold duty min | hold duty max | stop distance / step, max | "
             "unavoidable overshoot |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, ensemble in made.items():
        t_star, duty, stop, unstoppable = [], [], [], 0
        for row, scenario in zip(ensemble["scenarios"], ensembles.scenarios_of(ensemble)):
            plant, force = scenario.true_plant, row["force_N"]
            try:
                t_star.append(minimum_time_maneuver(
                    row["step_m"], plant, force, v0=row["initial_velocity_m_s"])["t_total_s"])
            except ValueError:        # cannot stop within the step: overshoot is unavoidable
                unstoppable += 1
            duty.append(equilibrium(plant, force)["duty_eq"])
            v0 = max(row["initial_velocity_m_s"], 0.0)
            stop.append(stopping_distance(v0, plant, force) / row["step_m"])
        lines.append(f"| {name} | {len(duty)} | {ensemble['duration_s']:.0f} | "
                     f"{min(t_star):.1f} | {np.median(t_star):.1f} | {max(t_star):.1f} | "
                     f"{min(duty):.3f} | {max(duty):.3f} | {max(stop):.3f} | {unstoppable} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
