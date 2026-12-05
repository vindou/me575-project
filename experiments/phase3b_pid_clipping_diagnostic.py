"""Exploratory diagnostic for Phase 3B (not part of the frozen methodology).

Question: is the negative mean error of the PID under strong measurement noise a
transient that the integral state removes, or does it persist? One noise realization
(Experiment G, replicate 0), 6000 s, both PID designs, with the frozen conditional-
integration anti-windup and, for comparison only, with it switched off. The variant
without anti-windup is not one of the designs under test.

    python experiments/phase3b_pid_clipping_diagnostic.py
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import phase3b_analysis as b  # noqa: E402
from cubesat_sim.config import load_controllers  # noqa: E402
from cubesat_sim.sim import simulate  # noqa: E402

WINDOWS = ((300.0, 600.0), (1500.0, 3000.0), (3000.0, 6000.0))


def main():
    conditions = json.loads((ROOT / "results/phase3b/G_position_noise/conditions.json").read_text())
    rows = []
    for level in (0.02, 0.05):
        condition = next(c for c in conditions
                         if abs(c["levels"]["position_noise"] - level) < 1e-9)
        definition = copy.deepcopy(condition["scenario"])
        definition["simulation"]["duration_s"] = 6000.0
        scenario = b.scenario_from_dict(definition)
        for family in b.FAMILIES:
            settings = dict(load_controllers(ROOT / b.a3.FAMILY_FILES[family])["pid"])
            for anti_windup in (True, False):
                settings["anti_windup"] = anti_windup
                z = simulate(scenario, b.build_controller(
                    "pid", scenario.nominal_plant, scenario.reference, settings, seed=0)).arrays
                t = np.asarray(z["t"])
                e = scenario.reference.position - np.asarray(z["p"])
                row = {"position_noise_mm": 1e3 * level, "family": family,
                       "anti_windup": anti_windup}
                for lo, hi in WINDOWS:
                    row[f"bias_mm_{lo:.0f}_{hi:.0f}"] = 1e3 * float(np.mean(e[(t >= lo) & (t <= hi)]))
                rows.append(row)
                print(row)
    out = ROOT / "results/phase3b/report/pid_clipping_diagnostic.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
