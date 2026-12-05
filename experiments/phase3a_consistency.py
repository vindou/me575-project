"""Consistency diagnostic between code versions (Phase 3A audit, Section 3.1).

Runs frozen designs on recorded Phase 2A scenario sets with the code found under --root
(this tree, or a checkout of the Phase 2A commit) and writes every run's metrics. With
--noise off the measurement noise of each scenario is removed, so that any difference
between two code versions is a difference of implementation or of metric definitions,
not of noise realizations.

    python experiments/phase3a_consistency.py --root . --noise off --out new_off.json
    python experiments/phase3a_consistency.py --root .worktrees/phase2a --noise off --out old_off.json
    python experiments/phase3a_consistency.py --compare old_off.json new_off.json

Uses only functions that exist in both versions.
"""
import argparse
import json
import math
import sys
from pathlib import Path

SETS = {"test": 64, "regulation_test": 8}
FAMILIES = {"nominal": "config/control/matched.yaml",
            "ensemble": "config/control/ensemble_matched.yaml"}


def run(root, noise, controllers, limit, mppi_limit):
    sys.path.insert(0, str(Path(root).resolve()))
    from cubesat_sim import ensembles, simulate
    from cubesat_sim.config import load_controllers, scenario_from_dict
    from cubesat_sim.controllers import build_controller
    from cubesat_sim.metrics import result_metrics
    from cubesat_sim.results import to_jsonable

    here = Path(__file__).resolve().parents[1]          # designs and sets of this tree
    out = {}
    for set_name, count in SETS.items():
        ensemble = ensembles.load_ensemble(here / f"config/ensembles/phase2a/{set_name}.yaml")
        for row in ensemble["scenarios"][:min(count, limit)]:
            definition = ensembles.scenario_definition(ensemble, row)
            if noise == "off":
                definition["measurement"] = {"type": "identity"}
            scenario = scenario_from_dict(definition)
            for family, path in FAMILIES.items():
                settings = load_controllers(here / path)
                for name in controllers:
                    if name == "mppi" and (set_name != "test"
                                           or int(row["id"].split("-")[-1]) > mppi_limit):
                        continue
                    controller = build_controller(name, scenario.nominal_plant,
                                                  scenario.reference, settings[name], seed=2000)
                    metrics = result_metrics(simulate(scenario, controller))
                    out[f"{set_name}/{row['id']}/{family}/{name}"] = to_jsonable(metrics)
            print(set_name, row["id"], flush=True)
    return out


def compare(path_a, path_b):
    a, b = json.loads(Path(path_a).read_text()), json.loads(Path(path_b).read_text())
    keys = sorted(set(a) & set(b))
    print(f"runs in both: {len(keys)} (only first: {len(set(a) - set(b))}, "
          f"only second: {len(set(b) - set(a))})")
    worst, flags = {}, {}
    for key in keys:
        controller = key.split("/")[-1]
        for metric in sorted(set(a[key]) & set(b[key])):
            x, y = a[key][metric], b[key][metric]
            if isinstance(x, bool) or isinstance(y, bool) or x is None or y is None:
                if x != y:
                    flags[(controller, metric)] = flags.get((controller, metric), 0) + 1
                continue
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                if math.isnan(x) and math.isnan(y):
                    continue
                d = abs(x - y) / max(abs(x), abs(y), 1e-12)
                if d > worst.get(controller, (0.0, None, None))[0]:
                    worst[controller] = (d, metric, key)
    new = sorted(set(b[keys[0]]) - set(a[keys[0]]))
    gone = sorted(set(a[keys[0]]) - set(b[keys[0]]))
    print("metrics only in the second:", ", ".join(new) or "none")
    print("metrics only in the first:", ", ".join(gone) or "none")
    for controller in sorted({k.split("/")[-1] for k in keys}):
        d, metric, key = worst.get(controller, (0.0, None, None))
        n = sum(k.endswith("/" + controller) for k in keys)
        print(f"{controller:5s} runs {n:4d}  largest relative difference of a common metric "
              f"{d:.3e} ({metric}, {key})")
    print("flag or undefined-value changes:", flags or "none")
    return worst, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".")
    parser.add_argument("--noise", choices=("on", "off"), default="off")
    parser.add_argument("--controllers", nargs="+", default=["pid", "lqr", "mpc", "mppi"])
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--mppi-limit", type=int, default=8,
                        help="MPPI runs on the first test scenarios only")
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    result = run(args.root, args.noise, args.controllers, args.limit, args.mppi_limit)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result))
    print(f"wrote {args.out}: {len(result)} runs")


if __name__ == "__main__":
    main()
