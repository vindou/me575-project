"""Tune controller settings on a nominal scenario with the common objective.

Usage:
    python experiments/tune_controllers.py config/tuning/matched.yaml
    python experiments/tune_controllers.py config/tuning/multirate.yaml --controllers mpc mppi
    python experiments/tune_controllers.py config/tuning/matched.yaml --no-write

For each controller this writes results/tuning/<name>/<controller>.json (every candidate,
its metrics and objective, the search and objective settings, the selected settings and
the held-out seed check) and, unless --no-write is given, stores the selected settings in
the tuning file's `control_file`. A tuning file may also `copy` a controller's settings
from another control file instead of searching (run that file's tuning first). The selected settings are a fixed design: later
experiments load the control file and do not retune.
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cubesat_sim.config import load_controllers, load_scenario  # noqa: E402
from cubesat_sim.tuning import check_objective, check_search, tune  # noqa: E402


def load_tuning(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "scenario", "control_file", "objective", "search"):
        if key not in config:
            raise ValueError(f"{path}: {key} is missing")
    objective = config["objective"]
    if isinstance(objective, str):
        objective = yaml.safe_load((ROOT / objective).read_text(encoding="utf-8"))
    config["objective"] = check_objective(objective)
    for search in config["search"].values():
        check_search(search)
    return config


def write_control_file(path, tuning_path, selected, script="experiments/tune_controllers.py",
                       records="results/tuning/", method="docs/tuning_methodology.md"):
    """Replace the settings of the tuned controllers in the control file."""
    path = Path(path)
    current = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    controllers = dict((current or {}).get("controllers") or {})
    controllers.update(selected)
    header = (
        f"# Controller settings selected by {script}\n"
        f"# from {Path(tuning_path).as_posix()} (last update {date.today().isoformat()}).\n"
        f"# These are fixed designs: robustness experiments load this file and do not retune.\n"
        f"# Search records: {records}. Method: {method}.\n")
    order = [n for n in ("pid", "lqr", "mpc", "mppi") if n in controllers]
    order += [n for n in controllers if n not in order]
    body = yaml.safe_dump({"controllers": {n: controllers[n] for n in order}},
                          sort_keys=False, default_flow_style=False)
    path.write_text(header + body, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("--controllers", nargs="+", default=None)
    parser.add_argument("--no-write", action="store_true",
                        help="do not store the selected settings in the control file")
    args = parser.parse_args()
    config = load_tuning(args.tuning)
    scenario = load_scenario(config["scenario"])
    out_dir = ROOT / "results" / "tuning" / config["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {}
    for name in args.controllers or list(config["search"]):
        if name not in config["search"]:
            parser.error(f"{args.tuning} has no search for controller {name!r}")
        start = time.perf_counter()

        def progress(record, best, name=name):
            value = "infeasible" if record["objective"] is None else f"{record['objective']:.3f}"
            print(f"\r{name}: candidate {record['id'] + 1:4d}  J = {value:>10s}  "
                  f"best = {best['objective'] if best else float('nan'):.3f}", end="", flush=True)

        report = tune(scenario, name, config["search"][name], config["objective"],
                      rng_seed=config.get("rng_seed", 0), progress=progress)
        report["wall_time_s"] = time.perf_counter() - start
        report["tuning_file"] = args.tuning.as_posix()
        (out_dir / f"{name}.json").write_text(json.dumps(report, indent=1))
        print()
        if report["selected"] is None:
            print(f"{name}: no feasible candidate among {report['evaluations']}")
            continue
        chosen = report["selected"]
        selected[name] = chosen["settings"]
        m = chosen["metrics"]
        print(f"{name}: {report['evaluations']} candidates ({report['feasible']} feasible, "
              f"{report['simulations']} simulations) in {report['wall_time_s']:.1f} s")
        print(f"  selected J = {chosen['objective']:.3f} ({chosen['status']}): "
              f"settling {m['settling_time_s']} s, overshoot {100 * m['overshoot_fraction']:.2f} %, "
              f"ss rms error {1e3 * m['ss_rms_error_m']:.2f} mm, "
              f"ss rms velocity {1e3 * m['ss_rms_velocity_m_s']:.3f} mm/s")
        print(f"  settings: {chosen['settings']}")
        if report["holdout"]:
            h = report["holdout"]
            print(f"  held-out seeds: J = {h['objective_mean']:.3f} +/- {h['objective_std']:.3f} "
                  f"(max {h['objective_max']:.3f}), settled {h['settled']}/{len(h['seeds'])}")
    for name, source in (config.get("copy") or {}).items():
        if args.controllers is None or name in args.controllers:
            selected[name] = load_controllers(source)[name]
            print(f"{name}: copied from {source}")
    if selected and not args.no_write:
        write_control_file(ROOT / config["control_file"], args.tuning, selected)
        print(f"wrote {config['control_file']}")


if __name__ == "__main__":
    main()
