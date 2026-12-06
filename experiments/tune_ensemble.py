"""Tune controller settings on scenario ensembles (Phase 2A).

Usage:
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml --controllers pid lqr
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml --no-write

For each controller this writes, under results/phase2a/tuning/<name>/:
    <controller>.json          the search report: every candidate, its aggregate and
                               per-run objectives at every level, the finalists, the
                               selected design and the computational expenditure
    <controller>_runs.jsonl    per-run metrics of every simulation (also the cache: an
                               interrupted search continues from it without repeating runs)
and, unless --no-write is given, stores the selected settings in the tuning file's
`control_file`. The selected settings are a fixed design family; the Phase 1 control
files are not touched.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from cubesat_sim import ensembles  # noqa: E402
from cubesat_sim.ensemble_tuning import check_search, tune_ensemble  # noqa: E402
from cubesat_sim.evaluation import Evaluator  # noqa: E402
from cubesat_sim.tuning import check_ensemble_objective  # noqa: E402
from tune_controllers import write_control_file  # noqa: E402


def load_tuning(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "control_file", "objective", "ensembles", "search"):
        if key not in config:
            raise ValueError(f"{path}: {key} is missing")
    if set(config["ensembles"]) != {"train", "validation", "regulation"}:
        raise ValueError(f"{path}: ensembles needs exactly train, validation, regulation")
    objective = config["objective"]
    if isinstance(objective, str):
        objective = yaml.safe_load((ROOT / objective).read_text(encoding="utf-8"))
    config["objective"] = check_ensemble_objective(objective)
    for search in config["search"].values():
        check_search(search)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning", type=Path)
    parser.add_argument("--controllers", nargs="+", default=None)
    parser.add_argument("--no-write", action="store_true",
                        help="do not store the selected settings in the control file")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    config = load_tuning(args.tuning)
    loaded = {key: ensembles.load_ensemble(path) for key, path in config["ensembles"].items()}
    if config.get("separate", True):      # a nominal (one-scenario) search sets separate: false
        ensembles.check_separate(*loaded.values())
    definitions = {key: ensembles.scenario_definitions(e) for key, e in loaded.items()}
    results_dir = config.get("results_dir", "results/phase2a/tuning")
    out_dir = ROOT / results_dir / config["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {}
    for name in args.controllers or list(config["search"]):
        if name not in config["search"]:
            parser.error(f"{args.tuning} has no search for controller {name!r}")
        with Evaluator(out_dir / f"{name}_runs.jsonl",
                       workers=args.workers or config.get("workers", 1),
                       chunk=config.get("chunk", 8)) as evaluator:
            report = tune_ensemble(name, config["search"][name], config["objective"],
                                   definitions, evaluator,
                                   rng_seed=config.get("rng_seed", 0),
                                   progress=lambda text: print(text, flush=True))
        report["tuning_file"] = args.tuning.as_posix()
        report["ensembles"] = {key: {"file": config["ensembles"][key], "seed": e["seed"]}
                               for key, e in loaded.items()}
        (out_dir / f"{name}.json").write_text(json.dumps(report, indent=1))
        chosen, spent = report["selected"], report["expenditure"]
        print(f"{name}: {report['candidates_total']} candidates, {spent['simulated_runs']} new "
              f"runs, {spent['elapsed_s']:.0f} s elapsed, {spent['worker_time_s']:.0f} s of "
              f"worker time")
        if chosen is None:
            print(f"{name}: no feasible finalist")
            continue
        selected[name] = chosen["settings"]
        for level in ("train", "validation", "regulation"):
            s = chosen[level]
            print(f"  {level:10s} J = {s['objective']:.3f} (mean {s['mean']:.3f}, CVaR "
                  f"{s['cvar']:.3f}, worst {s['worst']:.3f}), settled {s['settled']}/{s['n']}")
        print(f"  selected candidate {chosen['id']} ({chosen['origin']}): {chosen['settings']}")
    if selected and not args.no_write:
        write_control_file(ROOT / config["control_file"], args.tuning, selected,
                           script="experiments/tune_ensemble.py",
                           records=f"{results_dir}/{config['name']}/",
                           method=config.get("method", "docs/ensemble_tuning.md"))
        print(f"wrote {config['control_file']}")


if __name__ == "__main__":
    main()
