"""Run a declarative experiment and draw its figures.

    python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --reduced
    python experiments/run_experiment.py <spec> --dry-run        # expand and validate only
    python experiments/run_experiment.py <spec> --workers 12 --no-figures

Running the same command again continues an interrupted experiment (finished runs are
read from the cache in the output folder). See docs/experiments.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", nargs="+", help="experiment specification file(s)")
    parser.add_argument("--reduced", action="store_true",
                        help="apply the specification's `reduced` section")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", default=None, help="output folder (one specification)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.output and len(args.spec) > 1:
        parser.error("--output needs a single specification")

    from cubesat_sim.runner import run_experiment
    from cubesat_sim.viz_experiments import make_figures

    for spec in args.spec:
        result = run_experiment(spec, reduced=args.reduced, workers=args.workers,
                                output=args.output, dry_run=args.dry_run,
                                echo=lambda text: print(f"  {text}", flush=True))
        counts = result["counts"]
        print(f"{result['spec']['name']}: {counts['conditions']} conditions, "
              f"{counts['runs']} runs" + ("" if args.dry_run else
              f", {counts['simulated_now']} simulated, {counts['failed']} failed, "
              f"{counts['wall_s']} s -> {result['output']}"), flush=True)
        if not (args.dry_run or args.no_figures):
            for path in make_figures(result["output"]):
                print(f"  wrote {path}")


if __name__ == "__main__":
    main()
