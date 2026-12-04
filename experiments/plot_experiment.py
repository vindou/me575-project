"""Draw the figures of a finished experiment from its dataset (no simulation).

    python experiments/plot_experiment.py results/experiments/08_mass_uncertainty_reduced
    python experiments/plot_experiment.py <folder> --formats pdf svg png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="+")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()
    from cubesat_sim.viz_experiments import make_figures
    for folder in args.folder:
        for path in make_figures(folder, formats=tuple(args.formats)):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
