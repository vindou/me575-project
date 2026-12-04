# ME 575 project: 1D CubeSat position control with a one-directional thruster

A point mass (11 kg, 6U-class) moves along one axis. Its single thruster pushes in the
positive direction only, between 0 and 0.1 N. A constant external force of −10 mN
opposes it; this is a hypothetical benchmark condition, and it is the only way the
vehicle can decelerate. Four controllers move the mass 1 m and hold it there:

| Controller | Method |
|---|---|
| PID | pole-placement or manual gains, conditional-integration anti-windup |
| LQR | discrete infinite-horizon regulator from the Riccati equation, no integral state |
| MPC | shooting MPC, Optax L-BFGS over a bounded duty-cycle plan, warm-started |
| MPPI | annealed, median-normalized sampling controller on the same plan and cost |

The controllers know the nominal mass, the nominal thrust limit, the reference and the
measured state. They are **not** told the external force and have no feedforward for it;
MPC and MPPI predict with a disturbance-free model. Steady-state offsets that follow
from this are reported, not hidden.

Status:

- **Phase 1** (done): model, controllers, single-scenario tuning, verification and the
  nominal comparison. It showed that designs tuned on one scenario are adapted to that
  scenario's braking force and step size.
- **Phase 2A** (done): tuning on an ensemble of operating conditions with a
  risk-sensitive objective, and a comparison of the two design families on validation,
  held-out test and long-duration scenarios.
- The disturbance, noise, plant-uncertainty and computation experiment matrices are
  later phases; their interfaces are in place.

Two design families are kept side by side, both loaded through the same factory:

| Family | Control file | Tuned on |
|---|---|---|
| nominal (Phase 1) | `config/control/matched.yaml`, `config/control/multirate.yaml` | the nominal scenario |
| ensemble (Phase 2A) | `config/control/ensemble_matched.yaml` | 32 training scenarios, selected on 32 validation and 8 long-duration scenarios |

## Documentation

| Document | Content |
|---|---|
| [docs/physical_model.md](docs/physical_model.md) | plant, saturation, equilibrium, feasibility, reachability, parameter table |
| [docs/controller_derivations.md](docs/controller_derivations.md) | the four controllers as implemented; stability; complexity |
| [docs/tuning_methodology.md](docs/tuning_methodology.md) | common objective, search, budgets, selected settings |
| [docs/nominal_results.md](docs/nominal_results.md) | nominal comparison, metric definitions, findings, timing |
| [docs/ensemble_tuning.md](docs/ensemble_tuning.md) | Phase 2A: scenario ensembles, risk-sensitive objective, staged search, selection |
| [docs/phase2a_results.md](docs/phase2a_results.md) | Phase 2A: selected designs, nominal vs ensemble families on validation, test and long runs |
| [docs/experiments.md](docs/experiments.md) | Phase 2B: declarative experiments, specification schema, datasets, figures, the 15 study templates |
| [docs/experiment_metrics.md](docs/experiment_metrics.md) | Phase 2B: every metric, the harmonic response estimate, statistics and their interpretation |
| [docs/literature_review.md](docs/literature_review.md), [docs/references.bib](docs/references.bib) | sources for parameters and methods |
| [docs/architecture.md](docs/architecture.md) | code structure and interfaces |
| [docs/verification.md](docs/verification.md) | test suite, what it covers, last recorded run |

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Developed and tested with Python 3.14. Everything runs on the CPU in double precision.

## Run one controller

    python run_sim.py --controller pid
    python run_sim.py config/scenarios/nominal_multirate.yaml --controller mpc
    python run_sim.py config/scenarios/disturbance_pulse.yaml --controller mppi --seed 3

This prints the metrics and saves `run.npz`, `meta.json` and `metrics.json` under the
scenario's output folder.

From Python:

```python
from cubesat_sim import load_scenario, simulate, result_metrics

scenario = load_scenario("config/scenarios/nominal_matched.yaml")
controller = scenario.controller("lqr")          # built from the nominal model only
result = simulate(scenario, controller)
print(result_metrics(result)["settling_time_s"])
```

## Reproduce Phase 1

    python -m pytest                                              # fast tests
    python -m pytest -m "slow or not slow"                        # all tests
    python experiments/tune_controllers.py config/tuning/matched.yaml     # about 1 h, mostly MPPI
    python experiments/tune_controllers.py config/tuning/multirate.yaml
    python experiments/nominal.py                                 # results, tables, figures
    python experiments/investigate.py                             # explanatory checks
    marimo edit notebooks/compare_controllers.py                  # interactive comparison

## Reproduce Phase 2A

    python experiments/make_ensembles.py                          # scenario sets (recorded in config/ensembles/phase2a/)
    python experiments/mppi_sampling_check.py                     # MPPI sampling sufficiency check
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml   # hours, mostly MPPI; resumable
    python experiments/evaluate_designs.py                        # both families: tables and figures

Ensemble tuning uses worker processes (`workers` in the tuning file) and caches every
run under `results/phase2a/tuning/`; a stopped search continues where it stopped when
the command is run again. The scenario sets and the tuned control file are in the
repository, so `evaluate_designs.py` can be run directly.

Tuning writes `config/control/matched.yaml` and `config/control/multirate.yaml`. Those
files are in the repository, so the tuning step can be skipped. The searches are seeded
and the simulations are deterministic on one machine; across machines and library
versions, floating-point differences can change which candidate wins a close search.
Timing results depend on the host.

## Controlled experiments (Phase 2B)

Robustness, sensitivity and computational studies are YAML files run by one script; the
controller designs are fixed.

    python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --dry-run   # expand and validate
    python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --reduced   # small representative run
    python experiments/run_experiment.py config/experiments/*.yaml --reduced --workers 12        # all 15 reduced studies (minutes)
    python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --workers 12 # full study
    python experiments/plot_experiment.py results/experiments/08_mass_uncertainty_reduced        # figures from the dataset only
    marimo edit notebooks/explore_experiment.py                                                   # interactive inspection

Each run writes a dataset (`runs.csv`, `summary.csv`, conditions, designs, provenance,
log, optional trajectories, figures) to `results/experiments/<name>`; running the
command again resumes it. The reduced versions of all 15 templates are in the
repository under `results/experiments/*_reduced/`. The full Phase 3 matrices have not
been run. See [docs/experiments.md](docs/experiments.md).

## Configuration

- `config/plant/cubesat_6u.yaml`: mass, thrust limit, thrust effectiveness.
- `config/scenarios/*.yaml`: one experiment condition each: nominal and true plant,
  initial state, reference, step and duration, disturbance, measurement model, seeds,
  the control file, metric settings.
- `config/control/*.yaml`: tuned controller settings for the two rate configurations.
  `matched`: every controller at 2 Hz. `multirate`: PID and LQR at 20 Hz, MPPI at 2 Hz,
  MPC at 1 Hz.
- `config/tuning/*.yaml`: the tuning objective and the search spaces.
- `config/ensembles/phase2a.yaml` and `config/ensembles/phase2a/*.yaml`: the ranges and
  the recorded training, validation, regulation and held-out test scenario sets.
- `config/evaluation/phase2a.yaml`: which families and sets the comparison uses.
- `config/experiments/*.yaml`: experiment specifications: controllers and families, base
  scenario, factors and their levels, design, replications and seeds, analysis,
  execution, figures, and a `reduced` variant.

Unknown keys and invalid values are rejected with a message naming the key.

## Earlier model

The repository previously held a 3D attitude model with reaction wheels. It was removed
in this phase; it remains available in the git history up to commit `3242dbf`.
