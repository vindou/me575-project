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

This is Phase 1: model, controllers, tuning, verification and the nominal comparison.
Robustness experiments are Phase 2; their interfaces (true-versus-nominal plant,
disturbances, measurement models, seeds) are in place.

## Documentation

| Document | Content |
|---|---|
| [docs/physical_model.md](docs/physical_model.md) | plant, saturation, equilibrium, feasibility, reachability, parameter table |
| [docs/controller_derivations.md](docs/controller_derivations.md) | the four controllers as implemented; stability; complexity |
| [docs/tuning_methodology.md](docs/tuning_methodology.md) | common objective, search, budgets, selected settings |
| [docs/nominal_results.md](docs/nominal_results.md) | nominal comparison, metric definitions, findings, timing |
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
    python experiments/tune_controllers.py config/tuning/matched.yaml     # about 1.5 h, mostly MPPI
    python experiments/tune_controllers.py config/tuning/multirate.yaml
    python experiments/nominal.py                                 # results, tables, figures
    python experiments/investigate.py                             # explanatory checks
    marimo edit notebooks/compare_controllers.py                  # interactive comparison

Tuning writes `config/control/matched.yaml` and `config/control/multirate.yaml`. Those
files are in the repository, so the tuning step can be skipped. The searches are seeded
and the simulations are deterministic on one machine; across machines and library
versions, floating-point differences can change which candidate wins a close search.
Timing results depend on the host.

## Configuration

- `config/plant/cubesat_6u.yaml`: mass, thrust limit, thrust effectiveness.
- `config/scenarios/*.yaml`: one experiment condition each: nominal and true plant,
  initial state, reference, step and duration, disturbance, measurement model, seeds,
  the control file, metric settings.
- `config/control/*.yaml`: tuned controller settings for the two rate configurations.
  `matched`: every controller at 2 Hz. `multirate`: PID and LQR at 20 Hz, MPPI at 2 Hz,
  MPC at 1 Hz.
- `config/tuning/*.yaml`: the tuning objective and the search spaces.

Unknown keys and invalid values are rejected with a message naming the key.

## Earlier model

The repository previously held a 3D attitude model with reaction wheels. It was removed
in this phase; it remains available in the git history up to commit `3242dbf`.
