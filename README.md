# ME 575 project: 6U CubeSat with four reaction wheels and one thruster

A 6U CubeSat (11 kg) is controlled by **four reaction wheels** (attitude) and **one
body-fixed thruster that pushes in one direction only** (translation). The direction of
the thrust in space is set by the attitude, so the two control problems are coupled: the
spacecraft has to point before it can move, and thrust delivered while it points the
wrong way leaves a lateral velocity that can be removed only by re-pointing the thrust
axis on purpose, which the controllers here do not do.

Four controller families command all five actuators and are compared on the same
simulated maneuvers:

| Controller | Attitude | Translation | Coupling |
|---|---|---|---|
| PID | quaternion-error PID with a slew-rate limit | axial PID | pointing gate on the thrust |
| LQR | feedback-linearization LQR (after Navabi and Hosseini) | discrete axial LQR, no integral state | pointing gate on the thrust |
| MPC | one nonlinear shooting problem over wheels and thrust (L-BFGS) | same problem | prediction model and cost |
| MPPI | one annealed sampling problem over wheels and thrust | same problem | prediction model and cost |

Each family is tuned twice, on the nominal maneuver and on an ensemble of scenarios,
which gives eight frozen designs. The controllers know the nominal model, the reference
and the measured state. They are never told the external force or torque or the true
plant parameters.

**Everything in this repository is numerical simulation.** There is no hardware, and no
result is a statement about flight readiness or six-degree-of-freedom controllability.
The constant −10 mN force used in the benchmark is a hypothetical condition that gives
the one-directional thruster something to brake against; it is not an orbital
environment force. The controllers hold one fixed attitude reference and do not plan
reorientations, so in these experiments braking comes only from that force. That is a
limit of the prescribed task, not of the spacecraft: it could brake by turning its
thrust axis around (at least 360 s at the 0.5 deg/s rate limit, by analysis; not
simulated). See [docs/integrated_model.md](docs/integrated_model.md), Section 4.

## Where to start

| Document | Content |
|---|---|
| [docs/project_reference.md](docs/project_reference.md) | **Consolidated technical reference of the integrated study.** Start here |
| [docs/recovery_report.md](docs/recovery_report.md) | what the full-scope recovery did, what it found, what it superseded |
| [docs/integrated_model.md](docs/integrated_model.md) | equations of motion, parameters, actuator limits, actuator authority at four levels (actuator, one instant, prescribed task, spacecraft over a maneuver) |
| [docs/literature_review.md](docs/literature_review.md) | literature basis of the spacecraft class, hardware and controllers; parameter provenance; claim-to-source table; references recommended for the report |
| [docs/integrated_controllers.md](docs/integrated_controllers.md) | the four controller families and their derivations; what can be said about stability |
| [docs/requirements.md](docs/requirements.md) | frozen requirements and benchmark objectives; hard limits against soft penalties |
| [docs/integrated_tuning.md](docs/integrated_tuning.md) | objective, scenario ensembles, search, frozen designs |
| [docs/recovery_methodology.md](docs/recovery_methodology.md) | how the experiments compare the designs (written before the runs) |
| [docs/recovery_results.md](docs/recovery_results.md) | tuning, disturbance, plant, noise, generalization and computation results |
| [results/MANIFEST.md](results/MANIFEST.md) | which result folder belongs to which model; reused, reproduced and superseded results |
| [docs/recovery_plan.md](docs/recovery_plan.md) | scope discrepancy and the plan of the recovery |

## Results in brief

From the corrected experiments of the eight frozen designs (21 datasets, 2432 simulated
runs; [docs/recovery_results.md](docs/recovery_results.md)):

- All eight designs complete the nominal maneuver (20° slew, 1 m, −10 mN) within 600 s.
  Only the PID meets every objective; LQR, MPC and MPPI keep a steady position offset of
  6 to 19 mm because they have no integral action and no disturbance estimate.
- Under a constant torque the PID holds the attitude; the others show an offset
  proportional to the torque, largest for MPPI.
- MPC and MPPI thrust before the axis is aligned and leave 1.4 to 6.2 mm/s of lateral
  speed that no controller removes afterwards (that would take a deliberate re-pointing).
- On 32 held-out scenarios both PID designs and the ensemble MPC settle all of them, LQR
  two thirds, MPPI about one in nine.
- No design can stop without an opposing force or finish a 90° slew within 600 s. These
  are limits of the prescribed task (fixed attitude reference, 0.5 deg/s rate limit) and
  of controllers without maneuver planning, not of the spacecraft.
- No design can hold attitude once the wheels are full; nothing in the model unloads
  momentum.
- Median update latencies on one shared host: 0.1 ms (PID, LQR), 11 to 13 ms (MPC), 91
  to 93 ms (MPPI), against a 500 ms update interval. Measurements, not guarantees.

## Models in the repository

| Model | Code | Role |
|---|---|---|
| Integrated (wheels and thruster) | `cubesat_sim/integrated/` | the approved project |
| Attitude only (rigid body and four wheels) | `cubesat_sim/attitude/` | literature benchmark of the feedback-linearization law |
| Translational only (1D thruster) | `cubesat_sim/thruster1d.py` and the top-level controllers | reduced-order model along the positioning axis; the study of Phases 1 to 4A |

The translational-only study came first and treated the attitude as fixed and aligned.
Its results are kept unchanged and are valid for the one-axis model; the lower half of
this file describes it.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Developed and tested with Python 3.14. Everything runs on the CPU in double precision.

## Run the integrated model

    python run_sim.py config/integrated/scenarios/nominal_combined.yaml --controller pid
    python run_sim.py config/integrated/scenarios/nominal_combined.yaml --controller mpc
    marimo edit notebooks/attitude/view_run.py            # attitude-only model, interactive

## Reproduce the integrated study

    python -m pytest                                      # fast tests
    python -m pytest -m "slow or not slow"                # all tests

    # scenario sets (recorded in config/integrated/ensembles/)
    python experiments/make_ensembles.py config/integrated/ensembles/recovery.yaml
    python experiments/make_ensembles.py config/integrated/ensembles/nominal.yaml

    # searches (resumable; MPC and MPPI take hours on 12 cores)
    python experiments/tune_ensemble.py config/integrated/tuning/nominal.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/ensemble.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/nominal_r2.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/ensemble_r2.yaml --no-write
    python experiments/freeze_designs.py                  # control files and frozen.json
    python experiments/freeze_designs.py --check          # verify them against the reports
    python experiments/tuning_summary.py

    # analysis and benchmarks that need no search
    python experiments/integrated_analysis.py             # authority, controllability, sampled-data stability
    python experiments/attitude_benchmark.py              # Navabi and Hosseini benchmark
    python experiments/reduced_order_check.py             # the integrated loop reproduces the 1D results

    # experiments (hours on 12 cores, mostly MPC and MPPI; resumable)
    python experiments/run_experiment.py config/integrated/experiments/*.yaml --workers 12 --no-figures
    # timing: alone on one machine; never compare hosts
    python experiments/integrated_benchmark.py
    python experiments/integrated_audit.py                # dataset integrity
    python experiments/integrated_report.py               # tables, figures, catalog
    python experiments/integrated_pivots.py               # level-by-design tables (report/pivots.md)

The frozen control files, the scenario sets and the search reports are in the
repository, so every step after the searches can be run directly. Searches are seeded
and the simulations are deterministic on one machine; across machines and library
versions floating-point differences can change which candidate wins a close search.
Timing results depend on the host.

## Configuration of the integrated study

- `config/integrated/plant/cubesat_6u.yaml`: mass, inertia, wheel geometry and limits,
  thruster.
- `config/integrated/scenarios/*.yaml`: nominal combined, attitude-only,
  translation-only and off-axis maneuvers.
- `config/integrated/control/{nominal,ensemble}.yaml`, `frozen.json`: the eight frozen
  designs and their hashes.
- `config/integrated/tuning/*.yaml`: objective, search spaces, budgets (two rounds).
- `config/integrated/ensembles/`: ranges and recorded training, validation, regulation
  and held-out test sets.
- `config/integrated/experiments/*.yaml`: the 21 experiment specifications.

---

## Historical: the translational-only study (Phases 1 to 4A)

The rest of this file is the README of the one-axis study, kept for reproduction. In
that study a point mass moves along one axis, the attitude is assumed fixed and aligned,
and the controllers command the thruster only.


A point mass (11 kg, 6U-class) moves along one axis. Its single thruster pushes in the
positive direction only, between 0 and 0.1 N. A constant external force of −10 mN
opposes it; this is a hypothetical benchmark condition, and in this fixed-attitude
model it is the only way the vehicle can decelerate. Four controllers move the mass 1 m and hold it there:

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
- **Phase 2B** (done): one declarative framework for all controlled experiments.
- **Phase 3A** (done): the canonical family comparison regenerated with the final
  simulation code, and the full disturbance-rejection and plant-robustness experiments
  (constant force, sinusoidal force, force pulse, mass, thrust limit and effectiveness,
  long-duration regulation) with their analysis.
- **Phase 3B** (done): measurement-noise robustness (position, velocity, joint), a
  covariance analysis of the sampled loop, maneuver generalization (displacement,
  displacement and force, initial velocity) and combined uncertainty inside and beyond
  the training ranges.
- **Phase 3C** (done): timing benchmark of every controller on one host, update-interval
  sensitivity with a sampled-data stability analysis, and sensitivity of the MPC to its
  horizon and iteration budget and of the MPPI to its samples, horizon, rounds and
  temperature, with performance against computation.

Two design families are kept side by side, both loaded through the same factory:

| Family | Control file | Tuned on |
|---|---|---|
| nominal (Phase 1) | `config/control/matched.yaml`, `config/control/multirate.yaml` | the nominal scenario |
| ensemble (Phase 2A) | `config/control/ensemble_matched.yaml` | 32 training scenarios, selected on 32 validation and 8 long-duration scenarios |

### Documentation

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
| [docs/phase3a_methodology.md](docs/phase3a_methodology.md) | Phase 3: frozen methodology (outcome classes, metrics, aggregation, experiment definitions, hypotheses), written before the runs |
| [docs/phase3a_analysis.md](docs/phase3a_analysis.md) | Phase 3A: derivations (authority, minimum time, braking, offsets, local modes, disturbance response) |
| [docs/phase3a_results.md](docs/phase3a_results.md) | Phase 3A: consistency audit, canonical dataset, results and interpretation of every experiment |
| [docs/phase3b_methodology.md](docs/phase3b_methodology.md) | Phase 3B: frozen methodology for the noise and generalization experiments, written before the runs |
| [docs/phase3b_analysis.md](docs/phase3b_analysis.md) | Phase 3B: derivations (noise covariance of the sampled loop, clipping bias, braking distance) |
| [docs/phase3b_results.md](docs/phase3b_results.md) | Phase 3B: results and interpretation of every experiment |
| [docs/phase3c_methodology.md](docs/phase3c_methodology.md) | Phase 3C: frozen methodology for the computation, update-interval and sensitivity experiments, written before the runs; corrections found afterwards in its last section |
| [docs/phase3c_analysis.md](docs/phase3c_analysis.md) | Phase 3C: derivations (operation counts, stability limits of the sampled loop, receding-horizon offset, optimality gap, MPPI weights) |
| [docs/phase3c_results.md](docs/phase3c_results.md) | Phase 3C: timing, stability and sensitivity results, hypotheses, limitations |
| [docs/project_reference_translational_only.md](docs/project_reference_translational_only.md) | Phase 4A: consolidated reference of the translational-only study (historical) |
| [docs/literature_review.md](docs/literature_review.md) | literature basis of the integrated spacecraft, parameter provenance, claim-to-source table |
| [docs/references.bib](docs/references.bib), [docs/source_verification.md](docs/source_verification.md) | BibTeX database (publication fields only); what was read of each source |
| [docs/architecture.md](docs/architecture.md) | code structure and interfaces |
| [docs/verification.md](docs/verification.md) | test suite, what it covers, last recorded run |

### Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Developed and tested with Python 3.14. Everything runs on the CPU in double precision.

### Run one controller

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

### Reproduce Phase 1

    python -m pytest                                              # fast tests
    python -m pytest -m "slow or not slow"                        # all tests
    python experiments/tune_controllers.py config/tuning/matched.yaml     # about 1 h, mostly MPPI
    python experiments/tune_controllers.py config/tuning/multirate.yaml
    python experiments/nominal.py                                 # results, tables, figures
    python experiments/investigate.py                             # explanatory checks
    marimo edit notebooks/compare_controllers.py                  # interactive comparison

### Reproduce Phase 2A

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

### Controlled experiments (Phase 2B)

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
repository under `results/experiments/*_reduced/`. These templates were not run in
full: the full studies were run from the Phase 3A, 3B and 3C experiment files (sections
below), which supersede them. See [docs/experiments.md](docs/experiments.md).

### Phase 3A experiments

    # the canonical family comparison (the Phase 2A evaluation with the final code)
    python experiments/evaluate_designs.py config/evaluation/phase3a_canonical.yaml --workers 12
    # every Phase 3A experiment, full size (about 3700 runs; hours on 12 cores)
    python experiments/run_experiment.py config/experiments/phase3a/*.yaml --workers 12
    # old against new simulation code on the Phase 2A sets, with and without noise
    python experiments/phase3a_consistency.py --root . --noise off --out results/phase3a/consistency/new_noise_off.json
    # dataset integrity, then all tables, figures and numbers of the report
    python experiments/phase3a_audit.py
    python experiments/phase3a_analysis.py

Datasets are in `results/phase3a/<experiment>/`, the report tables (CSV and LaTeX),
figures (PDF, SVG, PNG) and `numbers.json` in `results/phase3a/report/`. See
[docs/phase3a_results.md](docs/phase3a_results.md).

### Phase 3B experiments

Measurement noise (G, H, I), maneuver generalization (J, J2, K), combined uncertainty
(L, M) and two diagnostics (N1, N2); 12 696 runs, about 20 core-hours.

    python experiments/make_ensembles.py config/ensembles/phase3b.yaml   # reproduces the recorded sets
    python experiments/run_experiment.py config/experiments/phase3b/*.yaml --workers 12
    python experiments/phase3b_audit.py
    python experiments/phase3b_analysis.py

Datasets are in `results/phase3b/<experiment>/`, tables, figures and `numbers.json` in
`results/phase3b/report/`; the four curated report figures are
`results/phase3b/report/figures/report_*.pdf`. See
[docs/phase3b_results.md](docs/phase3b_results.md).

### Phase 3C experiments

Timing benchmark (N), update interval and sampled-data stability (O), MPC horizon (P) and
iteration budget (Q), MPPI samples (R), MPPI horizon, rounds and temperature (S);
2105 closed-loop runs. The 20 Hz MPPI runs of `O2_update_interval_mppi` dominate
the run time (hours on a 12-core machine); everything else takes minutes.

    python experiments/run_experiment.py config/experiments/phase3c/*.yaml --workers 12
    # timing: on one machine with nothing else running; never mix hosts
    python experiments/phase3c_benchmark.py --output results/phase3c/benchmark
    python experiments/phase3c_audit.py
    python experiments/phase3c_analysis.py

Closed-loop datasets are in `results/phase3c/<experiment>/` and record no latency.
Timing data are in `results/phase3c/benchmark*/` (one folder per session and host, each
with its `environment.json`); tables, the three figures and `numbers.json` are in
`results/phase3c/report/`. The frozen design files are not modified: every other setting
is a sensitivity variant set by the experiment file, and the fixed-gain LQR diagnostic
lives in `config/control/phase3c/`. Measured times are wall-clock samples on a
general-purpose operating system and give no real-time guarantee. See
[docs/phase3c_results.md](docs/phase3c_results.md).

### Configuration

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

### Earlier model

Phase 1 removed a 3D attitude model with reaction wheels from the repository (history up
to commit `3242dbf`). The full-scope recovery restored it in `cubesat_sim/attitude/` and
`tests/attitude/`; see the top of this file.
