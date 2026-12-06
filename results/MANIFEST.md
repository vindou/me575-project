# Results manifest

Which result folders belong to which model, and what the full-scope recovery
(`docs/recovery_plan.md`) did with each. Every result in this repository comes from
numerical simulation.

## Namespaces

| Namespace | Model | Status |
|---|---|---|
| `results/tuning/`, `results/nominal/`, `results/nominal_matched/`, `results/nominal_multirate/`, `results/investigations/`, `results/phase2a/`, `results/experiments/`, `results/phase3a/`, `results/phase3b/`, `results/phase3c/` | **historical, translational only**: one-axis thruster model, attitude assumed fixed and aligned | kept unchanged |
| `results/attitude_benchmark/` | **recovered, attitude only**: rigid body with four reaction wheels, no thruster (literature benchmark of the feedback-linearization law) | regenerated in the recovery with the restored code |
| `results/integrated/` | **corrected, integrated**: four reaction wheels and one body-fixed thruster | new in the recovery |

Documents follow the same split: `docs/project_reference_translational_only.md` and the
`docs/phase*.md`, `docs/nominal_results.md`, `docs/tuning_methodology.md`,
`docs/ensemble_tuning.md` files describe the historical study;
`docs/project_reference.md` and the `docs/integrated_*.md`, `docs/requirements.md`,
`docs/recovery_*.md` files describe the integrated study.

## What happened to the historical results

| Historical result | Status in the integrated study | Evidence |
|---|---|---|
| 1D plant, equilibrium, minimum-time and reachability analysis (`docs/physical_model.md`) | **Valid** as the reduced-order model along the positioning axis when the thrust axis is aligned and fixed | `tests/test_integrated_plant.py::test_reduces_to_the_1d_translational_plant_at_fixed_aligned_attitude` |
| Nominal PID and LQR runs of the translational study (`results/nominal_matched/`) | **Reproduced** exactly by the integrated closed loop with the same axial gains from an aligned rest state (position difference 0 m; same settling time and steady error as the stored metrics) | `results/integrated/reduced_order_check.md` |
| PID, LQR, MPC, MPPI designs of `config/control/` | **Superseded** as designs for the approved system: they command the thruster only. Kept as the frozen designs of the historical study. The integrated designs are in `config/integrated/control/` | `docs/integrated_tuning.md` |
| Phase 2A ensemble tuning and family comparison | **Superseded** for the approved system by the integrated tuning; the method is reused | `docs/integrated_tuning.md` |
| Phase 3A disturbance and plant experiments (force, sinusoid, pulse, mass, thrust) | **Valid only for the 1D model.** The integrated study repeats force, mass and thrust effectiveness and adds torque, inertia, wheel effectiveness and thrust-line offset. Sinusoidal and pulse force experiments were not repeated | `docs/recovery_results.md` |
| Phase 3B noise and generalization experiments | **Valid only for the 1D model.** The integrated study repeats position and velocity noise, displacement and combined uncertainty and adds attitude and rate noise and initial attitude conditions. Initial-velocity sweeps, expanded envelopes and long noisy runs were not repeated | `docs/recovery_results.md` |
| Phase 3C timing benchmark | **Not comparable.** It timed thruster-only controllers. The integrated controllers were timed again on one host; the two sets of timings must not be compared as like for like | `results/integrated/phase3c/benchmark/` |
| Phase 3C update-interval, horizon, iteration and sample sensitivities | **Valid only for the 1D model.** Repeated in reduced form for the integrated controllers. The 1D sampled-data stability analysis of the axial loop still applies to the axial loop of the integrated PID and LQR families | `docs/recovery_results.md`, `results/integrated/analysis/` |
| Historical attitude tests and the literature benchmark of the earlier attitude branch | **Restored and passing** (159 tests); benchmark regenerated | `tests/attitude/`, `results/attitude_benchmark/navabi.json` |

"Valid only for the 1D model" means: the numbers are correct for a spacecraft whose
attitude is perfect, and they are an optimistic bound for the approved system, in which
the translation has to wait for, and is disturbed by, the attitude.

## Integrated results

| Folder | Content |
|---|---|
| `results/integrated/tuning/` | search reports of the eight designs, `summary.md` |
| `results/integrated/analysis/` | actuator structure, controllability, sampled-data stability of the PID and LQR loops |
| `results/integrated/reduced_order_check.*` | reproduction of the 1D results by the integrated loop |
| `results/integrated/phase3a/` | nominal cases, force, torque, plant variations, long duration |
| `results/integrated/phase3b/` | sensor noise, generalization, held-out test ensembles |
| `results/integrated/phase3c/` | timing benchmark, update interval, horizon, iterations, samples |
| `results/integrated/report/` | tables, figures, `report.md` (catalog), `pivots.md` (level-by-design tables), `summary.json` |
| `results/integrated/audit.md` | bookkeeping audit of all integrated datasets |
