# Recovery plan: full CubeSat (four reaction wheels + one thruster)

Branch `full-cubesat-recovery`, started from `09a1058` (`phase4a-consolidation`).
This plan is written before the implementation and fixes its scope. Deviations found
during the work are recorded in the final recovery report, not edited into this file.

## 0. Scope discrepancy

The approved project is a 6U CubeSat with **four reaction wheels (attitude)** and **one
one-directional thruster (translation)**. The repository history shows how the attitude
part was lost:

| Commit | Content |
|---|---|
| `f51a46d` … `b3c0061` | attitude-only plant (quaternion, four wheels), PD, nonlinear MPC, MPPI |
| `c0bbf86` | 1D thruster plant added **next to** the attitude plant |
| `3242dbf` | last commit on `main` history with both plants (separate, not coupled) |
| `f90a6f6` (`albert-dev`) | feedback-linearization LQR for attitude (Navabi & Hosseini) and its benchmark |
| `5a5e3cd` (Phase 1) | attitude plant, its controllers, tests and configs **removed**; 1D plant only |
| `09a1058` (Phase 4A) | everything since Phase 1 is translational-only |

The two plants were never coupled: at `3242dbf` the thrust acted on a separate
one-dimensional model, independent of the attitude. So "recovery" means restoring the
attitude model **and** building the coupling that never existed.

## 1. Required physical system

One rigid body, state (17 stored components, 16 degrees of freedom):

    x = [ r (3, inertial, m) | v (3, inertial, m/s) | q (4, body-to-inertial, [x y z w]) |
          w (3, body, rad/s) | h (4, wheel momenta about the spin axes, N m s) ]

    r_dot = v
    m v_dot = R(q) b_T F + F_d                       F = eta_T * F_max * clip(u_F / F_max, 0, 1)
    q_dot = 1/2 q (x) [w, 0]
    J w_dot = -w x (J w + A h) + A u + r_T x (b_T F) + tau_ext
    h_dot = -u                                       u = eta_w * limited wheel torque (4)

Command u_cmd = [wheel torques (4), thrust (1)]. Parameters: the historical 6U values
(11 kg, J = diag(0.1192, 0.0917, 0.0458) kg m², pyramid at 35.2644° / azimuths 45, 135,
225, 315°, 4 mN m and 15 mN m s per wheel, 0.1 N thrust, −10 mN benchmark force along the
positioning axis). The thrust line passes through the centre of mass in the baseline
(r_T = 0, an assumption); an offset is supported but is not studied beyond a test.

Task: move 1 m along an inertial axis **a** while holding the attitude q_ref that points
the body-fixed thrust axis b_T along **a**. Lateral position and velocity are propagated
and reported; there is no lateral actuator and no lateral guidance.

## 2. Recovered components

From `origin/albert-dev` (= `3242dbf` + Albert's commit), restored as the package
`cubesat_sim/attitude/` with only import paths changed:

- `dynamics.py`, `config.py`, `sim.py` — attitude-only plant (historical reference model)
- `controller.py` — PD and **Albert's feedback-linearization LQR** (`fl_terms`,
  `lqr_double_integrator`, `fl_lqr_controller`)
- `horizon.py`, `mpc.py`, `mppi.py` — attitude nonlinear shooting MPC and MPPI
- `viz.py` — 3D spacecraft / wheel visualization
- `cubesat_sim/quaternion.py` — shared by the attitude package and the integrated plant
- configs under `config/attitude/` (6U, coupled, Navabi benchmark and its control file,
  controller settings); historical tests under `tests/attitude/`
  (dynamics, quaternion, physics, integrator, limits, JAX, horizon controllers, FL-LQR)

The attitude package stays runnable on its own: it is the reference for the Navabi &
Hosseini benchmark and for the "integrated plant reduces to the attitude plant" test.

## 3. Components that stay unchanged

- The 1D plant (`thruster1d.py`), its four controllers, its metrics, tuning files, frozen
  designs (`config/control/matched.yaml`, `ensemble_matched.yaml`, `multirate.yaml`),
  datasets (`results/phase*`), phase documents and all 565 tests. They are kept as the
  **reduced-order regression model** and as historical evidence.
- Generic machinery: `noise.py`, `evaluation.py` (cache, workers), `runner.py`,
  `experiments.py` (declarative experiments), `stats.py` statistics, `ensemble_tuning.py`
  stages, `tuning.py` search, `benchmarking.py` timing statistics.

## 4. Components that are generalized

A scenario gains a `model` key (`thruster_1d`, the default, or `cubesat`). The generic
entry points dispatch on it; nothing in the 1D path changes behaviour.

| Entry point | Generalization |
|---|---|
| `config.scenario_from_dict` | builds a `cubesat` scenario (plant, 17-state x0, reference, force and torque disturbances, sensor model) |
| `controllers.build_controller` | integrated controllers registered per model |
| `sim.simulate`, `simulate_batch` | integrated rollout (same multi-rate zero-order-hold schedule) |
| `metrics.result_metrics`, `window_metrics` | attitude + translation + actuator metrics |
| `stats.classify` | outcome classes with attitude and translation objectives |
| `tuning` objectives | combined attitude/translation objective, scenario-relative scales |
| `ensembles` | rotational and translational variables |
| `benchmarking.benchmark_controller` | integrated closed loop |
| `viz` | attitude, wheels, axial and lateral motion; 3D view |

New code lives in `cubesat_sim/integrated/` (plant, simulation, scenario, sensors,
disturbances, metrics, controllers, ensembles, analysis).

## 5. Controller integration

Every family commands all four wheels and the thruster from the measured 17-state.
Common conventions: disturbance-blind, nominal model only, actuator limits enforced by
the plant, same reference task and measurements, same update interval.

| Family | Attitude | Translation (axial p = a·r, v = a·v) | Coupling used by the controller |
|---|---|---|---|
| PID | quaternion-error PID (PD + optional integral, conditional anti-windup), minimum-norm wheel allocation | existing PID law | thrust inhibited while the thrust axis is outside a gate angle |
| LQR | Albert's feedback-linearization LQR, executed at the update rate | existing discrete LQR | same gate |
| MPC | one nonlinear shooting problem over the integrated nominal model, 5 inputs, optax L-BFGS, bounded parameterization, warm start | same problem | predicted through R(q) |
| MPPI | one annealed, median-normalized sampler over the same model and cost; wheel noise projected off the allocation null space; separate noise scales for wheels and thrust | same problem | predicted through R(q) |

If the unified predictive problems turn out impractical, a structured
attitude/translation MPC is the documented fallback; no family falls back to another
family's attitude loop.

## 6. Results to regenerate

All of Phases 1–3C are regenerated for the integrated plant in a reduced, representative
form (the historical translational matrices are not repeated):

- nominal and ensemble tuning, frozen designs, held-out comparison;
- 3A: nominal maneuvers (attitude-only, aligned translation, combined, off-axis), force
  and torque disturbances, plant parameters, long-duration regulation;
- 3B: sensor noise (attitude, rate, position, velocity, combined), maneuver
  generalization, combined uncertainty;
- 3C: latency benchmark on one host, update interval, horizon, iterations, samples;
- analysis: controllability, local and sampled-data stability, structural limits.

Namespaces: `results/phase*` historical translational-only (untouched),
`results/attitude_benchmark/` recovered attitude-only, `results/integrated/` corrected
system. A manifest states which earlier findings still apply, were reproduced, or are
superseded.

## 7. Verification and completion criteria

- R1: plant tests (quaternion, thrust rotation, angular and linear momentum balances,
  limits, allocation rank/null space, reduction to the 1D and attitude-only equations,
  integration convergence); historical attitude tests and the Navabi benchmark pass.
- R2: each family drives all five actuators on a combined maneuver; derivations written.
- R3: nominal and ensemble designs tuned with a combined objective; frozen with hashes.
- R4: experiments executed, audited (missing/duplicate runs, quaternion norm, limits,
  momentum bookkeeping, finite metrics, classification), figures regenerated.
- R5: `docs/project_reference.md` rewritten for the integrated system; the Phase 4A
  version kept as `docs/historical/`; README updated; recovery report.

Out of scope (unchanged from the request): orbital mechanics, flexible modes, extra
propulsion, momentum unloading, estimators, adaptive or learning control, formal
nonlinear proofs, exhaustive sweeps. All verification is numerical; no hardware exists.
