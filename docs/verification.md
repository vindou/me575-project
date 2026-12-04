# Verification

## Running the tests

    python -m pytest                          # fast tests (default)
    python -m pytest -m slow                  # slow tests only
    python -m pytest -m "slow or not slow"    # everything

Slow tests are closed-loop convergence runs, multi-seed MPPI runs, and tests that start
the command-line scripts and notebooks as subprocesses. `pytest.ini` deselects them by
default.

## Last recorded run

2026-12-04, Apple-silicon laptop (macOS, arm64), CPU, float64. Python 3.14.6, jax
0.11.2, optax 0.2.8, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, plotly 7.1.0, marimo
0.25.1, pytest 9.1.1.

| Command | Collected | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| `python -m pytest` | 262 (17 slow deselected) | 262 | 0 | 0 | 92 s |
| `python -m pytest -m "slow or not slow"` | 279 | 279 | 0 | 0 | 172 s |

These are the runs for the Phase 2A commit, with all four ensemble designs in
`config/control/ensemble_matched.yaml`. Phase 1 recorded 224 and 239 items; Phase 2A
added 40 (`test_ensembles.py`, `test_ensemble_tuning.py`). One Phase 1 expectation was
corrected: `test_plant.py` matched the old wording of an error message that Phase 2A
changed when the minimum-time formula gained an initial velocity; the check itself (a
zero external force is rejected) is unchanged.

Both runs were made while other jobs used the machine, so the times are upper
estimates. The complete run was made with the final tuned settings in
`config/control/`. No test was removed, skipped or loosened to obtain this result.
During development several tests failed first; each case was resolved by fixing the
code (for example a NaN in the MPPI weights when all sample costs are equal, and a
search range that exceeded its bound by rounding) or by correcting an expectation that
was physically wrong, in which case the corrected physics became the test (for example:
without an opposing force, an overshoot is permanent).

Numbers of tests are pytest items; parametrized tests count once per parameter set.

## What is tested

| File | Items (slow) | Scope |
|---|---|---|
| `test_plant.py` | 24 | state derivative; duty cycle and force limits for negative, interior and excessive commands; effectiveness; closed-form motion under constant forces; RK4 against the exact zero-order-hold step; step-size independence; linear model matrices; equilibrium conditions and hold thrust; acceleration authority and minimum time; permanent overshoot without an opposing force; parameter validation; `jax.grad` and `vmap` through a rollout |
| `test_sim.py` | 43 | controller runs only at update instants and the command is held; array lengths and no controller update at the final time; rejected durations and intervals; no state shared between runs; no recompilation for equal structure; identity, perturbed, noisy and stateful measurement models (the controller receives the perturbed state while the plant keeps the true one); piecewise, pulse, sinusoid, function and stochastic disturbances acting on the plant only; independence of the three random streams; true plant separate from the nominal model; result save/load; configuration loading and validation |
| `test_metrics.py` | 7 | first-order response against analytical values; overshoot and steady-state window; RMS of a sinusoid; no settling time for unsettled runs; actuation metrics on exact intervals; non-finite runs; settings validation |
| `test_controllers_common.py` | 41 (4) | registry; common interface and state; reset and determinism; `jit` and `vmap`; sign of the response to a tracking error; zero command at the reference; schedule and limits in closed loop; reproducibility; the controller's design depends on the nominal model only; the tuned controllers on the nominal scenario |
| `test_pid.py` | 19 | pole-placement gains and characteristic polynomial; placed poles of the closed-loop matrix; Routh–Hurwitz; control law with manual gains; integration with the controller interval; unsaturated loop against the linear discrete model; rejection of a constant force; anti-windup at the upper and at the lower limit; invalid settings |
| `test_lqr.py` | 23 | exact discretization; controllability and detectability; Riccati residual and gain; optimality of the gain against perturbed gains; feedback sign; effect of the weights; unsaturated loop against the linear closed loop; steady-state offset $-F_d/K_p$; cases where that relation does not apply; saturated law differs from the linear law; invalid settings |
| `test_mpc.py` | 33 (2) | prediction against the plant without disturbance; the model has no disturbance and uses nominal parameters; stage and terminal cost by hand; bounded parameterization; gradient against finite differences; solver against the exact optimum; iteration budgets; first action applied and warm start shifted; non-finite measurement handled; closed-loop diagnostics and limits; holds short of the reference under the unknown force; permanent overshoot with a short horizon and no braking force; invalid settings |
| `test_mppi.py` | 24 (1) | sample dimensions, unperturbed sample and clipping; noise knots; sample costs equal the shared cost; weights and their numerical stability; annealing schedule; sample trace; first action and warm start; seeds and reset; closed-loop diagnostics and limits; performance over several seeds; invalid settings and seeds |
| `test_tuning.py` | 7 | objective terms; infeasible and unsettled candidates; objective validation; sampling and range shrinking; reproducible search that records every candidate; rejected and stochastic candidates; the tuning files |
| `test_ensembles.py` | 19 | seeded and reproducible sampling; ranges; space filling; the anchor is the base scenario; recorded sets load back identically; training, validation and test sets share no seed, id, operating point or noise seed; the scenarios an ensemble builds (true plant, force, noise, seeds) with the nominal plant unchanged; minimum time with an initial velocity |
| `test_ensemble_tuning.py` | 21 (2) | batch simulation equals single simulations for every controller; scenario-relative scales; mean–CVaR aggregate against hand values; infeasible and unsettled runs; regulation score; run keys; the evaluator's cache, resumption after a truncated file and compressed archive; worker processes; paired environment seeds across controllers; staged search with a small budget (reproducible, records every candidate, pinned designs, held-out sets never read); the two design families load through the factory |
| `test_benchmarking_viz.py` | 10 | latency statistics; benchmark states follow the simulated loop; synthesis timing; timing metadata; fixed styles; nominal figures; generic experiment figures; interactive figure and table |
| `test_scripts.py` | 8 (8) | `run_sim.py` for each controller and with bad input; the tuning script without writing; both notebooks run as scripts |

## Independent checks used

- **Plant.** Closed-form constant-acceleration motion and the exact matrix-exponential
  step.
- **LQR.** The Riccati residual, eigenvalues of $A_d - B_dK$, comparison of the
  infinite-horizon cost of the gain against perturbed gains, and the analytical offset.
- **MPC.** The exact optimum of the same problem from `scipy.optimize.lsq_linear`
  (a different algorithm and a different formulation, built from explicit sensitivity
  matrices instead of the rollout), and central finite differences for the gradient.
- **MPPI.** Sample costs are recomputed with the shared cost function;
  closed-loop behaviour is checked statistically over seeds.
- **Simulation.** Counting controller calls and comparing hold patterns sample by
  sample; analytical impulse of piecewise disturbances.

## Not covered

- Robustness to noise, parameter error and time-varying disturbances is not evaluated
  in this phase; the tests check only that these interfaces work.
- Timing tests check structure and plausibility, not absolute values.
- Figures are checked for successful drawing and consistent styles, not for appearance;
  appearance was inspected manually.
- The interactive notebooks are executed as scripts; their widgets are not exercised.
- No test runs on a GPU or in single precision.
