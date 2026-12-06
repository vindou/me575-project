# Verification

## Running the tests

    python -m pytest                          # fast tests (default)
    python -m pytest -m slow                  # slow tests only
    python -m pytest -m "slow or not slow"    # everything

Slow tests are closed-loop convergence runs, multi-seed MPPI runs, and tests that start
the command-line scripts and notebooks as subprocesses. `pytest.ini` deselects them by
default.

## Last recorded run

2026-12-05, Apple-silicon laptop (macOS, arm64), CPU, float64, after the full-scope
recovery (integrated model, restored attitude package).

| Command | Collected | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| `python -m pytest` | 767 (28 slow deselected) | 767 | 0 | 0 | 348 s |
| `python -m pytest -m slow` | 28 | 28 | 0 | 0 | 159 s |

These runs were made after the last change of the recovery (stages R4 and R5 changed
scripts and documents only, not the package or the tests; the fast run was made with
other work on the machine). Total 795 tests. The recovery added 230 items (5 slow): 159 restored attitude tests
(`tests/attitude/`) and 71 items in `test_integrated_plant.py`,
`test_integrated_controllers.py` and `test_integrated_tuning.py` (26, 16 and 12 test
functions, some parametrized). No test of the translational-only study was changed,
removed or loosened; its 565 tests still pass. See "Integrated model" below for what the
new tests cover.

### Record before the recovery (translational-only study)

2026-12-04, same machine. Python 3.14.6, jax
0.11.2, optax 0.2.8, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, plotly 7.1.0, marimo
0.25.1, pytest 9.1.1.

| Command | Collected | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| `python -m pytest` | 542 (23 slow deselected) | 542 | 0 | 0 | 226 s |
| `python -m pytest -m "slow or not slow"` | 565 | 565 | 0 | 0 | 321 s |

These are the runs for Phase 3C, made after the last change to the package and the tests
(the analysis and audit scripts, which have no tests of their own, changed afterwards).
Phase 3C added 64 items in `test_phase3c.py` (1 slow); no existing test was changed,
removed or loosened. The Phase 3B record was 479 fast and 501 in total. Phase 3B
added 22 items in `test_phase3b.py` (2 slow); no existing test was changed, removed or
loosened. The Phase 3A record was 459 fast and 479 in total. Phase 3A
added 44 items in `test_phase3a.py`; no existing test was changed, removed or loosened.
The Phase 2B record was 415 fast and 435 in total, made with the reduced experiment datasets present
(without any dataset under `results/experiments` the notebook test for
`explore_experiment.py` is skipped: 434 passed, 1 skipped). History of the item count:
Phase 1 239, Phase 2A 279 (40 added in `test_ensembles.py` and
`test_ensemble_tuning.py`), Phase 2B 435 (156 added in `test_noise_models.py`,
`test_experiment_metrics.py`, `test_experiments.py` and `test_scripts.py`), Phase 3A 479
(44 added in `test_phase3a.py`), Phase 3B 501 (22 added in `test_phase3b.py`), Phase 3C
565 (64 added in `test_phase3c.py`).

Existing tests changed in Phase 2A and 2B, and why:

- `test_plant.py`: matched the old wording of an error message that Phase 2A changed
  when the minimum-time formula gained an initial velocity. The check itself (a zero
  external force is rejected) is unchanged.
- `test_ensembles.py`: "a measurement model with zero noise equals the identity" was an
  exact comparison and is now a comparison to $10^{-12}$ m. The time-indexed noise
  model adds `0 * sample` instead of branching, which differs from the identity by
  rounding ($10^{-16}$).
- `test_sim.py`: a stochastic force in a test scenario now states its sampling
  interval, which the model requires.

During Phase 2B the new tests found: a metric name in six templates that does not exist
(`ss_error_m`), which produced empty figures and led to the validation of metric and
factor names; a job format change that broke a direct caller of `run_job` (made
backward compatible); and a design-family file without a controller being detected
only at run time (now at load time).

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
| `test_noise_models.py` | 31 | sinusoid magnitude, frequency and phase; constant plus sinusoid; activation windows with absolute-time phase; multisine; step and pulse timing in the recorded force history; composition; rejected components; white and Gauss–Markov force statistics (mean, standard deviation, autocorrelation against $e^{-k\Delta/\tau}$), hold and activation; reproducibility and seeding; independent sub-streams of summed components; force history independent of the plant step; intervals without braking or forward authority against the analytical duration; measurement noise distribution (bias, standard deviations, channel correlation, whiteness); temporally correlated measurement noise; percent levels with fixed scales; controllers at 2 Hz and 4 Hz receive the same perturbation at common instants; common random numbers across PID, LQR and MPPI; each of the three seeds changes its own stream only |
| `test_experiment_metrics.py` | 24 | synthetic data with known answers: harmonic fit (amplitude, phase, bias; in noise and with a second harmonic), gain and phase sign convention, whole-period window after the transient, transient flag, zero amplitude, phase wrapping; recovery time of an exponential return, undefined recovery, deviation relative to the pre-event error; drift, bias and error statistics of a linear error; saturation fractions and thrust statistics; boundedness flag; mean, standard deviation, quantiles, CVaR and $t$ interval against closed forms; coverage of the $t$ interval by simulation; Wilson interval values; seeded bootstrap; failures counted and kept in rates; paired differences with incomplete pairs and sign test; change relative to the baseline |
| `test_experiments.py` | 98 | grid, sweep, list, random, LHS, Sobol, anchored, crossed and recorded-ensemble designs (order, reproducibility, ranges, stratification); multi-path levels and overrides; training-envelope flag; 26 invalid specifications and 5 invalid conditions rejected with a message; invalid controller designs rejected before any run; reduced variants; true-plant factors never change the nominal model or the controller design; a varied setting leaves all others and the family file unchanged; integer settings stay integers; shared environment seeds across conditions, controllers and families; per-condition noise; complete dataset (files, types, flags, summary, provenance, log); retained trajectory equals a direct simulation; resume from a cache with a truncated line; regenerated trajectory file; identical runs simulated once and reported; duplicate conditions dropped and counted; a run that raises is recorded and the others finish; non-finite runs count as failed; CSV round trip; dry run; same metrics as a plain evaluator request (shared with the ensemble tuning); harmonic and event analysis through the runner; latency per design; every plot type drawn with the simulator disabled, in PDF, SVG and PNG; interactive figure; misspelt columns and unknown plot types; all 15 templates expand and validate in full and reduced form, with fixed settings in studies 1–12 and a declared varied parameter in 13–15 |
| `test_benchmarking_viz.py` | 10 | latency statistics; benchmark states follow the simulated loop; synthesis timing; timing metadata; fixed styles; nominal figures; generic experiment figures; interactive figure and table |
| `test_scripts.py` | 11 (11) | `run_sim.py` for each controller and with bad input; the tuning script without writing; the three notebooks run as scripts; a reduced experiment template through the command line with worker processes (dry run, run, resume, figures from the dataset); an invalid specification reported by the script |

| `test_phase3a.py` | 44 | recovery metrics: return to the reference against return to the pre-disturbance operating point, pre-pulse window for end events, peak velocity, saturation time and effort after the event, undefined recovery; harmonic window statistics and the transient allowance; the four outcome classes; nested aggregation (mean over controller seeds within an environment first, unequal seed counts, failures kept); run-level against scenario-level tail risk; cluster bootstrap wider than treating runs as independent; LQR offset against simulation for both families, three forces and an effectiveness; sampled-data disturbance response of PID and LQR against small-signal simulation; PID modes and Routh-Hurwitz; simulated decay of the PID slow mode; LQR closed loop with the true mass; onset of the low-mass thrust alternation against simulation for both LQR designs; minimum-time profile and momentum balance; all Phase 3A templates expand and validate; the inactive factor level gives one baseline; the pulse end event refers to the time before the onset |
| `test_phase3b.py` | 22 | bias and variance decomposition of the error (RMS² = mean² + SD²); fraction of time within tolerance; thrust variation counted on the update sequence; lag-one autocorrelation and Nyquist-band fraction on white, alternating and constant sequences; stopping distance, braking ratio and minimum overshoot; braking-onset metric on the minimum-time maneuver; LQR and PID noise covariance against the Lyapunov equation, a Monte Carlo of the linear model and the simulator; rejection of an unstable loop and linear scaling; clipped-Gaussian mean; G, H and I share their noise realizations and the grid edges are runs of the single-channel experiments; a noise level scales one realization; Phase 3B scenario sets reproducible, inside their ranges, separate from the Phase 2A sets, and the expanded set beyond the training ranges; scenarios as the units of the paired family comparison; all Phase 3B templates expand and validate |
| `test_phase3c.py` | 64 (1) | the update interval is applied by every controller and must be a multiple of the plant step; the update count follows the interval; PID gains do not depend on the interval and the LQR gain is re-synthesized for it; the fixed-gain LQR files hold the frozen 2 Hz gain, apply the same law and report an unstable loop instead of rejecting it; the two stability limits of the sampled loop against its eigenvalues; effect of thrust effectiveness on the flip interval; the PID flip interval equals the PD limit; MPC horizon and iteration budget are applied and recorded; a horizon must be a whole number of steps; MPPI knots are not reduced silently; MPPI sample and round settings and the anneal schedule; optimizer metrics; the receding-horizon offset is an equilibrium of the exact optimum and the MPC holds it (slow); utilization and latency statistics, phase labels, the benchmark returns the states it timed; scaling exponent and nondominated set; outcome summary counts every run once and never counts an undefined objective as a success; all Phase 3C templates expand, leave the frozen design files untouched and vary only the designated setting |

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

## Reduced experiments (Phase 2B)

Besides the tests, the reduced variant of each of the 15 experiment templates was run
end to end (all four controllers, both families, worker processes, analysis, dataset,
figures): `results/experiments/<name>_reduced/`. Their `provenance.json` files record
the commit, the package versions and the counts of simulated, cached and failed runs.
They exercise the infrastructure; they are too small to support conclusions about the
controllers.

## Phase 3A datasets

The full Phase 3A experiments are audited by `experiments/phase3a_audit.py` (expected
against actual runs, unique run ids and keys, statuses, non-finite metrics, factor levels,
control-file hashes); the result is `results/phase3a/audit.md` and is summarized in
[phase3a_results.md](phase3a_results.md), Section 12. The consistency of the Phase 2B
infrastructure with the Phase 2A code is checked by `experiments/phase3a_consistency.py`
(448 noise-free runs identical to the last bit). The analysis script
`experiments/phase3a_analysis.py` has no unit tests of its own; its tables were checked
against the datasets by hand at the points quoted in the report, and its analytical
helpers are those tested in `test_phase3a.py`.

Defect found in Phase 3A: the pre-event window of a pulse's end event (see the results
document, Section 2.5); covered by two tests.

## Phase 3B datasets

The full Phase 3B experiments (12 696 runs) are audited by `experiments/phase3b_audit.py`:
expected against actual runs, unique run ids and keys, statuses, non-finite metrics,
factor levels and seeds, control-file hashes, the identity RMS² = mean² + SD² of the
window metrics, fractions within [0, 1], and the shared noise seed of experiments G, H
and I. Result: no problem in any of the ten datasets (`results/phase3b/audit.md`); all
record commit `d21b78b`. The analysis script `experiments/phase3b_analysis.py` has no
unit tests of its own; its analytical helpers are tested in `test_phase3b.py`, and the
numbers quoted in [phase3b_results.md](phase3b_results.md) were checked against its
tables. One defect was found in it and fixed before the results were written: the three
datasets joined for the joint-noise grid reuse condition identifiers, which made the
join fail; the identifiers are now prefixed by the dataset. The exploratory script
`experiments/phase3b_pid_clipping_diagnostic.py` is not tested.

## Phase 3C datasets

The Phase 3C closed-loop experiments (2105 runs in 18 datasets) are audited by
`experiments/phase3c_audit.py`: the Phase 3B checks, plus the recorded hashes of the
frozen design files, that only the designated setting of each experiment differs from
the frozen design, requested against actual settings in `designs.json`, the number of
controller updates against duration / interval, MPC iterations within the budget, the
MPPI effective sample size within [1, samples], the outcome classes adding up to the
attempts, the absence of latency columns in closed-loop datasets, one commit, and for
each benchmark folder its row counts, environment record and the absence of host and
user names. Result: no problem in any dataset or benchmark folder (`results/phase3c/audit.md`). The analysis script
`experiments/phase3c_analysis.py` has no unit tests of its own; its analytical helpers
are tested in `test_phase3c.py`, and the numbers quoted in
[phase3c_results.md](phase3c_results.md) were checked against its tables. Defects found
in it and fixed before the results were written: the objective scales failed for
scenarios with a pulse component; the optimality gap of the 2 m scenario was computed
with a 1 m reference; a reference that is not a valid bound on the MPPI offset was
removed. The stability limits are verified two ways: against the eigenvalues of the
sampled loop in the tests, and against 240 simulated cells in the results. Timing
measurements are not verifiable by repetition to the digit; two sessions per host show
their spread.

## Integrated model (full-scope recovery)

All of the following is numerical verification. There is no hardware.

| File | Tests | What is checked |
|---|---|---|
| `tests/test_integrated_plant.py` | 26 | parameters and wheel geometry; allocation rank, null space, minimum norm; torque authority and momentum capacity against hand calculation; wheel saturation time under constant torque; quaternion norm and sign invariance; thrust along the rotated body axis and its axial/lateral split; one-directional, bounded thrust; conservation of inertial angular momentum without external torque and its change by the torque impulse with one; r × F torque of an offset thrust; linear momentum balance; wheel torque limit, effectiveness and momentum block with exact bookkeeping; **reduction to the 1D plant** at a fixed aligned attitude and **to the historical attitude plant** with the thruster off; fourth-order convergence; reference attitude; scenario construction and input rejection; disturbance directions; sensor noise and bias; reproducibility with seeds |
| `tests/test_integrated_controllers.py` | 16 | factory dispatch; invariance to the quaternion sign; zero command at the reference; PID pole placement; **PID attitude part equals the historical PD law when the integral pole is zero**; slew-rate limit and anti-windup; pointing gate; **LQR attitude part equals Albert's feedback-linearization law** and yields the double integrator on the nominal model; refusal of a singular reference; predictive cost against a hand rollout; prediction model without external loads; MPC plan inside the limits and without null-space torque; MPPI seeded, bounded, null-space projected; all five actuators used in a combined maneuver; attitude error moves thrust off the axis in closed loop |
| `tests/test_integrated_tuning.py` | 12 | objective file and dispatch; characteristic time; objective terms and the unsettled penalty; infeasible runs; regulation terms; ensemble reproducibility, range checks, separation of tuning and test sets; classification with the integrated objectives; latency benchmark; figures; every experiment scenario loads |
| `tests/attitude/` | 159 | the restored attitude-only package: dynamics, quaternion algebra, physics invariants, integrator, limits, JAX transformations, horizon controllers, feedback-linearization LQR |

Checks outside the test suite:

| Script | Output | What it shows |
|---|---|---|
| `experiments/attitude_benchmark.py` | `results/attitude_benchmark/navabi.json` | the LQR gains of the Navabi and Hosseini benchmark (0.0316, 0.2535) are reproduced to four decimals |
| `experiments/reduced_order_check.py` | `results/integrated/reduced_order_check.md` | the integrated closed loop with the historical axial gains reproduces the stored 1D PID and LQR runs (position difference 0) |
| `experiments/integrated_analysis.py` | `results/integrated/analysis/analysis.md` | actuator structure, controllability ranks, sampled-data stability of the frozen PID and LQR designs |
| `experiments/integrated_checks.py` | `results/integrated/analysis/checks.md` | thrust limit cycle beyond the axial sampled-data limit; push-back during the slew against F t²/(2m) |
| `experiments/freeze_designs.py --check` | console | frozen control files equal the search reports |
| `experiments/integrated_audit.py` | `results/integrated/audit.md` | dataset bookkeeping: planned runs present, limits and unit quaternion in every run, angular momentum conserved without torque, frozen designs used |

Not covered for the integrated model: the experiment, report, audit and analysis
scripts have no tests of their own (the audit and `--check` are their verification); the
MPC and MPPI closed loops have no stability test, only bounded-run and limit tests; no
test exercises wheel failure, thrust misalignment in angle or an estimator, because the
model has none.

## Not covered

- No real-time or worst-case execution-time property is established by the Phase 3C
  timing measurements, and computational delay is not simulated in any closed-loop run.
- The stability analysis of Phase 3C is linear; the saturated behavior above the limit
  and the update-interval dependence of MPC and MPPI are described from simulation only.
- Disturbance rejection and plant robustness were evaluated in Phase 3A, measurement
  noise and maneuver generalization in Phase 3B, computation settings in Phase 3C.
- Measurement filters, observers and noise models other than white Gaussian noise are
  not implemented and not tested.
- Parallel execution is tested with two worker processes; behaviour after a worker
  process is killed is not tested.
- Statistical tests of the noise generators use fixed seeds and tolerances of a few
  standard errors; they would not detect small deviations from normality.
- Timing tests check structure and plausibility, not absolute values.
- Figures are checked for successful drawing and consistent styles, not for appearance;
  appearance was inspected manually.
- The interactive notebooks are executed as scripts; their widgets are not exercised.
- No test runs on a GPU or in single precision.
