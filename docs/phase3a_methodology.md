# Phase 3 experimental methodology (frozen for Phase 3A)

This document was written and committed **before** any full Phase 3A experiment was
run. It fixes what is run, how it is measured and how it is aggregated. Phases 3B and 3C
use the same conventions. Anything added after seeing results is listed in
[phase3a_results.md](phase3a_results.md) under "Exploratory and diagnostic runs" and is
not part of this methodology.

Related documents: metric definitions in [experiment_metrics.md](experiment_metrics.md),
the framework in [experiments.md](experiments.md), derivations in
[phase3a_analysis.md](phase3a_analysis.md).

## 1. Designs under test

Eight frozen designs: PID, LQR, MPC and MPPI, each nominally tuned (Phase 1, family
`nominal`) and ensemble tuned (Phase 2A, family `ensemble`), all at the matched 2 Hz
update rate. Nothing is tuned in Phase 3. No controller receives the true plant, the
disturbance or the noise.

| File | SHA-256 (first 16 hex digits) |
|---|---|
| `config/control/matched.yaml` (nominal family) | `3838f0e95dfb6947` |
| `config/control/ensemble_matched.yaml` (ensemble family) | `aaf8fa318da664f5` |
| `config/tuning/ensemble_objective.yaml` | `97a116205a530863` |
| `config/ensembles/phase2a/train.yaml` | `4f0484a033575d6a` |
| `config/ensembles/phase2a/validation.yaml` | `1bd2844588a5781a` |
| `config/ensembles/phase2a/test.yaml` | `e4c599c66478254d` |
| `config/ensembles/phase2a/regulation_test.yaml` | `358db1ed0710d3a8` |

Every dataset stores the hash of both control files and of the complete settings of
each design that ran (`provenance.json`: `control_files`, `design_hashes`). The
multirate designs (`config/control/multirate.yaml`) are not used before Phase 3C.

## 2. Outcome classes

Four nested levels describe a run (`stats.classify`, columns `valid`, `bounded`,
`settled`, `objectives_met`, `outcome`). Each level requires the one before it.

| Level | Condition | What it does and does not say |
|---|---|---|
| 1. valid | the run completed, every sample is finite, $0 \le F \le \eta F_{\max}$ in every interval | The simulation is numerically sound and physically admissible. It says nothing about control. A run that is not valid is `failed`. |
| 2. bounded | valid, $\max\lvert e\rvert \le 10$ m over the run and $\max\lvert e\rvert \le 0.1$ m over the steady window | An empirical flag for the simulated time only. Not a stability statement and not precision positioning. |
| 3. settled | bounded, and the state enters the band $\lvert e\rvert \le 20$ mm, $\lvert v\rvert \le 2$ mm/s and stays in it to the end, for at least 10 s | The regulation task succeeded within the simulated time. |
| 4. objectives met | settled, steady-state RMS error $\le 10$ mm, steady-state RMS velocity $\le 1$ mm/s, overshoot $\le 5$ % of the displacement | The engineering benchmark objectives are met. |

Review of the thresholds:

- **Boundedness, 10 m and 0.1 m (retained).** 10 m is ten times the nominal
  displacement and equals the divergence limit of the tuning objective; 0.1 m is five
  times the settling band. They separate "wandered off" from "stayed near the target",
  nothing finer. A bounded run can still miss the target by 99 mm.
- **Settling band, 20 mm and 2 mm/s (retained).** Fixed values of the base scenario
  (2 % of the 1 m step); they do not scale with the displacement.
- **Objectives.** The three limits are the benchmark scales that normalize the tuning
  objective (`config/tuning/objective.yaml`, tagged `[BENCHMARK]`): engineering
  benchmark values of this project, not mission requirements. A settling-time limit is
  not part of level 4; settling time is reported separately.

Rules that follow:

- Rates use **all** runs in the denominator. A failed, unbounded or non-settling run
  counts as a non-success; it is never dropped.
- **Settling time** is defined only for settled runs. It is always reported as the pair
  (settling rate, distribution of the settling time among settled runs). The conditional
  distribution alone is not interpreted.
- **Physically infeasible conditions** are identified from the scenario, not from the
  outcome (Section 4), are run and reported like every other condition, and are shown
  separately from the robustness comparisons.
- **Performance degradation** of a run is the difference and the ratio of a metric to
  the baseline run of the same design with the same environment replicate and controller
  seed (`__delta`, `__ratio`).

## 3. Metrics

Definitions are in [experiment_metrics.md](experiment_metrics.md); all use the true
state and the applied thrust.

| Quantity | Column | Note |
|---|---|---|
| Settling time | `settling_time_s` (+ `settled`) | conditional on settling |
| Steady-state RMS error | `ss_rms_error_m` | bias and fluctuation together, last 60 s (300 s in long runs) |
| Steady-state bias | `ss_mean_error_m` | signed, $e = p_\text{ref} - p$ |
| Overshoot | `overshoot_fraction` | fraction of the displacement |
| Recovery time | `ev_<event>_recovery_time_s`, `ev_<event>_return_time_s` | to the reference band, and to a band around the pre-disturbance error |
| Numerical failure | `finite`, `status` | |
| Actuator constraint violation | `constraints_ok` | |
| Empirical boundedness | `bounded` | |
| Degradation | `<metric>__delta`, `__ratio` | paired with the baseline run |

**Primary metrics** (decided here): settling rate and settling time, overshoot,
steady-state bias, steady-state RMS error, and the outcome class. **Secondary**: IAE,
peak speed, thrust impulse, control energy, control variation, saturation fractions,
times without braking or forward authority. For the periodic disturbance the primary
metrics are the fundamental error amplitude $A_e$, $G_d = A_e / A_d$, the RMS error over
the fit window and the fit quality; for the pulse, peak deviation, return time and
recovery time.

Changes to metric code made for Phase 3A (all before the runs):

- `recovery_metrics` additionally reports the peak velocity deviation, the return to
  the pre-disturbance operating point, the RMS error after the event, the residual
  offset, and saturation time, control energy and control variation after the event.
- **Defect corrected.** For an event at the *end* of a pulse, Phase 2B took the
  "error before the event" from the 10 s before the end, i.e. during the pulse. It now
  uses the 10 s before the pulse's onset. Affected columns of Phase 2B datasets:
  `ev_end_error_before_m` and `ev_end_peak_deviation_m` of
  `results/experiments/04_pulse_recovery_reduced` (regenerated).
  `ev_end_recovery_time_s` and all `ev_onset_*` columns were not affected.
- `harmonic_response` additionally reports the RMS error, the saturation fractions and
  the fraction of time without braking authority over the fit window.
- No existing metric changed its definition or value.

## 4. Physical feasibility

For a constant external force $F_d$, true mass $m$ and largest thrust
$F_\text{cap} = \eta F_{\max}$:

| Class | Condition | Meaning |
|---|---|---|
| interior | $-F_\text{cap} < F_d < 0$ | an equilibrium exists and the mass can be accelerated in both directions: $a_{\min} = F_d/m < 0 < a_{\max} = (F_\text{cap} + F_d)/m$ |
| boundary | $F_d = 0$ or $F_d = -F_\text{cap}$ | an equilibrium exists (zero or full thrust) but acceleration is available in one direction only; an error on the wrong side cannot be corrected |
| infeasible | $F_d > 0$ or $F_d < -F_\text{cap}$ | no equilibrium: the mass accelerates away whatever the controller does |

For time-varying forces the dataset reports the time (or the fraction of the fit window)
with $F_d \ge 0$ (no braking authority) and with $F_d \le -F_\text{cap}$ (no forward
authority). A temporary loss of authority is reported, not assumed to make regulation
impossible; the outcome is measured.

## 5. Randomness, replication and aggregation

Three sources of variation are kept apart.

| Source | What varies | Where |
|---|---|---|
| Physical scenario | mass, force, displacement, effectiveness, initial velocity, noise levels | the conditions of a design (grid, sweep, ensemble) |
| Environment | the realization of measurement noise and stochastic forces | `replicate`, seeds from `(replications.seed, r)`; recorded seeds in ensemble sets |
| Controller | MPPI's sampling | `controller_seed` |

- **Common random numbers.** Every design sees the same scenario and the same
  environment realization, so comparisons between designs are paired
  (`stats.paired_differences`, paired by condition and replicate).
- **Nested aggregation.** When the question is robustness to the environment, runs are
  first averaged over the controller seeds within each environmental realization
  $i$ (`stats.aggregate_replications`), $\bar J_i = \frac{1}{R_i} \sum_r J_{i,r}$, and the
  $\bar J_i$ are then aggregated across realizations with equal weights. MPPI with five
  seeds therefore counts once per environment, like the deterministic controllers.
  Rates become the mean over environments of the per-environment success fraction.
- **Run-level distributions** are reported separately when the question is MPPI's own
  sampling variability (spread over seeds within one environment).
- **Two tail risks.** `stats.risk_levels` reports the mean and the CVaR (worst 20 %) at
  both levels: over individual runs ("how bad can one execution be") and over the
  per-environment means ("how bad is the expected performance in the hardest
  environments"). The Phase 2A objective $J = 0.7\,\text{mean} + 0.3\,\text{CVaR}$ was
  computed over runs; the canonical dataset reports it at both levels.
- **Uncertainty.** Intervals across environments use the per-environment values
  ($t$ interval of the mean, Wilson interval of a rate when the rate is a count of
  environments) or a bootstrap that resamples whole environments
  (`stats.cluster_bootstrap`). Runs that share an environment are never treated as
  independent observations.
- **Deterministic experiments.** Experiments A, C, D, E, F and the B grids have no
  measurement noise and no stochastic force. The deterministic controllers then give
  one number per condition, one run is made, and no interval is reported. For MPPI the
  mean over its seeds is reported with the minimum and maximum over seeds; this spread
  is controller-internal variability only.
- **MPPI seeds (planned).** Five seeds (0 to 4) in the one-factor sweeps (A, D, E), three
  (0 to 2) in the grids and long runs (B, B2, C, E2, F), one in the 60 000 s runs (B3).
  Additional seeds added later are exploratory and marked as such.
- No correction for multiple comparisons is applied.

## 6. Experiments

All use `config/scenarios/nominal_matched.yaml` (1 m step from rest, −10 mN, 11 kg,
100 mN, plant step 0.05 s, controller updates at 2 Hz, perfect measurements) as base and
change only what is listed. Files are in `config/experiments/phase3a/`; outputs in
`results/phase3a/<name>/`.

| Experiment | File | Varied | Duration | Evaluation | Conditions / runs |
|---|---|---|---|---|---|
| Canonical family comparison | `config/evaluation/phase3a_canonical.yaml` | the Phase 2A sets: nominal, validation (32), test (64), regulation test (8) | 300 s; 6000 s | as Phase 2A | 1040 runs |
| A constant force | `A_constant_force` | $F_d$ = −120, −100, −80, −50, −30, −25, −20, −15, −12.5, −10, −7.5, −5, −2.5, −2, −1, 0, +5 mN | 600 s | last 60 s | 17 / 272 |
| B sinusoid in regulation (primary) | `B_sinusoid_regulation` | $A_d$ = 1, 2, 5, 10, 20 mN × $f$ = 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5 Hz; one $A_d = 0$ baseline | 4000 s, sinusoid on at 600 s | last 5 whole periods, not before 1500 s | 41 / 492 |
| B2 sinusoid during the maneuver | `B2_sinusoid_maneuver` | the same grid, sinusoid from $t = 0$ | 600 s | maneuver metrics, last 60 s | 41 / 492 |
| B3 very low frequency | `B3_sinusoid_low_frequency` | $A_d$ = 5 mN, $f$ = 0.1, 0.2, 0.5, 1 mHz | 60 000 s, on at 600 s | last 5 periods (4 at 0.1 mHz), not before 6600 s | 4 / 32 |
| C pulse | `C_pulse_recovery` | pulse −120, −50, −20, −10, −5, +5, +10, +20, +50 mN × 2, 10, 30, 100 s at 600 s; one zero-pulse baseline | 2000 s | events at onset and end | 37 / 444 |
| D mass | `D_mass` | $m_\text{true}/m_\text{nom}$ = 0.5, 0.7, 0.8, 0.9, 0.95, 1, 1.05, 1.1, 1.2, 1.3, 1.5, 2 | 600 s | last 60 s | 12 / 192 |
| E thrust | `E_thrust` | $F_{\max,\text{true}}/F_{\max}$ = 0.08 … 1.5 (12 levels); $\eta$ = 0.08 … 1.5 (14 levels); one at a time | 600 s | last 60 s | 25 / 400 |
| E2 thrust × force | `E2_thrust_force` | $\eta$ ∈ {0.7, 1, 1.3} × limit ∈ {0.3, 1} × $F_d$ ∈ {−20, −10, −5} mN | 600 s | last 60 s | 18 / 216 |
| F long duration | `F_long_duration` | $F_d$ = −20, −15, −5, −2 mN; mass 0.8, 1.2; a step of −5 or +5 mN in $F_d$ at 6000 s; one at a time | 12 000 s | eight windows from 240 s to 12 000 s; last 300 s | 9 / 108 |

Total planned: 3688 runs.

Choices and their reasons:

- **600 s instead of 300 s** for the maneuver experiments. The ensemble designs settle
  the nominal step in 143 to 184 s (Phase 2A); in a 300 s run a slow design and one that
  never settles are hard to tell apart, and the 60 s steady window would overlap the
  transient.
- **Disturbances start at 600 s** in B and C, so that the response to the disturbance is
  not mixed with the positioning maneuver. The error just before the onset is recorded
  (`w0_mean_error_m` over 540 to 600 s in B, `ev_onset_error_before_m` in C); a nonzero
  value there (LQR's offset, PID's slowly decaying error) is a residual pre-disturbance
  transient or offset and is reported with the result.
- **Harmonic window.** The last five whole periods, starting no earlier than 900 s after
  the onset. At 0.002 Hz that is 2500 s. A result is called a *periodic steady state*
  only if `h_amplitude_change` (relative change of $A_e$ between the two halves of the
  window) is below 5 %; otherwise it is a *finite-window response* and marked.
  $G_d$ is an empirical describing quantity at one amplitude, not a transfer function.
- **Amplitude classes** for $F_d(t) = -10\ \text{mN} + A_d \sin(2\pi f t)$: $A_d < 10$ mN
  keeps braking authority throughout; $A_d = 10$ mN reaches zero net force once per
  period; $A_d = 20$ mN leaves no braking authority for one third of each period.
- **B3** was added to the plan from the analysis below, before any run: PID's integral
  term exceeds its proportional term only below $f = K_i / (2\pi K_p) \approx 0.12$ mHz
  (nominal) and $0.11$ mHz (ensemble).
- **Infeasible and boundary levels** in A (0, +5, −100, −120 mN), E (largest thrust 8 mN,
  below the 10 mN force) and C (pulses to −130 mN and to +40 mN) are included to show the
  actuator limits. They are excluded from robustness rankings.
- **12 000 s in F**: more than eight times the slowest PID mode (Section 7), with the
  force step at 6000 s so that as much time follows it as precedes it.
- **In and out of distribution.** Phase 2A training ranges: force −15 to −5 mN, mass
  ±10 %, effectiveness 0.9 to 1.1. The thrust limit, sinusoidal forces, pulses and force
  steps were never part of any tuning. Levels inside the ranges are in-distribution for
  the ensemble family only; the nominal family was tuned at the single nominal point.
- **Trajectories** are stored for the conditions listed in each file, thinned to every
  4th to 40th plant sample (`stride` in the file); metrics are always computed from the
  full-rate simulation.

## 7. Hypotheses recorded before the runs

Computed with `cubesat_sim/analysis.py` from the frozen gains (unsaturated loop, true
mass 11 kg, $T$ = 0.5 s).

| Quantity | Nominal family | Ensemble family |
|---|---|---|
| PID continuous poles (rad/s) | −1.63, −0.0450, −0.000800 | −1.13, −0.0290, −0.000702 |
| PID slowest time constant | 1250 s | 1424 s |
| PID Routh–Hurwitz critical mass $K_d K_p / K_i$ | 23 400 kg | 18 700 kg |
| LQR gain $K_p$, $K_v$ | 0.963 N/m, 21.7 N s/m | 0.660 N/m, 22.1 N s/m |
| LQR offset at −10 mN, $-F_d/K_p$ | 10.4 mm | 15.2 mm |
| LQR slow time constant | 22.1 s | 33.0 s |
| $\lvert G_d\rvert$ at 5 mHz, PID / LQR | 1.02 / 0.85 m/N | 1.87 / 1.05 m/N |

- **H-A1.** LQR's steady error is $-F_d/K_p$: it leaves the 20 mm band for
  $\lvert F_d\rvert > 19.3$ mN (nominal) and $> 13.2$ mN (ensemble). The ensemble LQR is
  therefore expected *not* to settle at −15 mN, inside its own training range.
- **H-A2.** With a weaker opposing force every design tuned near −10 mN brakes too late;
  overshoot grows as $\lvert F_d\rvert$ falls because the stopping distance
  $m v^2 / (2\lvert F_d\rvert)$ grows. At $F_d \ge 0$ an overshoot cannot be undone.
- **H-A3.** PID has no steady offset in principle, but its slow mode (1250 to 1424 s) is
  far longer than the run: a finite-window bias that depends on the force is expected.
- **H-A4.** MPC and MPPI predict with a disturbance-free model; they are expected to hold
  a force-dependent offset like LQR's, of a size set by their cost weights.
- **H-B1.** In the range 2 mHz to 0.5 Hz PID's integral action gives no advantage; the
  PID responds like a PD loop and its $G_d$ is comparable to LQR's. An advantage should
  appear only near and below 0.1 mHz (B3).
- **H-B2.** The ensemble designs have lower position gains and are therefore *more*
  sensitive to low-frequency forces than the nominal designs.
- **H-B3.** For $A_d \le 5$ mN the thrust stays unsaturated and PID and LQR follow the
  small-signal prediction; at 10 and 20 mN the thrust reaches zero and the response
  departs from it.
- **H-C1.** Peak velocity change of an uncompensated pulse is bounded by $F\tau/m$; short
  pulses act as impulses. A pulse that removes braking authority (net force $\ge 0$)
  leaves an overshoot that can only be undone by the −10 mN force after the pulse.
- **H-D1.** No local instability within 0.5 to 2 times the nominal mass (PID critical
  mass above 18 000 kg; LQR eigenvalues to be evaluated). Any effect of the mass comes
  from the saturated maneuver (acceleration authority $\propto 1/m$), not from the local
  loop.
- **H-E1.** Effectiveness scales the loop gain: LQR's offset becomes $-F_d/(\eta K_p)$;
  PID's is unaffected in the limit. A lower thrust limit changes only the saturated part
  of the maneuver as long as it stays above $\lvert F_d\rvert$.
- **H-F1.** PID's error decays with its slowest mode, not with $K_p / K_i$ alone (the
  two happen to be close here: 1274 and 1460 s). LQR's and MPC's long-run offsets are
  constant and proportional to the force.

## 8. Execution and integrity

- Framework: `experiments/run_experiment.py` (Phase 2B) for A to F,
  `experiments/evaluate_designs.py` for the canonical dataset. Full versions only.
- Hosts: three 12-core Linux machines, each running whole experiments from a copy of the
  committed tree; the commit is recorded in every `provenance.json`
  (`commit_source: exported tree`). Wall times and latencies are not compared across
  hosts and are not results of this phase.
- After the runs every dataset is audited by `experiments/phase3a_audit.py`: expected
  number of runs, unique run ids and keys, statuses, non-finite metrics, factor levels
  against the specification, and control-file hashes against the table in Section 1.
- All tables and figures of the report are produced by
  `experiments/phase3a_analysis.py` from the saved datasets.
