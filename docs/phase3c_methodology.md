# Phase 3C methodology: computational resources, sampled-data stability, controller sensitivity

Recorded and committed **before** the full Phase 3C experiments were run. Results are in
[phase3c_results.md](phase3c_results.md); derivations in
[phase3c_analysis.md](phase3c_analysis.md). Anything decided after the runs is marked as
such in the results document, not here.

Phase 3C asks three questions of the eight designs frozen in Phase 2A:

1. What does each controller cost to evaluate, and how does the cost scale?
2. How does each loop depend on the controller update interval, and where does the
   sampled loop stop being stable?
3. How do the predictive controllers depend on the settings that set their cost: horizon,
   iteration budget, sample count, annealing rounds, temperature?

No design is retuned and no new controller is introduced.

## 1. Designs under test and sensitivity variants

| Family | File | SHA-256 (first 16) |
|---|---|---|
| nominal (primary) | `config/control/matched.yaml` | `3838f0e95dfb6947` |
| ensemble | `config/control/ensemble_matched.yaml` | `aaf8fa318da664f5` |
| multirate (secondary) | `config/control/multirate.yaml` | `57052bf5633fcadd` |

The files are not modified. Every experiment loads a family file and changes **one**
setting through an experiment factor (`controller.<name>.<setting>`); the changed setting
is written to each run row (`varied_settings`). A run with a changed setting is a
**sensitivity variant**, not a design: it was not tuned, and where it does better than the
frozen design that is reported as a sensitivity, not as a new design.

Two files hold the only new controller settings, both sensitivity variants:

| File | Content | SHA-256 (first 16) |
|---|---|---|
| `config/control/phase3c/lqr_fixed_gain_nominal.yaml` | the gain of the nominal LQR at 2 Hz, as numbers | `9baff3b42287dade` |
| `config/control/phase3c/lqr_fixed_gain_ensemble.yaml` | the gain of the ensemble LQR at 2 Hz | `f7635a6afa84cbc0` |

What changing the update interval $T_c$ means for each controller (plant step 0.05 s):

| Controller | Frequency-adjusted implementation | Fixed-gain scheduling diagnostic |
|---|---|---|
| PID | Gains $K_p, K_i, K_d$ are given numbers and do not depend on $T_c$; the integral uses $I \mathrel{+}= T_c e$. | The same thing: the two readings coincide. |
| LQR | The gain is synthesized again from the **same** Bryson weights for the zero-order-hold model at $T_c$. | The 2 Hz gain is applied at $T_c$ (`K` setting, added in this phase). |
| MPC | Horizon fixed in seconds; $N = H/T_c$ steps; stage cost already multiplied by $T_c$; iteration budgets unchanged. | Not applicable (no gain). |
| MPPI | As MPC; samples, rounds, knots, noise scale and temperature unchanged. | Not applicable. |

Unsupported combinations are reported, not repaired. At $T_c$ = 4 s the nominal MPPI
horizon (30 s) is not a whole number of steps, and the ensemble MPPI horizon (20 s) has 5
steps, fewer than its 8 noise knots. Both are rejected by the controller factory. The knot
count is part of the tuned design, so MPPI is **not run at 4 s**; its range is 0.05 to 2 s.
The same rule applies to the MPPI horizon sweep (ensemble design: 8 knots need at least 8
steps, which every tested horizon has).

Out of scope, by instruction: disturbance observers, feedforward, integral-augmented LQR,
offset-free MPC, adaptive control, measurement filters, other anti-windup rules, any new
tuning. The permanent bias of the PID under clipping (Phase 3B) stays a documented
limitation.

## 2. Code added for this phase

| Addition | Where |
|---|---|
| Fixed-gain LQR (`K` setting; metadata reports the eigenvalues at the actual interval, nothing rejected) | `cubesat_sim/controllers/lqr.py` |
| Optimizer summary per run: iterations used, plan cost, cost decrease over the warm start, gradient norm, fallback fraction, effective sample size | `metrics.optimizer_metrics`, called for every run |
| Latency statistics: standard deviation, utilization percentiles, share of updates longer than $T_c$; phase labels of a benchmark trajectory; compile time; the trajectory the benchmark stepped through | `cubesat_sim/benchmarking.py` |
| Sampled-data stability limits, flip interval by bisection, LQR gain at an interval, structural offset of a receding-horizon cost, scaling exponent, nondominated set | `cubesat_sim/analysis.py` |
| Failure-aware counts | `stats.outcome_summary` |
| Timing benchmark | `experiments/phase3c_benchmark.py` |
| Tests | `tests/test_phase3c.py` |

No existing behaviour changed: the full default test suite passes with these additions
(542 tests, before the runs).

## 3. Experiment N: timing benchmark

**Host.** One machine, the development laptop (Apple silicon, CPU backend), with nothing
else running: no experiment workers, no test run. The closed-loop experiments of
Section 4 run on other machines and record **no** latency; no time measured there is
used. The environment (CPU, core count, memory, operating system, Python, JAX, jaxlib,
NumPy, SciPy, optax versions, backend, devices, float precision, thread settings, load
average before and after) is written to `results/phase3c/benchmark/environment.json`. No
host or user name is recorded.

**Quantities, measured separately** (definitions in `cubesat_sim/benchmarking.py`):

| Quantity | Definition |
|---|---|
| synthesis | building the controller from the nominal model: gains or Riccati solution, checks, initial state. Median of 5 builds after one unmeasured build. |
| first call | the first controller update, including tracing and compilation |
| cold update | the same first update repeated, compiled: the cold-started optimization |
| compile | first call − cold update |
| warm latency | every later update along a closed-loop trajectory, one compiled update per call from Python; the clock stops after `block_until_ready` on every output |
| simulation runtime | the whole compiled closed-loop simulation, first call (with compilation) and second call; also per update |
| utilization | $U = t_\text{eval}/T_c$ per update; median, 95th, 99th percentile, maximum; share of updates with $U > 1$ |

The warm latency includes the dispatch of one compiled call from Python (tens of
microseconds, which is most of the PID and LQR figure) and excludes the plant step, the
measurement model, logging and file output. The simulation runtime per update is the
complementary figure without the Python dispatch.

**States.** The benchmark trajectory is the loop's own: 1 m maneuver against −10 mN,
a +20 mN pulse for 10 s at 200 s (net force positive at zero thrust: no braking
authority), 300 s in total. Warm starts, the MPPI random key and the PID integral evolve
as in a run. Each update is labelled from the true state: *acceleration* (up to the
largest forward speed), *braking* (until error and velocity stay inside the settling band
for 10 s), *regulation* (after that), *recovery* (the 40 s after the pulse onset). A
second trajectory with measurement noise (1 mm, 0.1 mm/s) gives *noisy regulation*.
Noise-free trajectory: 2 passes (MPC, MPPI) or 3 passes (PID, LQR).

**Variants.** The same script measures the warm latency of every sensitivity variant
whose closed loop is run in Experiments O to S and that changes the cost: update interval
(all controllers), MPC horizon and iterations, MPPI samples, horizon and rounds; up to
1500 updates each. These give the scaling exponents.

**What is not claimed.** These are wall-clock times of one non-real-time operating
system on one machine. A percentile is a description of the sample, not a bound: no
worst-case execution time and no real-time guarantee follows. Times from this host are
not compared with times from any other host or from the literature. Utilization below
one says that the update *was* evaluated within its interval in the benchmark, with the
computational delay not simulated (all closed-loop runs assume zero delay).

**Complexity recorded beforehand.** PID and LQR: $O(1)$ per update. MPC: one L-BFGS
iteration costs one rollout and its reverse pass, $O(N)$, plus a line search that may
evaluate the objective several times and an $O(mN)$ two-loop recursion (memory $m$);
an update is $O(I\,N)$ with a line-search factor that is not constant. MPPI: $O(I\,K\,N)$
for $I$ rounds of $K$ rollouts of $N$ steps, plus $O(K\log K)$ per round for the median.
At a fixed horizon in seconds, $N \propto 1/T_c$, so the cost per second of simulated
time scales as $1/T_c^2$ for both.

## 4. Closed-loop experiments

Common: plant step 0.05 s; scenario files as in Phase 3A/3B; nominal case = 1 m step, mass
11 kg, −10 mN, exact measurements; settling band 20 mm and 2 mm/s; steady window the
last 60 s. All experiments are in `config/experiments/phase3c/`; outputs in
`results/phase3c/<name>/`. 18 experiments, 2105 runs.

### Experiment O: update interval

| File | Controllers | Factor levels | Scenarios | Runs |
|---|---|---|---|---|
| `O1_update_interval` | PID, LQR (adjusted), MPC; both families | $T_c$ = 0.05, 0.1, 0.2, 0.5, 1, 2, 4 s | nominal; −5 mN; mass 0.6 | 126 |
| `O2_update_interval_mppi` | MPPI; both families; controller seeds 0, 1 | 0.05 to 2 s | same three | 72 |
| `O3_stability_map` | PID, LQR (adjusted) | $T_c$ = 0.2, 0.5, 0.8, 1, 1.2, 1.5, 2, 4 s × mass ratio 0.5, 0.6, 0.8, 1, 1.5 | nominal force | 160 |
| `O4_fixed_gain_lqr` | LQR with the 2 Hz gain | same grid | nominal force | 80 |
| `O5_update_interval_noise` | all four | 0.1, 0.5, 1, 2 s | 1 mm + 0.1 mm/s noise, 5 realizations | 160 |
| `O6_multirate` | the multirate family (PID, LQR 20 Hz; MPC 1 Hz; MPPI 2 Hz) | none | the three scenarios | 15 |

Scenarios: the nominal case is the reference. The weaker force (−5 mN) halves the braking
authority and is the "challenging maneuver" for update interval: a slow loop commits
more overshoot between updates. The reduced mass is the direction in which the sampled
loop loses stability (Section 5); 0.6 is inside the mass range of Phase 3A. Low noise checks that the conclusions
are not an artefact of exact measurements. The stability map is run for PID and LQR only,
because only for them does a prediction exist to compare with.

### Experiment P: MPC horizon

| File | Levels | Scenarios | Runs |
|---|---|---|---|
| `P1_mpc_horizon` | $H$ = 5, 10, 20, 40, 60, 80 s at 2 Hz ($N$ = 10 to 160); both families | nominal; −5 mN; 2 m step; +20 mN pulse for 10 s at 500 s; 900 s runs | 48 |
| `P2_mpc_horizon_noise` | same | low noise, 5 realizations | 60 |

The cost is $J = T_c\sum_{k<N}(\text{stage}) + \text{terminal}$ with the terminal weights
of the design **unchanged**. Changing $H$ therefore changes the balance between the stage
sum (which grows with $H$) and the terminal term (which does not), and moves the point
where the terminal term is applied. The horizon sweep is a sweep of this whole cost, not
of "how far the controller sees" alone; the results are read that way.

### Experiment Q: MPC iteration budget

| File | Levels | Scenarios | Runs |
|---|---|---|---|
| `Q1_mpc_iterations` | warm-started budget 1, 5, 10, 20, 50, 100 (first update as designed) | the four of P1 | 48 |
| `Q2_mpc_first_iterations` | first-update budget 1, 5, 10, 20, 50, 100 (later updates as designed) | nominal; 2 m step | 24 |
| `Q3_mpc_iterations_noise` | as Q1 | low noise, 5 realizations | 60 |

The gradient tolerance of the designs is zero, so the budget is spent at every update
unless the line search stalls; the iterations actually executed are recorded per update.
The plan-cost gap to the converged optimum is evaluated after the runs at states taken
from the saved trajectories, against `mpc.reference_solution` (exact box-constrained
least squares, independent of L-BFGS).

### Experiment R: MPPI samples

| File | Levels | Scenarios | Runs |
|---|---|---|---|
| `R1_mppi_samples` | $K$ = 64, 128, 256, 512, 1024, 2048; both families; 5 controller seeds | nominal; −5 mN; 2 m step (noise-free) | 180 |
| `R2_mppi_samples_noise` | same; 2 controller seeds | low noise (1 mm, 0.1 mm/s) and moderate noise (5 mm, 0.5 mm/s), 10 realizations | 480 |

Offset investigation. MPPI and MPC have no integral action and a disturbance-free
prediction model, so both hold a nonzero steady error against a constant force.
`analysis.receding_horizon_offset` computes the error at which the **exact** optimum of
the MPPI design's own cost and model commands the holding thrust. That value is the
structural offset: what a perfect optimizer with this cost would hold. The measured
offset minus the structural one is attributed to sampling (finite samples, knot
parameterization, temperature). If the two disagree by more than the seed spread at the
largest sample count, the discrepancy is reported as unresolved; no further mechanism is
searched.

### Experiment S: MPPI horizon, rounds, temperature

| File | Levels | Scenarios | Runs |
|---|---|---|---|
| `S1_mppi_horizon` | $H$ = 5, 10, 20, 30, 40, 60 s; 3 seeds | nominal; −5 mN | 72 |
| `S2_mppi_iterations` | rounds 1, 4, 8, 16, 32; 3 seeds | nominal; −5 mN | 60 |
| `S3_mppi_temperature` | temperature × 0.25, 0.5, 1, 2, 4; 3 seeds | nominal; −5 mN | 60 |
| `S4_mppi_temperature_noise` | same; 2 seeds | moderate noise, 10 realizations | 200 |
| `S5_mppi_iterations_noise` | rounds as S2; 2 seeds | moderate noise, 10 realizations | 200 |

Annealing depends on the round count: the sampling standard deviation shrinks
geometrically from `noise_sigma` to `final_sigma_fraction × noise_sigma` over the rounds
of one update, whatever their number. With fewer rounds the same two ends are joined in
larger steps; with one round only the widest distribution is used. Changing the rounds
therefore changes the schedule as well as the amount of computation, and the two cannot
be separated in this experiment. The first-update budget is unchanged. The
effective sample size of the last round is recorded at every update.

## 5. Sampled-data stability: predictions recorded before the runs

Loop $u = K_p e - K_v v$ (LQR; PID with $K_v = K_d$ plus a small integral term), force
held over $T$, mass $m$, effectiveness $\eta$, thrust inside its limits. With
$a = \eta K_p/m$, $c = \eta K_v/m$ the characteristic polynomial of $(e, v)$ is

$$\lambda^2 - \bigl(2 - cT - \tfrac{1}{2}aT^2\bigr)\lambda + \bigl(1 - cT + \tfrac{1}{2}aT^2\bigr),$$

and the Jury conditions give Schur stability if and only if

$$T < \frac{2m}{\eta K_v} \quad\text{(a real eigenvalue leaves through } -1\text{)}, \qquad
T < \frac{2K_v}{K_p} \quad\text{(a complex pair leaves the circle)}.$$

The first limit is where the estimate $\lambda_\text{fast} \approx 1 - \eta K_v T/m$
reaches −1; at that point the estimate is exact. The same limit holds for the PID with
any $K_p$ and $K_i$, because the held-force position response has a zero at
$\lambda = -1$ (checked numerically in the tests). For all four designs the second limit
is 45 s or more and never binds.

Predicted flip interval $T^\ast = 2m/K_v$ of the **gains as designed at 2 Hz** (η = 1):

| Design | $K_v$ (N s/m) | $T^\ast$ at mass ratio 0.5 | 0.6 | 0.8 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|
| Nominal PID | 18.38 | 0.60 s | 0.72 | 0.96 | 1.20 | 1.80 |
| Nominal LQR, fixed gain | 21.75 | 0.51 | 0.61 | 0.81 | 1.01 | 1.52 |
| Ensemble PID | 12.80 | 0.86 | 1.03 | 1.38 | 1.72 | 2.58 |
| Ensemble LQR, fixed gain | 22.12 | 0.50 | 0.60 | 0.80 | 0.99 | 1.49 |

A grid cell of O3/O4 with $T_c > T^\ast$ is predicted locally unstable. Above the limit
the linear model predicts an alternating (period-two) divergence; the thrust limits bound
it, so the expected observation is a sustained oscillation at the Nyquist frequency of
the controller, not a departure. Whether it stays near the reference is an empirical
question. Diagnostics: thrust history, successive differences of the command, lag-one
autocorrelation of the command, share of command power at the Nyquist frequency, thrust
variation, saturation fractions.

Frequency-adjusted LQR. The weights of both designs make the synthesized loop close to
deadbeat in velocity: $\lambda_\text{fast}$ is 0.02 (nominal) and 0.002 (ensemble) at
2 Hz, i.e. $K_v T/m \approx 1$ at **every** interval (the gain falls from $K_v$ = 104 and
188 N s/m at 0.05 s to 3.0 and 2.9 N s/m at 4 s). Two predictions follow:

- at the nominal mass the adjusted LQR is stable at every tested interval;
- its critical mass ratio $K_v T/(2m_\text{nom})$ is close to one half at every interval:
  0.24 to 0.49 for $T_c \le 0.5$ s and 0.50 to 0.54 for $T_c \ge 0.8$ s (nominal design);
  0.43 to 0.50 and 0.51 to 0.53 (ensemble). The cells at mass ratio 0.5 with
  $T_c \ge 0.8$ s are therefore predicted (marginally) unstable for the adjusted LQR too,
  and those at 0.6 stable.

Because the adjusted gain changes by a factor of 40 across the sweep, the "frequency
adjusted LQR" at 0.05 s and at 4 s are very different controllers; the comparison across
intervals describes the synthesis rule with fixed weights, not one controller.

MPC and MPPI have no fixed gain; their dependence on the interval is assessed empirically,
with the same oscillation diagnostics.

## 6. Metrics

All metrics of Phases 3A and 3B (definitions in
[experiment_metrics.md](experiment_metrics.md)), plus the optimizer summary of Section 2.
Principal ones here: outcome class; scalar objective $J$ (historical definition,
unchanged); overshoot; settling time; steady-state error mean and RMS; thrust variation;
lag-one autocorrelation and Nyquist power share of the command; saturation fractions;
impulse. Event metrics for the pulse (peak deviation, recovery time). Timing metrics
only from Experiment N.

## 7. Failure-aware reporting

Every table of a closed-loop experiment states, per group: runs attempted; numerical
failures (invalid); left the bounds; bounded but not settled; settled without meeting the
objectives; objectives met (`stats.outcome_summary`). The counts add up to the attempts.

$J$ is defined only for runs that settle. A statistic of $J$ is reported with the number
of runs it is computed from and the number attempted. A missing $J$ is a missing
observation; it is never ranked as good, and a group with no defined $J$ has no $J$. A
comparison restricted to runs where both sides are defined is labelled conditional.
Rejected configurations (Section 1) are listed as unsupported, not as failures of the
controller and not as successes.

Aggregation is nested as before: controller seeds are averaged within an environment
realization first; realizations (not runs) are the observations.

## 8. Performance against computation

Each configuration gets a computation coordinate (median warm latency on the benchmark
host, from Experiment N) and performance coordinates from the closed-loop experiments.
The nondominated set (`analysis.nondominated`) is reported for stated pairs of
coordinates and stated scenarios only; it is a description of the tested configurations
on this host and scenario set, not an optimum.

Every limitation found is assigned to one of three sources, with the evidence:
**computational** (it goes away with more iterations, samples or a faster update, at a
measured cost), **design** (it follows from the cost, weights, horizon or gain chosen in
Phase 2A and would need a design change), **structural or physical** (it follows from
the architecture or the plant: no integral action, one-sided thrust, braking authority
set by the opposing force).

## 9. Hypotheses recorded before the runs

- **H1 (cost ordering).** Median warm latency orders PID ≈ LQR ≪ MPC < MPPI, with at
  least two orders of magnitude between the feedback laws and the optimizing controllers,
  and every frozen design has 99th-percentile utilization below 0.1 at 2 Hz on the
  benchmark host.
- **H2 (scaling).** MPC latency grows about linearly with horizon steps and with the
  iteration budget; MPPI latency about linearly with samples, rounds and horizon steps,
  once above a fixed overhead (exponents between 0.7 and 1.2 over the upper half of each
  range).
- **H3 (flip instability).** For the fixed-gain LQR and the PID, the cells of the
  stability map with $T_c > 2m/(\eta K_v)$ show a period-two command oscillation (lag-one
  autocorrelation of the command near −1) and do not meet the objectives; the cells below
  the limit do not show it. The oscillation is bounded by the thrust limits.
- **H4 (adjusted synthesis).** The frequency-adjusted LQR and the MPC remain stable at
  the nominal mass over the whole range 0.05 to 4 s, with performance degrading gradually
  (not abruptly) as the interval grows; faster than 2 Hz gives little improvement in the
  noise-free nominal case.
- **H5 (MPC horizon).** Horizons shorter than the braking phase (5 and 10 s) degrade the
  maneuver (more overshoot or failure to meet the objectives), most in the weak-force and
  2 m cases; beyond the designed horizon the closed-loop metrics change little while the
  latency keeps growing.
- **H6 (MPC iterations).** With warm starts, a budget of 5 to 10 iterations reproduces
  the closed-loop metrics of the 50-iteration design to within a few percent; one
  iteration does not. The first-update budget matters less than the warm-started one.
- **H7 (MPPI samples and offset).** The steady error of MPPI falls with the sample count
  but levels off above the structural offset of its cost; seed-to-seed spread falls with
  samples; beyond 512 samples the gain is small compared with the latency it costs.
  Rounds and temperature change the result at least as much as samples do.

A hypothesis that the data contradict is reported as contradicted.

## 10. Execution and integrity

- Closed-loop runs: `experiments/run_experiment.py config/experiments/phase3c/<name>.yaml`
  on three 12-core Linux machines, each running whole experiments from a copy of the
  committed tree; the commit is recorded in every `provenance.json`. The 20 Hz MPPI runs
  are the long ones (10 to 20 minutes each).
- Timing: `experiments/phase3c_benchmark.py` on the benchmark host only, alone.
- Audit: `experiments/phase3c_audit.py` (expected runs, unique ids, statuses, non-finite
  values, factor levels and seeds against the specification, requested against actual
  settings, control-file hashes against Section 1, one timing environment).
- Tables and figures: `experiments/phase3c_analysis.py`, from the saved datasets only.

## 11. Corrections and deviations recorded after the runs (2026-12-04)

Sections 1 to 10 are as committed in `ab8ee71` before the full runs and are not edited.
What follows was found while running and analyzing; the results document repeats each
item where it matters.

1. **Definition of $J$ (Section 7 was wrong).** The sentence "$J$ is defined only for
   runs that settle" does not describe the historical objective. $J$
   (`tuning.scenario_objective`) is defined for every run that is finite, respects the
   constraints and does not diverge; a run that does not settle carries the unsettled
   penalty and has a $J$. Only a run flagged as diverged lacks one (one run in the whole
   phase). The tables therefore show $J$ for unsettled groups; the outcome
   counts beside it say how many runs settled. The objective itself was not changed.
2. **Benchmark conditions (Section 3).** "Nothing else running" was not achieved on the
   laptop: no experiment worker and no test ran, but desktop applications were open and
   the load average at the start was 4.9 (first session) and 4.1 (second). A first
   attempt with heavier desktop load was discarded before analysis because the same MPPI
   configuration measured 8.9 ms and 5.0 ms within it; it is not used anywhere. Two full
   laptop sessions are kept (`benchmark`, the primary one, and `benchmark_repeat`). The
   same script was also run twice on one of the Linux machines after its experiments had
   finished (`benchmark_host2`, `benchmark_host2_repeat`). The second host is reported
   separately; its times are never pooled with or substituted for the laptop's. The audit
   checks the environment record of each benchmark folder, not "one timing environment".
3. **Oscillation criterion (Section 5, H3).** The criterion recorded beforehand (lag-one
   autocorrelation of the command below −0.5 with a command standard deviation above
   10⁻⁵ N) detects a period-two oscillation only. Far above the limit the saturated loop
   oscillates with a longer period and the criterion misses it. A second criterion was
   added **after seeing the data**: sustained oscillation = command standard deviation
   over 450 to 600 s above 10⁻⁵ N and at least half of that over 300 to 450 s (it does
   not decay). Both are reported and the second is labelled post hoc.
4. **Unsupported configuration.** MPPI at a 4 s update interval is rejected by the
   controller construction (nominal design: the 30 s horizon is not a whole number of 4 s
   steps; ensemble design: 5 steps for 8 knots). It is absent from Experiments O and N by
   design and listed as unsupported. The knot count was not changed.
5. **Eligibility for the nondominated sets (Section 8)** was fixed at analysis time: a
   configuration is eligible if every nominal-case run settled and no benchmark update
   exceeded its interval on the primary host. "Objectives met" was not used because the
   frozen nominal MPC misses the 10 mm objective by its 10.17 mm structural offset, which
   would have removed every MPC point for a reason unrelated to computation.
6. **Reference dropped.** A "knot-restricted optimum" planned as a second reference for
   the MPPI offset was removed from the analysis: the receding-horizon loop re-anchors the
   knots at every update, so that optimum is not a bound on the closed-loop offset.
