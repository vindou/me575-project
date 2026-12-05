# Phase 3C results: computational resources, sampled-data stability, controller sensitivity

Results of the experiments defined in [phase3c_methodology.md](phase3c_methodology.md)
(frozen in commit `ab8ee71` before the runs; corrections found afterwards are in its
Section 11). Derivations are in [phase3c_analysis.md](phase3c_analysis.md). Every number
below comes from `results/phase3c/report/` (tables as CSV and LaTeX, `numbers.json`),
written by `experiments/phase3c_analysis.py` from the saved datasets.

Conventions. *Nominal case*: 1 m step, 11 kg, −10 mN opposing force, exact measurements.
*Nominal design* and *ensemble design* are the two frozen families
(`config/control/matched.yaml`, `config/control/ensemble_matched.yaml`); neither file was
changed. A row at a setting other than the frozen one is a **sensitivity variant**, not a
design. Outcome classes: left the bounds / bounded but not settled / settled without
meeting the objectives / objectives met (steady RMS error ≤ 10 mm, steady RMS velocity
≤ 1 mm/s, overshoot ≤ 5 %). $J$ is the historical scalar objective; it depends on the
run length, so it is compared within one experiment only. All closed-loop runs assume
zero computational delay.

## 1. Summary

1. **Cost.** On the benchmark laptop the median time of one warm update is 10 µs (LQR),
   16 µs (PID), 0.97 ms (MPC) and 4.0 ms (MPPI) for the nominal designs, and 1.5 ms and
   7.5 ms for the ensemble MPC and MPPI. The PID and LQR figures are almost entirely the
   cost of one call from Python (inside the compiled simulation they cost about 1 µs per
   update). At the designed 2 Hz every design used at most 1.8 % of its update interval
   in every measured update. These are measurements on one non-real-time system, not
   bounds.
2. **Scaling.** MPPI time grows nearly in proportion to samples (exponent 0.89) and
   rounds (0.99). Both predictive controllers grow much less than proportionally with the
   horizon length on this host (exponents 0.3 to 0.4). MPC time grows faster than
   proportionally between 50 and 100 iterations (4.4 times for twice the budget).
3. **Update interval and stability.** For the PID and for an LQR whose gain is kept at
   its 2 Hz value, the loop loses stability when the update interval exceeds
   $T^\ast = 2m/(\eta K_v)$. On a grid of 8 intervals and 5 masses the prediction
   separates the cells with a sustained command oscillation from those without in
   240 of 240 cells. This limit has nothing to do with computation: at 2 s the PID uses
   10⁻⁵ of its interval. Several unstable cells still meet the tracking objectives while
   the thruster switches between zero and about 20 mN at every update.
4. **Faster is not uniformly better.** An LQR re-synthesized for each interval is stable
   at every interval at the nominal mass, and its steady offset is proportional to the
   interval (2.1 mm at 0.05 s, 10.4 mm at 0.5 s, 87.5 mm at 4 s). With measurement noise
   the same fast designs are worse: at 0.1 s the thrust variation is 12 to 14 times that
   at 0.5 s. MPC at 0.05 and 0.1 s with the unchanged 50-iteration budget does not
   converge and chatters.
5. **MPC horizon.** The simulated steady offset equals the offset of the exact optimum of
   the receding-horizon problem to four digits at every horizon; it is a property of the
   cost, not of the optimizer. It is smallest at the designed horizon for the nominal
   design (10.17 mm at 20 s) and grows with the horizon beyond it (24.6 mm at 80 s, not
   settled). No horizon reduces the 100 mm deviation caused by a pulse the thruster
   cannot oppose.
6. **MPC iterations.** 20 warm-started iterations reproduce the 50-iteration design
   within 1.6 % of $J$ (nominal design); 5 and 10 do not (46 % and 30 % worse; for the
   ensemble design they do not settle). 100 iterations change nothing for the nominal
   design and cost 4.4 times as much.
7. **MPPI.** More samples reduce the seed-to-seed spread and the steady error, but the
   error levels off at 16.5 mm with 2048 samples against 9.96 mm for the exact optimum of
   the same cost. More refinement rounds close more of that gap (12.5 mm at 32 rounds).
   Temperature matters little within a factor of 4 either way for the nominal design.
8. **Three sources of limitation.** Computational: MPC below 20 iterations, MPPI below
   256 samples or 8 to 16 rounds, MPC at 10 to 20 Hz with 50 iterations. Design: the
   steady offset of LQR, MPC and MPPI (no integral action, weights and horizon), the
   horizon chosen for one maneuver, the gain-interval product. Structural or physical:
   the flip limit of a held command, one-sided thrust and the braking authority set by
   the opposing force. Section 12 lists the evidence for each.

## 2. Runs and audit

All 18 closed-loop experiments ran in full on three 12-core Linux machines from a copy of
commit `ab8ee71` (recorded in every `provenance.json`). **2105 runs attempted, 2105
completed, 0 not completed, 0 numerical failures.** One run has no $J$ (it left the
bounds and is flagged as diverged: ensemble MPC, 5 s horizon, 2 m step); it is counted
as a failure of that variant, not dropped.

| Dataset | Runs (expected) | Numerical failure | Left bounds | Bounded, not settled | Settled, objectives not met | Objectives met | Design variants |
|---|---|---|---|---|---|---|---|
| O1_update_interval | 126 (126) | 0 | 8 | 32 | 28 | 58 | 42 |
| O2_update_interval_mppi | 72 (72) | 0 | 0 | 18 | 42 | 12 | 12 |
| O3_stability_map | 160 (160) | 0 | 14 | 62 | 27 | 57 | 32 |
| O4_fixed_gain_lqr | 80 (80) | 0 | 14 | 14 | 42 | 10 | 16 |
| O5_update_interval_noise | 160 (160) | 0 | 0 | 64 | 41 | 55 | 32 |
| O6_multirate | 15 (15) | 0 | 0 | 0 | 11 | 4 | 4 |
| P1_mpc_horizon | 48 (48) | 0 | 1 | 13 | 31 | 3 | 12 |
| P2_mpc_horizon_noise | 60 (60) | 0 | 0 | 20 | 40 | 0 | 12 |
| Q1_mpc_iterations | 48 (48) | 0 | 3 | 11 | 32 | 2 | 12 |
| Q2_mpc_first_iterations | 24 (24) | 0 | 0 | 0 | 24 | 0 | 12 |
| Q3_mpc_iterations_noise | 60 (60) | 0 | 5 | 16 | 39 | 0 | 12 |
| R1_mppi_samples | 180 (180) | 0 | 0 | 22 | 157 | 1 | 12 |
| R2_mppi_samples_noise | 480 (480) | 0 | 0 | 229 | 251 | 0 | 12 |
| S1_mppi_horizon | 72 (72) | 0 | 0 | 27 | 42 | 3 | 12 |
| S2_mppi_iterations | 60 (60) | 0 | 0 | 13 | 47 | 0 | 10 |
| S3_mppi_temperature | 60 (60) | 0 | 0 | 3 | 57 | 0 | 10 |
| S4_mppi_temperature_noise | 200 (200) | 0 | 0 | 118 | 82 | 0 | 10 |
| S5_mppi_iterations_noise | 200 (200) | 0 | 0 | 118 | 82 | 0 | 10 |
| **Total** | **2105** | **0** | **45** | **780** | **1075** | **205** | |

- "Not settled" and "objectives not met" are outcomes, not errors, and most of them are
  the point of a sensitivity study: 780 runs did not settle and 45 left the bounds,
  nearly all at settings chosen to be too slow, too short or too small.
- Only 205 runs (10 %) meet the objectives. The frozen LQR, MPC and MPPI designs do not
  meet the 10 mm objective in the nominal case themselves (offsets of 10.2 to 17.8 mm),
  so most of their variants cannot either.
- Unsupported, not run: MPPI at a 4 s update interval (methodology, Section 11, item 4).
- Timing: four benchmark sessions, each with 12 designs (72 rows with the loop phases)
  and 112 variants; no variant was rejected or failed.
- Audit (`experiments/phase3c_audit.py`, `results/phase3c/audit.md`): no problem found
  in any dataset or benchmark folder. It checks expected against actual runs, unique
  ids, statuses, non-finite values, factor levels and seeds, hashes of the frozen design
  files, that only the designated setting varies, requested against actual settings,
  update counts, iteration budgets, effective sample sizes, the outcome partition, the
  absence of latency columns in closed-loop data, and the environment record of each
  benchmark folder.

## 3. Benchmark environment (Experiment N)

| | Primary host | Second host (reported separately) |
|---|---|---|
| CPU | Apple M2, arm64, 8 logical cores, 16 GB | AMD EPYC-Milan, x86_64, 12 logical cores, shared Linux server |
| Operating system | Darwin 25.6.0 | Linux 7.0.0-44 |
| Python / JAX / jaxlib | 3.14.6 / 0.11.2 / 0.11.2 | 3.12.3 / 0.11.2 |
| NumPy / SciPy / optax | 2.5.3 / 1.18.1 / 0.2.8 | see `environment.json` |
| Backend, precision | CPU (no accelerator used), float64 | CPU, float64 |
| Threads | defaults; no limit set, thread use not measured | defaults |
| Processes | one Python process, controllers one after another | same |
| Timer | `time.perf_counter`, stopped after `block_until_ready` | same |
| Load average at start | 4.9 (session 1), 4.1 (session 2) | 1.4 and 1.7 |
| Folders in `results/phase3c/` | `benchmark`, `benchmark_repeat` | `benchmark_host2`, `benchmark_host2_repeat` |

The laptop was not idle: desktop applications were open (methodology, Section 11, item
2). The numbers in this document are from the first laptop session unless a host is
named. Times from the two hosts are never combined.

**Repeatability.** Second laptop session against the first: the median latency of the
twelve frozen designs (three families) changes by a factor of 0.98 to 1.05; over the 112
variants the quartiles of that factor are 0.997, 1.003 and 1.012 (range 0.89 to 2.55).
The 99th percentiles change by a factor of 0.69 to 5.3. Medians are repeatable to a few
percent; tail percentiles are not. On the second host the two sessions agree to a factor
of 0.86 to 1.01 in the medians and 0.58 to 1.56 in the 99th percentiles.

## 4. Timing results

Frozen designs at 2 Hz, primary host (`tables/N_designs.csv`; times in ms):

| Design | Synthesis | Compile | Cold update | Median | Mean | Std | p95 | p99 | Max | $U$ p99 | $U$ max | In compiled loop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nominal PID | 0.17 | 32 | 0.041 | 0.0155 | 0.0159 | 0.0027 | 0.0168 | 0.0236 | 0.082 | 4.7e-5 | 1.6e-4 | 0.0013 |
| Nominal LQR | 1.04 | 17 | 0.026 | 0.0102 | 0.0104 | 0.0029 | 0.0108 | 0.0145 | 0.121 | 2.9e-5 | 2.4e-4 | 0.0011 |
| Nominal MPC | 0.50 | 657 | 1.27 | 0.967 | 0.971 | 0.151 | 1.14 | 1.36 | 3.59 | 0.0027 | 0.0072 | 0.573 |
| Nominal MPPI | 0.57 | 384 | 19.4 | 4.00 | 4.05 | 0.316 | 4.25 | 5.31 | 8.47 | 0.0106 | 0.0169 | 4.00 |
| Ensemble PID | 0.19 | 27 | 0.042 | 0.0159 | 0.0162 | 0.0022 | 0.0174 | 0.0240 | 0.077 | 4.8e-5 | 1.5e-4 | 0.0012 |
| Ensemble LQR | 0.92 | 16 | 0.021 | 0.0101 | 0.0103 | 0.0016 | 0.0107 | 0.0145 | 0.042 | 2.9e-5 | 8.3e-5 | 0.0011 |
| Ensemble MPC | 0.48 | 663 | 2.12 | 1.53 | 2.01 | 1.30 | 4.90 | 5.85 | 6.37 | 0.0117 | 0.0127 | 1.35 |
| Ensemble MPPI | 0.56 | 817 | 18.8 | 7.53 | 7.51 | 0.178 | 7.75 | 8.03 | 8.79 | 0.0161 | 0.0176 | 7.56 |

"In compiled loop" is the second run of the whole compiled simulation divided by its
number of updates; it has no Python call per update and includes the plant steps. The
multirate family is in the table file (PID and LQR at 20 Hz: $U$ max 1.1e-3).

- One-time costs are dominated by compilation: 16 to 32 ms for the feedback laws, 0.38
  to 0.82 s for the predictive controllers. Synthesis (gains, Riccati solution, checks)
  is about 1 ms or less for all four.
- The MPPI cold update (19 ms) is five times its warm update; the cause was not
  isolated. The MPC cold update is 1.3 times its warm one.
- By loop phase (`tables/N_phases.csv`): MPPI time does not depend on the state (3.99 to
  4.05 ms median in every phase; the work is fixed). MPC time does: the ensemble MPC
  takes 3.5 ms while accelerating, 2.1 ms while braking, 1.25 ms in regulation and
  0.28 ms after the pulse, because L-BFGS stops early when its tolerance is met. A
  data-dependent time is harder to bound than a fixed one.
- No frozen design exceeded its interval in any measured update on either host.

**Scaling** (`tables/N_variants.csv`, `tables/N_scaling.csv`; log-log slope of the median
against the size, over all levels and over the upper half of the range):

| Controller | Size varied | Range | Median, smallest to largest (ms) | Exponent, all | Exponent, upper half |
|---|---|---|---|---|---|
| Nominal MPC | horizon steps $N$ (fixed $T_c$) | 10 to 160 | 0.54 to 1.36 | 0.36 | 0.30 |
| Nominal MPC | iteration budget | 1 to 100 | 0.15 to 4.28 | 0.67 | 1.31 |
| Nominal MPC | $N$ through $T_c$ = 4 to 0.05 s | 5 to 400 | 0.27 to 2.38 | 0.46 | 0.39 |
| Nominal MPPI | samples $K$ | 64 to 2048 | 0.58 to 13.7 | 0.90 | 0.89 |
| Nominal MPPI | rounds | 1 to 32 | 0.56 to 15.8 | 0.96 | 0.99 |
| Nominal MPPI | horizon steps $N$ (fixed $T_c$) | 10 to 120 | 1.98 to 5.31 | 0.40 | 0.42 |
| Nominal MPPI | $N$ through $T_c$ = 2 to 0.05 s | 15 to 600 | 2.15 to 18.5 | 0.59 | 0.79 |
| Ensemble MPC | horizon steps $N$ | 10 to 160 | 0.11 to 1.65 | 1.09 | 0.11 |
| Ensemble MPC | iteration budget | 1 to 100 | 0.10 to 6.53 | 0.88 | 1.61 |
| Ensemble MPPI | samples $K$ | 64 to 2048 | 1.05 to 24.1 | 0.90 | 0.84 |
| Ensemble MPPI | rounds | 1 to 32 | 0.54 to 15.0 | 0.96 | 0.99 |
| Ensemble MPPI | horizon steps $N$ | 10 to 120 | 5.15 to 11.9 | 0.34 | 0.37 |

- PID and LQR time does not depend on the update interval (exponent 0.00 ± 0.01).
- MPPI is proportional to samples and rounds, as the operation count says.
- Against the horizon both predictive controllers grow far less than the $O(N)$ count:
  16 times the MPC horizon costs 2.5 times the time. A fixed cost per update dominates
  at these sizes, and the vectorized update may use several threads. The operation count
  is not a prediction of the time at these problem sizes.
- The MPC iteration budget is the one super-linear case: 50 to 100 iterations costs 4.4
  times (nominal) and 4.3 times (ensemble) although the mean number of iterations used
  only doubles (49.8 to 97.4). The cause was not isolated (candidates: more line-search
  evaluations per iteration near convergence, memory effects of the larger compiled
  loop).
- The ensemble MPC at short horizons (0.11 ms at $N$ = 10 against 1.10 ms at $N$ = 40)
  reflects early termination, not size: those variants converge in few iterations.
- **Exponents depend on the host.** On the second host the MPPI horizon exponent over the
  upper half is 1.18 (nominal) against 0.42 on the laptop, and the sample exponent 1.07
  against 0.89. The ordering of the four controllers is the same on both hosts.

**Utilization against the update interval** (99th percentile of $U$, primary host): PID
and LQR stay below 4e-4 at every interval. Nominal MPC rises from 9e-5 at 4 s to 0.070 at
0.05 s, nominal MPPI from 0.0011 at 2 s to 0.43 at 0.05 s, ensemble MPC to 0.50 and
ensemble MPPI to 0.87 at 0.05 s. The only configuration with updates longer than their
interval on the laptop is the ensemble MPPI at 0.05 s (0.5 % of updates in the first
session, 0.4 % in the second; median $U$ 0.51 and 0.58). In the second session one
update of the ensemble MPC variant with 100 iterations at 2 Hz also took longer than its
0.5 s interval (1 of 599 updates, with a median $U$ of 0.018): an isolated stall of the
kind a general-purpose operating system produces and a percentile does not rule out.

**Second host** (`tables/N_host2.csv`). Median latencies are 1.4 to 2.0 times the
laptop's (nominal MPC 1.65 ms, MPPI 7.5 ms; ensemble MPC 2.56 ms, MPPI 15.2 ms) and the
99th percentiles are much larger (11 to 34 ms for the predictive controllers). There the
MPPI at 0.05 s does not keep up: 51 % (nominal) and 81 % (ensemble) of updates exceed
the interval, with median $U$ of 1.01 and 1.63; the ensemble MPC at 0.05 s exceeds it in
1.1 % of updates and the ensemble MPPI at 0.1 s in 0.4 %. The second session reproduces
these shares (53 %, 78 %, 0.8 %, 0.5 %). Whether a 20 Hz MPPI is computable in time is
therefore a property of the host, and on neither host is it a guarantee.

## 5. Update interval: nominal-mass behavior (O1, O2, O5, O6)

One run per cell for the deterministic controllers (`tables/O_update_interval.csv`).
Nominal case:

| $T_c$ (s) | PID nominal | PID ensemble | LQR nominal (re-synthesized) | LQR ensemble | MPC nominal | MPC ensemble |
|---|---|---|---|---|---|---|
| 0.05 | met, $J$ 0.94 | met, 2.12 | met, 1.02, offset 2.1 mm | met, 1.91, 1.8 mm | met, 15.7, chatter | met, 6.21, chatter |
| 0.1 | met, 0.93 | met, 2.12 | met, 1.07, 2.9 mm | met, 2.09, 3.2 mm | met, 11.8, chatter | met, 2.81 |
| 0.2 | met, 0.90 | met, 2.12 | met, 1.25, 4.6 mm | met, 2.46, 6.1 mm | met, 1.29, 4.6 mm | met, 2.96, 6.9 mm |
| 0.5 (designed) | met, 0.81 | met, 2.11 | settled, 1.88, 10.4 mm | settled, 3.73, 15.2 mm | settled, 1.85, 10.2 mm | settled, 3.76, 15.1 mm |
| 1 | met, 1.41 | met, 2.13 | not settled, 20.6 mm | not settled, 30.5 mm | not settled, 20.4 mm | not settled, 29.6 mm |
| 2 | settled, 16.6, overshoot 47 %, alternates | met, 3.12, alternates | not settled, 42.0 mm | not settled, 61.9 mm | not settled, 41.3 mm | not settled, 58.5 mm |
| 4 | left bounds | not settled | not settled, 87.5 mm | left bounds, 127 mm | not settled, 86.7 mm | left bounds, 114 mm |

("met" = objectives met; "settled" = settled without meeting the objectives.)

- **PID.** Unchanged from 0.05 to 1 s (the gains are not re-tuned; the integral removes
  the offset). The nominal PID is best at its designed 0.5 s. At 2 s, beyond its flip
  limit of 1.20 s, the command alternates and the overshoot is 47 %; at 4 s the run
  leaves the bounds. The ensemble PID (limit 1.72 s) alternates at 2 s yet still meets
  the objectives; at 4 s it does not settle. In the low-mass case (ratio 0.6) the limits
  are 0.72 s and 1.03 s and the nominal PID already alternates at 1 s.
- **LQR, re-synthesized at each interval.** It never alternates at the nominal mass, as
  predicted. With fixed weights the synthesis gives $K_p \propto 1/T_c$ approximately
  (4.67 N/m at 0.05 s, 0.96 at 0.5 s, 0.11 at 4 s), so the offset $|F_d|/K_p$ is
  proportional to the interval. The simulated offsets equal that formula (2.14, 2.86,
  4.57, 10.38, 20.63, 41.99, 87.53 mm). From 1 s on the offset is outside the 20 mm
  settling band and the run counts as not settled although it is at rest. Faster than
  2 Hz the LQR meets the objectives that it misses at 2 Hz.
- **MPC.** At 0.2 s and slower it follows the LQR row closely (its offset equals the
  exact-optimum offset: 4.56, 10.17, 20.39, 41.32, 86.71 mm). At 0.1 and 0.05 s the
  horizon has 200 and 400 steps and the unchanged budget of 50 iterations no longer
  converges: the steady optimality gap is 1.4e-4 and 4.7e-3 against below 1e-9 at 0.2 s
  and slower, the thrust variation is 0.14 and 0.21 N/s against below 1e-5, and the
  command is at zero thrust for 30 % and 43 % of the steady window. The position still
  meets the objectives; $J$ is 6 to 8.5 times worse because of the actuator activity. This
  is a computational limitation created by the faster rate, not a sampled-data one.
- **Opposite sign of the two limits.** For the PID the fast limit is harmless and the
  slow limit is instability. For the LQR and MPC the slow limit is a growing offset
  without oscillation and, for the MPC, the fast limit is an unconverged optimizer.

**MPPI** (O2; intervals 0.05 to 2 s; 2 seeds per cell; horizon, samples, rounds and knots
unchanged; 4 s unsupported). Nominal case:

| $T_c$ (s) | Nominal design: outcome | $J$ | Steady error / exact-optimum offset (mm) | Ensemble design: outcome | $J$ | Steady error / exact (mm) | CPU, nominal / ensemble (ms per s) |
|---|---|---|---|---|---|---|---|
| 0.05 | met (2 of 2) | 2.21 | 8.97 / 2.27 | settled | 5.11 | 11.95 / 1.41 | 370 / 511 |
| 0.1 | met | 2.03 | 9.76 / 2.65 | settled | 4.19 | 12.40 / 2.82 | 111 / 169 |
| 0.2 | settled | 2.08 | 11.30 / 4.02 | settled | 3.88 | 13.56 / 5.64 | 30.8 / 57.1 |
| 0.5 (designed) | settled | 2.64 | 16.84 / 9.96 | settled | 4.26 | 17.76 / 14.07 | 8.0 / 15.1 |
| 1 | not settled | 8.21 | 25.63 / 19.66 | not settled | 8.71 | 28.23 / 28.10 | 2.7 / 6.0 |
| 2 | not settled | 10.9 | 39.14 / 38.33 | not settled | 11.7 | 56.07 / 56.04 | 1.1 / 2.6 |

- At slow rates the MPPI error approaches the exact-optimum offset of its cost (56.07
  against 56.04 mm at 2 s): with 10 to 15 horizon steps the sampler solves the problem,
  and what remains is the design offset, which grows with the interval as for the MPC.
- At fast rates the exact-optimum offset falls to 1.4 to 2.3 mm but the MPPI error stops
  near 9 to 12 mm: with 400 to 600 steps and the same samples and rounds, the sampler's
  own bias dominates. The nominal design just meets the 10 mm objective at 0.05 and
  0.1 s.
- The gain is small for its cost. From 0.5 to 0.1 s the nominal $J$ improves from 2.64
  to 2.03 for 14 times the computation, and from 0.1 to 0.05 s it gets worse (2.21, more
  actuator activity) for a further 3.3 times. For the ensemble design $J$ is best at
  0.2 s. On the second host the 0.05 s configurations could not be computed in time at
  all (Section 4), and the ensemble one exceeded its interval in 0.5 % of updates on the
  laptop.
- No alternation at the designed rate or faster. At 2 s both designs show a period-two
  component in the command (lag-one autocorrelation −0.49 to −0.85) while not settled.
- In the weak-force case the nominal design overshoots by 87 to 104 % at every interval;
  the rate does not repair a design limitation.

**With measurement noise** (O5; 1 mm, 0.1 mm/s; 5 realizations;
`tables/O5_update_interval_noise.csv`). A shorter interval with a re-synthesized LQR
raises the gains ($K_v$ = 77.6 N s/m at 0.1 s against 21.7 at 0.5 s for the nominal
design) and with them the response to noise: thrust variation 0.109 N/s at 0.1 s
against 0.0094 at 0.5 s (nominal), 0.132 against 0.0092 (ensemble), and $J$ 8.7 against
2.6 and 11.6 against 4.5, although the error itself is smaller and the objectives are
met. The MPC behaves the same way (0.151 against 0.0096 N/s). The PID, whose gains do
not change, is also more active at 0.1 s (0.025 against 0.0072 N/s, nominal) because the
same noise is acted on five times as often. For every controller the least actuator
activity is at the slow end and the least error at the fast end; the designed 2 Hz is
close to the best $J$ for the nominal LQR, MPC and PID under this noise.

**Multirate family** (O6; PID and LQR at 20 Hz, MPC at 1 Hz, MPPI at 2 Hz;
`tables/O6_multirate.csv`): PID and LQR meet the objectives in the nominal and low-mass
cases ($J$ 0.88 and 0.98 nominal); the 1 Hz MPC settles with a 19.5 mm offset ($J$ 3.42)
and the MPPI with 16.8 mm ($J$ 2.64). In the weak-force case all four overshoot by 87 to
106 %, as the nominal designs do at any rate. This family supports the same reading: the
feedback laws gain from a fast rate at negligible cost, the MPC loses from a slow one
through its offset.

## 6. Sampled-data stability (O3, O4)

**Analytical result.** For $u = K_p e - K_v v$ held over $T$, with mass $m$ and thrust
effectiveness $\eta$, the sampled loop is stable if and only if $T < 2m/(\eta K_v)$ and
$T < 2K_v/K_p$ (derivation in [phase3c_analysis.md](phase3c_analysis.md)). The first
limit is where an eigenvalue passes through −1. It holds unchanged for the PID with any
$K_p$ and $K_i$. The second limit is 45 s or more for all four designs. Limits at the
nominal mass: nominal PID 1.197 s, nominal LQR (2 Hz gain) 1.012 s, ensemble PID
1.719 s, ensemble LQR (2 Hz gain) 0.994 s. The limit is proportional to the mass: a
lighter spacecraft has a shorter one. The analysis is linear; it says nothing about what
happens once the thrust saturates.

**Numerical result** (240 cells: 8 intervals from 0.2 to 4 s, 5 mass ratios from 0.5 to
1.5, PID / fixed-gain LQR / re-synthesized LQR, two families; one noise-free run each;
`tables/O_stability_map.csv`, Figure 2):

| Loop | Cells | Predicted unstable | of these, sustained oscillation | Predicted stable with sustained oscillation | Recorded lag-one criterion agrees |
|---|---|---|---|---|---|
| LQR, 2 Hz gain, nominal | 40 | 23 | 23 | 0 | 25 |
| LQR, 2 Hz gain, ensemble | 40 | 27 | 27 | 0 | 26 |
| PID, nominal | 40 | 23 | 23 | 0 | 29 |
| PID, ensemble | 40 | 15 | 15 | 0 | 34 |
| LQR, re-synthesized, nominal | 40 | 6 | 6 | 0 | 40 |
| LQR, re-synthesized, ensemble | 40 | 7 | 7 | 0 | 40 |
| Total | 240 | 101 | 101 | 0 | 194 |

- With the post-hoc criterion (sustained, non-decaying command oscillation) the linear
  prediction and the simulation agree in all 240 cells. The closest cells are within
  0.3 % to 3 % of the limit on either side.
- With the criterion recorded before the runs (lag-one autocorrelation below −0.5) they
  agree in 194. It was the wrong detector, not a wrong prediction: just above the limit
  ($\lambda$ between −1 and about −1.8) the command alternates with period two and the
  lag-one autocorrelation is −0.96 to −1.00; far above it ($\lambda$ from −1.7 to −16)
  the saturated loop oscillates with a longer period and the autocorrelation is −0.1 to
  −0.5. The one opposite disagreement is a stable cell at $\lambda = -0.976$ whose
  alternation decays slowly and is still visible at 300 s.
- **The oscillation is not always bounded near the reference.** Just above the limit the
  applied thrust switches between zero and about 20 mN (twice the opposing force) and
  the position stays within millimeters. 22 unstable cells meet all three objectives
  (error RMS 0.3 to 8.5 mm) with a command standard deviation of 10 to 28 mN: the
  objectives do not look at the actuator. Far above the limit 24 unstable cells leave
  the bounds, with errors up to 1.2 m.
- **The frozen ensemble LQR is at its limit at half mass.** At 2 Hz and mass ratio 0.5
  its eigenvalue is −1.011 (critical mass ratio 0.503) and the run shows the period-two
  oscillation. The nominal LQR is just inside (critical ratio 0.494, $\lambda$ = −0.98
  at ratio 0.5). The LQR weights of both designs produce a loop that is nearly deadbeat
  in velocity, which leaves a gain margin of two and hence a mass margin of one half.
- **Re-synthesis does not remove the limit, it moves with it.** The re-synthesized LQR
  keeps $K_v T/m \approx 1$ at every interval, so it is stable at the nominal mass for
  every interval and unstable at mass ratio 0.5 for intervals of 0.8 s and above
  (nominal) or 0.5 s and above (ensemble), as predicted before the runs. Four stable
  cells of the ensemble design at 4 s leave the bounds through their 127 mm offset, not
  through oscillation.

The eigenvalue estimate $1 - \eta K_v T/m$ is exact at the limit and within 0.13 of the
exact eigenvalue for the re-synthesized loops; far from the limit it is off by up to 1.2
and should not be used there.

## 7. MPC horizon (P1, P2)

Nominal case (`tables/P_mpc_horizon.csv`; update interval 0.5 s, 50 iterations):

| Horizon (s) | Nominal design: outcome | $J$ | Settling (s) | Offset, simulated / exact optimum (mm) | Ensemble design: outcome | $J$ | Overshoot (%) | Offset, simulated / exact (mm) |
|---|---|---|---|---|---|---|---|---|
| 5 | not settled | 14.2 | – | 61.4 / 60.2 | settled | 89.8 | 395 | 2.49 / 2.49 |
| 10 | settled | 5.00 | 264 | 18.58 / 18.58 | settled | 47.1 | 209 | 4.39 / 4.39 |
| 20 | settled (**frozen**) | 1.89 | 47.2 | 10.17 / 10.17 | settled | 10.9 | 43 | 8.06 / 8.06 |
| 40 | settled | 3.26 | 146 | 13.25 / 13.25 | settled (**frozen**) | 3.84 | 0 | 15.13 / 14.93 |
| 60 | settled | 5.13 | 275 | 18.75 / 18.75 | not settled | 8.68 | 0 | 22.9 / 21.45 |
| 80 | not settled | 8.78 | – | 24.61 / 24.60 | not settled | 9.81 | 0 | 30.7 / 27.81 |

- **The offset is structural.** The simulated steady error equals the steady offset of
  the exact optimum of the horizon problem (`analysis.receding_horizon_offset`) to four
  digits for the nominal design. The optimizer is not the cause (steady optimality gap
  below 1e-9). For the ensemble design at 40 s and above the simulation is 0.2 to 2.9 mm
  above the exact value: the 50-iteration budget is not quite enough for 80 to 160 steps
  (Section 8).
- **Longer is not better.** Beyond the designed horizon the offset grows (the terminal
  weight is spread over a longer plan while the model contains no opposing force), the
  approach becomes slower, and at 80 s neither design settles. For the nominal design
  $J$ is lowest at the designed 20 s; for the ensemble design at its designed 40 s.
- **Shorter is worse for a different reason in each design.** The nominal design at 5 s
  has a 60 mm offset. The ensemble design at 5 to 20 s overshoots by 395, 209 and 43 %:
  its weights rely on the long horizon to start braking in time.
- **The best horizon depends on the scenario.** In the weak-force case (−5 mN) the frozen
  nominal design (20 s) overshoots by 90 %, while the 10 s and 60 s variants meet the
  objectives; for a 2 m step the frozen nominal design overshoots by 68 % and the 60 s
  variant by none. The horizon of the nominal design was tuned for one maneuver. The
  ensemble design at 40 s has no overshoot in the nominal, weak-force and 2 m cases. One run left
  the bounds (ensemble design, 5 s, 2 m step).
- **Pulse the thruster cannot oppose.** A +20 mN pulse for 10 s gives a peak deviation
  of 100 mm (99.7 to 104 mm) at every horizon in both designs and a recovery time of 26
  to 28 s where the loop settles at all. With the thrust at zero the net force is
  +10 mN during the pulse and −10 mN after it; no plan changes that. This is the
  physical limit of one-sided thrust.
- **Prediction mismatch.** The model omits the opposing force. While a plan coasts the
  predicted position is wrong by $|F_d|H^2/(2m)$: 11 mm over 5 s, 45 mm over 10 s,
  182 mm over 20 s. A longer horizon looks further with a model that is more wrong at
  the far end.
- **Local feedback gain.** The static law implied by the MPC has a velocity gain of 21.7
  to 22.2 N s/m at every horizon (the LQR value), so its flip limit is about 1.0 s for
  all of them. The position gain is what the horizon changes (0.17 N/m at 5 s, 0.98 at
  20 s, 0.75 at 40 s for the nominal design).
- With low noise (P2, 5 realizations per cell) the classification of every cell is the
  same as without noise and the ordering of horizons is unchanged
  (`tables/P2_mpc_horizon_noise.csv`).

## 8. MPC iteration budget (Q1, Q2, Q3)

Nominal case (`tables/Q_mpc_iterations.csv`). The gap is (plan cost − exact optimum) /
exact optimum, evaluated along the trajectory.

| Budget | Nominal design: outcome | $J$ | Offset (mm) | Steady gap (median) | Ensemble design: outcome | $J$ | Offset (mm) | Steady gap |
|---|---|---|---|---|---|---|---|---|
| 1 | not settled | 8.03 | 21.7 | 0.24 | left bounds | 21.2 | 137 | 0.30 |
| 5 | settled | 2.76 | 13.5 | 0.086 | not settled | 9.75 | 36.1 | 0.056 |
| 10 | settled | 2.46 | 11.4 | 0.0089 | not settled | 8.55 | 24.6 | 0.022 |
| 20 | settled | 1.92 | 10.22 | 1.8e-4 | settled | 4.58 | 18.9 | 0.0085 |
| 50 (**frozen**) | settled | 1.894 | 10.17 | < 1e-9 | settled | 3.84 | 15.13 | 1.2e-5 |
| 100 | settled | 1.894 | 10.17 | < 1e-9 | settled | 3.74 | 14.93 | < 1e-9 |

- An under-converged plan shows up as **extra steady offset**, not as noise: the
  warm-started iterate lags the optimum in the same direction at every update.
- Diminishing returns are clear. Nominal design: 20 iterations are within 1.6 % of the
  frozen $J$ at half the time (0.49 against 0.97 ms); 100 iterations change nothing in
  the fourth digit and cost 4.28 ms. Ensemble design (80 steps): 20 iterations are
  needed to settle at all, 50 to 100 still gains 2.7 % of $J$ and reaches the exact
  offset of 14.93 mm, at 6.5 ms against 1.5 ms.
- The budget needed grows with the number of horizon steps: 40 steps converge in 20 to
  50 iterations, 80 steps in 50 to 100, and 200 to 400 steps (Section 5) do not converge
  in 50.
- In the weak-force case the nominal design overshoots by 72 to 90 % at every budget:
  that failure is in the design, and more iterations make the plan more accurate, not
  better.
- **First-update budget** (Q2). The first, cold-started update has a gap of 0.71, 0.024,
  8.8e-4 and 8e-7 after 1, 5, 10 and 20 iterations (nominal) and 7.8, 0.63, 0.025 and
  2.9e-5 (ensemble). The closed loop hardly notices: $J$ is 1.871 with one first
  iteration against 1.854 with 5 or more (nominal), 3.783 against 3.760 (ensemble). The
  warm-started budget is the one that matters.
- With low noise (Q3) the classification follows the same pattern; the ensemble design
  at 20 iterations settles in 4 of 5 realizations.
- No MPC update returned a non-finite value in any of the 325 MPC runs of this phase.

## 9. MPPI samples (R1, R2)

Nominal case, 5 controller seeds per cell (`tables/R_mppi_samples.csv`):

| Samples | Nominal design: settled | $J$ (seed SD) | Steady error, mean (seed SD) (mm) | Effective sample size | Ensemble design: settled | $J$ | Steady error (mm) | Effective sample size |
|---|---|---|---|---|---|---|---|---|
| 64 | 4 of 5 | 4.70 (1.92) | 19.45 (0.19) | 2.1 | 0 of 5 | 8.99 | 25.0 | 1.15 |
| 128 | 5 | 2.84 (0.020) | 18.06 (0.17) | 3.5 | 0 | 8.38 | 21.3 | 1.38 |
| 256 | 5 | 2.71 (0.008) | 17.23 (0.068) | 6.2 | 5 | 4.66 | 19.1 | 1.81 |
| 512 (**frozen**) | 5 | 2.635 (0.005) | 16.81 (0.054) | 11.8 | 5 | 4.25 | 17.7 | 2.89 |
| 1024 | 5 | 2.593 (0.005) | 16.59 (0.049) | 22.9 | 5 | 4.03 | 17.0 | 4.93 |
| 2048 | 5 | 2.569 (0.002) | 16.48 (0.021) | 45.7 | 5 | 3.89 | 16.5 | 8.84 |
| Exact optimum of the cost | | | 9.96 | | | | 14.07 | |

- **Stochastic error falls with samples.** The seed-to-seed standard deviation of the
  steady error falls from 0.19 to 0.02 mm, and the effective sample size is proportional
  to the sample count.
- **The bias does not go to the optimum.** The steady error of the nominal design levels
  off near 16.5 mm, 6.5 mm above the offset of the exact optimum of the cost it
  minimizes. Each doubling beyond 512 samples removes 0.1 to 0.2 mm. The remaining gap is
  a property of the sampling scheme (finite rounds with a shrinking search width, knot
  parameterization, a weighted average pulled toward the previous plan), not of the
  sample count.
- **No run met the objectives** in the nominal case at any sample count: the offset is
  above 10 mm.
- The ensemble design needs 256 samples to settle. Its effective sample size is 1.2 to
  1.4 at 64 to 128 samples: one rollout carries nearly all the weight.
- **Cost of the gain.** 512 to 2048 samples: $J$ improves by 2.5 % (nominal) and 8.5 %
  (ensemble) for 3.4 and 3.2 times the latency.
- **With noise** (R2, 20 realizations per cell, `tables/R2_mppi_samples_noise.csv`). Low
  noise: same pattern. Moderate noise (2 mm, 0.2 mm/s): the frozen nominal MPPI settles
  in 1 of 20 realizations, and 2048 samples raise that only to 2 of 20, because the mean
  error (20.5 to 20.0 mm) sits on the 20 mm settling band. That count is a statement
  about a threshold next to a bias, not about variability. The ensemble design settles in
  18 of 20 at 512 samples and 20 of 20 at 2048.

## 10. MPPI horizon, rounds and temperature (S1 to S5)

**Horizon** (`tables/S1_mppi_horizon.csv`, 3 seeds, knot counts as frozen). Nominal
design: 5, 10 and 20 s overshoot by 294, 221 and 73 %; the designed 30 s is the only
level that settles quickly without overshoot ($J$ 2.64); 40 and 60 s do not settle
(steady error 24.9 and 45.2 mm). Ensemble design: the 10 s variant ($J$ 3.95, 15.8 mm)
is slightly better than the frozen 20 s (4.26, 17.8 mm); 5 s and 30 to 60 s do not
settle. At long horizons the simulated error is far above the exact-optimum offset (45
against 19 mm at 60 s, nominal; 71 against 26 mm, ensemble): with the knot count fixed
the plan gets coarser and the sampling worse as the horizon grows. In the weak-force
case the nominal design overshoots by 91 % at 30 s and 19 % at 40 s. The horizon is the
most sensitive MPPI setting tested.

**Rounds** (`tables/S2_mppi_iterations.csv`, 3 seeds). The anneal end points are fixed,
so the ratio of the search width between rounds changes with the round count.

| Rounds | Nominal: settled | $J$ | Steady error (mm) | Ensemble: settled | $J$ | Steady error (mm) | Median latency, nominal (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 0 of 3 | 8.19 | 24.8 | 0 of 3 | 10.6 | 36.7 | 0.56 |
| 4 | 3 | 6.73 (settles after 511 s) | 19.8 | 0 | 8.74 | 24.5 | 2.03 |
| 8 (nominal frozen) | 3 | 2.64 | 16.8 | 2 | 7.45 | 20.0 | 4.00 |
| 16 (ensemble frozen) | 3 | 2.36 | 14.2 | 3 | 4.26 | 17.8 | 7.92 |
| 32 | 3 | 2.31 | 12.5 | 3 | 3.78 | 15.4 | 15.8 |
| Exact optimum | | | 9.96 | | | 14.07 | |

Rounds reduce the bias that samples do not: 32 rounds bring the nominal steady error to
12.5 mm, against 16.5 mm for 2048 samples at a comparable latency (15.8 against
13.7 ms). Under moderate noise (S5, 20 realizations) the nominal design settles in 1 of
20 with 8 rounds, 18 of 20 with 16 and 20 of 20 with 32 ($J$ 8.71, 5.72, 3.90).

**Temperature** (`tables/S3_mppi_temperature.csv`, ratio to the frozen value). Nominal
design: $J$ = 2.64, 2.63, 2.64, 2.71, 2.89 at ratios 0.25, 0.5, 1, 2, 4, with the
effective sample size rising from 5.8 to 23.8 and the steady error from 16.5 to 19.1 mm.
A lower temperature is slightly more accurate and slightly less averaged; within a
factor of four it hardly matters. The ensemble design is flat from 0.25 to 1 and does
not settle at 4 (20.6 mm). Its minimum effective sample size is 1.00 at ratios up to 1:
at some updates a single rollout carries all the weight. Under moderate noise (S4) the
nominal design settles in 6, 2, 1, 0, 0 of 20 at the five ratios; again a count decided
by a mean error of 19.4 to 22.3 mm beside a 20 mm band.

## 11. Performance against computation

Computation coordinate: median warm latency on the primary host divided by the update
interval (milliseconds of CPU time per second of control). Performance: $J$ and settling
time in the nominal case. A configuration is eligible if all its nominal-case runs
settled and no benchmark update exceeded its interval. `tables/tradeoff.csv`,
Figure 3(f).

Frozen designs:

| Design | CPU (ms per s) | $J$ | Settling (s) | Steady error (mm) | Nondominated in ($\text{CPU}$, $J$) |
|---|---|---|---|---|---|
| Nominal LQR | 0.020 | 1.88 | 47.0 | 10.4 | no |
| Nominal PID | 0.031 | 0.81 | 48.3 | 0.4 | yes |
| Nominal MPC | 1.94 | 1.85 | 47.2 | 10.2 | no |
| Nominal MPPI | 8.01 | 2.63 | 47.1 | 16.8 | no |
| Ensemble LQR | 0.020 | 3.73 | 177 | 15.2 | no |
| Ensemble PID | 0.031 | 2.11 | 143 | 2.6 | yes |
| Ensemble MPC | 3.05 | 3.76 | 174 | 15.1 | no |
| Ensemble MPPI | 15.1 | 4.25 | 182 | 17.7 | no |

Nondominated sets among the tested configurations, nominal case, this host:

- **Nominal family, (CPU, $J$):** PID at 2 s, PID at 1 s, PID at 0.5 s (frozen). Nothing
  costlier has a lower $J$.
- **Nominal family, (CPU, settling time):** PID at 2 s, PID at 1 s, LQR at 0.5 s
  (frozen, 46.95 s), MPPI at 0.2 s (46.88 s: 0.07 s faster for 1500 times the
  computation of the LQR, a difference of no practical meaning).
- **Ensemble family, (CPU, $J$):** PID at 2, 1 and 0.5 s, then LQR at 0.1 and 0.05 s
  ($J$ 2.09 and 1.91).
- **Ensemble family, (CPU, settling time):** PID at 2 s, LQR at 0.1 and 0.05 s, and the
  MPC variant with a 20 s horizon (95 s).

Qualifications, without which these sets mislead:

- They describe the configurations tested, one scenario, one host and the stated
  eligibility rule. They are not optima.
- The PID at 2 s is on every front only because it is the cheapest eligible point; it
  is beyond the flip limit of the nominal PID (47 % overshoot, alternating command,
  $J$ 16.6) and at the limit of the ensemble PID (alternating command).
- The MPC variant with a 20 s horizon on the ensemble settling front overshoots by 43 %
  in the nominal case and 170 % in the weak-force case.
- The nominal family's ranking does not survive the weak-force case, where every frozen
  nominal design overshoots by 88 to 91 %.
- No MPC or MPPI configuration is nondominated in $J$ for either family. In this
  problem, with these costs, the predictive controllers buy no nominal-case performance
  for 60 to 750 times the computation of the PID. Their reason for existing here would
  have to be something this comparison does not measure (constraint handling beyond
  clipping, preview of a changing reference); neither was tested. The MPPI variants at
  0.05 to 0.2 s are the most expensive points tested (31 to 511 ms per second).
- The differences in CPU time among the feedback laws are differences in call overhead
  and have no practical meaning: all are below 0.4 ms per second.

## 12. Three sources of limitation

| Limitation observed | Source | Evidence | What changes it, at what cost |
|---|---|---|---|
| MPC steady offset above the exact-optimum offset with 1 to 10 iterations (nominal), 1 to 20 (ensemble) | computational | gap 0.24 to 0.009; offset 21.7 to 11.4 mm against 10.17 | 20 to 50 iterations: 0.5 to 1.0 ms |
| MPC chatter at 0.05 and 0.1 s | computational | gap 4.7e-3 and 1.4e-4, thrust variation 0.21 and 0.14 N/s | more iterations for 200 to 400 steps (not tested), or a slower rate |
| MPPI does not settle with 64 to 128 samples (ensemble) or fewer than 8 to 16 rounds | computational | Sections 9 and 10 | samples and rounds, latency proportional to both |
| MPPI seed-to-seed spread | computational | SD 0.19 to 0.02 mm for 64 to 2048 samples | samples |
| MPPI steady error 16.5 mm against 9.96 mm at 2048 samples | design of the sampler (partly computational) | flat in samples; 12.5 mm at 32 rounds | rounds, anneal schedule; not removed in the range tested |
| MPPI at 20 Hz exceeds its interval on the second host | computational | 51 to 81 % of updates | fewer samples or rounds, or a faster host |
| Steady offset of LQR (10.4 mm), MPC (10.17 mm), MPPI | design / architecture | equals $|F_d|/K_p$ and the exact-optimum offset to four digits | integral action or a disturbance estimate (excluded from this project); a faster re-synthesized LQR reduces it in proportion to $T_c$ |
| Offset growing with horizon beyond the designed one | design | exact-optimum offset 13.3, 18.8, 24.6 mm at 40, 60, 80 s | re-weighting for the new horizon (not done: no re-tuning) |
| Overshoot of the nominal designs in the weak-force and 2 m cases | design | 68 to 92 % at every iteration budget and sample count | the ensemble designs; a different horizon |
| Sensitivity to noise at fast rates | design | thrust variation 12 to 14 times at 0.1 s | lower gains or filtering (not tested) |
| Loss of stability for $T_c > 2m/(\eta K_v)$ | structural (sampled data) | 240 of 240 cells | a lower $K_v$ or a faster rate; no amount of computation |
| Mass margin of one half for both LQR designs | design, through the structural limit | critical mass ratio 0.494 and 0.503 at 2 Hz | weights with a smaller $K_v T/m$ |
| 100 mm deviation under a +20 mN pulse | physical | same at every horizon, 99.7 to 104 mm | thrust in the other direction |
| Braking no faster than the opposing force allows | physical | Phase 3B braking distance; unchanged by any setting here | none within the plant |

The principal conclusion of the phase is the middle of this table. For this plant, at
the designed rate, none of the four controllers is limited by computation: the frozen
MPC is converged (gap below 1e-9) and the frozen MPPI is within reach of its sampler's
floor. What separates the controllers is the offset each design accepts and the gain it
carries, and what bounds all of them is the one-sided actuator.

## 13. Hypotheses

Recorded before the runs (methodology, Section 9):

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | PID ≈ LQR ≪ MPC < MPPI, two orders of magnitude apart, $U$ p99 < 0.1 at 2 Hz | supported in part | Ordering and utilization hold (max $U$ p99 0.016). The factor between MPC and the feedback laws is 62 to 151 per call from Python, not always 100; inside the compiled loop it is about 450 to 1200. MPPI is 250 to 750 times. |
| H2 | Latency about linear in horizon steps, iterations, samples, rounds (exponent 0.7 to 1.2, upper half) | supported for samples (0.84 to 0.89) and rounds (0.99); **contradicted** for horizon steps (0.11 to 0.42) and for MPC iterations (1.31 to 1.61) | Section 4. Host-dependent: on the second host the MPPI horizon exponent is 1.18 (nominal). |
| H3 | Above $2m/(\eta K_v)$: period-two oscillation, objectives not met, bounded; below: none | supported in part | Sustained oscillation in 101 of 101 unstable and 0 of 139 stable cells (post-hoc criterion). **Contradicted** on three points: period two only near the limit (recorded criterion agrees in 194 of 240); 22 unstable cells meet the objectives; 24 unstable cells leave the bounds. |
| H4 | Re-synthesized LQR and MPC stable at nominal mass from 0.05 to 4 s, gradual degradation, little gain faster than 2 Hz | supported in part | LQR: stable throughout, offset proportional to $T_c$ (gradual, but not settled from 1 s). **Contradicted**: faster than 2 Hz improves the LQR markedly ($J$ 1.02 against 1.88; objectives met); the MPC is not well behaved at 0.05 to 0.1 s with its 50 iterations. |
| H5 | Short MPC horizons degrade, most in weak-force and 2 m cases; beyond the designed horizon little change | supported in part | 5 s fails for the nominal design; 5 to 20 s overshoot for the ensemble design. **Contradicted**: longer horizons are clearly worse (offset, settling), and in the weak-force case the 10 s variant of the nominal design beats the designed 20 s. |
| H6 | 5 to 10 warm-started iterations within a few percent of 50; one is not; first-update budget matters less | **contradicted** for 5 to 10 (46 % and 30 % worse; ensemble does not settle); supported for 20 (1.6 %, nominal), for one iteration, and for the first-update budget | Section 8 |
| H7 | MPPI error falls with samples, levels off above the structural offset; spread falls; little gain beyond 512; rounds and temperature matter at least as much | supported, except temperature | Section 9 and 10. Rounds matter more than samples; temperature matters less (nominal $J$ 2.63 to 2.89 over a factor of 16). |

The seven hypotheses suggested in the assignment:

| | Hypothesis | Verdict |
|---|---|---|
| 1 | PID and LQR need substantially less online computation than MPC and MPPI | supported: 60 to 750 times less per update on the primary host; same ordering on the second |
| 2 | MPPI cost increases with samples, horizon and iterations | supported; proportional to samples and rounds, weaker than proportional to the horizon on the primary host |
| 3 | MPC cost increases with horizon and optimization effort | supported; weakly with the horizon, more than proportionally from 50 to 100 iterations; the time also depends on the state through early termination |
| 4 | A lower execution frequency can degrade sampled-data stability independently of computational resources | supported: the limit is $2m/(\eta K_v)$ and is reached at a utilization of 1e-5 |
| 5 | A longer horizon does not necessarily improve braking, since the model omits the opposing force | supported: larger offset and slower approach beyond the designed horizon; the pulse deviation is 100 mm at every horizon |
| 6 | Diminishing returns from optimization accuracy | supported: nothing gained from 50 to 100 iterations (nominal), 2.7 % (ensemble); gap already 1.8e-4 at 20 |
| 7 | More MPPI samples reduce stochastic error but not necessarily structural bias | supported: spread falls tenfold, the error levels off 6.5 mm above the exact optimum |

## 14. Unexpected results

- Unstable loops that pass the objectives (Section 6). A metric set without an actuator
  term would certify them.
- The frozen ensemble LQR is marginally beyond its flip limit at mass ratio 0.5 at its
  own design rate.
- MPC at 10 to 20 Hz is worse than at 5 Hz because the same iteration budget has to
  serve a problem five to ten times as large.
- The designed horizon of the nominal MPC and MPPI is the best in the nominal case and
  among the worst in the weak-force case.
- MPC time doubling the budget from 50 to 100 costs 4.4 times.
- The MPPI cold update costs five times a warm one.
- Scaling exponents differ between the two hosts by more than a factor of two for the
  horizon.

## 15. Figures, tables, datasets

- Figure 1, computational resources: `results/phase3c/report/figures/fig1_computational_resources.{pdf,svg,png}`
  (latency distributions; one-time and per-update costs; scaling; utilization against
  the update interval).
- Figure 2, update interval and stability: `fig2_update_interval_stability.{pdf,svg,png}`
  (fast eigenvalue against the interval; command below, at and above the limit; map of
  the lag-one autocorrelation with the predicted limit; nominal-case metrics against the
  interval).
- Figure 3, predictive controllers: `fig3_predictive_tradeoffs.{pdf,svg,png}` (MPC
  horizon: overshoot and offset against the exact optimum; optimality gap against the
  budget; MPPI offset against samples; rounds, temperature and samples; result against
  computation with the nondominated set).
- Tables: `results/phase3c/report/tables/*.csv` and `*.tex` (N_designs, N_phases,
  N_variants, N_scaling, N_repeat, N_host2, N_host2_repeat, O_update_interval,
  O_stability_map, O5, O6, P, P2, Q, Q2, Q3, R, R2, S1 to S5, outcomes, tradeoff).
- Numbers quoted here: `results/phase3c/report/numbers.json`.
- Datasets: `results/phase3c/<experiment>/` (`runs.csv`, `conditions.json`,
  `designs.json`, `provenance.json`; trajectories are stored for the noise-free
  experiments and are not in git). Benchmarks: `results/phase3c/benchmark*/`
  (`designs.csv`, `variants.csv`, `latencies.json` with every measured update,
  `environment.json`). Audit: `results/phase3c/audit.md`, `audit.json`.

## 16. Verification

- **Tests.** `python -m pytest`: 542 passed, 23 slow deselected, 226 s.
  `python -m pytest -m "slow or not slow"`: 565 passed, 0 failed, 0 skipped, 321 s. Run
  on the laptop after the last change to the package and the tests. 64 tests are new in
  `tests/test_phase3c.py` ([verification.md](verification.md) lists what they cover); no
  existing test was changed.
- **Audit.** No problem found in 18 datasets (2105 runs) and 4 benchmark folders.
- **Analytical against numerical.** The stability limits agree with the eigenvalues of
  the sampled loop (tests) and with the simulation in 240 of 240 cells under the post-hoc
  criterion (194 under the recorded one, Section 6). The LQR offset equals $|F_d|/K_p$
  and the MPC offset equals the exact-optimum offset to four digits at every interval
  and horizon where the optimizer converges.
- **Not verified.** The analysis script has no unit tests; its quoted numbers were
  checked by hand against its tables. Thread use during the benchmark was not measured.
  The causes of the super-linear MPC iteration cost and of the slow MPPI cold update
  were not isolated. Nothing here verifies a real-time property.

## 17. Limitations

- **Timing.** One laptop with desktop load and one shared Linux server, both with a
  general-purpose operating system, Python dispatch for every update, unknown thread use.
  The percentiles describe these samples (about 1200 to 1800 updates per design). No
  worst-case execution time and no real-time guarantee follows, and nothing here says
  what a flight processor would do. The computational delay was never fed back into the
  simulation: every closed-loop run assumes the command is available at the sampling
  instant.
- **Stability.** The analysis is linear and local. Above the limit the behavior is that
  of the saturated loop, described from simulation only (one noise-free run per cell, one
  initial condition). No stability proof is given for MPC or MPPI; their dependence on
  the interval is empirical.
- **Sensitivity is one factor at a time.** No interaction was explored (horizon with
  iterations, samples with rounds, interval with budget). The MPC at 20 Hz was not
  re-run with more iterations, so "computational" there is an inference from the
  optimality gap, not a demonstrated cure.
- **No re-tuning.** Every variant keeps the weights tuned for the frozen setting. "A
  60 s horizon is worse" means with weights tuned for 20 s.
- **Deterministic cells have one run.** O1, O3, O4, P1 and Q1 have one run per cell;
  differences there are exact for the simulated system and carry no statistical
  statement. Counts next to a threshold (the 20 mm band, the 10 mm objective) flip with
  small changes and are reported with the mean error beside them.
- **MPPI seeds.** 3 to 5 controller seeds per noise-free cell; 20 realizations with one
  seed each under noise.
- **The model.** One axis, point mass, constant opposing force, ideal thruster apart
  from its limits, zero-order hold, no delay, no quantization, no minimum impulse.
- $J$ is a tuning objective inherited from Phase 2A, not a mission requirement; it
  weights actuator activity, which is why chatter is visible in $J$ and not in the
  outcome class.

## 18. Decisions made without guidance

- Benchmark host: the laptop as recorded in the methodology, despite its desktop load;
  the Linux machine as a separately reported second host; two sessions on each.
- 300 s benchmark trajectory with a pulse and a noisy pass; up to 1500 updates per
  variant; no thread pinning.
- Fixed-gain LQR introduced as a diagnostic (`config/control/phase3c/`), in addition to
  the frequency-adjusted synthesis, to separate the effect of the interval from the
  effect of re-synthesis.
- Mass ratios 0.5 to 1.5 and intervals 0.2 to 4 s for the stability map.
- MPPI at 4 s reported as unsupported instead of changing its knot count.
- MPPI round count varied with fixed anneal end points; temperature varied as a ratio to
  the frozen value.
- Optimality gap measured against a box-constrained least-squares solution of the same
  horizon problem.
- Eligibility rule and coordinates of the nondominated sets (methodology, Section 11).
- Post-hoc oscillation criterion, kept beside the recorded one.
- Three composite figures; thresholds for "settled" and "objectives met" unchanged from
  Phase 3A.

## 19. Reproduction

    python experiments/run_experiment.py config/experiments/phase3c/*.yaml --workers 12
    python experiments/phase3c_benchmark.py --output results/phase3c/benchmark   # on the benchmark host, alone
    python experiments/phase3c_audit.py
    python experiments/phase3c_analysis.py            # tables, figures, numbers.json
    python experiments/phase3c_analysis.py --only bench figures
    python -m pytest                                  # fast tests
    python -m pytest -m "slow or not slow"            # all tests

The closed-loop datasets are deterministic for a given platform and library versions
(seeds are in the experiment files). The benchmark is not reproducible to the digit; the
repeat sessions show by how much it moves.
