# Phase 3A results: consistency, disturbance rejection and physical plant robustness

Eight frozen designs (PID, LQR, MPC, MPPI; nominally tuned and ensemble tuned; 2 Hz) were
evaluated without any retuning. The methodology was fixed and committed before the full
runs ([phase3a_methodology.md](phase3a_methodology.md), commit `cdf9fba`); derivations
are in [phase3a_analysis.md](phase3a_analysis.md). Every number below comes from
`results/phase3a/report/numbers.json` and the tables in `results/phase3a/report/tables/`,
which `experiments/phase3a_analysis.py` produces from the saved datasets.

Conventions: $e = p_\text{ref} - p$ (a positive error means the spacecraft is short of
the target), forces in the thrust direction are positive, the nominal external force is
−10 mN. "Nominal" and "ensemble" name the two tuning families. Outcome classes
(valid, bounded, settled, objectives met) are defined in the methodology, Section 2.

## 1. Summary

1. **The Phase 2B infrastructure reproduces Phase 2A exactly when no noise is drawn.**
   448 noise-free runs are bit-identical between the Phase 2A commit and the current
   code. With measurement noise the numbers change because Phase 2B replaced the noise
   generator; the regenerated (canonical) dataset changes no ranking and no conclusion
   of Phase 2A, but it lowers the ensemble LQR and MPC settled counts on the held-out
   test set from 56 to 52 of 64.
2. **Ensemble tuning improves the mean and the tail, not the typical scenario.** On the
   test set the paired improvement of the objective is significant in the mean for all
   four controllers, but only 52 to 61 % of the scenarios improve and the median
   improvement is not distinguishable from zero. In regulation-only scenarios the
   ensemble LQR and MPC are worse than the nominal ones in 8 of 8 scenarios.
3. **A constant force exposes one mechanism per direction.** A stronger opposing force
   produces a steady offset in every controller without integral action
   ($-F_d/K_p$ for LQR, matched to four digits; the same law for MPC; larger for MPPI),
   so the ensemble LQR and MPC already fail to settle at −15 mN, inside their own
   training range. A weaker opposing force produces overshoot that no controller can
   avoid once it has committed to its speed: the nominal designs travel at the
   time-optimal speed for −10 mN and overshoot 27 to 30 % at −7.5 mN and 88 to 91 % at
   −5 mN. The ensemble designs avoid this down to −5 mN by travelling at about two
   thirds of that speed, which is why they settle three to four times slower.
4. **Against sinusoidal forces the PID's integral action gives no benefit above about
   0.2 mHz**; between 0.5 mHz and 0.2 Hz the PID responds more strongly than LQR. For
   amplitudes up to 10 mN the PID and LQR responses equal the sampled-data linear
   prediction within 3 %. The ensemble PID, LQR and MPC are more sensitive at low
   frequency than the nominal ones. At 20 mN, where braking authority is lost for a
   third of each period, no design stays bounded below 20 to 50 mHz.
5. **Pulses inside the actuator authority are handled by every design as predicted by a
   first-order PD model. Pulses that remove braking authority produce the same
   excursion for every design**, set by momentum alone, and the PID then recovers three
   to four times slower than LQR, MPC and MPPI because its integral state is displaced
   during the excursion and relaxes with its 1250 to 1424 s mode.
6. **Mass.** The ensemble designs are insensitive to the true mass between 0.5 and 2
   times nominal. The nominal designs overshoot when the mass is higher than modelled
   (5 to 7 % at +10 %, 60 to 64 % at +100 %). An unexpected result: at half the nominal
   mass several designs alternate the thrust between 0 and 20 mN at every update while
   still being classified as settled. This is a sampled-data instability (an eigenvalue
   leaving the unit circle through −1), predicted by the linear analysis to within one
   level of an exploratory mass sweep for PID, LQR and MPC.
7. **Thrust.** A lower thrust limit only lengthens the maneuver. A lower thrust
   effectiveness raises the offset of LQR, MPC and MPPI as $1/\eta$; the ensemble
   designs stop settling at $\eta \le 0.7$.
8. **Long runs.** The PID's error decays with exactly the slowest closed-loop mode
   (1250 s nominal, 1424 s ensemble) for every force, mass and after a force step; its
   600 s biases are transients, and a design reported as not settled at 600 s can meet
   the objectives at 12 000 s. LQR, MPC and MPPI hold constant offsets with no drift
   over 12 000 s; a 5 mN change of the force moves them permanently to a new offset.

No controller or simulator code was changed in this phase apart from the metric
extensions and the one metric defect listed in Section 2.5.

## 2. Consistency audit

### 2.1 Regenerating the Phase 2A evaluation

The complete Phase 2A family evaluation (nominal scenario, validation set of 32,
held-out test set of 64, regulation test set of 8 scenarios of 6000 s) was run again with
the final infrastructure: `config/evaluation/phase3a_canonical.yaml`, 1040 runs, output
`results/phase3a/canonical/`. The original results stay untouched in
`results/phase2a/evaluation/` as the historical record. **The regenerated dataset is the
canonical one from here on.** Nothing was retuned; both control files have the hashes
recorded in the methodology.

The physical scenario definitions are unchanged: the ensemble files and the scenario
files have not been modified since the Phase 2A commit `0d49b3f` (checked with
`git diff`), and their hashes are recorded in the methodology.

### 2.2 Why the numbers differ from Phase 2A

`experiments/phase3a_consistency.py` runs the designs on the test and regulation test
sets from two source trees (the Phase 2A commit and the current tree), with the
measurement noise on and off, and compares every metric the two have in common.

| Comparison | Runs | Result |
|---|---|---|
| Noise off, Phase 2A code against current code | 448 | all 21 common metrics identical to the last bit; no flag differs |
| Noise on | 448 | metrics differ; the settled flag differs in 5 LQR, 5 MPC and 2 MPPI runs |

(PID, LQR and MPC on 64 + 8 scenarios in both families; MPPI on 8 test scenarios.)

The simulation, the controllers and every metric that existed in Phase 2A are therefore
unchanged. The differences come from one implementation change: Phase 2B replaced the
stateful noise generator by time-indexed random streams (`cubesat_sim/noise.py`), so the
same seed now produces a different realization of the same distribution. No difference is
due to a metric change. Twelve metrics exist only in the current code.

| Set | Controller | Family | $J$ Phase 2A | $J$ canonical | Settled Phase 2A | Settled canonical |
|---|---|---|---|---|---|---|
| nominal scenario | all | both | | identical (no noise) | | identical |
| test | PID | nominal / ensemble | 20.22 / 4.67 | 19.63 / 4.67 | 61 / 62 of 64 | 61 / 62 |
| test | LQR | nominal / ensemble | 21.02 / 7.08 | 20.38 / 7.27 | 61 / 56 of 64 | 61 / **52** |
| test | MPC | nominal / ensemble | 19.90 / 7.10 | 19.40 / 7.29 | 64 / 56 of 64 | 64 / **52** |
| test | MPPI | nominal / ensemble | 21.16 / 8.39 | 20.76 / 8.38 | 70 / 75 of 128 | 72 / 76 |
| validation | LQR, MPC | ensemble | 6.82, 6.86 | 6.99, 7.01 | 28 of 32 | 27 |
| regulation test | LQR | nominal / ensemble | 1.29 / 4.60 | 1.29 / 4.15 | 8 / 5 of 8 | 8 / 6 |
| regulation test | MPC | nominal / ensemble | 1.28 / 4.63 | 1.27 / 4.17 | 8 / 5 of 8 | 8 / 6 |
| regulation test | PID | nominal / ensemble | 0.30 / 0.24 | 0.31 / 0.27 | 8 / 8 | 8 / 8 |

Full table: `results/phase3a/report/tables/canonical_families.csv`. The settled counts of
the ensemble LQR and MPC move by four runs because their steady error (about 15 mm from
the offset, Section 4) lies close to the 20 mm band: a different noise sequence decides
whether a run stays inside it. This sensitivity of a threshold metric to the noise
realization is itself a result and matters for Phase 3B.

### 2.3 Aggregation

Three sources of variation are kept apart: the physical scenario, the environment
realization (noise) and the controller's own randomness (MPPI). Implementation:
`stats.aggregate_replications` (mean over controller seeds within each environment,
$\bar J_i = \frac{1}{R_i}\sum_r J_{i,r}$), `stats.risk_levels` (mean and CVaR over runs
and over environments), `stats.cluster_bootstrap` (resampling whole environments),
`stats.paired_differences` (paired by scenario).

In the canonical dataset the two levels give nearly the same objective because the MPPI
seed-to-seed standard deviation of $J$ within a scenario is small (median 0.009 to 0.016
on the test set, against scenario-to-scenario differences of order 10). Example, test
set, nominal MPPI: $J$ = 20.76 over runs and 20.76 over scenario means; validation set:
17.0 against 16.9. The scenario-level value is the one used for comparisons between
controllers, so that MPPI with two seeds does not count twice.

### 2.4 Definitions and outcome classes

The definitions of settling time, steady-state RMS error and bias, overshoot, recovery
time, numerical failure, constraint violation, boundedness and degradation were reviewed
and are stated in [experiment_metrics.md](experiment_metrics.md) and in the methodology
(Sections 2 and 3). The four nested outcome levels are implemented in `stats.classify`
and stored for every run. The 10 m and 0.1 m boundedness thresholds were retained with
their meaning stated: "bounded" separates a run that stays near the target from one that
wanders off; it is neither a stability statement nor precision positioning. No run is
excluded from any rate. Settling times are given only together with the number of runs
that settled.

Two limits of the outcome classes became visible in the results and are reported where
they occur:

- A run can be "settled" or even "objectives met" while its thrust alternates between 0
  and 20 mN at every update (Section 7.3). The classes look at position and velocity
  only.
- "Bounded" over the whole run fails for a run that left the 10 m range during a pulse
  and came back; the recovery metrics describe such runs better (Section 6).

### 2.5 Defects found

| Defect | Consequence | Correction | Regenerated |
|---|---|---|---|
| For an event at the end of a pulse, the "error before the event" was taken from the 10 s before the end, i.e. during the pulse (`experiments.py`, Phase 2B) | `ev_end_error_before_m` and `ev_end_peak_deviation_m` were measured against the wrong level; `ev_end_recovery_time_s` and all `ev_onset_*` columns were correct | the window is now the 10 s before the pulse's onset (`pre_s`); test `test_pulse_end_event_uses_pre_pulse_window` | `results/experiments/04_pulse_recovery_reduced` |

In the regenerated dataset (24 runs) exactly those two columns changed; every other
metric that existed before is identical. No Phase 2B conclusion depended on them (the
reduced datasets were infrastructure checks). No defect was found in a controller or in
the simulator.

### 2.6 Dataset audit

`experiments/phase3a_audit.py` checks every dataset for missing runs, duplicate run ids
and cache keys, statuses, non-finite metrics, factor levels against the specification
and control-file hashes against the frozen ones. Result: `results/phase3a/audit.md`;
see Section 12 for the counts.

## 3. Canonical family comparison

**Question.** Does the Phase 2A conclusion (ensemble tuning lowers the ensemble
objective on unseen scenarios) hold with the final infrastructure, and how certain is it?

**Method.** As Phase 2A; additionally scenario-level aggregation, outcome classes and
paired comparisons between the families (same scenario, same noise realization).

**Results (held-out test set, 64 scenarios; objective, lower is better).**

| Controller | $J$ nominal | $J$ ensemble | Mean, 95 % interval, nominal | Mean, 95 % interval, ensemble | Settled nominal / ensemble | Objectives met nominal / ensemble |
|---|---|---|---|---|---|---|
| PID | 19.63 | 4.67 | 12.3 [7.7, 16.8] | 3.79 [3.31, 4.27] | 95 % / 97 % | 41 % / 72 % |
| LQR | 20.38 | 7.27 | 13.2 [8.8, 17.6] | 6.04 [5.40, 6.67] | 95 % / 81 % | 14 % / 16 % |
| MPC | 19.40 | 7.29 | 12.7 [8.6, 16.9] | 6.07 [5.44, 6.69] | 100 % / 81 % | 16 % / 12 % |
| MPPI | 20.76 | 8.38 | 14.7 [10.6, 18.8] | 7.20 [6.44, 7.96] | 56 % / 59 % | 2 % / 5 % |

Paired change, ensemble minus nominal, per scenario (test set):

| Controller | Mean change, 95 % interval | Median change, 95 % interval | Scenarios improved | Sign test $p$ |
|---|---|---|---|---|
| PID | −8.47 [−12.77, −4.17] | −3.78 [−6.28, 0.35] | 59 % | 0.17 |
| LQR | −7.16 [−11.42, −2.90] | −1.39 [−5.60, 1.24] | 52 % | 0.90 |
| MPC | −6.66 [−10.66, −2.66] | −1.32 [−5.58, 1.28] | 52 % | 0.90 |
| MPPI | −7.52 [−11.24, −3.81] | −3.47 [−6.45, 0.25] | 61 % | 0.10 |

Regulation test set (8 scenarios, 6000 s, no maneuver): the ensemble LQR and MPC are
worse than the nominal ones in 8 of 8 scenarios (sign test $p$ = 0.008; mean change
+1.69 and +1.73); the ensemble PID is slightly better in 7 of 8 (−0.035
[−0.058, −0.011]).

Figure: `results/phase3a/report/figures/canonical_test.pdf`.

![Canonical test set](../results/phase3a/report/figures/canonical_test.png)

**Interpretation.**

- The ensemble designs win on the mean and on the tail because the nominal designs
  have very bad outcomes in part of the scenarios (overshoot when the opposing force is
  weak or the mass is high, Sections 4 and 7), not because they are better in the
  typical scenario: in roughly half of the scenarios the nominal design is the better
  one. The mean improvement is significant; the sign test is not.
- The ensemble LQR and MPC settle less often than their nominal versions (81 % against
  95 to 100 %) although their objective is lower. The reason is their lower position
  gain: the offset $-F_d/K_p$ grows from 10.4 to 15.2 mm at −10 mN and passes the 20 mm
  band for forces beyond −13.2 mN, which occur in the test set. The ensemble objective
  traded steady accuracy for the absence of overshoot.
- Among the outcome levels, only the PID reaches "objectives met" in a large share of
  the scenarios (72 % ensemble), because it is the only design that removes the offset.
- MPPI's sampling variability is negligible at the level of the objective (seed
  standard deviation about 0.01 to 0.02); its low settled rate comes from its larger
  offset (16.8 to 17.7 mm at −10 mN), not from randomness.

**Limitations.** The intervals describe the 64 sampled scenarios, drawn from the Phase 2A
ranges; they say nothing about other ranges. One noise realization per scenario. No
correction for multiple comparisons.

## 4. Experiment A: constant opposing force

**Question.** How does each frozen design behave when the constant external force differs
from the −10 mN it was designed for, and which part of the behaviour follows from
physics?

**Hypotheses** (methodology H-A1 to H-A4): LQR offset $-F_d/K_p$, so the ensemble LQR
should not settle at −15 mN; overshoot grows as the opposing force weakens; PID shows a
finite-window bias; MPC and MPPI hold a force-dependent offset.

**Method.** `A_constant_force`: 17 force levels from −120 to +5 mN, 600 s, no noise,
272 runs. Levels −100 and 0 mN are boundary cases, −120 and +5 mN infeasible
(methodology Section 4). Training range of the ensemble family: −15 to −5 mN.

**Results.** Table: `results/phase3a/report/tables/A_constant_force.csv`. Figures:
`A_force_sensitivity`, `A_force_outcomes`, `A_force_trajectories`, `A_force_actuation`,
`A_static_law`, `A_force_infeasible`.

![A outcomes](../results/phase3a/report/figures/A_force_outcomes.png)

![A sensitivity](../results/phase3a/report/figures/A_force_sensitivity.png)

Steady bias in mm (mean error over the last 60 s); *italic*: not settled.

| $F_d$ (mN) | PID nom. | PID ens. | LQR nom. | LQR ens. | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| −30 | 13.6 | *40.9* | *31.1* | *45.5* | *30.5* | *44.8* | *64.8* | *56.9* |
| −20 | 5.5 | *21.8* | *20.8* | *30.3* | *20.3* | *29.9* | *39.5* | *36.1* |
| −15 | 1.7 | 12.3 | 15.6 | *22.7* | 15.2 | *22.5* | *27.9* | *26.6* |
| −12.5 | 0.06 | 7.6 | 13.0 | 18.9 | 12.7 | 18.9 | *22.2* | *22.1* |
| −10 | 0.38 | 2.6 | 10.4 | 15.2 | 10.2 | 15.1 | 16.8 | 17.7 |
| −7.5 | 2.1 | −2.1 | 7.8 | 11.4 | 7.6 | 11.4 | 12.1 | 13.4 |
| −5 | 3.5 | −4.9 | 5.2 | 7.6 | 5.1 | 7.7 | 8.3 | 9.0 |
| −2 | 5.5 | 3.6 | 1.6 | 3.0 | 2.0 | 3.2 | 3.9 | 3.7 |

Overshoot in % of the 1 m step, and settling time in s (settled runs):

| $F_d$ (mN) | PID nom. | LQR nom. | MPC nom. | MPPI nom. | PID ens. | LQR ens. | MPC ens. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| −10 | 0 / 48 | 0 / 47 | 0 / 47 | 0 / 47 | 0 / 143 | 0 / 177 | 0 / 174 | 0 / 182 |
| −7.5 | 27 / 127 | 29 / 124 | 30 / 96 | 29 / 96 | 0.2 / 132 | 0 / 158 | 0 / 155 | 0 / 151 |
| −5 | 88 / 202 | 88 / 201 | 90 / 160 | 91 / 160 | 0.6 / 116 | 0 / 110 | 0 / 88 | 5.6 / 87 |
| −2.5 | 269 / 388 | 267 / 389 | 269 / 340 | 276 / 343 | 68 / 272 | 85 / 285 | 89 / 224 | 109 / 246 |
| −2 | 359 / 478 | 356 / 480 | 359 / 429 | 368 / 433 | 108 / 338 | 130 / 356 | 136 / 289 | 161 / 315 |
| −1 | 810 (unbounded) | 811 (unb.) | 811 (unb.) | 827 (unb.) | 313 (unb.) | 355 (unb.) | 367 (unb.) | 417 (unb.) |

Outcome classes: the nominal PID settles from −30 to −2 mN and meets the objectives from
−25 to −10 mN; the ensemble PID meets them from −12.5 to −5 mN and does not settle at
−20 mN or beyond within 600 s. LQR and MPC settle from −15 to −2 mN (nominal) and from
−12.5 to −2 mN (ensemble). MPPI settles from −10 to −2 mN in both families. At −50 and
−80 mN the runs are bounded but not settled (MPPI and all ensemble designs at −80 mN:
unbounded). At −1 mN every design leaves the 10 m range or does not return within
600 s. The boundary and infeasible levels (−120, −100, 0, +5 mN) are unbounded for every
design, as they must be.

**Explanation.**

*Offset under a stronger force (structural for a controller without integral action).*
At rest the thrust must equal $-F_d$. LQR's thrust is $K_p e$, so $e = -F_d/K_p$:
1.038 mm/mN (nominal) and 1.515 mm/mN (ensemble). The measured bias equals the prediction
to the printed digits at every interior level (table column `predicted_bias_mm`).
MPC predicts with a disturbance-free model and behaves as a static law $u = \varphi(e)$
at rest; evaluating that law off-line for the frozen designs (Figure `A_static_law`)
predicts the measured bias exactly for the nominal MPC (10.17 mm at −10 mN) and within
0.2 mm for the ensemble MPC from −30 to −5 mN (0.4 to 0.8 mm at −2.5 and −2 mN, where
the run has not fully converged in 600 s). MPPI holds a larger offset (1.7 to 2.2 mm/mN
depending on the force) because its sampled average is pulled toward the centre of its
sampling distribution; this was not derived, only measured. Consequently the ensemble LQR
and MPC, whose position gain the ensemble tuning lowered, do not settle at −15 mN (22.7
and 22.5 mm), **inside the range they were tuned on**. H-A1 and H-A4 are confirmed.

*PID.* The integral state must reach $-F_d/K_i$; it does so with the slowest closed-loop
mode (1250 s nominal, 1424 s ensemble), far longer than the 600 s run. The PID biases in
the table are therefore finite-window values that are still decaying (H-A3 confirmed;
Section 9 follows them to 12 000 s). The ensemble PID at −20 mN (21.8 mm at 600 s) is an
example of "has not settled yet", not of "cannot settle".

*Overshoot under a weaker force (structural: one-directional thrust).* Braking is done
by the external force alone. A design that approaches at speed $v$ with remaining
distance $e$ will pass the target by $m v^2 / (2\lvert F_d\rvert) - e$ even with zero
thrust (analysis Section 3). The nominal designs follow the time-optimal profile for
−10 mN almost exactly: peak speed 39.7 to 40.3 mm/s against the optimum 40.4 mm/s, and
settling in 0.95 to 0.98 of the minimum time of 49.4 s. They cut the thrust when the
remaining distance is about 0.90 m, which is the stopping distance at −10 mN. With a
force $F_d$ the stopping distance becomes $0.90\,(10\ \text{mN}/\lvert F_d\rvert)$ m and
the overshoot $0.90\,(10\ \text{mN}/\lvert F_d\rvert - 1)$ m: 30 %, 90 %, 270 %, 360 %,
810 % at −7.5, −5, −2.5, −2, −1 mN, against 27 to 30 %, 88 to 91 %, 267 to 276 %, 356 to
368 % and 810 to 827 % measured. The measured overshoot equals the committed overshoot
computed from the state at peak speed in every case (table `A_braking.csv`). All four
nominal architectures are equal here because the outcome is decided by the speed at
thrust cut-off, which they share. H-A2 is confirmed.

*Why the ensemble designs avoid it, and what it costs.* They reach only 26.5 to
29.7 mm/s. Their stopping distance at peak speed under −10 mN is 0.39 to 0.49 m against
0.94 m remaining, so they keep thrusting while they decelerate; they behave like a
design that assumes a braking force of only 4.1 to 5.2 mN ("equivalent design force",
analysis Section 3). They therefore have no overshoot down to −5 mN (MPPI 5.6 %) and
overshoot below that (68 to 109 % at −2.5 mN). The price is the settling time at the
nominal force: 143 to 182 s against 47 to 48 s. The ensemble tuning did use a
conservative velocity profile, sized for the weak end of its training range.

**In and out of distribution.** Inside the ensemble training range (−15 to −5 mN) the
ensemble PID meets the objectives from −12.5 to −5 mN and settles at −15 mN; the
ensemble LQR and MPC fail to settle at −15 mN; the ensemble MPPI fails at −12.5 and
−15 mN. Outside it, toward weak forces, all ensemble designs still settle at −2.5 and
−2 mN but with 68 to 161 % overshoot. The nominal family was tuned at one point; its
no-overshoot range is −10 mN and stronger.

**Limitations.** One displacement (1 m). 600 s is too short for the PID's slow mode. The
MPPI offset is described, not explained analytically. "Unbounded" at −1 mN means the
run left 10 m or did not come back within 600 s; with more time the −1 mN force would
bring the spacecraft back.

## 5. Experiment B: sinusoidal force

**Question.** How much position error does a periodic force of amplitude $A_d$ and
frequency $f$ cause, for which amplitudes is the response linear, and what happens when
the force periodically removes the braking authority?

**Hypotheses** (H-B1 to H-B3): no advantage of the PID's integral action between 2 mHz
and 0.5 Hz; the ensemble designs are more sensitive at low frequency; PID and LQR follow
the small-signal prediction while the thrust stays unsaturated.

**Method.** Force $F_d(t) = -10\ \text{mN} + A_d \sin(2\pi f (t - t_0))$.

- *Primary* (`B_sinusoid_regulation`, 492 runs): the sinusoid starts at $t_0$ = 600 s,
  after the step has settled, common to all runs; 4000 s runs; $A_d$ = 1, 2, 5, 10,
  20 mN, $f$ = 2 mHz to 0.5 Hz; one run without sinusoid as the common baseline of all
  cells. The error over the last five whole periods (not before 1500 s) is fitted by
  least squares with a constant and the fundamental (harmonic regression). Reported:
  amplitude $A_e$, $G_d = A_e/A_d$, phase of the error relative to the force, bias, RMS,
  $R^2$ and residual of the fit, relative change of $A_e$ between the two halves of the
  window, fraction of the window at zero thrust, at full thrust, and with $F_d \ge 0$.
  **$G_d$ is an empirical ratio at one amplitude, not a transfer function** of the
  saturating loop. A cell is a *periodic steady state* if $A_e$ changes by less than 5 %
  between the window halves; otherwise it is a finite-window response (hatched in the
  maps). Cells that are not bounded are marked with a cross.
- *Secondary* (`B2_sinusoid_maneuver`, 492 runs): the same grid with the sinusoid
  running from $t$ = 0 during the 1 m step, 600 s, maneuver metrics.
- *Very low frequency* (`B3_sinusoid_low_frequency`): see 5.4.
- Linear reference for PID and LQR: the exact sampled-data response of the unsaturated
  loop with the frozen gains, including the 0.5 s hold (analysis Section 6,
  `analysis.disturbance_response`). It is valid only while $0 < F < F_{\max}$.

Authority classes: $A_d < 10$ mN keeps braking authority at all times; $A_d$ = 10 mN
reaches zero net force once per period; $A_d$ = 20 mN gives $F_d > 0$ for one third of
every period (measured: 33 % of the window).

### 5.1 Regulation: amplitudes up to 10 mN

Tables `B_sinusoid_regulation.csv`, `B_summary.csv`; figures `B_gain`, `B_phase`,
`B_amplitude_map`, `B_rms_map`, `B_bias_map`, `B_zero_thrust_map`, `B_responses`.

![B gain](../results/phase3a/report/figures/B_gain.png)

$G_d$ in m/N (equal for 1 to 10 mN within 1 % for PID, LQR and the nominal MPC):

| $f$ | PID nom. (predicted) | PID ens. (predicted) | LQR nom. (pred.) | LQR ens. (pred.) | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| 2 mHz | 1.19 (1.20) | 2.50 (2.53) | 1.00 (1.00) | 1.40 (1.40) | 0.98 | 1.37 | 1.97 | 1.64 |
| 5 mHz | 1.02 (1.02) | 1.87 (1.87) | 0.853 (0.853) | 1.05 (1.05) | 0.836 | 1.05 | 1.71 | 1.28 |
| 10 mHz | 0.723 (0.724) | 1.16 (1.16) | 0.607 (0.607) | 0.658 (0.658) | 0.596 | 0.666 | 1.24 | 0.849 |
| 20 mHz | 0.419 (0.419) | 0.620 (0.620) | 0.352 (0.352) | 0.355 (0.355) | 0.346 | 0.366 | 0.732 | 0.459 |
| 50 mHz | 0.175 (0.175) | 0.250 (0.250) | 0.148 (0.148) | 0.145 (0.145) | 0.145 | 0.151 | 0.305 | 0.187 |
| 0.1 Hz | 0.087 (0.087) | 0.119 (0.119) | 0.074 (0.074) | 0.072 (0.072) | 0.073 | 0.076 | 0.153 | 0.092 |
| 0.5 Hz | 0.012 (0.012) | 0.011 (0.011) | 0.012 (0.012) | 0.012 (0.012) | 0.012 | 0.011 | 0.012 | 0.012 |

(values at $A_d$ = 2 mN.)

- **Linearity and agreement with the analysis.** For $A_d \le 10$ mN the ratio of the
  measured $G_d$ to the linear prediction lies between 0.97 and 1.01 for the PID and
  between 1.00 and 1.01 for LQR in all 64 cells of each; the phases agree within 1°
  (for example nominal PID at 2 mHz: 168° measured and predicted). The lowest ratios
  (0.97 to 0.99) are the ensemble PID at 2 mHz, where five periods are too few for its
  slow mode to die out (amplitude change 1.2 %). Even at 10 mN, where the thrust
  touches zero for up to 10 % of the window, the response remains within 1 % of the
  linear prediction. H-B3 is confirmed and the "departure at 10 mN" expected there did
  not occur.
- **PID against LQR (H-B1).** In the tested band the PID is not better than LQR at
  rejecting the periodic force: its $G_d$ is 19 % higher at 2 mHz (nominal) and 79 %
  higher for the ensemble design; the two converge toward 0.5 Hz. The integral term
  changes the mean (bias 0.03 to 0.09 mm against LQR's 10.4 mm) but not the oscillation;
  around its slow-mode frequency it even adds phase lag. The larger total error of LQR
  (RMS 10.4 to 12.6 mm against 0.03 to 8.5 mm for the nominal PID) is the constant
  offset, not a poorer rejection of the sinusoid.
- **Ensemble against nominal (H-B2).** The ensemble PID, LQR and MPC are more sensitive
  below about 20 mHz (2 mHz: 2.50 against 1.19; 1.40 against 1.00; 1.37 against 0.98)
  because their position gain is lower. For LQR and MPC the families coincide from
  20 mHz upward, where the response is set by the velocity gain and the inertia; for
  the PID the difference persists up to 0.2 Hz. For MPPI the order is
  reversed (1.97 nominal, 1.64 ensemble).
- **MPC and MPPI.** The nominal MPC equals LQR within 2 %. MPPI's $G_d$ is about twice
  LQR's at low frequency (nominal) and equal at 0.5 Hz, consistent with its larger
  static offset per unit force (Section 4).
- **Outcome classes.** With LQR, MPC and MPPI the oscillation rides on the offset, so
  the 20 mm band is left although the oscillation is small: the ensemble LQR and MPC are
  only "bounded" at 10 mN and $f \le 10$ mHz (15.2 mm offset plus 6.6 to 14 mm
  amplitude), and MPPI already at 5 mN up to 20 mHz and at 10 mN up to 0.1 Hz (nominal)
  or 20 to 50 mHz (ensemble). The PID stays settled in all
  cells up to 10 mN and meets the objectives except for the ensemble PID at 10 mN and
  2 to 5 mHz (amplitude 19 to 25 mm).
- **Unresolved cells.** For MPPI and the ensemble MPC at small amplitude and high
  frequency the fundamental is below the controller's own thrust noise ($R^2$ down to
  0.10 for MPPI at 1 mN and 0.5 Hz, 0.50 for the ensemble MPC); $A_e$ changes by more
  than 5 % between the window halves in 1 to 3 of 8 cells per amplitude. These cells are
  hatched and their $G_d$ is not interpreted.

![B amplitude map](../results/phase3a/report/figures/B_amplitude_map.png)

### 5.2 Regulation: 20 mN (no braking authority for a third of each period)

At $A_d$ = 20 mN and $f \le 20$ mHz no design remains bounded (PID nominal bounded at
20 mHz with 52 mm amplitude; all others unbounded there). The error amplitude is 7.1 to
8.0 m at 2 mHz, 0.93 to 1.34 m at 5 mHz, 0.20 to 0.33 m at 10 mHz, with the mean error
negative by a similar amount: the spacecraft is pushed past the target while $F_d > 0$
and can only wait for the force to reverse. The apparent "gain" is 141 to 368 times the
linear prediction, which simply shows that $G_d$ is not a transfer function. The thrust
of PID, LQR and MPC is zero for 56 to 76 % of the window. At 50 mHz and 0.1 Hz the runs are bounded
(amplitude 8.4 to 13.4 mm and 2.6 to 4.0 mm) and from 0.1 or 0.2 Hz upward they settle (except the nominal MPPI at 0.5 Hz, whose
mean error of 21.3 mm is outside the band):
when the period is short, the momentum gained during the third of the period without
braking stays small ($\propto A_d / (m f)$).

This is a structural limit of the actuator, shared by all four architectures. The
designs differ in how they move between the excursions (third column of the figure
below; 20 mN, 10 mHz, nominal family, last four periods): MPC and MPPI return with full
thrust and reach the target every period (error between +52 and −621 mm, +34 and
−615 mm); LQR's linear law returns more slowly and has not arrived when the next
excursion starts (−44 to −513 mm); the PID stays between +65 and −413 mm. The
fundamental amplitude is therefore 30 to 36 % smaller for PID and LQR than for MPC and
MPPI at 10 and 20 mHz, but for LQR this reflects an incomplete return rather than a
better rejection. Peak excursion is the more meaningful number here: PID 0.41 m, LQR
0.51 m, MPC and MPPI 0.62 m. The smaller excursion of the PID was observed, not
predicted, and was not analysed further.

![B responses](../results/phase3a/report/figures/B_responses.png)

### 5.3 Sinusoid during the maneuver (B2)

Table `B2_sinusoid_maneuver.csv`; figures `B2_settled_map`, `B2_overshoot_map`. With
the phase used here the force weakens first, during the approach.

| Design | Cells settled (of 40) | Cells meeting the objectives |
|---|---|---|
| PID nominal / ensemble | 34 / 32 | 23 / 31 |
| LQR nominal / ensemble | 35 / 33 | 4 / 2 |
| MPC nominal / ensemble | 34 / 33 | 4 / 2 |
| MPPI nominal / ensemble | 25 / 27 | 0 / 0 |

The nominal designs overshoot whenever the force is weaker than −10 mN while they
brake: at 5 mN and 5 to 10 mHz 41 to 44 %, at 10 mN and 5 mHz 172 to 175 %, at 20 mN
and 2 mHz about 2200 %. The ensemble designs have no overshoot up to 5 mN (PID at most
0.7 %) and 13 to 61 % at 10 mN and 5 to 10 mHz. Above 50 mHz the sinusoid averages out
over the maneuver and neither family is affected (settling times within a few seconds
of the baseline). This is Experiment A's braking mechanism with a time-varying force:
what matters is the force during the few tens of seconds of braking.

### 5.4 Very low frequency (B3)

`B3_sinusoid_low_frequency`: $A_d$ = 5 mN at 0.1, 0.2, 0.5 and 1 mHz, 60 000 s runs,
one MPPI seed; 32 runs; table `B3_low_frequency.csv`; these points are the squares in
the gain figure above. Every cell is a periodic steady state ($R^2 \ge 0.996$).

| $f$ | PID nom. (predicted) | PID ens. (predicted) | LQR nom. | LQR ens. | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| 0.1 mHz | 0.77 (0.77) | 1.84 (1.84) | 1.04 | 1.52 | 1.02 | 1.50 | 1.98 | 1.75 |
| 0.2 mHz | 1.05 (1.05) | 2.41 (2.41) | 1.04 | 1.51 | 1.02 | 1.49 | 1.98 | 1.74 |
| 0.5 mHz | 1.20 (1.20) | 2.68 (2.68) | 1.04 | 1.51 | 1.01 | 1.49 | 1.98 | 1.74 |
| 1 mHz | 1.22 (1.22) | 2.69 (2.69) | 1.03 | 1.48 | 1.01 | 1.47 | 1.97 | 1.72 |

($G_d$ in m/N; LQR's measured values equal its prediction to the printed digits.)

H-B1 is confirmed and sharpened. Without integral action $G_d$ tends to the static
value $1/K_p$ (1.04 and 1.52 m/N for LQR) as $f \to 0$. The PID's $G_d$ falls toward
zero only below its integral corner $K_i/(2\pi K_p) \approx 0.12$ mHz; just above it,
the integral term adds phase lag and the PID's $G_d$ peaks at 1.22 m/N (nominal) and
2.69 m/N (ensemble) near 1 mHz, **above** LQR's. The nominal PID is better than the
nominal LQR only at 0.1 mHz (0.77 against 1.04), equal at 0.2 mHz, and worse from
0.5 mHz to 0.2 Hz. The ensemble PID is worse than the ensemble LQR at every tested
frequency, including 0.1 mHz (1.84 against 1.52). A force period of nearly three hours
is needed before the integral action of these designs helps against a periodic force;
what it does provide at all frequencies is a zero mean error (bias below 0.001 mm
against 10.2 to 17.8 mm for the others).

**Limitations.** One onset time and one phase; the maneuver results (B2) depend on the
phase at the moment of braking, which was not varied. Five periods at 2 mHz leave a
1 % transient of the PID's slow mode in the window. $G_d$ at 20 mN describes a
saturated limit cycle and must not be used as a gain. No noise.

## 6. Experiment C: force pulse during regulation

**Question.** How far does a force pulse move the regulated spacecraft, how long does it
take to come back, and what changes when the pulse exceeds the actuator authority?

**Hypothesis** (H-C1): the velocity change is bounded by $F\tau/m$; a pulse that removes
braking authority leaves an excursion that only the −10 mN force can undo.

**Method.** `C_pulse_recovery`: a rectangular force added to the −10 mN at 600 s, after
the step has settled; magnitudes −120, −50, −20, −10, −5, +5, +10, +20, +50 mN,
durations 2, 10, 30, 100 s; 2000 s runs; 444 runs. Authority classes by the net force
during the pulse: −120 mN gives −130 mN (no forward authority, more than the 100 mN
thrust); −50 to +5 mN stay interior (more or less thrust needed); +10 mN gives zero net
force and +20, +50 mN a net forward force (no braking authority). Two recovery measures:
*return time* to a band around the error before the pulse (the operating point), and
*recovery time* to the reference band ($\lvert e\rvert \le 20$ mm, $\lvert v\rvert \le$
2 mm/s). Times are counted from the end of the pulse.

**Results.** Table: `C_pulse_recovery.csv`. Figures: `C_recovery_curves`,
`C_peak_vs_impulse`, `C_responses`.

![C responses](../results/phase3a/report/figures/C_responses.png)

![C recovery](../results/phase3a/report/figures/C_recovery_curves.png)

Peak deviation from the pre-pulse error (mm), 30 s pulses:

| Pulse (mN) | Net (mN) | PID nom. | PID ens. | LQR nom. | LQR ens. | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|---|
| −120 | −130 | 1800 | 1840 | 1800 | 1800 | 1800 | 1800 | 2030 | 1880 |
| −50 | −60 | 45.2 | 78.6 | 38.5 | 45.1 | 37.7 | 44.9 | 102 | 71.4 |
| −20 | −30 | 18.1 | 31.4 | 15.4 | 18.0 | 15.1 | 18.0 | 37.1 | 24.9 |
| −5 | −15 | 4.5 | 7.8 | 3.9 | 4.5 | 3.8 | 4.5 | 8.4 | 5.7 |
| +5 | −5 | 4.5 | 7.9 | 3.9 | 4.5 | 3.8 | 4.5 | 6.5 | 5.7 |
| +10 | 0 | 15.8 | 22.4 | 13.6 | 13.6 | 13.6 | 13.9 | 21.1 | 16.6 |
| +20 | +10 | 845 | 846 | 845 | 845 | 845 | 846 | 845 | 846 |
| +50 | +40 | 8250 | 8250 | 8250 | 8250 | 8250 | 8250 | 8250 | 8250 |

Recovery time to the reference band (s) after 30 s pulses; "–": not within the run:

| Pulse (mN) | PID nom. | PID ens. | LQR nom. | LQR ens. | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| −120 | 206 | 928 | 191 | 201 | 146 | 195 | 165 | 165 |
| −50 | 18 | 49 | 31 | 74 | 30 | 72 | 74 | 101 |
| −20 | 0 | 20 | 11 | 44 | 10 | 43 | 53 | 69 |
| +20 | 121 | 150 | 120 | 148 | 77 | 79 | 77 | 87 |
| +50 | 1170 | – | 330 | 375 | 320 | 357 | 341 | 276 |

**Explanation.**

*Inside the authority.* While the thrust stays between its limits, the fast response of
the PID and LQR loops to a force step is first order: the error moves toward the
quasi-static deflection $F/K_p$ with time constant $K_d/K_p$ (22 to 35 s), so the peak
after a pulse of length $\tau$ is $\frac{\lvert F\rvert}{K_p}\,(1 - e^{-\tau K_p/K_d})$
(analysis Section 7). This predicts the measured peak within 1 % for the 2 to 30 s pulses
and within 5 % at 100 s for PID and LQR (the ensemble PID's 2 s values are masked by
its own residual drift of 1.6 mm, visible in the zero-pulse baseline) (column `predicted_peak_mm`: for example
nominal LQR, −50 mN, 30 s: 38.2 predicted, 38.5 measured). The response is symmetric in
the sign of the pulse (±5 mN: 4.5 mm both ways), and the peak velocity deviation stays
far below the free value $F\tau/m$ because the thrust compensates the pulse (H-C1). MPC
matches LQR; MPPI deviates 1.7 to 2.7 times more (nominal) for the same pulse. The
ensemble designs deviate more than the nominal ones (lower $K_p$).

*Return against recovery.* LQR, MPC and MPPI return to their operating point, which is
the offset of 10 to 18 mm from the reference. Because that operating point is close to
the edge of the 20 mm band, their recovery time to the reference band is long even for
small pulses (ensemble LQR after −20 mN for 30 s: return 0 s, recovery 44 s): they
recover along the slow tail of the response. The PID has the opposite pattern: recovery
to the band is immediate for interior pulses.

*No braking authority.* From +20 mN upward the thrust is zero during the pulse and the
motion is free: the velocity grows by $(F_d + F)\tau/m$ (27.3 mm/s for +20 mN and 30 s,
measured 27.7; 109 mm/s for +50 mN, measured 110 to 117) and the excursion is the same
for every design, 0.85 m and 8.25 m. It can only be undone by the −10 mN force after the
pulse. This is a structural limit of the one-directional thruster; no controller using
the same actuator could do better during the pulse. The same holds for −120 mN with the
thrust at its upper limit (1.8 m for every design).

*Unexpected: slow PID recovery after a loss of authority.* After +50 mN for 30 s the
nominal PID needs 1170 s to recover and the ensemble PID does not recover within the
remaining 1370 s, against 276 to 375 s for the other designs. The stored trajectories
show the cause. The PID's anti-windup stops integrating only while the command is
saturated in the direction of the error. During the long return the damping term keeps
the command above zero, so the integral state keeps integrating the large negative
error: the integral term goes from +9.7 mN to −21.1 mN (nominal; +9.1 to −17.3 mN
ensemble). After the return it is 20 to 30 mN away from the 10 mN it must supply, and it
comes back with the slowest closed-loop mode (1250 to 1424 s), leaving tens of
millimetres of error for more than a thousand seconds (nominal: 25.5 mm at 1500 s,
17.1 mm at 2000 s). The same happens after the −120 mN pulse to the ensemble PID
(integral term 22 mN, recovery 928 s). This is a property of the frozen PID design
(conditional integration with a very slow integral mode), not a numerical problem; it was
not changed.

*Whole-run outcome classes.* The 100 s pulses of −120 and +50 mN take every design
beyond 10 m; these runs are classified unbounded although LQR, MPC and MPPI return and
recover within about 1000 s. The recovery metrics, not the outcome class, describe them.

**Limitations.** One pulse time (during regulation, not during the maneuver). No noise.
Pulses are rectangular. The PD formula applies to PID and LQR only.

## 7. Experiment D: true mass

**Question.** How sensitive is each design to a difference between the true mass and the
11 kg used in its design?

**Hypothesis** (H-D1): no local instability between 0.5 and 2 times the nominal mass;
effects come from the saturated maneuver. **Partly refuted**, see 7.3.

**Method.** `D_mass`: true mass 0.5 to 2.0 times nominal (12 levels, ±30 % and beyond),
600 s, 192 runs. Ensemble training range ±10 %. Local analysis: eigenvalues of the
discrete closed loops $A_\text{true} - B_\text{true} K$ for LQR and of the three-state
PID loop at $T$ = 0.5 s, and Routh–Hurwitz for the continuous PID loop (analysis
Section 5). These are local statements about the unsaturated loop.

### 7.1 Results

Table: `D_mass.csv`. Figures: `D_mass_sensitivity`, `D_mass_outcomes`,
`D_mass_trajectories`, `D_local_modes`.

![D sensitivity](../results/phase3a/report/figures/D_mass_sensitivity.png)

Overshoot (%) / settling time (s):

| $m/m_\text{nom}$ | PID nom. | LQR nom. | MPC nom. | MPPI nom. | PID ens. | LQR ens. | MPC ens. | MPPI ens. |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.4 / 85 | 0 / 105 | 0 / 104 | 0 / 125 | 0 / 143 | 0 / 177 | 0 / 174 | 0 / 184 |
| 0.7 | 0.3 / 85 | 0 / 104 | 0 / 103 | 0 / 123 | 0 / 143 | 0 / 178 | 0 / 174 | 0 / 183 |
| 0.9 | 0.1 / 77 | 0 / 87 | 0 / 87 | 0 / 107 | 0 / 144 | 0 / 177 | 0 / 174 | 0 / 183 |
| 1.0 | 0 / 48 | 0 / 47 | 0 / 47 | 0 / 47 | 0 / 143 | 0 / 177 | 0 / 174 | 0 / 182 |
| 1.1 | 5.5 / 76 | 5.4 / 72 | 6.3 / 68 | 6.6 / 69 | 0 / 144 | 0 / 177 | 0 / 174 | 0 / 182 |
| 1.3 | 19.8 / 114 | 19.6 / 110 | 20.3 / 88 | 20.0 / 89 | 0 / 144 | 0 / 177 | 0 / 173 | 0 / 181 |
| 1.5 | 32.9 / 136 | 33.2 / 133 | 34.2 / 106 | 32.4 / 106 | 0 / 144 | 0 / 176 | 0 / 172 | 0 / 178 |
| 2.0 | 63.1 / 179 | 63.0 / 178 | 64.0 / 146 | 60.1 / 170 | 0 / 141 | 0 / 162 | 0 / 154 | 0 / 115 |

Every run is settled; the nominal PID meets the objectives up to 1.05 and the ensemble
PID at every level. The steady biases do not depend on the mass (LQR 10.4 and 15.2 mm
at every level), as the offset formula says.

### 7.2 Explanation

- **Heavier than modelled.** The braking deceleration is $\lvert F_d\rvert/m$. The
  nominal designs cut the thrust where an 11 kg mass would stop; a heavier one needs
  proportionally more distance, and the overshoot grows almost linearly with the excess
  mass (about 6 % per 10 %). This is the mechanism of Section 4 again (stopping distance
  $\propto m/\lvert F_d\rvert$): a mass 10 % high acts like a force 9 % weak. At +10 %,
  the edge of the ensemble training range, the nominal designs already exceed the 5 %
  overshoot objective.
- **Lighter than modelled.** The nominal designs brake early, creep toward the target
  and settle later (85 to 125 s at 0.5 against 47 s), without overshoot.
- **Ensemble designs** are flat over the whole range (settling 141 to 184 s, no
  overshoot) because of their margin in the braking profile; at 2.0 they even settle
  faster, because the heavier spacecraft uses up that margin.
- **Local modes.** The slow modes barely depend on the mass (PID 1250 s and 1424 s,
  LQR 21.5 to 22.3 s and 32.5 to 33.2 s between 0.5 and 2.0). The Routh–Hurwitz limit of
  the continuous PID loop, $m < K_d K_p/K_i$, is 23 400 kg (nominal) and 18 700 kg
  (ensemble): irrelevant. So within 0.7 to 2.0 the effect of the mass is indeed a
  maneuver effect and not a loss of local stability, as hypothesized.

### 7.3 Unexpected result: thrust alternation at low mass (exploratory run X1)

At $m = 0.5\,m_\text{nom}$ the total thrust variation of three designs jumped from about
0.11 N to 20 N or more (ensemble LQR 23.1 N, nominal MPC 20.6 N, ensemble MPC 4.2 N)
while the runs were still classified as settled. The stored trajectories show the thrust
alternating between 0 and about 20 mN at every controller update.

*Cause.* The discrete loop has a fast real eigenvalue of approximately
$1 - \eta K_v T/m$. It decreases as the mass falls and leaves the unit circle through
−1, a sampled-data instability that the continuous analysis (Routh–Hurwitz) cannot see.
It is local: the growing alternation is clipped at zero thrust, giving a limit cycle
between 0 and $2\lvert F_d\rvert$ whose mean still balances the force. The velocity
ripple is about $\lvert F_d\rvert T/m$ peak, 0.9 mm/s at 5.5 kg, which stays inside the
settling band; hence "settled".

*Targeted investigation* (exploratory, added after seeing Experiment D, not part of the
frozen methodology): `X1_low_mass_chatter`, mass ratio 0.25 to 0.65 in steps of 0.05,
120 runs. Table `X1_low_mass.csv`, figures `X1_low_mass_sensitivity`,
`X1_low_mass_thrust`.

![X1](../results/phase3a/report/figures/X1_low_mass_sensitivity.png)

| Design | Predicted onset ($m/m_\text{nom}$) | Highest level with alternation | Lowest level without |
|---|---|---|---|
| PID nominal | 0.418 | 0.40 | 0.45 |
| PID ensemble | 0.291 | 0.25 | 0.30 (variation 0.29 N, slightly raised) |
| LQR nominal | 0.494 | 0.45 | 0.50 (0.26 N, slightly raised) |
| LQR ensemble | 0.503 | 0.50 | 0.55 |
| MPC nominal | 0.503 | 0.50 | 0.55 |
| MPC ensemble | 0.504 | 0.45 (0.50: 4.2 N, partial) | 0.55 (1.8 N against 0.6 N at nominal mass) |

The predictions for PID and LQR come from the eigenvalues of the loops with the frozen
gains. For MPC the local gain was obtained by finite differences of the frozen design's
converged command around its rest point ($K_p$ = 0.98, $K_v$ = 22.1 N s/m nominal;
0.66, 22.2 ensemble; nearly LQR's gains, as expected for the same weights). In every
case the onset lies between the two neighbouring levels of the sweep, or the level next
to the prediction shows a partial effect. MPPI has no sharp onset: the nominal MPPI stays
smooth down to 0.25 (variation 0.5 to 0.8 N), the ensemble MPPI degrades gradually from
0.45 downward (4 to 21 N). No local model of MPPI was attempted.

Below the onset the alternating runs remain bounded and most remain "settled" or
"objectives met" (late RMS velocity 0.3 to 1.2 mm/s); at 0.25 the nominal PID and LQR
and the ensemble LQR and MPC no longer settle.

*Consequences.* (1) H-D1 is refuted at its lower edge: LQR and MPC lose local
stability at $m \le 0.50\,m_\text{nom}$, the PID at 0.42 (nominal) and 0.29 (ensemble).
The margin to the ±30 % range of the specification is comfortable (the fast LQR
eigenvalue is −0.41 at 0.7). (2) The outcome classes do not see actuator chatter; thrust variation
must be read next to them. (3) The onset scales with $K_v T/m$, so it moves with the
update period; this matters for Phase 3C.

**Limitations.** One displacement, one force. The linear prediction is local and says
nothing about the limit cycle's amplitude, which is set by the zero-thrust bound. The
MPC gain estimate uses finite differences of a numerically solved law; the ensemble
MPC's converged command is not smooth at the 1 mN level (one of 13 sampled points
deviated by 1.5 mN), which is also visible as its higher thrust variation at nominal
mass (0.58 N against 0.11 N).

## 8. Experiment E: thrust limit and thrust effectiveness

**Question.** What happens when the true largest thrust or the true thrust per commanded
thrust differs from the model?

**Hypothesis** (H-E1): effectiveness scales the loop gain (LQR offset
$-F_d/(\eta K_p)$); a lower limit changes only the saturated part of the maneuver.

**Method.** `E_thrust` (one factor at a time, 600 s, 400 runs) and `E2_thrust_force`
(interaction with the constant force, 216 runs). Command convention of the plant
(`cubesat_sim/thruster1d.py`): $F = \eta\,\text{clip}(u, 0, F_{\max,\text{true}})$. The
*thrust limit* factor scales $F_{\max,\text{true}}$ and leaves the thrust inside the
limits unchanged; the *effectiveness* $\eta$ scales every applied force, so the largest
thrust is $\eta F_{\max}$. The controllers keep $F_{\max}$ = 100 mN and $\eta$ = 1. The
level 0.08 of either factor leaves at most 8 mN against the 10 mN force and is
infeasible. Ensemble training range: $\eta$ from 0.9 to 1.1; the limit was never varied.

**Results.** Tables `E_limit.csv`, `E_effectiveness.csv`, `E2_thrust_force.csv`; figures
`E_limit_sensitivity`, `E_limit_outcomes`, `E_effectiveness_sensitivity`,
`E_effectiveness_outcomes`, `E2_interaction`.

![E effectiveness](../results/phase3a/report/figures/E_effectiveness_sensitivity.png)

*Thrust limit.* Every design settles at every feasible level (0.15 to 1.5) with the
same steady bias as at the nominal limit. Only the maneuver changes: settling time at a
limit of 0.15 (15 mN, 5 mN of net forward force): nominal 121 to 153 s, ensemble 175 to
207 s. Above 1.0 MPC and MPPI are exactly unchanged, because they never command more
than their own 100 mN; PID and LQR use the extra thrust during the first seconds with no
visible benefit (settling 46.5 to 46.8 s) and up to 1.4 % overshoot (nominal LQR at 1.5).
The level 0.08 is unbounded for every design.

*Effectiveness.* Steady bias (mm) and outcome:

| $\eta$ | LQR nom. (predicted) | LQR ens. (predicted) | MPC nom. | MPC ens. | MPPI nom. | MPPI ens. | PID nom. | PID ens. |
|---|---|---|---|---|---|---|---|---|
| 0.5 | *20.8* (20.8) | *30.3* (30.3) | *20.3* | *29.9* | *39.5* | *36.1* | 7.7 | *22.5* |
| 0.7 | 14.8 (14.8) | *21.6* (21.6) | 14.5 | *21.6* | *26.3* | *25.3* | 3.4 | 11.2 |
| 0.9 | 11.5 (11.5) | 16.8 (16.8) | 11.3 | 16.7 | 19.2 | 19.7 | 1.1 | 4.9 |
| 1.0 | 10.4 (10.4) | 15.2 (15.2) | 10.2 | 15.1 | 16.8 | 17.7 | 0.4 | 2.6 |
| 1.1 | 9.4 (9.4) | 13.8 (13.8) | 9.2 | 13.7 | 15.0 | 16.2 | −0.2 | 0.9 |
| 1.5 | 6.9 (6.9) | 10.1 (10.1) | 6.8 | 10.3 | 10.7 | 11.9 | −0.8 | −3.8 |

(*italic*: not settled.) The LQR offset follows $-F_d/(\eta K_p)$ exactly; MPC follows
the same law; a constant force of −10 mN with $\eta$ = 0.5 is equivalent to −20 mN at
$\eta$ = 1 for the steady state (compare Section 4: 20.8 and 30.3 mm). The ensemble LQR,
MPC and MPPI stop settling at $\eta \le 0.7$, the nominal MPPI at $\eta \le 0.8$, the
nominal LQR and MPC at $\eta \le 0.5$. The PID's bias is again a finite-window value; the
nominal PID meets the objectives from $\eta$ = 0.5 to 1.3. With $\eta > 1$ the nominal
designs accelerate harder than modelled and overshoot (PID 7.0 %, LQR 9.6 %, MPC 11.1 %,
MPPI 4.2 % at 1.5; 2.9, 4.7, 5.9 and 2.3 % at 1.3; at most 1.3 % up to 1.1); the
ensemble designs do not (at most 0.4 %).

*Interaction with the force* (E2). The steady bias depends on $F_d/\eta$ only and not on
the limit: LQR at −20 mN and $\eta$ = 0.7 has 29.7 mm (nominal) and 43.3 mm (ensemble)
with either limit, equal to the prediction. The limit interacts with the force through
the maneuver: with a limit of 30 mN and −20 mN only 10 mN of net thrust remain and the
nominal PID needs 125 s instead of 101 s. A lower limit also reduces the overshoot of
the nominal designs at −5 mN (49 % at a 30 mN limit against 88 % at 100 mN), because the
approach speed is lower.

**Explanation.** Both hypotheses hold. Effectiveness enters the loop as a gain on the
controller output, so for the steady state it is indistinguishable from a change of the
external force by $1/\eta$, and for the maneuver $\eta > 1$ acts like a lighter
spacecraft during acceleration only (the braking is done by the external force and is
unaffected), which produces overshoot in the designs that brake at the last moment. The
thrust limit matters only while the command is saturated, i.e. during the first part of
the step.

**In and out of distribution.** Within 0.9 to 1.1 all ensemble designs keep their
nominal outcome class. The thrust limit was outside every tuning and is harmless.

**Limitations.** Effectiveness is constant in time. No actuator dynamics, minimum
impulse or quantization (later phases, if at all).

## 9. Experiment F: long duration

**Question.** What do the designs do over times much longer than a maneuver: does the
error keep changing, with what time constant, and how do they respond to a change of the
constant force during regulation?

**Hypothesis** (H-F1): the PID's error decays with its slowest closed-loop mode; the
offsets of LQR and MPC are constant and proportional to the force.

**Method.** `F_long_duration`: 12 000 s runs (about eight to ten PID slow time
constants); the nominal case, constant forces of −20, −15, −5 and −2 mN, true mass 0.8
and 1.2 times nominal, and a step of the force from −10 to −15 mN or to −5 mN at
6000 s; three MPPI seeds; 108 runs. Mean error in eight windows (240–300, 540–600,
1200–1500, 2700–3000, 5700–6000, 6300–6600, 8700–9000, 11 700–12 000 s); the PID's
integral state is stored. The PID time constant is fitted to $\ln\lvert e\rvert$ between
2000 and 5500 s and, after the step, between 7500 and 11 000 s.

**Results.** Table `F_long_duration.csv`; figures `F_error_time`, `F_pid_integral`.

![F error](../results/phase3a/report/figures/F_error_time.png)

Mean error (mm) in time windows:

| Design, case | 540–600 s | 1200–1500 s | 2700–3000 s | 5700–6000 s | 6300–6600 s | 8700–9000 s | 11 700–12 000 s |
|---|---|---|---|---|---|---|---|
| PID nominal, −10 mN | 0.376 | 0.202 | 0.061 | 0.0055 | 0.0034 | 0.0005 | 0.00005 |
| PID ensemble, −10 mN | 2.59 | 1.50 | 0.52 | 0.064 | 0.042 | 0.008 | 0.0009 |
| PID nominal, −20 mN | 5.51 | 2.96 | 0.89 | 0.081 | 0.050 | 0.007 | 0.0007 |
| PID ensemble, −20 mN | 21.8 | 12.6 | 4.40 | 0.54 | 0.35 | 0.065 | 0.008 |
| PID nominal, step to −15 mN | 0.376 | 0.202 | 0.061 | 0.0055 | 4.43 | 0.65 | 0.059 |
| PID ensemble, step to −15 mN | 2.59 | 1.50 | 0.52 | 0.064 | 10.4 | 1.93 | 0.23 |
| LQR nominal, −10 mN | 10.4 | 10.4 | 10.4 | 10.4 | 10.4 | 10.4 | 10.4 |
| LQR ensemble, step to −15 mN | 15.2 | 15.2 | 15.2 | 15.2 | 22.7 | 22.7 | 22.7 |
| MPC ensemble, −10 mN | 15.2 | 15.1 | 15.1 | 15.1 | 15.2 | 15.2 | 15.2 |
| MPPI nominal, −10 mN | 16.8 | 16.8 | 16.8 | 16.8 | 16.8 | 16.8 | 16.8 |

- **PID.** The error decays exponentially over the whole run. The fitted time constants
  are 1250 s (nominal) and 1424 s (ensemble) in every case, before and after the force
  step, for every force and for both masses, equal to the slowest eigenvalue of the
  discrete closed loop (1250.4 and 1424.0 s) and not to $K_p/K_i$ (1274 and 1460 s).
  H-F1 is confirmed. The integral term $K_i I$ converges to the force it must balance
  (9.98 to 10.0 mN at 6000 s, 19.8 to 19.9 mN for −20 mN; figure `F_pid_integral`). The
  size of the error at a given time is proportional to the distance the integral state
  still has to travel, hence to the force: at 600 s, 0.38 mm at −10 mN and 5.5 mm at
  −20 mN (nominal), 2.6 and 21.8 mm (ensemble). The ensemble PID at −20 mN, "not
  settled" in the 600 s runs of Experiment A, meets the objectives in the 12 000 s run:
  the earlier outcome was a matter of run length.
- **Force step during regulation.** A 5 mN step moves the PID by 5.8 mm (nominal) and
  12.6 mm (ensemble) at the peak, which then decays with the same slow mode: 4.4 and
  10.4 mm after 300 to 600 s, 0.06 and 0.23 mm after 6000 s. The PID therefore never
  leaves the 20 mm band, but for about one time constant after the step its error is of
  the same order as the offset change of the other designs. LQR, MPC and MPPI move to
  the offset of the new force within a few tens of seconds and stay there (LQR: 10.4 to
  15.6 mm and 15.2 to 22.7 mm, equal to $-F_d/K_p$; MPPI 16.8 to 27.9 mm). After the
  step to −15 mN the ensemble LQR, MPC and both MPPI designs are outside the band for
  the rest of the run; after the step to −5 mN all designs meet the objectives.
- **LQR, MPC.** Offsets constant to within $10^{-12}$ m/s of drift for LQR and the
  nominal MPC, equal to the predictions at every force and independent of the mass. The
  ensemble MPC fluctuates by 0.02 to 0.05 mm (RMS) around its offset.
- **MPPI.** No drift over 12 000 s (below 0.4 µm/s in every case, changing sign between
  cases); fluctuation around the offset 0.02 to 0.15 mm RMS; the three seeds differ by
  at most 0.2 mm in the mean of the last window (nominal 16.8 to 16.9 mm, ensemble 17.6
  to 17.8 mm). Its stochastic
  sampling causes no slow wander of the position.
- **Mass.** At 0.8 and 1.2 times nominal the long-run values are the same as at nominal
  mass; only the early windows differ (maneuver effect).
- **−2 mN.** After the large overshoot of the maneuver (first window: −0.19 to −3.5 m)
  all designs return and hold; the long-run biases are 2.0 to 3.9 mm for LQR, MPC and
  MPPI and decay to zero for the PID.

**Explanation.** In the unsaturated regime the designs are linear (PID, LQR), a static
law (MPC) or a static law with sampling noise (MPPI). Only the PID has a state that
evolves slowly, the integral, and its pole follows from the cubic characteristic
polynomial; because the three poles are well separated it lies within 2 % of
$-K_i/K_p$, but the measured value distinguishes the two. The slow pole is a design
choice of the frozen PID (pole placement with a small $K_i$), not a limit of PID
control.

**Limitations.** No noise and no slowly varying force other than one step; with
measurement noise or bias the integral state would also integrate those. One MPPI seed
set of three. The PID statements apply while the thrust is unsaturated.

## 10. Comparison across architectures and tuning methods

### 10.1 Structural limitations and shortcomings of the tuned designs

| Observation | Kind | Why |
|---|---|---|
| Excursion while $F_d \ge 0$ (pulses of +20, +50 mN; sinusoid of 20 mN at low frequency; forces 0 and +5 mN) is the same for all designs | structural: actuator | thrust cannot be negative; the motion is free |
| Excursion while $F_d < -F_{\max}$ (−120 mN pulse) | structural: actuator | thrust is at its limit |
| Overshoot when the braking force is weaker or the mass higher than assumed, once the approach speed is reached | structural for a given approach speed; a tuning choice in what speed is used | stopping distance $m v^2 / (2\lvert F_d\rvert)$ |
| Steady offset $-F_d/(\eta K_p)$ of LQR; equal law for MPC; larger for MPPI | structural: architecture without integral action or disturbance model (excluded by the scope of this phase) | the thrust at rest must come from a position error |
| Size of that offset (10.4 against 15.2 mm at −10 mN) | tuned design | position gain; the ensemble tuning lowered it |
| PID error decaying over 1250 to 1424 s; slow recovery after an integrator excursion | tuned design | $K_i$ is small relative to $K_p$; conditional-integration anti-windup |
| Thrust alternation at low mass | tuned design together with the 2 Hz update | fast eigenvalue $1 - \eta K_v T / m$ |
| MPPI's larger offset and larger response to forces | architecture as implemented (sampling), not separated further | measured only |

### 10.2 Architectures

- **PID** is the only design that meets the engineering objectives over a range of
  constant forces and effectiveness values, because it alone removes the offset. Its
  weaknesses are time scales: the integral mode is far slower than any maneuver, so its
  accuracy in runs of a few hundred seconds is a transient value, and after an excursion
  that displaces the integral state it recovers three to four times slower than the
  others.
- **LQR and MPC** behave almost identically in every experiment (bias within 2 %,
  $G_d$ within 2 %, the same low-mass onset). The MPC horizon and constraints give no
  measurable advantage in these disturbance and plant experiments because its model
  contains no disturbance; where it differs it is in the saturated return after large
  excursions (faster) and in thrust smoothness of the ensemble design (worse).
- **MPPI** follows the same pattern with a larger offset (16.8 to 17.7 mm at −10 mN) and
  about twice the low-frequency sensitivity; it therefore fails the settling band
  earlier (forces beyond −12.5 mN, $\eta \le 0.8$). Its seed-to-seed variability is
  small compared with every effect reported here. The nominal MPPI is the only design
  without a sharp low-mass alternation.

### 10.3 Tuning methods

| Property | Nominal family | Ensemble family |
|---|---|---|
| Settling at the design point | 47 to 48 s (0.95 to 0.98 of the minimum time) | 143 to 182 s |
| Overshoot with weaker force (−5 mN) | 88 to 91 % | 0 to 5.6 % |
| Overshoot with mass +30 % | 20 % | 0 % |
| Overshoot with $\eta$ = 1.5 | 4 to 11 % | below 0.5 % |
| Offset at −10 mN (LQR) | 10.4 mm | 15.2 mm |
| Strongest force still settled (LQR, MPC) | −15 mN | −12.5 mN |
| Lowest effectiveness still settled (LQR, MPC) | 0.7 | 0.8 |
| $G_d$ at 2 mHz (PID / LQR) | 1.19 / 1.00 m/N | 2.50 / 1.40 m/N |
| Peak deviation, −20 mN for 30 s (PID / LQR) | 18.1 / 15.4 mm | 31.4 / 18.0 mm |

The ensemble tuning bought robustness of the *maneuver* (no overshoot when braking is
weaker than assumed) with a slower approach and lower position gains. The lower gains
make *regulation* worse in every respect measured here: larger offset, larger response
to periodic forces and pulses, earlier loss of the settling band. This is the same
trade the canonical dataset shows (better mean and tail of the objective, more runs
that do not settle, worse regulation-only score for LQR and MPC), now with its
mechanism.

### 10.4 In and out of distribution

| Factor | Ensemble training range | Inside the range | Outside the range |
|---|---|---|---|
| Constant force | −15 to −5 mN | PID meets the objectives from −12.5 to −5 mN; LQR and MPC do **not** settle at −15 mN; MPPI not at −12.5 mN | stronger: offsets grow linearly, no design except the nominal PID settles at −20 mN; weaker: 68 to 161 % overshoot at −2.5 and −2 mN |
| Mass | ±10 % | no change | no change up to 2.0; thrust alternation at or below 0.5 |
| Effectiveness | 0.9 to 1.1 | outcome class unchanged | LQR, MPC, MPPI not settled at $\eta \le 0.7$ |
| Thrust limit | not varied | – | harmless down to 0.15 |
| Sinusoid, pulse, force step | not part of any tuning | – | Sections 5, 6, 9 |

Being inside the training range did not guarantee meeting the settling band: the
ensemble objective is an average over the range and tolerated the failure at its edge.
The nominal family has no training range; its behaviour away from −10 mN, 11 kg and
$\eta$ = 1 is out of distribution everywhere.

## 11. Analytical predictions against simulation

| Prediction | Source | Agreement |
|---|---|---|
| LQR offset $-F_d/(\eta K_p)$ | analysis Section 4 | equal to the printed digits at all interior forces, effectiveness values and masses (A, D, E, E2) |
| MPC offset from its static law | evaluated off-line from the frozen design | exact (nominal); within 0.2 mm from −30 to −5 mN (ensemble) |
| Minimum time and peak speed of the 1 m step | analysis Section 2 | nominal designs: 0.95 to 0.98 of 49.4 s; 39.7 to 40.3 of 40.4 mm/s |
| Overshoot $0.90\,(10\,\text{mN}/\lvert F_d\rvert - 1)$ m of the nominal designs | analysis Section 3 | within 3 percentage points of the step at −7.5 and −5 mN; within 3 % relative below |
| Committed overshoot from the state at peak speed | analysis Section 3 | equal to the measured overshoot in all cases of `A_braking.csv` |
| Sampled-data response to a sinusoid (gain and phase), PID and LQR | analysis Section 6 | ratio 0.97 to 1.01, phase within 1°, for $A_d \le 10$ mN |
| First-order peak after a pulse, PID and LQR | analysis Section 7 | within 1 % (2 to 30 s), 5 % (100 s) |
| Free velocity change without authority, $(F_d + F)\tau/m$ | momentum | 27.3 against 27.7 mm/s; 109 against 110 to 117 mm/s |
| Onset of thrust alternation at low mass | discrete eigenvalue at −1 | between neighbouring levels of the 0.05 sweep for PID, LQR, MPC |
| PID slow mode | analysis Section 5 | fitted 1250 and 1424 s against 1250.4 and 1424.0 s, in all nine cases and after the force step |
| PID continuous stability limit (Routh–Hurwitz) | analysis Section 5 | not testable in range (above 18 000 kg); it misses the sampled-data instability |

Where no prediction is given (MPPI's offset and sensitivity, the excursion differences
at 20 mN, the ensemble MPC's thrust noise) the result is empirical. None of the linear
results is a guarantee for the saturated loop; each was compared only where the thrust
stayed inside its limits, and the comparisons at larger amplitude are reported as
measurements.

## 12. Runs, failures and audit

| Dataset | Conditions | Runs attempted | Completed | Failed or not completed | Invalid (non-finite or constraint violation) | Compute (core-hours) |
|---|---|---|---|---|---|---|
| canonical (Phase 2A sets) | 105 scenarios | 1040 | 1040 | 0 | 0 | not recorded |
| A_constant_force | 17 | 272 | 272 | 0 | 0 | 0.6 |
| B_sinusoid_regulation | 41 | 492 | 492 | 0 | 0 | 6.3 |
| B2_sinusoid_maneuver | 41 | 492 | 492 | 0 | 0 | 1.9 |
| B3_sinusoid_low_frequency | 4 | 32 | 32 | 0 | 0 | 3.0 |
| C_pulse_recovery | 37 | 444 | 444 | 0 | 0 | 2.7 |
| D_mass | 12 | 192 | 192 | 0 | 0 | 0.5 |
| E_thrust | 25 | 400 | 400 | 0 | 0 | 0.9 |
| E2_thrust_force | 18 | 216 | 216 | 0 | 0 | 0.4 |
| F_long_duration | 9 | 108 | 108 | 0 | 0 | 3.9 |
| Planned total | | 3688 | 3688 | 0 | 0 | |
| X1_low_mass_chatter (exploratory) | 10 | 120 | 120 | 0 | 0 | 0.5 |
| Total | | 3808 | 3808 | 0 | 0 | 20.6 without the canonical set |

In addition: the consistency check (448 runs, each simulated with and without noise on
the Phase 2A code and on the current code) and the 24 runs of the regenerated Phase 2B
pulse dataset.

Every planned run was attempted and completed; none failed numerically and none
violated the actuator limits. **Unsuccessful control outcomes are part of the datasets
and of every rate above**; by outcome class (all experiment datasets, 2768 runs):

| Dataset | Unbounded | Bounded, not settled | Settled | Objectives met |
|---|---|---|---|---|
| A | 103 | 76 | 82 | 11 |
| B | 47 | 89 | 282 | 74 |
| B2 | 48 | 77 | 299 | 68 |
| B3 | 0 | 0 | 24 | 8 |
| C | 24 | 2 | 362 | 56 |
| D | 0 | 0 | 173 | 19 |
| E | 44 | 56 | 254 | 46 |
| E2 | 0 | 77 | 102 | 37 |
| F | 0 | 26 | 56 | 26 |
| X1 | 0 | 5 | 85 | 30 |

In the canonical dataset 223 of 1040 runs are not settled. The unbounded runs are those
at infeasible or boundary conditions, at −1 mN in A, at 20 mN and low frequency in B and
B2, and the longest pulses beyond authority in C.

Audit (`results/phase3a/audit.md`): for all eleven datasets the number of runs equals
the specification, run ids and cache keys are unique, no metric of a completed run is
non-finite where it must be defined, the factor levels equal the specification, and the
control-file hashes equal the frozen ones. No problem was found.

Stored: scalar metrics of every run (`runs.csv`), per-condition summaries, conditions,
design settings with hashes, provenance (commit, packages, platform, counts) and logs.
Trajectories are stored for the representative conditions named in each specification
(636 files). The trajectories and the run caches are kept on disk but not in the Git
repository (about 150 MB); they are regenerated by running the experiment again.

## 13. Exploratory and diagnostic work (not part of the frozen methodology)

| Item | Added | Purpose | Status |
|---|---|---|---|
| `X1_low_mass_chatter` (120 runs) | after seeing Experiment D | resolve the onset of thrust alternation between mass ratios 0.25 and 0.65 | exploratory; reported in 7.3 |
| Local gain of the MPC designs by finite differences (`local_gain` in the analysis script) | with X1 | predict the MPC onset | diagnostic |
| Static law of the MPC designs evaluated off-line (`static_law`) | after seeing Experiment A | explain the MPC offset | diagnostic |
| PID integral state through the pulses, from the stored trajectories | after seeing Experiment C | explain the slow PID recovery | diagnostic |
| Per-period error range at 20 mN, 10 mHz from the stored trajectories | after seeing Experiment B | interpret $G_d$ in saturation | diagnostic |

The template of X1 was written after commit `cdf9fba`; the hosts ran it from the
exported tree of that commit plus this one file, so its `provenance.json` names
`cdf9fba`. The simulator and controller code were identical for all runs.

## 14. Limitations of this phase

- No measurement noise and no stochastic force in experiments A to F: deterministic
  controllers give one number per condition, without uncertainty. Thresholded outcomes
  near the 20 mm band (LQR, MPC and MPPI offsets) are known from Section 2.2 to flip
  with the noise realization.
- One displacement (1 m from rest) and one base force in the sweeps; one factor at a
  time except E2. Interactions are otherwise untested.
- Runs of 600 s are short against the PID's slow mode; its biases there are
  transients.
- The PID, LQR offset and sampled-data results are local, linear statements. Nothing in
  this report is a stability or performance guarantee.
- MPPI was run with three to five seeds (one in the 60 000 s runs); its mechanisms were
  measured, not modelled.
- Constant plant parameters; no actuator dynamics, delay, quantization or minimum
  impulse.
- Wall-clock times come from three shared hosts and are not results.

## 15. Implications and recommendations for Phases 3B and 3C

Phase 3B (noise, displacement and initial conditions, combined uncertainty):

1. Report the offset and its distance to the settling band for every condition. The
   LQR, MPC and MPPI designs sit 2 to 10 mm inside the band at −10 mN; noise of a few
   millimetres will decide "settled" for them, as the canonical dataset already showed.
   Use several noise realizations per condition and the nested aggregation.
2. Add thrust variation (or the mean thrust step in the steady window) to the primary
   metrics. The outcome classes missed a 20 mN thrust alternation; noise on the velocity
   measurement enters the thrust through $K_v \approx 22$ N s/m (1 mm/s gives 22 mN), so
   3B will excite the same path.
3. Vary the displacement together with the force. The committed-overshoot relation
   predicts that the overshoot of the nominal designs scales with the stopping distance
   at their approach speed; 3B can test this prediction instead of only mapping it.
4. Combined uncertainty: use $F_d/\eta$ and $m/\lvert F_d\rvert$ as the natural
   combinations. A weak force with a heavy spacecraft is the worst case for overshoot; a
   strong force with low effectiveness is the worst case for the offset.
5. Keep 600 s or longer for maneuver runs and treat PID steady-state values at 600 s as
   transients.

Phase 3C (computation, update rate, horizons, samples):

1. The low-mass alternation depends on $K_v T/m$. At the nominal mass the fast LQR
   eigenvalue is near zero at 2 Hz; a slower update moves it toward −1 (for the frozen
   gains, a period of about 1 s at 11 kg). Update-rate studies should check thrust
   variation and this eigenvalue, and should not reuse gains across rates without it.
2. The ensemble MPC's command is not smooth at the 1 mN level at fixed state; iteration
   budgets and horizons should be examined for this, with thrust variation as a metric.
3. MPC's advantage over LQR appeared only in saturated returns after large excursions.
   Horizon studies should include such a case (a pulse beyond authority), not only the
   nominal step.
4. MPPI's offset and low-frequency sensitivity should be measured against the number of
   samples and the sampling standard deviation, which is where they are expected to
   originate.

Not for 3B or 3C but recorded: the offsets are a consequence of excluding integral
action and disturbance estimation from LQR, MPC and MPPI. Removing them needs one of
those, which this phase was not allowed to add.

## 16. Reproduction

    python experiments/evaluate_designs.py config/evaluation/phase3a_canonical.yaml --workers 12
    python experiments/run_experiment.py config/experiments/phase3a/*.yaml --workers 12
    python experiments/phase3a_consistency.py --root . --noise off --out results/phase3a/consistency/new_noise_off.json
    python experiments/phase3a_audit.py
    python experiments/phase3a_analysis.py            # tables, figures, numbers.json
    python -m pytest -m "slow or not slow"

The consistency check against Phase 2A needs a second tree at commit `0d49b3f`
(`git worktree add ../phase2a 0d49b3f`) passed as `--root`. Runs are cached per run in
`cache.jsonl` (not stored in the repository) and resume after an interruption. On a
The experiments used 20.6 core-hours on shared 12-core hosts; most of it is MPPI in the
long runs (B, B3, F).

## 17. Decisions made without guidance

- Maneuver experiments run for 600 s instead of the 300 s of Phase 2A (the ensemble
  designs need 143 to 184 s to settle).
- Disturbances in B and C start at 600 s; B2 covers the sinusoid during the maneuver as
  a secondary study.
- Objective thresholds for outcome level 4 are the benchmark scales of the tuning
  objective (10 mm, 1 mm/s, 5 %); no settling-time limit is part of the level.
- The 10 m and 0.1 m boundedness limits were kept.
- Frequencies were extended to 2 mHz and 0.5 Hz, and B3 (0.1 to 1 mHz, 60 000 s) was
  added to the plan before the runs because the analysis showed that the PID's integral
  action cannot matter above about 0.1 mHz.
- Experiment levels beyond the requested ones: forces of −50, −80, −100, −120, 0 and
  +5 mN; mass 0.5 and 2.0; thrust factors 0.08 to 1.5.
- MPPI seeds: five in A, D, E; three in the grids and long runs; one in B3.
- Trajectories are stored for selected conditions only, thinned by a stride, and are
  not committed to the repository (size); scalar datasets, tables and figures are.
- Runs were distributed over three hosts from an exported tree; the commit is recorded
  through an `EXPORTED_COMMIT` file.
- The regenerated Phase 2A evaluation is the canonical dataset; the original is kept.
- The exploratory run X1 was added and is labelled as such.
- Bibliography: the eight entries previously marked unverified were checked against
  publisher or library records and corrected or annotated in `docs/references.bib`
  (one location, Bryson's rule in Bryson and Ho, could not be confirmed and is marked;
  Routh–Hurwitz is cited from Franklin et al. instead of Åström and Murray, where it
  appears only as an exercise).
