# Results of the corrected integrated study (Recovery 3A, 3B, 3C)

What the eight frozen controller designs of the integrated CubeSat model did in the
corrected experiments, and why, as far as that was established. The model is the 6U
CubeSat with four reaction wheels (attitude) and one unidirectional thruster
(translation along the body thrust axis); see `docs/integrated_model.md`. The
controllers are described in `docs/integrated_controllers.md`, the tuning in
`docs/integrated_tuning.md`, the experiment definitions in
`docs/recovery_methodology.md`, the requirements and outcome classes in
`docs/requirements.md`.

**Every result in this document is a numerical simulation result.** No hardware,
hardware-in-the-loop or flight data exist in this project. The constant −10 mN axial
force of the benchmark is a hypothetical bias chosen to make the regulation problem
non-trivial for a thruster that can only push one way; it is not an estimate of an
orbital disturbance. Nothing here shows six-degree-of-freedom controllability or flight
readiness.

**Scope of the statements about braking and lateral velocity.** All controllers hold one
prescribed attitude reference, and none plans a reorientation. Braking by turning the
thrust axis around and removal of lateral velocity by re-pointing are possible for this
spacecraft in principle, but were not implemented or simulated
(`docs/integrated_model.md`, Section 4). Statements below such as "the only brake"
therefore describe the prescribed task and the implemented controllers, not the
spacecraft.

Evidence labels, as in the other project documents: **[A]** assumption; **[V]** verified
numerically by a test or an analysis script; **[E]** result of a numerical experiment;
**[P]** taken from a publication; **[U]** unverified, which here includes explanations
that fit the data but were not tested separately. "By analysis" marks a consequence of
the model equations that was not put into a test.

## 1. Data, checks and conventions

- 21 datasets, 2432 runs, under `results/integrated/phase3a/`, `phase3b/`, `phase3c/`;
  timing benchmark under `results/integrated/phase3c/benchmark/`.
- Audit (`results/integrated/audit.md`, `experiments/integrated_audit.py`): every planned
  run present, 0 failed, 0 non-finite, 0 runs outside the actuator limits, total angular
  momentum conserved to 4 × 10⁻¹⁵ N·m·s in the runs without external torque, each design
  identical to the one selected by its search report, tuning and test ensembles
  disjoint **[V]**. The audit checks bookkeeping; it does not validate the model.
- Tables: `results/integrated/report/tables/` (long format) and
  `results/integrated/report/pivots.md` (one row per level, one column per design; the
  layout quoted here). Figures: `results/integrated/report/figures/`, listed in
  `results/integrated/report/report.md`.
- Outcome of a run, from worst to best: **X** invalid (non-finite or a hard limit
  violated), **U** valid but not bounded, **b** bounded but not settled, **S** settled,
  **M** settled and all classification objectives met (10 mm and 30 arcsec steady-state
  RMS, 5 % overshoot, 1 mm/s lateral speed, among others; `docs/requirements.md`). In the
  level tables a cell shows the worst outcome of its runs and the median of the metric.
- "nom" and "ens" are the designs tuned on the nominal maneuver and on the tuning
  ensemble. PID and LQR runs are deterministic; MPPI runs were repeated with two
  controller seeds; noise experiments used three noise realizations.
- "LQR" is Albert's feedback-linearizing attitude law with LQR-designed gains plus a
  discrete axial LQR; it is not ordinary linear state feedback. "PID" has integral action
  in both loops.

### Frozen designs

| design | search report | settings SHA-256 (first 16) |
|---|---|---|
| PID nominal | `nominal` | `6c51deb05241adf9` |
| LQR nominal | `nominal` | `510e7232fb329a56` |
| MPC nominal | `nominal_r2` | `f2b4217b97c2489a` |
| MPPI nominal | `nominal_r2` | `bafe2983622fd0f1` |
| PID ensemble | `ensemble` | `53338b562e556b28` |
| LQR ensemble | `ensemble` | `d349db1664e232d0` |
| MPC ensemble | `ensemble_r2` | `693ccd6a5c6b599c` |
| MPPI ensemble | `ensemble_r2` | `4ef21f189c901d2a` |

## 2. Tuning results

Source: `results/integrated/tuning/summary.md`. J is the aggregated objective
(0.7 mean + 0.3 CVaR of the worst 20 %); lower is better. **[E]**

| design | validation J | settled (validation) | regulation J | settled | candidates | worker time [h] |
|---|---|---|---|---|---|---|
| PID nominal | 2.80 | 1/1 | 0.12 | 1/1 | 3601 | 0.19 |
| LQR nominal | 4.19 | 1/1 | 1.47 | 1/1 | 3600 | 0.17 |
| MPC nominal | 5.20 | 1/1 | 1.30 | 1/1 | 363 | 1.56 |
| MPPI nominal | 10.44 | 1/1 | 2.28 | 1/1 | 361 | 8.59 |
| PID ensemble | 7.52 | 16/16 | 1.70 | 4/4 | 3601 | 0.88 |
| LQR ensemble | 9.80 | 11/16 | 5.13 | 3/4 | 3600 | 0.92 |
| MPC ensemble | 11.91 | 16/16 | 2.40 | 4/4 | 227 | 3.58 |
| MPPI ensemble | 24.57 | 1/16 | 9.68 | 2/4 | 177 | 18.73 |

- The ranking PID < LQR < MPC < MPPI holds for both the nominal and the ensemble
  designs. It is a ranking of these tuned designs under this objective and these search
  budgets, not of the methods in general: the PID and LQR searches evaluated ten to
  twenty times more candidates than the MPC and MPPI searches, at a fraction of the
  compute.
- MPC and MPPI needed a second search round. Round 1 selected an MPC with validation
  J = 7.87 (nominal) and 17.11 with 0/16 settled (ensemble), and an MPPI with 24.31 and
  0/1 settled (nominal) and 32.80 with 0/16 settled (ensemble). Round 2 narrowed the
  ranges around what round 1 found. Both rounds are kept in the search reports.
- The MPPI search was restricted to a 10 s horizon, 1024 samples and 8 rounds because of
  compute; both selected MPPI designs sit at those values. The ensemble MPPI settles 1 of
  16 validation scenarios. This is an unsuccessful tuning outcome and is carried through
  the experiments as it is.
- The ensemble LQR settles 11 of 16 validation scenarios; the ones it misses carry a
  constant torque or a larger force, where a law without integral action leaves an
  offset (Section 4).

## 3. Nominal maneuvers

### 3.1 Combined maneuver (20 deg slew, 1 m step, −10 mN force)

Source: `tables/nominal_combined.md`, 300 s runs; Figure 1. **[E]**

| design | outcome | settling [s] | pos. RMS [mm] | att. RMS [arcsec] | peak rate [deg/s] | lateral speed [mm/s] | peak h/h_max |
|---|---|---|---|---|---|---|---|
| PID nom | objectives met | 141 | 2.5 | 0.012 | 0.447 | 0.137 | 0.161 |
| PID ens | bounded | – | 39.5 | ≈ 0 | 0.346 | 0.598 | 0.157 |
| LQR nom | settled | 122 | 14.4 | ≈ 0 | 0.425 | 0.135 | 0.159 |
| LQR ens | bounded | – | 24.4 | ≈ 0 | 0.494 | 0.344 | 0.164 |
| MPC nom | settled | 173 | 6.0 | 19.7 | 0.517 | 1.41 | 0.165 |
| MPC ens | settled | 190 | 11.8 | 8.5 | 0.529 | 3.12 | 0.166 |
| MPPI nom | settled | 179 | 18.6 | 10.0 | 0.509 | 5.71 | 0.163 |
| MPPI ens | settled | 174 | 14.9 | 8.4 | 0.505 | 6.23 | 0.162 |

With 600 s the ensemble PID meets the objectives (settling 302 s, 3.6 mm) and the
ensemble LQR settles (313 s, 18.1 mm): at 300 s they had not finished, they had not
failed. The other rows barely change.

What the table shows:

- **Only the nominal PID meets every objective at 300 s.** It is the only design that
  removes the position offset within the run and keeps the lateral speed low.
- **LQR, MPC and MPPI leave a steady position offset** of 6 to 19 mm. None of them has
  axial integral action; the offset balances the constant force (Section 4.1). The LQR
  offset of 14.4 mm exceeds the 10 mm objective, so the LQR settles (inside the 5 %
  band) without meeting the objectives.
- **MPC and MPPI leave attitude error of 8 to 20 arcsec and lateral speed of 1.4 to
  6.2 mm/s.** PID and LQR converge to numerically zero attitude error. The lateral speed
  is produced by thrusting before the thrust axis is aligned; PID and LQR gate the
  thruster on the pointing error (0.5 and 0.9 deg nominal, 1.5 and 1.4 deg ensemble) and
  stay below 0.6 mm/s. The
  optimizing controllers trade alignment against progress through their cost and thrust
  earlier. MPPI exceeds the 1 mm/s objective by a factor of about six. No controller
  removes the lateral velocity afterwards: that would need a deliberate re-pointing of
  the thrust axis, which is outside the prescribed task (`docs/integrated_model.md`,
  Section 4.4).
- **MPC and MPPI exceed the 0.5 deg/s slew limit slightly** (0.505 to 0.529 deg/s). The
  limit is a soft penalty for them and a command limit for PID and LQR.
- Wheel momentum stays below 17 % of the limit for every design; the thruster impulse is
  set by the constant force (3 N·s per 300 s) and is the same for all.

Push-back: while the spacecraft slews with the thruster off, the constant force moves it
backwards by F_d t²/(2m). For the nominal PID the first thrust is at 45 s and the
position is −0.92 m, exactly the formula; the lowest point is −1.02 m
(`results/integrated/analysis/checks.md`) **[V]**. The 1 m step is therefore closer to a
2 m maneuver for every design, and the peak axial error is 1.4 to 2.4 m.

### 3.2 Attitude-only and translation-only cases

Sources: `tables/nominal_attitude.md`, `tables/nominal_translation.md`. **[E]**

- Attitude-only (20 deg slew, no step, force present): all designs settle within 600 s;
  at 300 s the ensemble PID is still converging and one of the two nominal-MPPI seeds has
  not settled. No design can be classed "objectives met" here: overshoot is defined as a
  fraction of the step, the step is zero, the metric is undefined. This is an artifact of
  the classification, not a failure of the designs.
- Translation-only (1 m step, no slew): the nominal PID meets the objectives (141 s);
  PID ens, LQR and MPC settle. **Both MPPI designs overshoot by about 120 % of the step**
  and the nominal MPPI does not settle (20 mm offset). The cause is visible in the data:
  MPPI thrusts at 0.1 N for the first 7.5 s and reaches 60 mm/s with 0.77 m to go, while
  the only braking available at the fixed attitude reference is the −10 mN force,
  0.91 mm/s². The stopping distance
  v²/(2a) = 1.98 m exceeds the remaining distance by 1.21 m, which is the overshoot
  (by analysis). The other designs stay below 36 mm/s. That the 10 s horizon is too short to
  see the braking distance is the likely reason **[U]**.

### 3.3 Off-axis case (45 deg slew)

Source: `tables/nominal_off_axis.md`, 600 s and 1200 s runs. **[E]**

A 45 deg slew at 0.45 deg/s takes about 100 s, during which the force pushes the
spacecraft back about 4.6 m (nominal PID: first thrust at 100.5 s at −4.59 m, as
predicted **[V]**). All designs then approach fast and overshoot by 2 to 8 m (200 to
825 % of the step), because, at the fixed attitude reference, braking authority is only
the 10 mN force. At 600 s the
nominal PID is bounded and the ensemble PID is not bounded; at 1200 s both have settled
(1160 s and 629 s). LQR, MPC and MPPI settle within 600 s. MPPI ends with 13 mm/s
lateral speed.

The maneuver is feasible but none of the designs handles it well; they were tuned for
slews up to 30 deg. The overshoot is a property of the prescribed task (fixed attitude
reference, hence no braking thrust) combined with controllers that do not plan the
approach over the full braking distance.

## 4. Recovery 3A: disturbances and plant variations

### 4.1 Constant axial force

Source: `pivots.md`, A1; Figure 2 left. Steady-state position error RMS in mm. **[E]**

| force [mN] | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| −40 | S 15.8 | b 68.4 | b 60.3 | b 75.7 | b 47.7 | b 47.8 | b 50.1 | b 31.0 |
| −30 | M 9.49 | b 39.8 | b 44.7 | b 56.0 | b 34.6 | b 33.5 | b 36.1 | b 27.5 |
| −20 | M 3.51 | S 22.2 | b 29.6 | b 37.1 | S 19.9 | b 20.8 | b 30.5 | b 24.1 |
| −15 | M 1.26 | S 14.7 | b 22.2 | b 27.8 | S 13.2 | S 15.9 | b 25.4 | b 20.2 |
| −10 (nominal) | M 2.06 | M 8.01 | S 14.7 | S 18.6 | S 5.68 | S 11.2 | S 18.5 | S 14.9 |
| −5 | S 4.37 | M 1.87 | S 5.90 | M 9.26 | S 4.77 | S 6.10 | S 9.98 | S 8.22 |
| −2 | U 793 | S 34.1 | U 965 | S 40.8 | S 2.63 | S 2.58 | S 3.91 | S 3.51 |
| 0 | U | U | U | U | U | U | U | U |

- **Larger force.** For the designs without axial integral action the offset is
  proportional to the force: the nominal LQR gives 14.7, 29.6, 44.7, 60.3 mm at 10, 20,
  30, 40 mN, i.e. 1.47 mm/mN. A proportional law needs a position error to command the
  thrust that balances the force (by analysis); the measured slope is the inverse of the
  effective position gain. Beyond about 15 mN these designs leave the 5 % band and are
  only bounded. The nominal PID removes the offset and meets the objectives from −15 to
  −30 mN; at −40 mN it settles with 15.8 mm still decaying. The ensemble PID has a much
  smaller integral gain and has not converged within the run at −30 and −40 mN.
- **Smaller force.** At the fixed attitude reference the force is the only brake. At −5 mN the nominal PID and LQR
  overshoot by 65 to 68 %; at −2 mN they overshoot by more than 200 % and do not return
  within the run; at 0 mN no design can stop and all eight are not bounded (overshoot
  600 to 940 %). The ensemble designs and the optimizing controllers approach more
  slowly and still settle at −2 mN, with 43 to 106 % overshoot. **A nominal design tuned
  at −10 mN relies on that braking force being there.**
- The 0 mN column is a limit of the prescribed task, not of the tuning: with the thrust
  axis held on the positioning axis and no opposing force, any forward velocity is
  permanent **[V]**. It is not a limit of the spacecraft. Stopping would need a braking
  burn after a 180° slew, which takes at least 360 s at the 0.5 deg/s limit (by
  analysis; `docs/integrated_model.md`, Section 4.4). No controller here generates such
  a maneuver, and none was simulated.

### 4.2 Constant body torque

Source: `pivots.md`, A2 (600 s) and F (3000 s); Figure 2 right. Steady-state attitude
error RMS in arcsec. **[E]**

| torque [µN·m] | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens | peak h/h_max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | M ≈0 | M ≈0 | S ≈0 | S ≈0 | S 19.2 | S 8.25 | S 10.8 | S 8.27 | 0.16 |
| 1 | M ≈0 | M ≈0 | S 31.4 | S 3.82 | S 17.6 | S 11.5 | b 118 | b 141 | 0.16 |
| 2 | M ≈0 | M ≈0 | b 62.7 | S 7.64 | S 21.8 | S 24.9 | b 240 | b 284 | 0.18 |
| 5 | M ≈0 | M ≈0 | b 157 | S 19.1 | b 52.1 | b 67.4 | b 606 | U 721 | 0.27 |
| 10 | M ≈0 | M ≈0 | b 314 | S 38.2 | b 110 | b 144 | U 1220 | U 1470 | 0.42 |
| 20 | M ≈0 | M ≈0 | b 627 | b 76.4 | b 225 | b 289 | U 2500 | U 3150 | 0.72 |
| 50 | U | U | U | U | U | U | U | U | 1.0 |

- **Integral action decides this experiment.** The PID designs hold the attitude to
  numerically zero up to 20 µN·m. Every other design has an attitude offset proportional
  to the torque: 31.4 arcsec per µN·m for the nominal LQR, 3.8 for the ensemble LQR
  (higher gains), about 11 to 14 for the MPCs above 2 µN·m, and 118 to 141 for the MPPIs.
  A steady offset proportional to a constant torque is what a loop without integral
  action must show (by analysis); the coefficient is the inverse of the effective attitude
  stiffness, so **the MPPI designs have by far the softest effective attitude loop**, the
  nominal LQR the next softest **[E]**.
- For the MPPI designs 1 µN·m, which is inside the tuning range of the ensemble, is
  enough to exceed the 30 arcsec objective by a factor of four. This is the main reason
  the ensemble MPPI settles so few ensemble scenarios (Section 2, Section 5.3) **[U]**.
- For MPC and MPPI the position error grows with the torque as well (MPC nom 6 → 81 mm,
  MPPI nom 18 → 423 mm from 0 to 20 µN·m): the pointing offset misdirects the thrust and
  the internal model, which does not know the torque, predicts wrongly. PID and LQR
  position errors do not change **[E]**.
- **Momentum.** The wheels absorb the torque impulse; the peak momentum rises with torque
  and is the same for all designs (last column). Nothing in this spacecraft can unload
  momentum, so any constant torque saturates the wheels eventually (by analysis). At 50 µN·m
  this happens within 600 s and every design loses attitude. In the 3000 s runs,
  2 µN·m is held by the designs that hold it at 600 s, and at 10 µN·m all eight are not
  bounded, with a wheel at its limit for about 1240 s of the run (MPC: about 400 s,
  because it distributes the momentum differently, but it loses attitude as well).
  **The time to saturation, not the controller, bounds the mission duration under a
  constant torque.**

Force and torque together (A3, 90 runs) behave as the two separate experiments combined:
the position columns follow the force and the attitude columns follow the torque; there
is no additional interaction for PID and LQR, and for MPC and MPPI the position error
grows with torque as above **[E]**.

### 4.3 Sinusoidal torque (5 µN·m amplitude)

Source: `pivots.md`, A4. Steady-state attitude error RMS in arcsec. **[E]**

| frequency [Hz] | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| 0.003 | S 37.0 | M 6.31 | b 94.3 | S 12.1 | S 29.3 | S 35.1 | b 266 | b 292 |
| 0.01 | S 59.3 | M 14.8 | b 107 | S 12.7 | b 48.2 | b 49.0 | b 331 | b 363 |
| 0.03 | b 80.3 | M 25.6 | b 109 | S 13.9 | S 32.8 | S 28.3 | b 140 | b 143 |
| 0.1 | M 29.2 | M 15.8 | S 29.7 | S 12.8 | S 22.3 | S 12.0 | S 33.4 | S 33.1 |
| 0.3 | M 3.53 | M 3.73 | S 3.42 | S 4.18 | S 20.3 | S 7.89 | S 11.4 | S 9.87 |

The error is largest between 0.003 and 0.03 Hz, near and below the attitude loop
bandwidths, and small at 0.3 Hz, where the inertia filters the torque. The integral
action of the nominal PID no longer cancels the torque at 0.01 to 0.03 Hz (59 to
80 arcsec, compared with zero for a constant torque). The ensemble PID and the ensemble
LQR, which have the stiffer attitude loops, stay below 26 and 14 arcsec; only the
ensemble PID meets the objectives at every frequency. MPPI is again the most sensitive.

### 4.4 Plant variations

Source: `pivots.md`, D (31 conditions, one true-plant parameter changed at a time, the
controller model unchanged); Figure 3. **[E]**

- **Mass (−30 % to +30 %), inertia (×0.7 to ×2), principal-axis rotation (to 40 deg),
  wheel effectiveness (×0.5 to ×1.5): little effect** on any design. The PID designs meet
  the objectives in 26 (nominal) and 28 (ensemble) of the 31 conditions.
- **Thrust effectiveness.** At ×0.5 every design is only bounded: a 0.1 N thruster
  delivering 50 mN still exceeds the 10 mN force, but the offset of the laws without
  integral action doubles (LQR nom 29.4 mm, exactly 14.7/0.5 (by analysis)) and the PID
  integrators have not converged within the run. Higher effectiveness helps everyone.
- **Inertia ×0.5 breaks the MPC designs**: the nominal MPC reaches a peak rate of
  5.63 deg/s (limit 0.5) and ends at 1760 arcsec, bounded but far from settled; the
  ensemble MPC reaches 0.97 deg/s and 171 arcsec. With half the inertia the planned wheel
  torques produce twice the acceleration. The MPC peak rate also rises with higher wheel
  effectiveness (0.71 deg/s at ×1.5) and with principal-axis rotation (0.66 deg/s at
  20 deg). The MPC is the design that depends most on its attitude model **[E]**; PID,
  LQR and MPPI are unaffected by inertia ×0.5.
- **Thrust-line offset** (the thrust axis misses the center of mass by 0.5, 2, 5 mm,
  giving a torque proportional to thrust that the controllers do not model): this is a
  constant torque while thrusting (10 mN × 2 mm = 20 µN·m) and behaves as in Section 4.2.
  PID designs are unaffected (at most 0.17 arcsec). LQR nom is bounded with 115, 459,
  1150 arcsec; LQR ens 14, 56, 140; MPC 59 to 550; **both MPPI designs are not bounded at
  2 and 5 mm**.
- Wheel effectiveness ×0.25: the ensemble MPPI is not bounded; everything else settles.

## 5. Recovery 3B: noise, generalization, test ensemble

### 5.1 Sensor noise, one sensor at a time

Source: `pivots.md`, G (690 runs, medians of three realizations); Figure 4. **[E]**

- **Attitude noise.** The steady-state attitude error is proportional to the noise
  standard deviation: 0.46× for PID nom, 0.54× for PID ens, 0.36× for LQR nom, 0.67× for
  LQR ens, and about 0.2× for the MPPI designs at 300 arcsec. At 300 arcsec no design
  settles and the nominal MPC is not bounded.
- **Rate noise.** Also proportional: 5400 to 6100 arcsec per deg/s for PID and LQR nom,
  3900 for LQR ens. At 0.03 deg/s both MPPI designs are not bounded.
- **The softest loop is the least sensitive to attitude noise and the most sensitive to
  torque.** MPPI passes the least attitude noise to the attitude and has the largest
  torque offset; the ensemble LQR is the reverse. This is the ordinary trade between
  disturbance rejection and noise transmission (by analysis), visible across designs **[E]**.
- **Position noise up to 20 mm has little effect** on PID, LQR and MPC ens. The nominal
  MPC stops settling at 10 mm.
- **Velocity noise is the critical translational measurement.** At 1 mm/s the nominal
  MPC is not bounded (103 mm, 348 arcsec) and the ensemble PID no longer settles; at
  2 mm/s only bounded outcomes remain and the nominal MPC is at 570 mm. The derivative
  and velocity gains are large because the plant is a slow double integrator.
- A side effect: moderate velocity noise *reduces* the steady offset of the LQR designs
  (LQR nom 14.7 → 4.0 mm at 1 mm/s; LQR ens meets the objectives there). The thrust
  cannot go below zero, so zero-mean noise on the command is rectified into extra mean
  thrust **[U]**. This is not a benefit to rely on.

Combined noise (H; all four sensors at a multiple of the tuning maximum): at 1× the PID
and LQR designs are unaffected in outcome (15 to 17 arcsec) and the nominal MPC is
bounded at 61 arcsec; at 2× the nominal MPC is not bounded and at 4× neither MPC is. PID
and LQR degrade gradually (63 to 70 arcsec at 4×, bounded) **[E]**.

### 5.2 Other maneuvers

Source: `pivots.md`, J (600 s runs); Figure 5. **[E]**

- **Slew angle.** Up to 20 deg all designs behave as in the nominal case. At 45 deg the
  push-back during the slew produces overshoot of 190 to 806 %; LQR, MPC and MPPI settle
  within 600 s, the nominal PID is bounded and the ensemble PID is not bounded at 600 s
  (they settle later, Section 3.3). **At 90 and 150 deg no design is bounded within
  600 s**: the slew takes 200 to 330 s, the push-back is tens of meters. These cases
  need a different strategy (for example slewing before the force matters, or a longer
  run); they are outside the tuned range of 0 to 30 deg.
- **Displacement.** 0.1 to 0.5 m: as nominal. At 2 and 4 m the nominal designs overshoot
  by 53 to 214 % (MPC nom the most) and the nominal PID is only bounded at 4 m; **the
  ensemble designs overshoot far less** (PID ens 0.06 % and 17 %, LQR ens 0 % and 43 %).
  The ensemble contained steps to 2 m; the nominal designs learned the approach speed for
  1 m only.
- **Initial body rate** up to four times nominal (1.1 deg/s): all settle. At eight times
  (2.15 deg/s) **both MPPI designs are not bounded**; the others are unaffected.
- **Initial wheel momentum** up to 0.96 h_max peak: no design is disturbed, apart from
  one nominal-MPPI seed that is bounded rather than settled at the highest level.
- **Lateral speed grows with slew angle and step for MPPI** (13 mm/s at 45 deg, 11 mm/s
  at 4 m) and for the ensemble MPC (4 to 5 mm/s); PID and LQR stay below 0.7 mm/s.

### 5.3 Test ensemble

Source: `tables/test_ensemble.md`. 32 scenarios drawn from the same distribution as the
tuning ensemble but not used in tuning (force, torque, mass, inertia, effectiveness,
noise, initial condition all varied together). **[E]**

| design | settled [%] | objectives met [%] | settling median [s] | pos. RMS median / max [mm] | att. RMS median / max [arcsec] | overshoot max [%] | lateral speed median [mm/s] |
|---|---|---|---|---|---|---|---|
| PID nom | 100 | 38 | 193 | 5.05 / 12.4 | 9.64 / 14.8 | 254 | 0.12 |
| PID ens | 100 | 53 | 284 | 6.83 / 17.0 | 9.52 / 14.2 | 0.99 | 0.56 |
| LQR nom | 69 | 0 | 248 | 13.2 / 21.4 | 31.7 / 93.5 | 270 | 0.21 |
| LQR ens | 66 | 9 | 254 | 17.7 / 27.7 | 10.2 / 16.9 | 13 | 0.33 |
| MPC nom | 84 | 0 | 248 | 8.42 / 33.2 | 28.8 / 140 | 419 | 1.11 |
| MPC ens | 100 | 0 | 177 | 10.4 / 17.1 | 21.4 / 43.4 | 31 | 2.86 |
| MPPI nom | 11 | 0 | 203 | 16.2 / 33.1 | 123 / 347 | 247 | 4.70 |
| MPPI ens | 12 | 0 | 280 | 12.5 / 32.1 | 147 / 404 | 245 | 5.09 |

- **Both PID designs settle every test scenario; the ensemble MPC does too.** Ensemble
  tuning raised the MPC from 84 % to 100 % settled, and removed the large overshoots of
  the nominal designs (PID 254 % → 1 %, LQR 270 % → 13 %, MPC 419 % → 31 %), at the price
  of slower settling for PID.
- **Ensemble tuning did not help LQR or MPPI settle more scenarios** (69 → 66 %,
  11 → 12 %). For LQR it lowered the attitude error (31.7 → 10.2 arcsec median) and
  raised the position offset; without integral action it cannot do both under a constant
  force and torque. For MPPI the attitude error under the ensemble torques stays above
  100 arcsec in the median for both designs.
- **No MPC or MPPI design meets all objectives in any test scenario**; the lateral-speed
  objective (1 mm/s) alone excludes most of their runs.
- Long regulation test (L2, four scenarios, 3000 s): PID and MPC designs settle 4/4, LQR
  3/4, MPPI nom 1/4, MPPI ens 2/4. No design loses boundedness over 3000 s in these
  scenarios.

## 6. Recovery 3C: computation

### 6.1 Update latency

Source: `tables/timing.md`, `tables/timing_variants.md`,
`results/integrated/phase3c/benchmark/`; Figure 6. 399 timed updates per design on the
nominal maneuver, after JIT compilation. **[E]**

| design | median [ms] | p99 [ms] | max [ms] | p99 / T_c | first call incl. JIT [s] |
|---|---|---|---|---|---|
| PID nom | 0.128 | 0.253 | 2.02 | 0.0005 | 0.14 |
| LQR nom | 0.123 | 0.324 | 0.94 | 0.0006 | 0.18 |
| MPC nom | 11.4 | 23.3 | 37.7 | 0.047 | 6.46 |
| MPPI nom | 90.9 | 119 | 122 | 0.24 | 1.68 |
| PID ens | 0.109 | 0.211 | 0.89 | 0.0004 | 0.11 |
| LQR ens | 0.127 | 0.306 | 0.93 | 0.0006 | 0.16 |
| MPC ens | 12.6 | 41.4 | 49.1 | 0.083 | 6.08 |
| MPPI ens | 93.1 | 124 | 133 | 0.25 | 1.92 |

- On this host, no timed update of any design exceeded the 0.5 s update interval.
  MPC costs about 100 times a PID or LQR update, MPPI about 700 times.
- Scaling: MPC latency is close to linear in the horizon (7.6, 11.8, 22, 42, 61 ms at
  5, 10, 20, 40, 60 s) and sub-linear in the iteration limit (1.5, 2.8, 5.4, 12.4 ms at
  1, 5, 20, 50). MPPI latency is linear in samples (2.9, 8.2, 34, 70 ms at 32, 128, 512,
  1024), in rounds (8.8, 34, 72, 137 ms at 1, 4, 8, 16) and in horizon (38, 67, 124,
  243 ms at 5, 10, 20, 40 s).
- **Limits of these numbers.** They are empirical timings on one shared compute
  host (CPU reported as AMD EPYC-Milan, 12 logical CPUs, Linux, Python 3.12.3, JAX
  0.11.2, CPU only, default threading), with another user's job occupying about one core
  during the measurement (load 1.5 at the start). They are not worst-case execution
  times and give no real-time guarantee. They say nothing about a flight processor, which
  would be much slower and would not run this software stack. They must
  not be compared with the latencies of the translational-only study, which were measured
  on a different host.

### 6.2 Update interval

Source: `pivots.md`, O (nominal maneuver without noise; a second scenario with noise is
in the table). Steady-state position error RMS in mm. **[E]**

| interval [s] | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| 0.1 | M 1.22 | M 7.96 | M 3.01 | M 4.54 | S 2.47 | S 3.04 | S 17.8 | S 14.3 |
| 0.25 | M 1.39 | M 7.99 | M 7.34 | M 9.67 | S 3.00 | S 5.98 | S 17.7 | S 14.1 |
| 0.5 (design) | M 2.06 | M 8.01 | S 14.7 | S 18.6 | S 5.68 | S 11.2 | S 18.3 | S 14.7 |
| 1 | M 3.52 | M 6.84 | b 29.6 | b 36.8 | S 13.4 | b 24.1 | S 20.5 | S 17.0 |
| 2 | S 3.26 | U | b 60.0 | U | b 32.1 | b 50.6 | b 19.0 | U |
| 5 | U | U | U | U | b 88.8 | U | U | U |

The gains were not retuned for the other intervals; only the interval changed.

- The linear sampled-data analysis of the PID and LQR loops
  (`results/integrated/analysis/analysis.md`) gives the largest stable interval of each
  loop **[V]**: nominal PID 3.44 s (attitude) and 1.80 s (axial); ensemble PID 1.55 s and
  0.92 s; nominal LQR 4.45 s and 0.99 s; ensemble LQR 1.57 s and 1.00 s. The simulations
  agree **[V]**: the ensemble PID and ensemble LQR lose attitude at 2 s (beyond 1.55 and
  1.57 s) and the nominal ones do not until 5 s (beyond 3.44 and 4.45 s).
- Beyond the *axial* limit the loop does not diverge, because the thrust is clipped to
  [0, F_max]: the nominal PID at 2 s shows a bounded limit cycle with the thrust
  switching between 0 and 22 mN, off 37 % of the time, and 1.3 mm peak-to-peak position
  ripple, and is still classed as settled; the ensemble PID at 1 s shows the same with
  5.2 mm ripple (`results/integrated/analysis/checks.md`) **[V]**. The linear analysis
  predicts the onset; the saturation determines what happens after it.
- **The 2 Hz update rate is adequate for these designs but not generous for the ensemble
  designs**: their axial margins end at 0.92 and 1.00 s, a factor of two above the design
  interval.
- **The LQR position offset is proportional to the update interval** (3.0, 7.3, 14.7,
  29.6, 60.0 mm at 0.1 to 2 s, about 29.5 mm per second of interval) and the LQR designs
  meet the objectives at 0.1 and 0.25 s. The axial LQR gain is redesigned for each
  interval from the same weights; why the resulting static gain scales this way was not
  analysed **[U]**. The MPC offset also shrinks at shorter intervals.
- The MPC designs degrade gradually and remain bounded at 2 s; the nominal MPC is the
  only design still bounded at 5 s.

### 6.3 MPC horizon and iterations

Source: `pivots.md`, P and Q. Steady-state position error RMS in mm, nominal maneuver
without noise. **[E]**

| horizon [s] | MPC nom | MPC ens | | iterations | MPC nom | MPC ens |
|---|---|---|---|---|---|---|
| 5 | S 15.6 | S 19.8 | | 1 | U 181 | U 131 |
| 10 (design) | S 5.68 | S 11.2 | | 2 | U 592 | b 86.2 |
| 20 | S 14.4 | S 11.2 | | 5 | b 58.1 | b 26.5 |
| 30 | b 20.9 | S 15.4 | | 10 | S 14.4 | S 16.9 |
| 40 | b 28.9 | b 20.1 | | 20 | S 8.44 | S 11.6 |
| 60 | b 49.8 | b 31.8 | | 50 | S 6.15 | S 11.3 |

- **A longer horizon made the MPC worse, not better**, with everything else fixed: the
  offset grows from 6 mm at 10 s to 50 mm at 60 s and the runs stop settling at 30 to
  40 s. The iteration limit, the cost weights and the terminal weights were tuned for
  10 s; a longer horizon gives the optimizer a harder problem under the same iteration
  limit and changes the balance between stage and terminal cost **[U]**. The experiment
  does not show that long horizons are bad for this problem; it shows that the horizon
  cannot be changed without retuning. A short 5 s horizon settles, more slowly.
- **Ten iterations are needed to settle; more improve the offset slowly.** With one or
  two iterations the MPC is not bounded. The frozen designs use an iteration limit of 40
  (50 on the first update) and cost about 11 to 13 ms per update; 10 iterations cost 3.4 ms.
- With sensor noise the nominal MPC is only bounded at most levels of both experiments,
  including the design values (attitude error 47 to 70 arcsec), in line with Section 5.1.

### 6.4 MPPI samples, rounds and horizon

Source: `pivots.md`, R, S and T. Nominal maneuver without noise. **[E]**

| samples | pos. [mm] nom / ens | att. [arcsec] nom / ens | | rounds | pos. [mm] nom / ens | att. [arcsec] nom / ens |
|---|---|---|---|---|---|---|
| 32 | b 20.8 / S 14.1 | 35.9 / 32.3 | | 1 | b 46.1 / b 26.2 | 30.2 / 98.7 |
| 64 | b 19.6 / S 16.7 | 18.7 / 22.0 | | 2 | b 38.3 / b 26.7 | 27.7 / 30.6 |
| 128 | S 20.4 / S 16.5 | 15.9 / 14.7 | | 4 | b 21.7 / S 17.8 | 12.9 / 11.1 |
| 256 | S 19.3 / S 15.0 | 14.3 / 13.6 | | 8 (design) | S 18.7 / S 15.1 | 10.8 / 9.28 |
| 512 | S 18.7 / S 15.0 | 13.0 / 11.8 | | 16 | S 16.1 / S 12.9 | 6.86 / 4.97 |
| 1024 (design) | S 18.7 / S 15.1 | 10.8 / 9.28 | | | | |

| horizon [s] | pos. [mm] nom / ens | att. [arcsec] nom / ens |
|---|---|---|
| 5 | S 13.7 / S 10.9 | 2.81 / 2.50 |
| 10 (design) | S 18.7 / S 15.1 | 10.8 / 9.28 |
| 20 | b 40.9 / b 32.3 | 69.4 / 54.3 |
| 30 | b 76.8 / b 57.9 | 220 / 185 |
| 40 | U 140 / U 110 | 362 / 289 |

- **Samples matter little for the position error and moderately for the attitude
  error**: from 32 to 1024 samples the position offset stays at 15 to 21 mm while the
  attitude error falls from about 34 to 10 arcsec. 128 to 256 samples reach the outcome
  of 1024 at an eighth to a quarter of the latency (8 to 18 ms instead of 70 ms).
- **Rounds matter more than samples**: one or two annealing rounds do not settle; the
  error still falls from 8 to 16 rounds (attitude 10.8 → 6.9 arcsec nominal), at twice
  the latency. The search was capped at 8 rounds for compute reasons, so the frozen MPPI
  designs are not at the end of this trend.
- **A longer horizon degrades MPPI quickly** and at 40 s every run is not bounded (12 of
  the 60 runs of this experiment). With two control knots and a fixed number of samples,
  a longer horizon spreads the same parameters over a longer trajectory **[U]**. A 5 s
  horizon gives the smallest errors in this scenario (2.8 arcsec, 13.7 mm) at about half
  the latency; it was not a candidate value in the search, and its behaviour in other
  scenarios was not tested **[U]**.
- **The lateral speed of MPPI (5 to 7 mm/s) does not respond to any of the three budget
  settings.** It is a property of the tuned cost, not of insufficient computation
  **[E]**.

## 7. Comparison by cause

| Property | PID | LQR (FL attitude + axial LQR) | MPC | MPPI |
|---|---|---|---|---|
| Axial integral action | yes | no | no | no |
| Attitude integral action | yes | no | no | no |
| Offset under constant force | removed (slowly for ens) | 1.5 to 1.9 mm/mN | 0.6 to 1.1 mm/mN | 1.5 to 1.9 mm/mN |
| Offset under constant torque | none | 31 (nom), 3.8 (ens) arcsec/µN·m | 11 to 14 | 118 to 141 |
| Thruster gating on pointing error | hard gate | hard gate | through the cost | through the cost |
| Lateral speed, nominal | 0.1 to 0.6 mm/s | 0.1 to 0.3 | 1.4 to 3.1 | 5.7 to 6.2 |
| Slew-rate limit | command limit | command limit | soft penalty | soft penalty |
| Dependence on the model | low | low (inertia used for cancellation; ±30 % checked) | high (inertia ×0.5 breaks it) | moderate |
| Most damaging measurement noise | velocity ≥ 2 mm/s | velocity ≥ 2 mm/s | velocity ≥ 1 mm/s, attitude | rate ≥ 0.03 deg/s |
| Update latency (this host) | 0.1 ms | 0.1 ms | 11 to 13 ms | 91 to 93 ms |
| Test ensemble settled (nom / ens) | 100 % / 100 % | 69 % / 66 % | 84 % / 100 % | 11 % / 12 % |

The offsets per mN in the third row are the nominal-force values of Section 4.1 divided
by 10 mN; for MPC and MPPI the relation to force is roughly but not exactly linear.

The differences between the designs in these experiments are explained mostly by three
structural facts, not by the sophistication of the method:

1. **Integral action.** Constant force and constant torque are the dominant
   uncertainties of this benchmark, and only the PID has integrators for them. The LQR,
   MPC and MPPI as implemented regulate with a nominal model that contains the nominal
   force but no torque and no estimate of either; they are disturbance-blind by the rules
   of the study. An MPC or LQR with a disturbance estimate or integral state would not
   have this handicap; that was not built or tested.
2. **The thruster gate.** PID and LQR do not thrust until the axis is aligned; MPC and
   MPPI may, and pay in lateral velocity that they do not remove afterwards.
3. **Effective loop stiffness chosen by the tuning.** It sets the torque offset and the
   noise transmission in opposite directions, and it sets how far the update interval
   can be stretched.

Ensemble tuning bought robustness to larger steps and to the test ensemble (no large
overshoot, MPC 100 % settled) and cost nominal speed (PID 141 s → 302 s). It did not fix
what the controller structure cannot do (LQR and MPPI offsets).

## 8. Unsuccessful and unfavourable outcomes

All of these are in the datasets and are not excluded from any table.

1. The ensemble MPPI settles 1 of 16 validation scenarios and 12 % of the test ensemble;
   the nominal MPPI 11 % of the test ensemble. MPPI tuning under the available compute
   did not produce a design that is competitive outside the nominal scenario.
2. No MPC or MPPI design meets all classification objectives in any test-ensemble
   scenario; no LQR design does in the nominal maneuver.
3. First-round MPC and MPPI searches selected designs that did not settle the ensemble
   (0/16); a second round was required.
4. With zero external force no design can complete the maneuver (no braking at the
   fixed attitude reference, and no design re-points to brake); with
   −2 mN the nominal PID and LQR do not return within the run.
5. Slews of 90 and 150 deg are not completed by any design within 600 s; the 45 deg slew
   produces overshoot of 2 to 8 m.
6. A constant torque of 50 µN·m (600 s) or 10 µN·m (3000 s) saturates the wheels and
   every design loses attitude; there is no momentum unloading.
7. MPPI overshoots a pure 1 m translation by 120 % and is not bounded at eight times the
   nominal initial rate, at 2 mm thrust-line offset, or at 0.03 deg/s rate noise.
8. The nominal MPC violates the slew limit by a factor of eleven with half the inertia
   and is not bounded at 1 mm/s velocity noise or at twice the tuning noise.
9. The ensemble PID and LQR lose attitude at a 2 s update interval; every design except
   the nominal MPC is not bounded at 5 s.
10. Longer horizons degrade both MPC and MPPI at fixed budgets.
11. The ensemble PID and LQR have not settled the nominal maneuver at 300 s (they have at
    600 s).

## 9. Limitations and things to know before quoting these results

- **Numerical only**, with one model family. The true plant in every experiment is the
  same rigid-body model as the controller model with changed parameters; unmodelled
  dynamics (flexible modes, slosh, wheel friction and imbalance, thruster transients,
  minimum impulse bit, delays, quantization) are absent.
- **The disturbances are parametric and hypothetical**: constant or sinusoidal force and
  torque, not an orbital environment model. Relative orbital dynamics are not modelled.
- **Fixed attitude reference.** Every controller regulates to one prescribed attitude.
  Braking by reorientation and lateral correction by re-pointing are possible for the
  spacecraft in principle and were neither implemented nor simulated; statements about
  braking and lateral velocity describe the prescribed task
  (`docs/integrated_model.md`, Section 4).
- **Assumptions without a source.** The 0.5 deg/s slew-rate limit is conservative by a
  factor of 6 to 20 against published rates for this size of spacecraft; the push-back
  during slews and the failure of large slews depend on it. The inertia is that of an
  idealized uniform box smaller than the 6U envelope. The thrust is the average of a
  pulsed thruster; with a 5 mN·s minimum impulse bit and one pulse per update the
  smallest non-zero average is 10 mN, so millimetre-level steady-state results are
  results of the averaged model (`docs/literature_review.md`, Sections 4, 5 and 7).
- **Hard limits and soft penalties.** Thrust [0, 0.1 N], wheel torque ±4 mN·m and wheel
  momentum ±15 mN·m·s are enforced by the plant for every controller. The slew-rate limit
  (0.5 deg/s), the momentum warning level and the lateral-speed objective are soft: PID
  and LQR enforce the slew limit on their command, MPC and MPPI penalize it.
- **Classification artifact**: with a zero step the overshoot metric is undefined and
  "objectives met" cannot be reached (attitude-only case, Section 3.2).
- **Run length matters for the class**: several "bounded" outcomes are slow convergence
  (ensemble PID at 300 s, PID under large force), not failure. The tables give the
  duration.
- **Single realizations**: disturbance and plant experiments are one deterministic run
  per level for PID, LQR and MPC and two seeds for MPPI. Differences of a few percent
  between neighbouring levels should not be interpreted.
- **Unequal search effort** between controller families (Section 2), and an MPPI search
  restricted in horizon, samples and rounds.
- **Timing**: one host, shared, empirical; see Section 6.1.
- **Order of execution**: experiments were run in parts on three hosts and assembled
  through a content-keyed run cache (key: settings, scenario and seeds); the final
  datasets were regenerated from the merged cache on one host with no run re-simulated.
  The `wall_s` column of `runs.csv` therefore mixes hosts and load and is not a timing
  result; use the benchmark. The level `4 s` of the update-interval experiment was
  changed to `5 s` before any run because 4 s is incompatible with the 10 s MPC horizon
  grid (`docs/recovery_methodology.md`, Section 6).
- **Trajectories are not in the repository** (`trajectories/` and `cache.jsonl` are
  ignored by git because of their size). The tables can be regenerated from the committed
  `runs.csv`; Figure 1 needs the trajectories, which are recreated by rerunning the A0
  experiments.

## 10. Reproduction

```
python experiments/run_experiment.py config/integrated/experiments/<name>.yaml --no-figures   # one dataset
python experiments/integrated_benchmark.py                                             # timing
python experiments/integrated_audit.py                                                 # audit.md
python experiments/integrated_report.py                                                # tables, figures
python experiments/integrated_pivots.py                                                # pivots.md
python experiments/integrated_analysis.py                                              # sampled-data analysis
python experiments/integrated_checks.py                                                # limit cycle, push-back
```

The full sequence, from ensembles and tuning to the report, is in `README.md`; the
status of every result folder is in `results/MANIFEST.md`.
