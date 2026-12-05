# Phase 3B experimental methodology (frozen)

Measurement noise robustness and maneuver generalization. This document was written and
committed **before** any full Phase 3B experiment was run. It extends
[phase3a_methodology.md](phase3a_methodology.md), which stays in force: outcome classes
(Section 2), feasibility classes (Section 4), randomness and nested aggregation
(Section 5) are used unchanged. Only what is new or specific to Phase 3B is stated here.
Anything added after seeing results is listed in the results document under
"Exploratory and diagnostic runs".

## 1. Designs under test

The same eight frozen designs as Phase 3A at the matched 2 Hz update rate. Nothing is
tuned, filtered or added. Controllers receive the measured state, the reference, the
nominal model and their own state.

| File | SHA-256 (first 16 hex digits) |
|---|---|
| `config/control/matched.yaml` (nominal family) | `3838f0e95dfb6947` |
| `config/control/ensemble_matched.yaml` (ensemble family) | `aaf8fa318da664f5` |
| `config/tuning/ensemble_objective.yaml` | `97a116205a530863` |
| `config/ensembles/phase3b/envelope.yaml` (Experiment L) | `f5fc79aafa024183` |
| `config/ensembles/phase3b/expanded.yaml` (Experiment M) | `69eda91c1a9ee39e` |

## 2. Measurement model

$\hat p_k = p_k + \eta_{p,k}$, $\hat v_k = v_k + \eta_{v,k}$, zero-mean Gaussian, white
(one independent sample per controller update, `measurements.GaussianNoise`), the two
channels independent, no bias. Levels are absolute standard deviations; the percentages
of the specification refer to the fixed scales 1 m and 0.04 m/s.

The sample at time $t$ depends only on the measurement seed and $t$ (`noise.py`). So for
one seed every controller, family and noise level sees the same underlying standard
normal sequence, scaled by the level; the position and velocity channels are two
different sequences of the same seed.

## 3. Metrics added for Phase 3B

All use the true state and the applied thrust. Code: `cubesat_sim/metrics.py`
(`compute_metrics`, `window_metrics`, `thrust_sequence_metrics`). No existing metric
changed its definition or value.

| Quantity | Column | Definition |
|---|---|---|
| Tracking bias | `w0_mean_error_m`, `ss_mean_error_m` | mean of $e = p_\text{ref} - p$ over the window |
| Tracking fluctuation | `w0_std_error_m`, `ss_std_error_m` | standard deviation of $e$ over the window |
| RMS tracking error | `w0_rms_error_m`, `ss_rms_error_m` | $\text{rms}^2 = \text{mean}^2 + \text{std}^2$ exactly |
| Time in tolerance | `w0_in_band_fraction`, `ss_in_band_fraction` | fraction of the window samples with $\lvert e\rvert \le 20$ mm and $\lvert v\rvert \le 2$ mm/s |
| Thrust fluctuation | `w0_thrust_std_N` | RMS of the applied thrust about its window mean |
| Command fluctuation | `w0_command_std_N` | the same for the unclipped command |
| Thrust variation rate | `w0_thrust_variation_N_per_s` | $\sum_j \lvert F_j - F_{j-1}\rvert$ over successive controller updates, divided by the window length |
| Saturation | `w0_sat_lower_fraction`, `w0_sat_upper_fraction` | fraction of the window with the command $\le 0$, $\ge F_{\max}$ |
| Control effort | `w0_control_energy_N2_s` | $\sum F^2\,\Delta t$ over the window |
| Lag-one autocorrelation | `w0_thrust_lag1_autocorrelation` | $\sum x_j x_{j+1} / \sum x_j^2$, $x_j = F_j - \bar F$, update sequence; $-1$ for a period-two alternation |
| Power near Nyquist | `w0_thrust_nyquist_fraction` | share of the periodogram power of $x_j$ at $\ge 0.9$ of the Nyquist frequency (1 Hz); 0.1 for a white sequence |
| Braking onset | `peak_forward_speed_m_s`, `time_at_peak_forward_speed_s`, `error_at_peak_forward_speed_m` | largest velocity towards the reference, its time, and the distance left to the reference there |

`w0_` is the regulation window of the experiment (Section 5). The outcome classes
(valid, bounded, settled, objectives met) keep the Phase 3A definitions and windows.

**Primary metrics.** Noise experiments: bias, fluctuation and RMS of the tracking error
over the regulation window, settling rate, time in tolerance, thrust variation rate,
lower saturation fraction. Maneuver experiments: overshoot, settling rate and time, peak
forward speed, steady-state bias. Combined experiments: the Phase 2A per-run objective,
outcome rates, steady-state RMS error, overshoot. **Secondary**: everything else in the
table, RMS velocity, rise time, impulse, control energy.

A strict settling failure under noise is reported together with the time in tolerance.
It is not read as instability, and an alternating or noisy thrust sequence is not read
as instability either.

## 4. Statistics

- **Noise sweeps (G, H, I).** 20 noise realizations per condition, shared by all
  designs, levels and the three experiments (replication seed 3201). A realization is
  the statistical unit. MPPI runs are first averaged over its controller seeds within a
  realization. Reported: mean over realizations with a 95 % $t$ interval; settling rate
  with a Wilson interval; degradation relative to the noise-free run of the same design
  and realization.
- **MPPI seeds.** Two in G and H (to compare seed-to-seed with realization-to-realization
  spread), one in I and N1 (the edges of the grid reuse seed 0 of G and H), three in the
  deterministic maneuver experiments J, J2, K (mean with minimum and maximum over
  seeds), two in L and M. More are added only if the G and H spread shows a need, and
  would be labelled exploratory.
- **Deterministic experiments (J, J2, K).** One run per deterministic design and
  condition; no interval.
- **Combined uncertainty (L, M).** The scenario is the unit; each has one recorded noise
  realization; MPPI seeds are averaged within the scenario. Reported per design: mean,
  median, quantiles, CVaR (worst 20 %) and $0.7\,\text{mean} + 0.3\,\text{CVaR}$ of the
  per-scenario objective, outcome rates, and per architecture the paired difference
  $\Delta J_i = J_{i,\text{ensemble}} - J_{i,\text{nominal}}$: mean, median, fraction of
  scenarios improved, bootstrap interval over scenarios. Significance tests are
  secondary.
- **Per-run objective in L and M.** `tuning.scenario_objective` with
  `config/tuning/ensemble_objective.yaml`, unchanged. In M the simulated duration is
  900 s instead of 300 s; the duration-dependent scales follow the definition. The
  objective is undefined where it was undefined in Phase 2A: a run whose error exceeds
  10 m ("diverged") and a scenario in which the mass cannot stop within the displacement
  (no minimum time; one scenario of M). Such runs are counted and reported with their
  physical metrics and outcome class; the paired $\Delta J$ uses the scenarios in which
  both families have a defined objective, and that number is stated.
- All runs stay in the denominators of all rates.

## 5. Experiments

Base: `config/scenarios/nominal_matched.yaml` (11 kg, −10 mN, 1 m step from rest, plant
step 0.05 s, 2 Hz updates). Files: `config/experiments/phase3b/`; outputs:
`results/phase3b/<name>/`.

| Experiment | File | Varied | Duration | Regulation window | Replicates | MPPI seeds | Runs |
|---|---|---|---|---|---|---|---|
| G position noise | `G_position_noise` | $\sigma_p$ = 0, 1, 2.5, 5, 10, 20, 50, 100 mm | 600 s | 300–600 s | 20 | 2 | 1600 |
| H velocity noise | `H_velocity_noise` | $\sigma_v$ = 0, 0.04, 0.1, 0.2, 0.4, 0.5, 0.8, 2, 4 mm/s | 600 s | 300–600 s | 20 | 2 | 1800 |
| I joint noise | `I_joint_noise` | $\sigma_p$ = 1, 5, 10, 20, 50 mm × $\sigma_v$ = 0.1, 0.2, 0.5, 0.8, 2 mm/s; the zero edges come from G and H | 600 s | 300–600 s | 20 | 1 | 4000 |
| N1 low mass with noise (diagnostic) | `N1_low_mass_noise` | mass 0.5, 0.6, 0.8, 1 × (no noise; 5 mm and 0.5 mm/s) | 600 s | 300–600 s | 10 | 1 | 640 |
| N2 long low-noise runs (diagnostic) | `N2_noise_long` | PID and LQR only; 1 mm; 0.1 mm/s; both | 12 000 s | 6000–12 000 s | 20 | – | 240 |
| J displacement | `J_displacement` | $\Delta p$ = 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5 m | 900 s | last 60 s | 1 | 3 | 108 |
| J2 displacement × force | `J2_displacement_force` | $\Delta p$ = 0.5, 1, 2, 5 m × $F_d$ = −20, −15, −10, −7.5, −5, −2 mN | 1200 s | last 60 s | 1 | 3 | 288 |
| K initial velocity | `K_initial_velocity` | $v_0$ = −0.04 … +0.04 m/s at 1 m (7 levels); six cases with $\Delta p$ = 0.25, 0.5 m and $v_0$ = 0.02, 0.03, 0.04 m/s; two translated cases | 900 s | last 60 s | 1 | 3 | 180 |
| L combined, training ranges | `L_combined_envelope` | 128 Sobol scenarios, seed 20261201 | 300 s | last 60 s | 1 per scenario | 2 | 1280 |
| M combined, expanded ranges | `M_combined_expanded` | 256 Sobol scenarios, seed 20261202 | 900 s | last 60 s; 600–900 s | 1 per scenario | 2 | 2560 |

Total planned: 12 696 runs.

Choices and their reasons:

- **Regulation window 300–600 s** for the noise experiments. It starts after the slowest
  maneuver has settled (ensemble designs: 143 to 182 s) and holds 600 controller
  updates. It is shorter than PID's slowest mode (1250 to 1424 s): PID's noise-free
  error is still decaying inside the window (a few tenths of a millimetre), and a
  stationary PID covariance cannot be measured in it. Diagnostic N2 exists for that
  comparison. The settling flag and the outcome class use the Phase 3A definition
  (last 60 s).
- **Same realizations in G, H and I** so that the single-channel runs are exactly the
  zero edges of the joint grid, and a difference between levels is not a difference
  between noise samples.
- **I: velocity levels 0.1, 0.2, 0.5, 0.8, 2 mm/s** instead of the suggested 0.1, 0.25,
  0.5, 1, 2 mm/s, so that every edge level exists in H.
- **N1** answers one question: does noise excite the period-two mode of Phase 3A? Mass
  0.5 is below the predicted loss of stability of LQR and MPC (ratio 0.49 to 0.50),
  0.6 is just above it (fast eigenvalue about $-0.64$), 0.8 and 1 are references.
- **J, K at 900 s, J2 at 1200 s.** A 5 m step and the return from a large overshoot
  against −2 mN (deceleration 0.18 mm/s²) take several hundred seconds.
- **K.** At −10 mN the stopping distance from +0.04 m/s is 0.88 m, less than the 1 m
  step, so the primary sweep contains no physically unavoidable overshoot. Six added
  conditions with shorter steps do (lower bound
  $\max(0,\ m v_0^2 / (2\lvert F_d\rvert) - \Delta p)$: 0.245 and 0.63 m at 0.25 m, 0.38 m
  at 0.5 m). An initial position error at rest is the displacement of J and is not
  repeated. Two translated cases (start at 3 m, reference 4 m) check translation
  invariance.
- **L at 300 s**, as the Phase 2A sets, so that the Phase 2A objective applies as it
  was defined. **M at 900 s**: the minimum time of its slowest scenario is 226 s.
- **Independence of L and M.** New seeds; `ensembles.check_separate` confirms that they
  share no seed, scenario id, operating point or noise seed with the five Phase 2A
  sets (also a test).
- **Inside and outside the training ranges.** G: 0 to 5 mm inside. H: 0 to 0.5 mm/s
  inside. J: 0.5 to 2 m inside. K: ±0.01 m/s inside. L: every scenario inside in all
  seven variables. M: each scenario is described by the number of variables outside
  the training range and by which they are; only a negligible share of a uniform sample
  over the expanded ranges is inside in all seven. The expanded ranges are hypothetical
  stress-test values of this project.
- **Trajectories** are stored for the first realization of selected conditions (G, H),
  all conditions of N1, J and K, four conditions of J2. Representative poor scenarios of
  M are simulated again by the analysis script from the recorded scenario and seeds.

## 6. Analysis recorded before the runs

Sampled-data loop with measurement noise (`cubesat_sim/analysis.py`:
`pid_noise_model`, `lqr_noise_model`, `noise_response`). With $\hat e = e - \eta_p$,
$\hat v = v + \eta_v$, $z = (e, v)$ for LQR and $(e, v, I)$ for PID,

$$u_k = k z_k + g\,\eta_k, \qquad z_{k+1} = A z_k + B \eta_k, \qquad
P = A P A^\top + B \Sigma_\eta B^\top,$$

$g = (-K_p, -K_v)$, $B = b\,g$ on the plant rows ($b$: effect of a held force on
$(e, v)$) and $-T$ in the integral row for $\eta_p$ (the PID integrates the measured
error). Then $\operatorname{Var}(u) = k P k^\top + g \Sigma_\eta g^\top$,
$\operatorname{Cov}(u_{k+1}, u_k) = k A P k^\top + k B \Sigma_\eta g^\top$, and for a
Gaussian command $\mathbb E\lvert u_{k+1} - u_k\rvert = \sqrt{2/\pi}\,
\sqrt{2(\operatorname{Var} u - \operatorname{Cov})}$. The direct term alone is
$\sqrt{K_p^2\sigma_p^2 + K_v^2\sigma_v^2}$.

Predictions from the frozen gains (true mass 11 kg, $T$ = 0.5 s, unsaturated):

| Design | $K_p$ (N/m) | $K_v$ (N s/m) | $\sigma_u$ per 1 mm of $\sigma_p$ (mN): direct / loop | $\sigma_e$ per 1 mm of $\sigma_p$ (mm) | $\sigma_u$ per 0.1 mm/s of $\sigma_v$ (mN): direct / loop | $\sigma_e$ per 0.1 mm/s of $\sigma_v$ (mm) | Lag-one autocorrelation of $u$ |
|---|---|---|---|---|---|---|---|
| PID nominal | 0.819 | 18.4 | 0.82 / 1.08 | 0.107 | 1.84 / 2.42 | 0.238 | −0.41 |
| LQR nominal | 0.963 | 21.7 | 0.96 / 1.36 | 0.106 | 2.18 / 3.08 | 0.239 | −0.49 |
| PID ensemble | 0.371 | 12.8 | 0.37 / 0.44 | 0.086 | 1.28 / 1.53 | 0.295 | −0.29 |
| LQR ensemble | 0.660 | 22.1 | 0.66 / 0.94 | 0.087 | 2.21 / 3.15 | 0.291 | −0.50 |

The equilibrium thrust is 10 mN, 10 mN above the lower limit and 90 mN below the upper
one. The command reaches zero thrust regularly once $\sigma_u$ is a few millinewtons:
$\sigma_u = 5$ mN at $\sigma_p \approx$ 3.7 to 11 mm and at $\sigma_v \approx$ 0.16 to
0.33 mm/s, the latter inside the training range.

Maneuver. A linear law starts braking (commands zero thrust) at the remaining distance
$e = (K_v / K_p)\,v$; the mass then needs $m v^2 / (2\lvert F_d\rvert)$ to stop. At
−10 mN the two are equal at $v = 2\lvert F_d\rvert K_v / (m K_p)$: 0.041 m/s (nominal
PID, LQR), 0.061 m/s (ensemble LQR) and 0.063 m/s (ensemble PID). The minimum-time
maneuver reaches $0.040\sqrt{\Delta p / 1\,\text{m}}$ m/s, and its stopping-distance
ratio is $\beta = (F_\text{cap} + F_d)/F_\text{cap}$ = 0.9 at −10 mN for every
displacement.

## 7. Hypotheses recorded before the runs

- **H1.** Lower position gain reduces the direct amplification of position noise (table
  above: ensemble PID 0.44 against 1.08 mN per mm) but the designs without integral
  action hold a larger offset ($-F_d / K_p$: 10.4 mm nominal LQR, 15.2 mm ensemble).
- **H2.** Velocity noise produces large thrust variation: at 0.5 mm/s, the edge of the
  training range, the unsaturated prediction is $\sigma_u$ = 7.6 to 15.7 mN, of the
  order of the 10 mN equilibrium thrust, so the thrust is clipped at zero.
- **H2b.** In *tracking*, the ensemble designs are expected to be slightly *more*
  sensitive to velocity noise than the nominal ones (0.29 against 0.24 mm per
  0.1 mm/s) although their commands fluctuate less or equally: a lower position gain
  restores the error more slowly.
- **H3.** Noise lowers the settling rate first for the designs whose noise-free offset
  is closest to the 20 mm band (ensemble LQR and MPC 15.2 mm, MPPI 16.8 to 17.7 mm),
  before the nominal LQR and MPC (10.4 mm) and the PIDs.
- **H4.** LQR and MPC show the same local noise sensitivity within each family.
- **H4b.** While the thrust stays inside its limits the two channels add in variance.
  Clipping at zero thrust raises the mean thrust; a design without integral action must
  then lower its mean command, so its mean error moves from the positive offset towards
  and past zero. The PID's integral state removes this shift only as fast as its slow
  mode.
- **H5.** Ensemble tuning improves maneuver generalization through lower peak velocity.
  From the braking condition of Section 6: at −10 mN the nominal PID and LQR are
  expected to overshoot for steps above about 1 m and the ensemble PID and LQR above
  about 2.3 m, so the ensemble designs cover their 0.5 to 2 m training range and not
  5 m. Overshoot grows as the force weakens for every displacement (J2).
- **H5b.** A negative initial velocity costs time only. A positive one below the
  stoppable limit causes overshoot only through the controller; above the limit the
  overshoot is at least the physical lower bound.
- **H6.** On the new in-range scenarios (L) ensemble tuning lowers the mean and the tail
  of the objective for every architecture while improving only a little more than half
  of the individual scenarios, as on the Phase 2A test set. On the expanded scenarios
  (M) it reduces the severe maneuver outcomes but settles less often where the offset
  of the designs without integral action, $-F_d / (\eta K_p)$, exceeds the band:
  $\lvert F_d\rvert / \eta >$ 19.3 mN (nominal LQR), 13.2 mN (ensemble LQR).

## 8. Execution and integrity

- Framework and hosts as in Phase 3A (`experiments/run_experiment.py`, full versions,
  three 12-core Linux machines running whole experiments from a copy of the committed
  tree; the commit is recorded in every `provenance.json`).
- Audit: `experiments/phase3b_audit.py` (expected runs, unique ids and keys, statuses,
  non-finite values, factor levels and seeds against the specification, control-file
  hashes against Section 1).
- Tables and figures: `experiments/phase3b_analysis.py`, from the saved datasets only.
- Tests added: `tests/test_phase3b.py`.
