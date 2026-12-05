# Phase 3B results: measurement noise and maneuver generalization

The eight frozen designs (PID, LQR, MPC, MPPI; nominally tuned and ensemble tuned; 2 Hz)
were evaluated without retuning and without any change to a controller. The methodology,
levels, windows, metrics and hypotheses were committed before the full runs
([phase3b_methodology.md](phase3b_methodology.md), commit `d21b78b`); every dataset
records that commit. Derivations are in [phase3b_analysis.md](phase3b_analysis.md). Every
number below comes from `results/phase3b/report/numbers.json` and the tables in
`results/phase3b/report/tables/`, which `experiments/phase3b_analysis.py` produces from
the saved datasets.

Conventions: $e = p_\text{ref} - p$ (positive: short of the target); the nominal external
force is −10 mN; $\sigma_p$, $\sigma_v$ are the standard deviations of the position and
velocity measurement noise. "Bias" is the mean error and "fluctuation" its standard
deviation over 300 to 600 s, each averaged over 20 noise realizations. Outcome classes
(bounded, settled, objectives met) are those of Phase 3A. The training ranges of the
ensemble designs are $\sigma_p \le 5$ mm, $\sigma_v \le 0.5$ mm/s, steps of 0.5 to 2 m,
initial velocity within ±10 mm/s.

## 1. Summary

1. **All 12 696 planned runs completed; none failed numerically.** 377 runs left the
   error bounds, 3956 stayed bounded without settling, 5162 settled without meeting the
   objectives and 3201 met them. These outcomes are part of every rate below.
2. **Inside the training ranges, noise changes little.** Up to 5 mm and 0.2 mm/s every
   design settles in every realization and the RMS error grows by at most 0.25 mm (PID)
   or stays within 1.3 mm of the noise-free offset (LQR, MPC, MPPI). The fluctuation of
   the error is small because the loop attenuates noise: about 0.1 mm per mm of position
   noise and 2.4 to 3.0 mm per mm/s of velocity noise.
3. **The actuator, not the tracking error, is what noise loads first.** The command
   fluctuates by 1.1 to 1.4 mN per mm of position noise and 24 to 31 mN per mm/s of
   velocity noise (nominal PID, LQR), with a lag-one autocorrelation of −0.4 to −0.5.
   Since the equilibrium thrust is only 10 mN, the command is clipped at zero thrust
   from about 5 mm or 0.2 mm/s, and for 23 to 31 % of the time at 0.5 mm/s, the edge of
   the training range, for the nominal PID, LQR and MPC.
4. **Clipping turns zero-mean noise into a bias.** The mean thrust must stay 10 mN, so
   the mean command falls and the mean error moves towards and past zero: nominal LQR
   10.4 mm without noise, 8.2 mm at 10 mm, 0.8 mm at 20 mm, −33 mm at 50 mm. Moderate
   noise therefore *lowers* the RMS error of LQR and MPC and raises their
   objectives-met rate from 0 to 1 (nominal LQR at 10 to 20 mm and at 0.4 to 0.5 mm/s).
   This is an artifact of a one-sided actuator cancelling a structural offset, not a
   benefit of noise. Beyond 20 mm or 0.8 mm/s the bias exceeds the 20 mm band and
   settling is lost. For the PID this bias is permanent, because of its anti-windup rule
   (Section 12).
5. **The linear covariance analysis predicts the unsaturated loop to about 1 %** for PID
   and LQR in 12 000 s runs (error, velocity and command standard deviation, thrust
   variation, lag-one autocorrelation). The 300 to 600 s window underestimates the
   stationary fluctuation by 9 to 15 %.
6. **Displacement generalization is set by one number, the speed reached before
   braking.** Every design, including MPC and MPPI, starts to brake at the distance
   $(K_v/K_p)\,v$, and the overshoot equals the stopping distance $m v^2/(2\lvert
   F_d\rvert)$ minus that distance to within 5 %. The nominal designs overshoot 35 % at
   1.5 m, inside the range they were not tuned for, and 199 % at 5 m; the ensemble
   designs stay below 0.6 % up to 2 m and overshoot 18 to 39 % at 3 m and 74 to 100 % at
   5 m.
7. **On 128 new scenarios inside the training ranges, ensemble tuning halves the mean
   objective and removes the tail** (mean $J$ 12.3 to 15.0 nominal, 3.8 to 7.2
   ensemble; CVaR 35 to 37 against 6.5 to 10.8), while improving only 55 to 65 % of the
   individual scenarios, and settling *less* often for LQR and MPC (85 % against 97 to
   100 %).
8. **On 256 scenarios over the expanded ranges every design degrades substantially.**
   Settled rates are 26 to 62 % (nominal) and 31 to 66 % (ensemble); 4 to 12 % of the
   scenarios leave the 10 m bound. Ensemble tuning lowers the objective in 73 to 88 % of
   the scenarios and reduces overshoot, and it lowers the settled rate of LQR and MPC
   further because their offset $-F_d/(\eta K_p)$ exceeds the band earlier.

## 2. Runs and audit

| Experiment | Conditions | Runs | Failed | Left bounds | Bounded, not settled | Settled | Objectives met | Core-hours |
|---|---|---|---|---|---|---|---|---|
| G position noise | 8 | 1600 | 0 | 59 | 330 | 809 | 402 | 2.6 |
| H velocity noise | 9 | 1800 | 0 | 51 | 382 | 882 | 485 | 2.6 |
| I joint noise (interior grid) | 25 | 4000 | 0 | 0 | 1433 | 1095 | 1472 | 4.1 |
| N1 low mass with noise | 8 | 640 | 0 | 0 | 68 | 312 | 260 | 0.7 |
| N2 long runs, low noise | 3 | 240 | 0 | 0 | 0 | 120 | 120 | 0.01 |
| J displacement | 9 | 108 | 0 | 0 | 0 | 98 | 10 | 0.3 |
| J2 displacement × force | 24 | 288 | 0 | 36 | 72 | 147 | 33 | 1.1 |
| K initial velocity | 15 | 180 | 0 | 0 | 1 | 159 | 20 | 0.5 |
| L combined, in range | 128 | 1280 | 0 | 18 | 270 | 779 | 213 | 1.0 |
| M combined, expanded | 256 | 2560 | 0 | 213 | 1400 | 761 | 186 | 5.8 |
| Total | | 12 696 | 0 | 377 | 3956 | 5162 | 3201 | 18.9 |

"Left bounds" means an error above 10 m at any time or above 0.1 m at the end of the
run; in J2, L and M these are large overshoots that had not returned, not numerical
divergence. `experiments/phase3b_audit.py` checked every dataset (expected against actual
runs, unique ids and keys, statuses, non-finite values, factor levels and seeds, control
file hashes, $\text{RMS}^2 = \text{mean}^2 + \text{SD}^2$, fractions within [0, 1], the
shared noise seed of G, H and I): no problem found (`results/phase3b/audit.md`). The 160
noise-free runs that G and H have in common are identical.

Replications: 20 noise realizations per noise condition (common random numbers across
designs and levels); MPPI with 2 controller seeds in G, H, L, M, 1 in I and N1, 3 in J,
J2, K. Controller seeds are averaged within a realization or scenario before any
statistic across realizations. For MPPI the seed-to-seed standard deviation of the RMS
error is 3 to 25 times smaller than the realization-to-realization one, except for the
ensemble MPPI up to 2.5 mm and 0.1 mm/s, where its own sampling noise is comparable or
larger.

## 3. Position noise (G) and velocity noise (H)

Mean over 20 realizations, window 300 to 600 s. Thrust variation is the mean of
$\lvert\Delta F\rvert$ per second.

| Design | Level | Bias (mm) | Fluctuation (mm) | RMS (mm) | Settled | Objectives met | Thrust SD (mN) | Variation (mN/s) | Zero thrust (% of time) |
|---|---|---|---|---|---|---|---|---|---|
| PID nominal | none | 0.4 | 0.03 | 0.4 | 1 | 1 | 0 | 0 | 0 |
| | 5 mm | 0.3 | 0.53 | 0.6 | 1 | 1 | 5.2 | 14.0 | 3 |
| | 20 mm | −7.3 | 2.3 | 7.7 | 1 | 0.8 | 12.7 | 29.4 | 42 |
| | 50 mm | −37.6 | 6.7 | 38.3 | 0 | 0 | 19.7 | 34.6 | 67 |
| | 0.5 mm/s | −0.9 | 1.1 | 1.6 | 1 | 1 | 9.3 | 24.0 | 23 |
| | 2 mm/s | −27.9 | 6.1 | 28.6 | 0.05 | 0 | 19.0 | 34.2 | 65 |
| PID ensemble | none | 2.8 | 0.20 | 2.9 | 1 | 1 | 0 | 0 | 0 |
| | 5 mm | 2.9 | 0.48 | 3.0 | 1 | 1 | 2.2 | 5.6 | 0 |
| | 20 mm | 1.2 | 1.7 | 2.2 | 1 | 1 | 7.6 | 19.5 | 14 |
| | 50 mm | −15.2 | 4.5 | 15.9 | 0.6 | 0.05 | 13.1 | 29.0 | 44 |
| | 0.5 mm/s | 2.2 | 1.2 | 2.6 | 1 | 1 | 6.9 | 17.7 | 10 |
| | 2 mm/s | −26.8 | 6.2 | 27.5 | 0.15 | 0 | 15.7 | 31.3 | 54 |
| LQR nominal | none | 10.4 | 0 | 10.4 | 1 | 0 | 0 | 0 | 0 |
| | 5 mm | 10.1 | 0.52 | 10.2 | 1 | 0.4 | 6.2 | 17.3 | 7 |
| | 20 mm | 0.8 | 2.4 | 2.7 | 1 | 1 | 14.1 | 31.4 | 48 |
| | 50 mm | −32.9 | 7.0 | 33.7 | 0 | 0 | 21.2 | 35.6 | 71 |
| | 0.5 mm/s | 7.4 | 1.2 | 7.5 | 1 | 1 | 10.5 | 26.7 | 31 |
| | 2 mm/s | −27.8 | 6.4 | 28.5 | 0.1 | 0 | 20.5 | 35.3 | 69 |
| LQR ensemble | none | 15.2 | 0.02 | 15.2 | 1 | 0 | 0 | 0 | 0 |
| | 5 mm | 15.1 | 0.40 | 15.1 | 1 | 0 | 4.6 | 12.7 | 2 |
| | 20 mm | 8.6 | 1.8 | 8.8 | 1 | 0.8 | 11.6 | 28.6 | 37 |
| | 50 mm | −20.5 | 5.2 | 21.2 | 0.2 | 0 | 18.2 | 34.3 | 63 |
| | 0.5 mm/s | 10.6 | 1.4 | 10.7 | 1 | 0.3 | 10.6 | 27.0 | 31 |
| | 2 mm/s | −42.0 | 7.4 | 42.6 | 0 | 0 | 20.6 | 35.4 | 70 |
| MPC nominal | 5 mm | 9.9 | 0.53 | 10.0 | 1 | 0.6 | 6.4 | 17.9 | 7 |
| | 50 mm | −28.4 | 8.8 | 29.8 | 0 | 0 | 23.3 | 36.5 | 69 |
| | 0.5 mm/s | 7.2 | 1.1 | 7.3 | 1 | 1 | 10.5 | 26.9 | 30 |
| | 2 mm/s | −0.2 | 2.6 | 2.6 | 0.4 | 0.05 | 15.9 | 30.3 | 44 |
| MPC ensemble | 5 mm | 15.2 | 0.42 | 15.2 | 1 | 0 | 4.6 | 12.9 | 3 |
| | 50 mm | −16.6 | 6.3 | 17.8 | 0.2 | 0.05 | 20.4 | 35.7 | 70 |
| | 0.5 mm/s | 11.9 | 1.2 | 12.0 | 1 | 0.05 | 10.1 | 25.7 | 30 |
| | 2 mm/s | −2.9 | 3.3 | 4.4 | 0.2 | 0.05 | 19.1 | 32.4 | 60 |
| MPPI nominal | none | 16.8 | 0.05 | 16.8 | 1 | 0 | 0.3 | 0.6 | 0 |
| | 5 mm | 18.1 | 0.56 | 18.1 | 1 | 0 | 2.3 | 4.8 | 0 |
| | 10 mm | 20.0 | 1.1 | 20.0 | 0.25 | 0 | 4.5 | 9.7 | 0 |
| | 50 mm | 14.7 | 6.2 | 16.1 | 0.53 | 0 | 11.0 | 23.3 | 0 |
| | 0.5 mm/s | 20.4 | 1.1 | 20.4 | 0.1 | 0 | 4.7 | 10.2 | 0 |
| | 2 mm/s | 18.2 | 4.4 | 18.7 | 0.35 | 0 | 9.9 | 21.5 | 0 |
| MPPI ensemble | none | 17.7 | 0.12 | 17.7 | 1 | 0 | 1.0 | 2.8 | 0 |
| | 5 mm | 17.9 | 0.44 | 17.9 | 1 | 0 | 3.6 | 9.4 | 0 |
| | 50 mm | 1.2 | 5.3 | 5.8 | 0.8 | 0.73 | 14.0 | 29.4 | 0 |
| | 0.5 mm/s | 17.3 | 1.2 | 17.3 | 0.85 | 0 | 7.8 | 20.1 | 0 |
| | 2 mm/s | −0.1 | 4.0 | 4.2 | 0.75 | 0.58 | 14.0 | 28.9 | 0 |

All levels are in `G_position_noise.csv` and `H_velocity_noise.csv`. Every run of G and H
stayed bounded up to 50 mm and 2 mm/s. At 100 mm the bounded rate is 0.10 (nominal PID),
0.15 (nominal LQR), 0.35 (nominal MPC), 0.65 to 1 (ensemble designs, MPPI); at 4 mm/s it
is 0.65, 0.45, 1 for the nominal PID, LQR, MPC and 0.35, 0, 1 for the ensemble ones. The
ensemble LQR is the only design that left the final-error bound in every realization at
any level (4 mm/s, bias −127 mm).

What the table shows:

- **Fluctuation.** Almost independent of the architecture and of the tuning family at a
  given noise level: the loop attenuates position noise tenfold. For PID and LQR it is
  within 7 % of the unsaturated prediction from 2.5 to 10 mm and 3 to 20 % below it up
  to 0.5 mm/s (the window is short, Section 5). The ensemble PID is above the prediction
  up to 5 mm and at 0.04 mm/s because its noise-free drift (0.2 mm) adds.
- **Control activity.** The command standard deviation of PID and LQR equals the
  unsaturated prediction within 3 % up to 5 mm and 0.2 mm/s. Above that the thrust variation saturates near 35
  mN/s for every design: the command alternates between zero and a positive value, and
  more noise only lengthens the time at zero. The upper limit is never reached.
- **Spectrum.** The lag-one autocorrelation of the thrust is −0.41 (nominal PID), −0.49
  (nominal LQR), −0.29 (ensemble PID), −0.50 (ensemble LQR), equal to the predictions of
  the methodology to two digits; 14 to 20 % of the thrust power is at or above 0.9 times
  the Nyquist frequency of the 2 Hz update, against 10 % for a white sequence. No design
  band-limits the noise.
- **Bias from clipping.** The prediction of the bias from a clipped Gaussian command
  (nominal LQR: 7.8, −1.9, −48 mm at 10, 20, 50 mm) has the right sign and onset and
  overestimates the magnitude at high noise (measured 8.2, 0.8, −33 mm), as expected
  from using the unsaturated command spread.
- **MPPI.** It never commands exactly zero thrust (0 % at every level), and the thrust
  of the nominal MPPI fluctuates about half as much as that of LQR at the same noise. The nominal MPPI's
  bias *grows* with moderate noise (16.8 to 21.5 mm at 20 mm and 0.8 mm/s) and crosses
  the 20 mm band, so it is the first design to lose settling: 0.25 at 10 mm, 0.3 at 0.4
  mm/s and 0.1 at 0.5 mm/s, inside the velocity-noise training range in which it was
  not tuned. No analytical explanation is offered for the growth of its bias; it is a
  measured property of the sampled optimizer.
- **MPC.** It equals LQR while the constraint is inactive and departs from it under
  heavy velocity noise: at 2 and 4 mm/s its bias is −0.2 and −7 mm against −28 and −85
  mm for the nominal LQR. Its prediction includes the thrust limit, which the clipped
  linear law ignores. It still settles in only 40 % and 5 % of the realizations there
  because of the fluctuation.

Figures: `G_sensitivity`, `H_sensitivity`, `G_time_histories`, `H_time_histories`,
`report_1_noise_sensitivity`, `report_2_control_activity`.

## 4. Joint noise (I)

Six by six grid ($\sigma_p$ 0 to 50 mm, $\sigma_v$ 0 to 2 mm/s); the zero edges are the G
and H runs with the same noise realizations. Table `I_joint_noise.csv`, maps
`I_map_rms_error`, `I_map_settled`, `I_map_thrust_variation`, `I_map_bias`.

- Inside the training rectangle (up to 5 mm and 0.5 mm/s) every PID, LQR and MPC cell
  settles in all realizations. The nominal MPPI settles in 0.10 to 0.15 of the
  realizations along the whole 0.5 mm/s row; the ensemble MPPI in 0.75 to 0.85.
- **The channels add in variance approximately.** The ratio of the joint error variance
  to the sum of the single-channel variances is 1.00 to 1.29 for PID and LQR over the
  whole grid (1.04 to 1.22 up to 5 mm and 0.2 mm/s, largest where clipping has just
  begun). It reaches 1.9 for the ensemble MPPI at 50 mm and 2 mm/s and 3.7 for the
  nominal MPC at 20 mm and 2 mm/s, where MPC's fluctuation under velocity noise alone is
  small.
  The thrust variance is sub-additive (ratio down to 0.62 for PID and LQR), because the
  thrust cannot fall below zero.
- The bias interaction is below 1 mm for PID and LQR up to 10 mm and 0.8 mm/s (1.3 mm
  MPC, 3.1 mm MPPI) and reaches +16 mm for LQR at the far corner; the bias is governed
  by the total command spread, not by either channel separately.
- In the units of this study velocity noise is the more damaging channel relative to its
  training range: 0.5 mm/s produces the same thrust spread as about 11 mm of position
  noise (nominal LQR), twice the edge of the position range.

## 5. Covariance prediction against long simulations (N2)

PID and LQR, 12 000 s, statistics over 6000 to 12 000 s, 20 realizations, noise low
enough that the thrust is not clipped.

| Design | Noise | Error SD: simulated / predicted (mm) | Command SD (mN) | Variation (mN/s) | Lag-one autocorrelation | SD in the 300 to 600 s window / stationary |
|---|---|---|---|---|---|---|
| PID nominal | 1 mm | 0.106 / 0.107 | 1.08 / 1.08 | 2.90 / 2.89 | −0.411 / −0.411 | 0.88 |
| PID nominal | 0.1 mm/s | 0.240 / 0.238 | 2.42 / 2.42 | 6.49 / 6.50 | −0.410 / −0.411 | 0.91 |
| PID ensemble | 1 mm | 0.0865 / 0.0864 | 0.443 / 0.442 | 1.13 / 1.13 | −0.285 / −0.286 | 2.36 |
| PID ensemble | 0.1 mm/s | 0.297 / 0.295 | 1.53 / 1.53 | 3.90 / 3.90 | −0.285 / −0.286 | 1.10 |
| LQR nominal | 1 mm | 0.105 / 0.106 | 1.37 / 1.36 | 3.76 / 3.75 | −0.488 / −0.489 | 0.88 |
| LQR nominal | 0.1 mm/s | 0.240 / 0.239 | 3.07 / 3.07 | 8.46 / 8.47 | −0.487 / −0.489 | 0.90 |
| LQR ensemble | 1 mm | 0.0857 / 0.0867 | 0.941 / 0.939 | 2.60 / 2.60 | −0.498 / −0.499 | 0.86 |
| LQR ensemble | 0.1 mm/s | 0.292 / 0.291 | 3.15 / 3.15 | 8.69 / 8.70 | −0.497 / −0.499 | 0.86 |

All ratios of simulated to predicted values are between 0.99 and 1.01, inside the
realization-to-realization intervals. The joint case agrees equally. The 300 s window is
short compared with the correlation time of the error (the loop's slow real mode), so it
underestimates the stationary fluctuation by 9 to 15 %; for the ensemble PID it
overestimates it because its noise-free drift (0.2 mm) is still present at 300 s. The
fluctuation columns of Section 3 carry this bias; the comparisons between designs do
not depend on it. MPC and MPPI have no closed-form law here; the analysis script uses a
local finite-difference gain for them, which reproduces the nominal MPC's command spread
within 1 % up to 2.5 mm and overestimates the nominal MPPI's by a factor of 1.2 to 1.5
at low noise.

## 6. Low mass with noise (N1, diagnostic)

Mass at 0.5, 0.6, 0.8 and 1.0 of nominal, without noise and with 5 mm and 0.5 mm/s. In
Phase 3A several designs alternated the thrust at half mass. With noise:

- The linear model predicts a command spread that diverges as the fast eigenvalue
  approaches −1 (nominal LQR at half mass: eigenvalue −0.98, predicted 111 mN). The
  simulation gives 12.9 mN and a lag-one autocorrelation of −0.38 instead of −0.99:
  clipping at zero bounds the alternation, so the linear prediction is not usable here.
- Noise replaces the regular alternation by an irregular clipped signal of similar size.
  Ensemble LQR at half mass: 10.0 mN thrust SD and 39.9 mN/s variation without noise,
  12.7 mN and 32.7 mN/s with noise.
- Settled rates with noise fall at low mass for LQR and MPC (0.5 to 0.7 at half mass,
  0.8 to 0.9 at 0.6, 1 at 0.8 and above); the time in band stays above 0.98, so settling
  is lost through short excursions (the lowest value is 0.979). The nominal PID settles in 0.8 and 0.9; the ensemble
  PID in all realizations at every mass. The nominal MPPI does not settle at any mass at
  this noise level (bias 20.6 to 21.3 mm); the ensemble MPPI settles in 0.9 to 1.

## 7. Displacement (J)

No noise, −10 mN, 900 s. All 108 runs settled.

| Step (m) | Overshoot nominal PID / LQR / MPC / MPPI (%) | Overshoot ensemble (%) | Peak speed nominal / ensemble LQR (mm/s) | Minimum-time peak (mm/s) |
|---|---|---|---|---|
| 0.1 to 1 | 0 | 0 | 3.9 to 40.1 / 2.5 to 28.3 | 12.8 to 40.5 |
| 1.5 | 35.7 / 34.9 / 35.8 / 38.5 | 0.4 / 0 / 0 / 0 | 57.3 / 41.2 | 49.5 |
| 2 | 67.9 / 66.8 / 67.9 / 70.6 | 0.5 / 0 / 0 / 0.3 | 73.6 / 54.1 | 57.2 |
| 3 | 122 / 122 / 123 / 122 | 17.8 / 25.2 / 28.2 / 38.6 | 104 / 78.0 | 70.1 |
| 5 | 199 / 197 / 199 / 199 | 73.6 / 84.1 / 85.6 / 99.9 | 156 / 123 | 90.5 |

- The peak speed grows almost linearly with the step for every design, while the
  minimum-time peak grows as its square root. A design tuned at one step is therefore
  conservative below it and too fast above it. The crossing is at 1 m for the nominal
  designs and near 2 m for the ensemble ones.
- **Braking onset.** For steps of 0.5 m and more the distance left at peak speed equals
  $(K_v/K_p)\,v_\text{peak}$ within 5 % for all four architectures (for MPC and MPPI
  with the local gains), and the overshoot equals the stopping distance minus the
  distance left (ratio 1.00 to 1.05 wherever the committed overshoot exceeds 10 mm).
  The speed above which a design cannot stop is 39.8 to 41.0 mm/s (nominal) and 56.0 to
  62.8 mm/s (ensemble). MPC and MPPI, which could in principle plan the braking, behave
  like the linear law; a horizon too short to contain the stop is a possible reason and
  was not tested here.
- **Small steps.** The ensemble PID is slow: 363 s to settle a 0.1 m step and a bias of
  14 mm at 900 s (its integral state has to build the 10 mN equilibrium thrust through
  the slow mode). LQR, MPC and MPPI hold the same offset at every step (10.4, 10.2, 16.8
  mm nominal; 15.2, 15.2, 17.7 mm ensemble).
- Impulse is 9.0 N s for every design and step (momentum balance); the designs differ in
  control energy and variation.

## 8. Displacement and force (J2)

Steps 0.5, 1, 2, 5 m; forces −20 to −2 mN; 1200 s. Table `J2_displacement_force.csv`,
figures `J2_overshoot_beta`, `J2_committed_overshoot`.

- Overshoot is determined by the stopping-distance ratio $\beta = m v_\text{peak}^2 /
  (2\lvert F_d\rvert\,\Delta p)$ reached by the design. No condition with $\beta$
  above 0.92 is free of overshoot, and the committed overshoot predicts the measured
  one within 5 % in 107 of the 109 conditions with more than 10 mm. The two exceptions
  are ensemble PID cases with 11 and 20 mm that arise after the braking phase, from the
  integral state.
- The peak speed hardly depends on the force (nominal LQR at 1 m: 39.3 to 40.2 mm/s from
  −20 to −2 mN), so a weaker force raises the stopping distance as $1/\lvert F_d\rvert$:
  nominal designs at 1 m overshoot 0, 27 to 29, 88 to 91, 356 to 368 % at −10, −7.5,
  −5, −2 mN. At −2 mN and 5 m every design overshoots by 36 to 67 m. 36 runs end out of
  bounds, all at 2 or 5 m with −7.5 mN or weaker.
- A stronger force does not cause overshoot but leaves the designs without integral
  action outside the band: LQR, MPC and MPPI are bounded and not settled at −20 mN for
  every step, the ensemble ones and the nominal MPPI already at −15 mN (72 runs).
- The ensemble PID needs 579 to 1130 s to settle at −15 and −20 mN for a 0.5 m step.

## 9. Initial velocity (K)

- **1 m step, ±40 mm/s.** The nominal designs overshoot 57 to 92 mm at both +40 and −40
  mm/s and nothing at ±10 mm/s. A negative initial velocity does not only cost time: the
  designs accelerate longer and arrive faster (peak 43.3 mm/s against 39.7). The
  ensemble designs do not overshoot at any tested initial velocity.
- **Unavoidable overshoot.** For 0.25 m at 30 and 40 mm/s and 0.5 m at 40 mm/s the mass
  cannot stop in the distance; the lower bounds are 245, 630 and 380 mm. Every design
  equals the bound within 0.03 mm: all command zero thrust from the start. They differ
  afterwards: the other ensemble designs settle within 60 to 150 s, while the ensemble
  PID needs 752 to 810 s and is not settled at 900 s in one case (0.25 m, 40 mm/s, bias
  22.9 mm).
- **Translation.** Shifting the initial and reference positions by 3 m changes no
  metric for PID, LQR and MPPI (relative difference below $10^{-11}$) and at most 0.15 %
  for MPC (solver tolerance).

## 10. Combined uncertainty inside the training ranges (L)

128 new scenarios (seed 20261201, checked to share no scenario with the Phase 2A sets),
300 s, objective $J$ of Phase 2A per scenario.

| Design | Mean $J$ | Median | 95 % | CVaR (worst 20 %) | Worst | Settled | Objectives met | Overshoot median / max (%) |
|---|---|---|---|---|---|---|---|---|
| PID nominal | 12.3 | 6.6 | 33.5 | 36.9 | 142 | 0.97 | 0.41 | 17.7 / 185 |
| PID ensemble | 3.8 | 3.3 | 7.7 | 6.5 | 11.7 | 0.98 | 0.70 | 0.2 / 39 |
| LQR nominal | 13.2 | 7.7 | 33.2 | 37.0 | 136 | 0.97 | 0.10 | 17.8 / 185 |
| LQR ensemble | 5.9 | 5.3 | 10.0 | 9.7 | 15.1 | 0.85 | 0.13 | 0 / 52 |
| MPC nominal | 12.8 | 7.6 | 29.6 | 35.0 | 139 | 1.00 | 0.10 | 18.6 / 188 |
| MPC ensemble | 5.9 | 5.4 | 10.3 | 9.8 | 14.4 | 0.85 | 0.11 | 0 / 57 |
| MPPI nominal | 15.0 | 10.1 | 30.6 | 35.5 | 142 | 0.53 | 0.004 | 18.8 / 185 |
| MPPI ensemble | 7.2 | 7.8 | 10.5 | 10.8 | 16.8 | 0.58 | 0.05 | 0 / 69 |

Paired difference $\Delta J = J_\text{ens} - J_\text{nom}$ on the same scenario (bootstrap
95 % intervals over scenarios):

| Controller | Mean $\Delta J$ | Median $\Delta J$ | Scenarios improved | Median gain where improved | Median loss where worse |
|---|---|---|---|---|---|
| PID | −8.5 [−12.0, −5.7] | −3.6 [−5.6, −0.7] | 59 % | 9.2 | 1.3 |
| LQR | −7.3 [−10.6, −4.5] | −1.4 [−4.4, 1.1] | 55 % | 9.3 | 1.8 |
| MPC | −6.9 [−10.1, −4.2] | −1.3 [−4.4, 1.1] | 55 % | 9.1 | 1.7 |
| MPPI | −7.8 [−10.9, −5.4] | −3.1 [−5.5, −1.2] | 65 % | 7.2 | 0.8 |

- The result of Phase 3A on the 64-scenario test set is reproduced on an independent set
  twice as large: large gains in the scenarios where the nominal designs overshoot
  (mean overshoot term 7.1 to 7.3 nominal, 0.4 to 1.0 ensemble), small losses elsewhere,
  a median for LQR and MPC that cannot be distinguished from zero.
- The ensemble designs have a *larger* steady-state error in 72 to 97 % of the scenarios
  (PID, LQR, MPC; median +2.6 to +5.5 mm), and the ensemble LQR and MPC settle less
  often (19 scenarios not settled against 4 and 0). Three to five scenarios end outside
  the final-error bound at 300 s for the nominal designs (overshoot of 127 to 188 % not
  yet recovered); none for the ensemble ones.
- MPPI settles in about half of the scenarios in both families, because its offset is
  close to the band at the nominal force already.

## 11. Combined uncertainty over expanded ranges (M)

256 scenarios (seed 20261202), 900 s; each lies outside the training ranges in 2 to 7 of
the 7 varied quantities (10 scenarios in 2, 32 in 3, 65 in 4, 149 in 5 or more). $J$ is
undefined where a run left the bounds and in the one scenario whose initial velocity
cannot be stopped within the distance.

| Design | Bounded | Settled | Objectives met | $J$ defined | Mean $J$ | CVaR | Overshoot median / 95 % (%) | SS RMS median (mm) | Time in band (mean) |
|---|---|---|---|---|---|---|---|---|---|
| PID nominal | 0.88 | 0.62 | 0.15 | 225 | 23.3 | 52.1 | 49 / 474 | 7.5 | 0.82 |
| PID ensemble | 0.96 | 0.66 | 0.26 | 245 | 14.1 | 31.9 | 1.2 / 206 | 12.2 | 0.73 |
| LQR nominal | 0.88 | 0.43 | 0.04 | 225 | 24.4 | 52.6 | 49 / 473 | 13.7 | 0.68 |
| LQR ensemble | 0.95 | 0.31 | 0.08 | 242 | 16.8 | 34.1 | 1.5 / 227 | 19.8 | 0.50 |
| MPC nominal | 0.88 | 0.45 | 0.03 | 225 | 24.1 | 51.2 | 50 / 474 | 10.1 | 0.79 |
| MPC ensemble | 0.95 | 0.37 | 0.07 | 242 | 16.2 | 32.3 | 0.7 / 237 | 12.4 | 0.65 |
| MPPI nominal | 0.89 | 0.26 | 0.01 | 226 | 24.4 | 50.7 | 48 / 462 | 33.6 | 0.28 |
| MPPI ensemble | 0.95 | 0.38 | 0.04 | 241 | 17.1 | 34.6 | 0.2 / 254 | 22.5 | 0.46 |

Paired on the scenarios where both families have a defined $J$ (225 or 226; this leaves
out scenarios in which the nominal design left the bounds, which favours the nominal
family): mean $\Delta J$ −11.7 (PID), −9.7 (LQR), −10.0 (MPC), −9.4 (MPPI), all intervals
below −8; median −8.6, −7.0, −7.1, −7.7; improved in 88, 73, 73, 77 % of the scenarios.
Ensemble tuning kept 6 to 8 % more scenarios inside the bounds. It lowered the settled
rate of LQR by 12 points [7, 16] and of MPC by 7 [2, 13], and raised that of MPPI by 13
[8, 17]; the PID's change (+4 [−2, 9]) is not distinguishable from zero.

Mechanisms, from subsets of the scenarios (`M_subsets.csv`) and a rule-based label of
each scenario that did not settle (`M_unsettled_mechanisms.csv`, heuristic):

- **Weak opposing force and long steps: overshoot and loss of bounds.** With
  $\lvert F_d\rvert$ below 5 mN (33 scenarios) the nominal designs stay bounded in 42 %
  and the ensemble ones in 64 to 70 %; median overshoot 400 % and 170 to 220 %. With
  steps above 2 m the nominal bounded rate is 0.82 and the ensemble 0.91 to 0.94. This
  is the braking mechanism of Sections 7 and 8.
- **Strong opposing force or low effectiveness: structural offset.** Where
  $\lvert F_d\rvert/\eta$ exceeds 19.3 mN the settled rates are 0.13 and 0.11 (nominal
  LQR, MPC), 0.03 (ensemble LQR, MPC) and 0 (both MPPI), against 0.67 and 0.71 for the
  PIDs. Between 13.2 and 19.3 mN the nominal LQR settles in 0.57 and the ensemble LQR
  in 0.24, as the two thresholds predict. The offset is the most frequent label for
  LQR, MPC and MPPI (54 to 154 scenarios per design).
- **Noise.** With $\sigma_v$ above 1 mm/s the settled rates are 0.36 and 0.45 (PIDs),
  0.17 to 0.30 (LQR, MPC); with $\sigma_v \le 0.5$ mm/s 0.92 and 0.86 for the PIDs. For
  the PIDs the most frequent labels are the band being left intermittently (nominal, 55
  scenarios) and a bias beyond the band (ensemble, 55 scenarios), the clipping bias of
  Section 3 together with the slow integral mode.
- **Low mass** (below 0.8 of nominal, 43 scenarios): all ensemble designs stay bounded;
  the nominal ones in 0.88.

Representative scenarios (`M_poor_scenarios.csv`, figure `M_poor_scenarios`; PID and LQR
trajectories are simulated again from the recorded scenario and seeds):

| Case | Scenario | What happens |
|---|---|---|
| Largest gain of ensemble tuning | expanded-030: 1.65 m, −2.5 mN, +24 mm/s, 1.4 mm/s | Weak force: nominal designs overshoot 456 to 463 %, ensemble 179 to 234 %; $J$ 105 to 113 against 49 to 55. Still a poor outcome for both families. |
| Largest loss of ensemble tuning | expanded-228: 0.44 m, −12.7 mN, +29 mm/s, $\eta$ 0.89, 1.9 mm/s | Initial velocity uses 99 % of the stopping distance, so no design can do better in the transient; the ensemble PID then sits at +13.5 mm (nominal −4.1 mm), $J$ 17.5 against 11.0. |
| Worst remaining for both | expanded-044: 2.43 m, −4.4 mN, 13.9 kg, 14.9 mm, 1.8 mm/s | Higher mass and weak force: overshoot 398 to 406 % (nominal), 164 to 212 % (ensemble); afterwards a noise-induced bias of −42 to −64 mm for PID and LQR. |
| Unavoidable overshoot | expanded-112: 0.56 m, −4.8 mN, +26 mm/s | Stopping distance 1.45 times the step: every design overshoots 45.5 %, the physical minimum, and then settles. |

Figures: `L_distributions`, `M_distributions`, `M_paired_objective`,
`report_4_combined_uncertainty`.

## 12. Unexpected results

1. **Noise improves the outcome class of LQR and MPC** over a range of levels (Section
   1, item 4). The mechanism is clipping, and it was anticipated in direction (H4b) but
   not in its consequence for the settled and objectives-met rates.
2. **The PID's noise-induced bias is permanent.** The methodology expected the integral
   state to remove it at the rate of the slow mode. It does not, because the
   conditional-integration anti-windup stops integrating whenever the command is
   clipped. Diagnostic (`experiments/phase3b_pid_clipping_diagnostic.py`, one
   realization, 6000 s; exploratory, not part of the frozen plan):

   | PID | $\sigma_p$ | Bias 300 to 600 s (mm) | 1500 to 3000 s | 3000 to 6000 s | Same without anti-windup, 3000 to 6000 s |
   |---|---|---|---|---|---|
   | nominal | 20 mm | −7.7 | −9.8 | −10.8 | 0.1 |
   | ensemble | 20 mm | 0.6 | −2.4 | −3.7 | 0.4 |
   | nominal | 50 mm | −36.7 | −41.9 | −43.9 | −0.1 |
   | ensemble | 50 mm | −15.8 | −23.5 | −27.9 | 0.2 |

   The variant without anti-windup is not a design under test and was run only to
   identify the cause. The integral action of the frozen PID therefore does not give
   zero mean error once noise clips the command.
3. **A negative initial velocity causes overshoot** for the nominal designs (Section 9),
   contrary to H5b.
4. **The nominal MPPI loses settling inside the velocity-noise training range**, through
   a bias that grows with noise, the opposite direction to every other design.

## 13. Hypotheses

| | Hypothesis (short) | Verdict | Evidence |
|---|---|---|---|
| H1 | Lower position gain reduces amplification of position noise; designs without integral action keep a larger offset | Supported | Thrust SD at 5 mm: ensemble PID 2.2 against 5.2 mN, ensemble LQR 4.6 against 6.2 mN; offsets 15.2 against 10.4 mm. The error fluctuation itself is nearly the same in both families. |
| H2 | Velocity noise produces large thrust variation and clipping at 0.5 mm/s | Supported | Thrust SD 6.9 to 10.6 mN, zero thrust 10 to 31 % of the time (PID, LQR, MPC); not for MPPI (0 %). |
| H2b | Ensemble designs track slightly worse under velocity noise | Supported | Fluctuation at 0.5 mm/s: 1.23 against 1.11 mm (PID), 1.35 against 1.16 mm (LQR); long-run ratio 1.22 to 1.24 as predicted. |
| H3 | Settling is lost first by the designs whose offset is closest to the band | Mostly contradicted | Only the nominal MPPI behaves so. The ensemble LQR and MPC (15.2 mm) keep settling to 20 mm and 0.8 mm/s because clipping moves their bias towards zero, and they lose settling at the same level as, or later than, the nominal ones. The nominal PID does not outlast them (0 settled at 50 mm). |
| H4 | LQR and MPC have the same local noise sensitivity | Supported while unclipped | Thrust SD within 5 % up to 5 mm and 0.5 mm/s; at 2 and 4 mm/s MPC's bias is −0.2 and −7 mm against −28 and −85 mm. |
| H4b | Channels add in variance while unclipped; clipping shifts the mean error past zero; the PID removes the shift slowly | Supported, except the last part | Variance ratio 1.00 to 1.29 for PID and LQR; bias sign change measured; the PID does not remove the shift (Section 12). |
| H5 | Ensemble tuning generalizes better in displacement through lower peak speed; nominal overshoot above about 1 m, ensemble above about 2.3 m | Supported | Section 7; onset between 1 and 1.5 m and between 2 and 3 m. |
| H5b | Negative initial velocity costs time only; unavoidable overshoot equals the bound | Partly contradicted | Nominal designs overshoot 61 to 92 mm at −40 mm/s (1 m step). The bound is met within 0.03 mm. |
| H6 | In range: lower mean and tail, a little more than half of the scenarios improved. Expanded: fewer severe outcomes, less settling where the offset exceeds the band | Supported | Sections 10 and 11. For MPPI the settled rate rises instead. |

## 14. Comparison across architectures and tuning methods

- **PID.** Lowest error at low noise and the only architecture that settles under a
  changed force or effectiveness. Its integral action is slow (hundreds of seconds for
  small steps, changed forces and after unavoidable overshoot) and is defeated by
  clipping under strong noise.
- **LQR and MPC.** Indistinguishable in the unclipped noise response and in the maneuver.
  A structural offset governs their outcome class in every experiment with a changed
  force or effectiveness. MPC's knowledge of the thrust limit helps only under heavy
  velocity noise; its prediction does not help braking.
- **MPPI.** The least active actuator under noise and the largest offset; the nominal
  MPPI is the least robust design to noise in terms of settling, the ensemble MPPI
  among the most robust.
- **Tuning.** Ensemble tuning buys maneuver margin (speed about two thirds of the
  time-optimal one) and, for the PID, lower noise amplification. It pays with slower
  settling, a larger offset for LQR and MPC, and a lower settled rate for them in both
  combined experiments. It does not extend much beyond its training range in
  displacement: the margin is used up at about 2.3 m.

## 15. Limitations

- White Gaussian noise, independent between channels and samples, drawn at the control
  rate; no bias, drift, quantization, outliers or correlated noise. No filter or
  observer was added (by instruction), so the results describe raw-measurement feedback.
- The regulation window is 300 s long and underestimates stationary fluctuations by 9 to
  15 %. Biases of the PID measured in it are not stationary values.
- The analytical predictions hold for the unclipped loop; the clipping bias formula is
  an approximation that overestimates at high noise. MPC and MPPI are compared through
  local finite-difference gains only. The growth of the nominal MPPI's bias with noise
  is not explained.
- J, J2 and K are noise-free and have one run per condition (three seeds for MPPI);
  they carry no statistical uncertainty except for MPPI.
- The expanded ranges of M are hypothetical stress values chosen for this project. Rates
  in M depend on that choice and are not estimates for any real mission. The mechanism
  labels of M are a heuristic rule, not a measurement.
- Rates from 20 realizations have wide intervals (a rate of 1.0 has a 95 % lower bound
  of 0.84); differences of one or two realizations are not meaningful. No correction
  for multiple comparisons was made; intervals are descriptive.
- The outcome thresholds (20 mm band, 10 m and 0.1 m bounds) are those of Phase 3A.
  Several conclusions about "settled" for LQR, MPC and MPPI depend on how close their
  offset is to the 20 mm band.
- One design per architecture and family; results do not extend to other tunings.

## 16. Decisions made without guidance

- Levels beyond the requested ones: 0.5 mm/s (edge of the training range) in H; the
  joint grid as 6 × 6 with edges reused from G and H; steps of 0.1 to 5 m; forces of −20
  to −2 mN in J2; initial velocities to ±40 mm/s with three unavoidable-overshoot cases
  and a translation check.
- Experiments N1 (low mass with noise) and N2 (12 000 s runs for the covariance check)
  were added to the plan before the runs.
- Regulation statistics use 300 to 600 s of a 600 s run; maneuver experiments run 900
  or 1200 s; L uses the 300 s of the Phase 2A objective, M 900 s.
- MPPI controller seeds: 2 in the large experiments, 1 in I and N1, to bound the cost.
- Sizes of the scenario sets (128 and 256) and the expanded ranges
  (`config/ensembles/phase3b.yaml`).
- $J$ is reported as undefined, not as a penalty value, for runs that left the bounds
  and for the scenario that cannot be stopped; paired comparisons use the scenarios
  where both are defined, and the bounded rates are reported beside them.
- After the runs: the PID anti-windup diagnostic (Section 12) and the choice of the four
  representative scenarios of M. One analysis defect was fixed after the first complete
  pass: the three datasets joined for the 6 × 6 grid reuse condition identifiers, which
  are now prefixed by the dataset.

## 17. Implications for Phase 3C

- The update rate interacts with noise in two ways that Phase 3C should separate: the
  direct term $K_v\sigma_v$ does not depend on the rate, while the loop term and the
  low-mass alternation do. A lower rate brings the fast eigenvalue closer to −1.
- Clipping at zero thrust is active in most noisy conditions; computation-setting
  comparisons at $\sigma_v \ge 0.2$ mm/s will measure the clipped loop.
- MPC and MPPI do not use their horizon to brake. Horizon length is the natural factor
  to test against the displacement results of Section 7.
- MPPI's bias and its dependence on noise deserve a sample-count and temperature study;
  the seed-to-seed variation is small enough that two seeds suffice at these settings.
- If the PID is to be used with noisy measurements, its anti-windup rule is the first
  thing to revisit. This is a design change and was not made here.
- No filtering was tested. Any Phase 3C comparison of computation cost should state that
  a measurement filter would change the noise results for all four architectures.

## 18. Reproduction

    python experiments/make_ensembles.py config/ensembles/phase3b.yaml
    python experiments/run_experiment.py config/experiments/phase3b/*.yaml --workers 12
    python experiments/phase3b_audit.py
    python experiments/phase3b_analysis.py                 # tables, figures, numbers.json
    python experiments/phase3b_pid_clipping_diagnostic.py   # exploratory, Section 12
    python -m pytest -m "slow or not slow"

The runs used 18.9 core-hours on three shared 12-core hosts. Per-run caches and stored
trajectories are not in the repository; the tables and figures are produced from
`runs.csv` of each dataset, except the time-history figures and the trajectories of the
representative scenarios, which need the trajectories or simulate again.
