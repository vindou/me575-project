# Tuning of the integrated controllers

How the eight frozen designs of the integrated model were obtained: four controller
families (PID, LQR, MPC, MPPI), each tuned once on the nominal combined maneuver and
once on an ensemble of scenarios. The method is that of the translational-only study
(`docs/tuning_methodology.md`, `docs/ensemble_tuning.md`) with a new objective and new
ensembles; the search code is the same (`cubesat_sim/ensemble_tuning.py`).

Results in numbers: `results/integrated/tuning/summary.md` (generated from the search
reports by `experiments/tuning_summary.py`). Section 6 quotes the main ones.

All tuning is numerical optimization on simulated runs.

## 1. Objective

One objective for every controller (`cubesat_sim/integrated/objective.py`,
`config/integrated/tuning/objective.yaml`). Per run it is the weighted sum of thirteen
dimensionless terms, each a metric divided by a scale:

| Group | Term | Metric | Scale |
|---|---|---|---|
| Translation | tracking | integral of the absolute axial error | step × 1.2 T_char |
| | steady | steady-state RMS position error | 10 mm |
| | velocity | steady-state RMS axial velocity | 1 mm/s |
| | overshoot | overshoot fraction | 5 % |
| | actuation (weight 0.5) | thrust energy and thrust variation | F_max × force × T; 1 N per 300 s |
| Attitude | att_tracking | integral of the attitude error | 1.5 × (θ₀ T_slew / 2) + 10 deg·s |
| | att_steady | steady-state RMS attitude error | 30 arcsec |
| | att_rate | steady-state RMS body rate | 0.01 deg/s |
| | slew | peak body rate above the 0.5 deg/s limit | 0.1 deg/s |
| | wheels (weight 0.5) | wheel torque energy and variation | four wheels at 25 % torque; 0.02 N·m per 300 s |
| | momentum | peak wheel momentum above 0.8 h_max | 0.2 h_max |
| Coupling | lateral | final lateral speed | 1 mm/s |
| Both | settling | settling time of the later subsystem; 5 if either does not settle | 2.5 T_char |

T_char is the time of the simplest feasible strategy for the scenario: slew at the rate
limit with the thruster off (during which the external force moves the spacecraft), then
translate in minimum time. It is a scale, not a bound.

A design cannot score well by serving one subsystem only: both have tracking and
steady-state terms with equal weights, the settling term needs both, and the lateral
term charges the coupling between them.

A run is **infeasible** (and its candidate is rejected) if a value is not finite, an
actuator limit is violated or the axial error exceeds 10 m. A run that stays bounded
without settling is feasible and pays the penalty of 5.

Over a set of runs the score is J = 0.7 × mean + 0.3 × CVaR(worst 20 %). Selection among
finalists uses J on the validation set plus the regulation score on the long-duration
set (steady-state terms, momentum, and the penalty if the bands are not held to the
end).

## 2. Scenario sets

`config/integrated/ensembles/` (definitions recorded, generated with fixed seeds by
`experiments/make_ensembles.py`; scrambled Sobol sampling).

| Set | Scenarios | Duration | Used for |
|---|---|---|---|
| nominal (train, validation, regulation) | 1 each: the nominal combined maneuver | 300 s; 1500 s | nominal family |
| train | 16 (the nominal maneuver and 15 sampled) | 400 s | ensemble family: ranking |
| validation | 16 | 400 s | ensemble family: selection among finalists |
| regulation | 4 | 1500 s | ensemble family: selection (long-duration score) |
| test | 32 | 400 s | never read by a search; Recovery 3B |
| regulation_test | 4 | 3000 s | never read by a search; Recovery 3B |

Sampled ranges (engineering assumptions, not literature values):

| Variable | Range |
|---|---|
| true mass | 9.9 to 12.1 kg |
| true principal moments / nominal | 0.9 to 1.1, each axis |
| thrust effectiveness, wheel effectiveness | 0.9 to 1.1 |
| axial force | −15 to −5 mN |
| constant body torque (random direction) | 0 to 2 µN·m |
| displacement | 0.5 to 2 m |
| initial axial velocity | −10 to 10 mm/s |
| initial attitude error (random axis) | 0 to 30° |
| initial body rate (random axis) | 0 to 0.3 deg/s |
| largest initial wheel momentum | 0 to 0.3 h_max |
| tilt of the positioning axis from inertial +z | 0 to 30° |
| noise: position, velocity, attitude, rate | 0 to 5 mm, 0 to 0.5 mm/s, 0 to 20 arcsec, 0 to 0.002 deg/s |

The nominal plant, which the controllers are designed for, never varies.

The ensemble runs are 400 s, not 300 s: the slowest sampled maneuver has
T_char = 158 s, and a 300 s run would not have left it time to settle.

## 3. Search

For each controller: sample the search space, score on a growing part of the training
set and keep the best at each stage, refine around the best sampled candidate, then
score the finalists on the validation and regulation sets and select the one with the
lowest combined score. Search spaces and budgets: `config/integrated/tuning/*.yaml`.

| Controller | Tuned parameters |
|---|---|
| PID (8) | attitude ω_n, ζ, integral pole; slew-rate limit; thrust gate; axial K_p, K_i, K_d |
| LQR (6) | attitude error and rate weights; slew-rate limit; thrust gate; axial Bryson position and velocity limits |
| MPC (13, 14 in round 2) | horizon, iterations per update, eleven cost weights; round 2 adds the wheel/thrust variable scale |
| MPPI (19) | horizon, samples, rounds, noise knots, two noise levels, annealing factor, temperature, eleven cost weights |

Update interval 0.5 s for all. The PID and LQR searches evaluate 3 600 candidates each;
the MPC and MPPI searches evaluate far fewer (about 100 to 200 per round) because one of
their runs costs several hundred times more. This difference in search effort is a
property of the study and is reported with the results.

## 4. Second search round for MPC and MPPI

The first round ended with a clear defect for both optimizing controllers, and its cause
was found before any test data was read.

**MPC.** The first-round ensemble design settled none of the 16 training scenarios: it
held a steady position offset of about 34 mm, outside the 20 mm band. The offset is not
a structural limit of a disturbance-blind MPC. For the cost weights in use, a converged
optimizer would hold an offset of a few millimetres. The optimizer was not converging:
with a fixed, small number of L-BFGS iterations per update, the thrust variable was
under-optimized next to the four wheel variables. Two settings control this, the
iteration count and the relative scaling of wheel and thrust variables (`wheel_scale`).
On three training scenarios the first-round nominal design gave offsets of 6 to 10 mm
with the default scale 0.005, 2 to 6 mm with scale 0.001 or with 60 iterations, and 32
to 35 mm with scale 0.02.

Round 2 therefore added `wheel_scale` to the search space, allowed 40 iterations,
narrowed the cost-weight ranges around the first-round results, and pinned both
first-round selections as candidates.

**MPPI.** The first-round designs sat at the edge of the ranges that control sampling
resolution: the smallest wheel noise, the fewest noise knots, the most samples, the
highest temperature. Round 2 extended those ranges (wheel noise down to 2×10⁻⁴ of the
torque limit, up to 1024 samples) and raised the lower bounds of the
lateral-speed and slew-rate weights, whose correlation with the corresponding objective
terms in round 1 was strong (−0.8 for the lateral weight).

In round 2 the MPPI was restricted to a 10 s horizon and 8 rounds per update, for both
families. With 16 rounds or a 20 s horizon the searches and the experiments that follow
would have taken several hours on the available hosts. This is a compute limit of the
study: a longer horizon or more rounds were not shown to be worse, they were not
affordable.

**Selection across rounds.** Both rounds score their finalists on the same validation
and regulation sets with the same seeds. The frozen design of a controller is the
selection of the round with the lower combined score
(`experiments/freeze_designs.py`).

Both rounds read only the training, validation and regulation sets. The test sets were
generated before tuning and were not opened until the designs were frozen.

## 5. Frozen designs

`config/integrated/control/nominal.yaml` and `ensemble.yaml` hold the eight designs.
`config/integrated/control/frozen.json` records the SHA-256 of each file and of each
design's settings and the search report each design came from.
`python experiments/freeze_designs.py --check` verifies them against the reports. The
historical control files of the translational-only study (`config/control/`) are
unchanged.

## 6. Results

See `results/integrated/tuning/summary.md` for the full tables (objective per set,
objective terms, selected settings, settings at a range boundary, search expenditure).
The main numbers are quoted in `docs/recovery_results.md`, Section 2.
