# Frozen requirements of the integrated CubeSat benchmark

This file states the performance requirements and benchmark objectives used to tune and
evaluate the four controller families on the integrated model (four reaction wheels and
one thruster). The values were fixed in the configuration files listed below before any
controller search was run, and no value was changed afterwards. The requirements are
engineering benchmark choices of this project. They are not mission requirements, and
none of them is derived from a real mission.

Evidence labels used in the project documents: [A] assumption, [V] verified numerically
by a test, [E] result of a numerical experiment, [P] taken from a publication, [U]
unverified.

## 1. Where the values live

| What | File |
|---|---|
| Settling bands, steady-state window, slew-rate limit, momentum warning level | `metrics:` section of every scenario in `config/integrated/scenarios/` |
| Objective scales, weights, penalties, risk aggregation | `config/integrated/tuning/objective.yaml` |
| Classification objectives ("objectives met") | `cubesat_sim/integrated/objective.py` (`OBJECTIVES`) |

## 2. Task

The spacecraft must point its thrust axis along a given inertial positioning axis **a**
and move a given distance along that axis, against a constant force that no controller
is told about.

- Reference attitude: the shortest rotation that puts the body thrust axis on **a**.
- Reference position: `p_ref` along **a**, reference velocity zero.
- Nominal combined maneuver: 20° initial attitude error about [1, 1, −1], initial body
  rates [0.2, −0.15, 0.1] deg/s, initial wheel momenta [2, −1, 1.5, −0.5] mN·m·s, 1 m
  step, −10 mN force along **a**, 300 s.

The −10 mN force is a hypothetical benchmark condition [A]. It is not an orbital
environment force. It exists because the task prescribes a fixed attitude reference: with the
thrust axis held on **a**, the unidirectional thruster cannot decelerate the spacecraft,
so some opposing force is needed for a position step to be a well-posed regulation task.
The spacecraft itself could brake by turning its thrust axis around; that takes at least
360 s at the rate limit R4 and is not part of the task or of any controller
(`docs/integrated_model.md`, Section 4).

## 3. Requirements

| # | Quantity | Requirement | Kind | Source |
|---|---|---|---|---|
| R1 | Wheel torque | \|u_i\| ≤ 4 mN·m | hard, enforced by the plant | BCT RWp015 maximum torque [@bct_rw_2025] [P] |
| R2 | Wheel momentum | \|h_i\| ≤ 15 mN·m·s | hard, enforced by the plant | BCT RWp015 maximum momentum [@bct_rw_2025] [P] |
| R3 | Thrust | 0 ≤ F ≤ 100 mN | hard, enforced by the plant | project selection of a published thrust class [@ecaps_100mn; @vacco_argomoon] [A] |
| R4 | Body rate during a slew | \|ω\| ≤ 0.5 deg/s | soft: every controller is designed to respect it, the plant does not enforce it, and the excess is measured | historical attitude model of this project [A]; no source gives this value, and published rates for this size are 3 to 10 deg/s (`docs/literature_review.md`, Section 4.3) |
| R5 | Wheel momentum warning level | \|h_i\| ≤ 0.8 h_max | soft: measured and penalized | project assumption [A] |
| R6 | Attitude settling band | error ≤ 60 arcsec and rate ≤ 0.01 deg/s, held 10 s | evaluation | project assumption [A] |
| R7 | Translation settling band | \|position error\| ≤ 20 mm and \|velocity\| ≤ 2 mm/s, held 10 s | evaluation | Phases 1–3 of this project [A] |
| R8 | Steady-state pointing | RMS attitude error ≤ 30 arcsec over the last 60 s | benchmark objective | project assumption [A] |
| R9 | Steady-state rate | RMS body rate ≤ 0.01 deg/s over the last 60 s | benchmark objective | project assumption [A] |
| R10 | Steady-state position | RMS error ≤ 10 mm over the last 60 s | benchmark objective | Phases 1–3 [A] |
| R11 | Steady-state velocity | RMS axial velocity ≤ 1 mm/s over the last 60 s | benchmark objective | Phases 1–3 [A] |
| R12 | Overshoot | ≤ 5 % of the displacement | benchmark objective | Phases 1–3 [A] |
| R13 | Residual lateral speed | ≤ 1 mm/s at the end of the run | benchmark objective | project assumption [A] |

A run is **settled** only if both settling bands (R6 and R7) are entered and held. A run
**meets the objectives** if it is settled, R4 is not exceeded by more than 0.05 deg/s,
and R8 to R13 hold.

### Why R13 exists

No actuator can push the spacecraft sideways at a given attitude. Any thrust delivered
while the thrust axis is off the positioning axis leaves a lateral velocity. Removing it
later requires tilting the thrust axis on purpose while thrusting, which the prescribed
task and the implemented controllers do not do (`docs/integrated_model.md`,
Section 4.4); left uncorrected, the spacecraft drifts away from the axis without bound. Thrust of impulse I at a
pointing error θ leaves a lateral speed of I sin θ / m. R13 bounds that loss. It also
makes the attitude and translation tasks genuinely coupled: a controller that thrusts
early gains time and loses lateral accuracy.

## 4. Compatibility of the requirements

The checks below use the nominal plant. They are in `experiments/integrated_analysis.py`
and its output `results/integrated/analysis/`.

- **Slew rate against wheel momentum.** A body rate of 0.5 deg/s about the axis of
  largest inertia stores J ω = 0.1192 × 0.00873 = 1.04 mN·m·s in the body, which the
  wheels must absorb. The wheel set can absorb 34.6 mN·m·s about each body axis
  (`plant.momentum_capacity`). R4 therefore uses about 3 % of the capacity and is
  compatible with R2 and R5 when the wheels start below 30 % of h_max.
- **Slew rate against wheel torque.** The wheel set delivers at least 6.5 mN·m about any
  direction (9.2 mN·m about each body axis). Reaching 0.5 deg/s then takes at most
  0.16 s. Torque is not the limit of a
  slew; the rate limit is.
- **Slew time against translation time.** A 20° error at 0.5 deg/s takes at least 40 s.
  During a slew without thrust the −10 mN force moves the spacecraft 0.73 m backwards
  and gives it 36 mm/s. The following translation then takes about 71 s at best, against
  49 s from rest. The combined maneuver takes about 111 s (40 s + 71 s) if the thruster
  waits for alignment, so a 300 s run leaves room to settle. (An earlier version of this
  line said 80 s, an arithmetic slip; no requirement value depends on it.)
- **Pointing against lateral speed.** The translation needs about 5.8 N·s of thrust
  impulse in total over 300 s (0.01 N × 300 s for the hold plus the maneuver). At a
  constant pointing error of 30 arcsec (R8) that impulse leaves 0.08 mm/s, far inside
  R13. R13 is therefore decided by the thrust delivered during the slew, not by the
  steady pointing error.
- **Controller update rate.** All controllers run at 2 Hz (T_c = 0.5 s), as in the
  translational study. Section 5 checks that this rate is suitable for the attitude
  loop.

## 5. Suitability of the 2 Hz update rate

The translational study used 2 Hz. The attitude dynamics are faster than the
translational dynamics, so the rate was checked again instead of reused.

- The rate limit caps the useful closed-loop bandwidth. With an error-saturated law the
  attitude loop is linear only inside roughly θ ≈ 2 ζ ω_max / ω_n. Natural frequencies
  of 0.05 to 1 rad/s were allowed in the search. At 1 rad/s, ω_n T_c = 0.5, which is
  inside the stability range of the sampled double integrator with a zero-order hold
  (checked for the selected designs in `results/integrated/analysis/`).
- One update interval at full wheel torque changes the body rate by up to
  τ T_c / J = 0.00924 × 0.5 / 0.0458 = 0.10 rad/s = 5.8 deg/s about the body z axis,
  more than eleven times the rate limit. A controller that saturates the wheels can therefore break R4 within a
  single interval at 2 Hz. The linear laws avoid this by keeping their gains low; the
  optimizing controllers must learn it through the soft penalty. The update-frequency
  experiment (Phase 3C set) measures the sensitivity.

The conclusion is that 2 Hz is usable but not generous for the attitude loop, and that
results at other rates are needed before saying anything general. The update-frequency
experiment provides them.

## 6. What the requirements do not cover

Orbital dynamics, gravity gradient and other environment torques as models, momentum
unloading, flexible modes, propellant use, sensor and estimator dynamics, thruster
minimum impulse and misalignment. The disturbance torque in the experiments is a
constant or sinusoidal benchmark load, not an environment model.
