# Integrated physical model: four reaction wheels and one thruster

This is the model of the approved project: a 6U CubeSat whose attitude is controlled by
four reaction wheels and whose position is controlled by one unidirectional thruster
fixed in the body. The direction of the thrust in inertial space is set by the attitude,
so the two problems are coupled. Code: `cubesat_sim/integrated/`. Tests:
`tests/test_integrated_plant.py`.

The one-dimensional thruster model of Phases 1 to 3 (`cubesat_sim/thruster1d.py`,
`docs/physical_model.md`) is kept unchanged as the reduced-order model along the
positioning axis. The attitude-only model (`cubesat_sim/attitude/`) is kept for the
literature benchmark.

Evidence labels: [A] assumption, [V] verified numerically by a test, [P] publication.
Citation keys refer to `docs/references.bib`; `docs/literature_review.md` gives the
literature basis and the provenance class of every parameter (its Section 7).

## 1. State, inputs and frames

- Inertial frame I. Body frame B at the centre of mass.
- Quaternion q = [q_x, q_y, q_z, q_w], scalar last, rotating body vectors into the
  inertial frame: v_I = R(q) v_B.

| Symbol | Meaning | Size | Unit |
|---|---|---|---|
| r | position of the centre of mass, inertial | 3 | m |
| v | velocity, inertial | 3 | m/s |
| q | attitude | 4 | – |
| ω | angular velocity of the body, body frame | 3 | rad/s |
| h | wheel angular momenta about their spin axes, relative to the body | 4 | N·m·s |

The state is x = [r, v, q, ω, h], 17 numbers and 16 degrees of freedom. The command is
u = [u_w (4 wheel motor torques, N·m), u_F (thrust, N)]. Every controller commands all
five actuators.

## 2. Equations of motion

    ṙ = v
    m v̇ = R(q) b_T F + F_ext
    q̇ = ½ q ⊗ [ω, 0]
    J ω̇ = −ω × (J ω + A h) + A u + r_T × (b_T F) + τ_ext
    ḣ = −u

- J is the inertia of the whole spacecraft with the wheels locked. The total angular
  momentum in the body frame is J ω + A h.
- A is the 3×4 matrix whose columns are the wheel spin axes. The body torque of the
  wheels is τ = A u; each wheel's momentum changes by the opposite of its motor torque.
- b_T is the thrust direction in the body and r_T the point where the thrust acts. With
  r_T = 0 the thrust produces no torque.
- F_ext is an external force in the inertial frame and τ_ext an external torque in the
  body frame. Both are zero in every controller's model.

This is a rigid body in free space. There is no gravity, no orbit, no gravity-gradient
torque, no flexible mode and no propellant mass change [A].

### Actuator limits (in the plant)

    F = η_T F_max clip(u_F / F_max, 0, 1)
    u_i = η_w,i · block(clip(u_w,i, −u_max, u_max), h_i)

`block` sets a wheel torque to zero when |h_i| ≥ h_max and the torque would increase
|h_i| further. η_T and η_w are the effectiveness factors of the true plant (1 in the
nominal plant). Because the block is evaluated inside the integrator, a wheel can pass
h_max by at most u_max Δt in one step; the metrics allow exactly that margin.

### Integration

Fixed-step fourth-order Runge–Kutta with the commands held over each step, then the
quaternion is normalized. No state is clipped. Step Δt = 0.05 s. [V] The tests check
fourth-order convergence, conservation of the inertial angular momentum without external
torque to integration accuracy (residual below 2e-9 N·m·s over 30 s with all wheels
driven, falling with the order of the integrator when the step is reduced), the linear
momentum balance, and
agreement with the attitude-only model and with the 1D model in their special cases.

## 3. Parameters

File: `config/integrated/plant/cubesat_6u.yaml`.

| Parameter | Value | Source |
|---|---|---|
| Mass m | 11 kg | selection below the 12.00 kg typical maximum of a 6U [@cds_rev14_1] [A] |
| Inertia J | diag(0.1192, 0.0917, 0.0458) kg·m² | calculated for a uniform box 0.1 × 0.2 × 0.3 m at 11 kg [A]; the box is an idealization, see below |
| Wheel axes | pyramid, 35.26° from the body xy plane, azimuths 45°, 135°, 225°, 315° | geometry as in Navabi and Hosseini [@navabi2018modares] [P]; the angle maximizes the worst-direction torque and momentum of the array [@markley2010envelopes] [P] and gives A Aᵀ = (4/3) I [V] |
| Number of wheels | 4 | selection [A]; four wheels are common for fault tolerance [@nasa_soa_gnc], flown 6U spacecraft read in the review used three |
| Wheel torque limit u_max | 4 mN·m | BCT RWp015 datasheet [@bct_rw_2025; @nasa_soa_gnc] [P] |
| Wheel momentum capacity h_max | 15 mN·m·s | BCT RWp015 datasheet [@bct_rw_2025; @nasa_soa_gnc] [P] |
| Thrust at full duty F_max | 100 mN | selection [A]; a thrust class that exists and has flown on 6U spacecraft [@ecaps_100mn; @vacco_argomoon] |
| Thrust between 0 and F_max | continuous | average of a pulsed thruster [A]; see below |
| Thrust direction b_T | body +z (long axis) | project assumption [A] |
| Thrust offset r_T | 0 | project assumption [A] |

What the sources do not support (`docs/literature_review.md`, Sections 4, 5 and 7):

- **Geometry and inertia.** The 6U envelope of the design specification is
  100.0 × 226.3 × 366.0 mm [@cds_rev14_1], not 0.1 × 0.2 × 0.3 m, and no source
  supports a uniform mass distribution. A uniform box of the specification envelope at
  11 kg would have diag(0.170, 0.132, 0.056) kg·m², 1.22 to 1.44 times the values used;
  the one measured 6U inertia found differs again [@pong2018asteria]. The experiments
  vary the inertia by factors of 0.5 to 2.0.
- **Wheel size.** The manufacturer pairs the 15 mN·m·s wheel class with a 3U and the
  50 mN·m·s class with a 6U [@bct_adcs_2025]. The wheel limits are published values;
  their use on a 6U is this project's selection. The torque limit is taken as
  independent of wheel speed, and friction and imbalance are not modelled.
- **Continuous thrust.** Thrusters of this class are on-off devices with a minimum
  impulse bit of about 5 mN·s [@ecaps_100mn; @kilcoin2022ascent]. The model commands
  the average thrust over an update interval, as pulse modulation does in its linear
  range [@song1999pwpf; @mcelrath2023lfl]. With one pulse per 0.5 s interval the
  smallest non-zero average would be about 10 mN, which is the thrust that holds
  position against the benchmark force; the fine modulation around that level in the
  results is finer than such hardware could deliver (by arithmetic, not simulated).

Properties of the wheel set [V]:

- rank A = 3; the pseudoinverse is A⁺ = ¾ Aᵀ; A A⁺ = I.
- Null vector n = ½ [1, −1, 1, −1]: wheel torques along n produce no body torque and
  only move momentum between the wheels.
- The minimum-norm allocation u = A⁺ τ never excites the null direction.

## 4. Actuator authority: four levels

What this spacecraft "can do" depends on the level at which the question is asked. The
project documents keep four levels apart. The first two are properties of the hardware
model, the third is a property of the control task that was prescribed and implemented,
and the fourth is a property of the spacecraft that this project analysed but did not
demonstrate.

### 4.1 Unilateral body-frame thrust (actuator)

The thruster produces a force F b_T with 0 ≤ F ≤ F_max along one body direction. No
actuator produces a force along −b_T or perpendicular to b_T. This is a hard limit,
enforced by the plant [V].

### 4.2 Instantaneous translational underactuation (model, at one instant)

At a given attitude q the set of forces the spacecraft can produce is the segment
{R(q) b_T F : 0 ≤ F ≤ F_max}: one-dimensional and one-sided, for three translational
degrees of freedom. At that instant the spacecraft cannot decelerate along the thrust
direction and cannot accelerate sideways. Rotation about the thrust axis (roll) has no
effect on the translation. Spacecraft of this kind are called underactuated in
translation; the inertial thrust direction is commanded through the attitude
[@hakima2020concurrent; @oland2013underactuated; @muralidharan2017concurrent;
@wu2009integrated].

### 4.3 Authority under the prescribed attitude reference (the task of this project)

The task of this project prescribes one constant attitude reference q_ref with
R(q_ref) b_T = **a** for the whole run (Section 5). All four controller families
regulate to that reference. None of them generates an attitude reference, and none
plans a reorientation. Under this prescription, with pointing error θ:

    axial acceleration     (F cos θ + F_d) / m,   between F_d / m and (F_max + F_d) / m at θ = 0
    lateral acceleration   F sin θ / m,           small because θ is kept small

So, **in this task**, the thruster can only speed the spacecraft up along **a**;
deceleration along **a** comes only from the external force F_d < 0; and a lateral
velocity left by thrust delivered off the axis is not corrected afterwards. These three
statements describe the prescribed task and the implemented controllers. They are not
limits of the spacecraft.

### 4.4 Maneuver-level reachability through reorientation (spacecraft; analysed, not demonstrated)

The wheels give torque about all three body axes (Section 3), so within their torque and
momentum limits the thrust axis can be pointed in any inertial direction. Over a
maneuver the thrust can therefore be delivered in any direction, including opposite to
the velocity (a braking burn after a 180° slew) and perpendicular to **a** (a lateral
correction). Turning a single thrust axis before each burn is flown practice: CanX-4
and CanX-5 slewed their one thrust axis to the commanded direction before every thrust,
by up to 180° within 60 s [@roth2016canx45; @bonin2015canx45], and their design
included an arresting burn obtained by slewing the thrust axis against the velocity
[@eyer2009thesis]. Control laws that steer the thrust axis towards a desired force
direction while thrusting are published for this class of spacecraft
[@hakima2020concurrent; @oland2013underactuated]. No source read contains a
controllability theorem for it (`docs/literature_review.md`, Section 2.4). Braking and lateral correction are therefore available to this
spacecraft in principle; what they cost is time, set by the slew rate.

The figures below are analytical (by analysis). **No reorientation maneuver was
simulated in this project, and no attitude-reference generator or maneuver planner
exists in the code.**

- **Time to reverse the thrust direction.** A 180° slew at the rate limit of R4,
  0.5 deg/s, takes at least 360 s (the wheels reach that rate in 0.16 s, so the ramps do
  not matter). R4 is a requirement of this project [A], not a hardware limit, and no
  source gives this value: published rates for spacecraft of this size are 3 to
  10 deg/s (CanX-4/-5: 180° in 60 s [@roth2016canx45]; a 14 kg 6U attitude unit: up to
  10 deg/s [@bct_adcs_2025]). At 3 deg/s the reversal would take 60 s. The wheel
  set alone would allow far higher rates: for an idealized single-axis rest-to-rest slew
  about a transverse body axis, starting with empty wheels and limited only by the
  wheel-set torque (9.24 mN·m) and momentum (34.6 mN·m·s), 180° takes about 12 to 15 s
  (peak rate 17 to 22 deg/s). That figure ignores gyroscopic coupling, settling, stored
  momentum and any margin, and is a lower bound, not an expected performance.
- **Rest-to-rest translation without an external force.** A maneuver that starts and
  ends at rest must deliver zero net impulse, so its thrust directions cannot all lie
  in one open hemisphere, and the thrust axis must sweep at least 180° between the first
  and last burn. Under R4 any such maneuver therefore takes at least 360 s, whatever the
  strategy. The simplest one (burn along **a**, slew 180°, equal burn) moves 1 m in
  about 361 s with two 0.31 s burns at full thrust and a coast at 2.8 mm/s. With the
  wheel-set-limited slew of about 15 s instead, the same strategy takes about 25 s.
  These are lower bounds from a point-mass calculation; they are inside the 600 s runs
  of the experiments but were not attempted.
- **Reorientation when the benchmark force is present.** With the −10 mN force a
  reversal is not attractive at the 1 m scale: during a 360 s slew without thrust the
  force would move the spacecraft 58.9 m (F_d t² / 2m) and give it 0.33 m/s. The
  benchmark force already brakes at 0.91 mm/s², which is why the prescribed task does
  not need a reversal. The dependence of the experiments on that force for braking
  follows from the fixed attitude reference together with R4, not from the actuator
  set.
- **Lateral velocity.** Tilting the thrust axis by θ towards the direction opposite to
  the lateral velocity, with the thrust chosen so that the axial force stays balanced
  (F cos θ = |F_d|), gives a lateral deceleration of |F_d| tan θ / m. For θ = 5° that is
  0.080 mm/s², which removes 1.4 mm/s in 18 s and 6.2 mm/s in 78 s (the range left by
  MPC and MPPI in the nominal maneuver), plus at least 10 s for each 5° slew under R4.
  During the correction the pointing error is θ, far outside the 30 arcsec objective
  (R8), and the lateral position reached in the meantime is not brought back. A
  lateral correction is therefore possible but requires leaving the prescribed
  attitude reference on purpose.

### 4.5 What has and has not been shown

- Shown by test [V]: the force acts along R(q) b_T only and is one-sided; the wheels
  give full-rank torque.
- Shown by a local linear rank test [V] (`results/integrated/analysis/analysis.md`):
  the linearization about an aligned state with a constant 10 mN thrust has full rank
  (12 of 12); with the thruster off the lateral states are not reached (8 of 12). The
  rank test assumes a two-sided, unbounded input and is not a controllability proof for
  the one-sided, bounded thruster.
- Not shown: controllability or reachability of the translation at maneuver level,
  braking by reorientation, and lateral correction by re-pointing. Section 4.4 gives the
  argument and the time bounds only.
- The wheels exchange momentum with the body and cannot change the total angular
  momentum. A constant external torque fills them in a finite time, and nothing in this
  model empties them (no magnetorquers or thrusters for unloading are modelled). This is
  a limit of the modelled actuator set.

No result of this project is a statement about six-degree-of-freedom controllability or
flight readiness.

## 5. Reference and scenario

A scenario gives a positioning axis **a** (inertial unit vector) and a target p_ref for
p = **a**·r. The reference attitude q_ref is the shortest rotation that puts b_T on
**a**, so the reference is physically compatible by construction: R(q_ref) b_T = **a**.
A deliberate offset can be added to study incompatible references.

Scenario files (`config/integrated/scenarios/`) have the same sections as the 1D ones and
the key `model: cubesat`. The nominal plant is what controllers are designed for; the
true plant is what is simulated and may differ in mass, inertia (scaled moments, rotated
principal axes), wheel and thruster effectiveness, limits and thrust offset.

Disturbances (`cubesat_sim/integrated/wrench.py`): force components along **a** (same
formats as the 1D model), forces along any inertial direction, and body torques;
constant, sinusoidal, pulse and random. Sensors (`cubesat_sim/integrated/sensors.py`):
additive white noise and bias on position, velocity, rate and wheel momentum, and a
small random rotation on the attitude, one sample per controller update.

## 6. Relation to the earlier models

| Model | Where | Role now |
|---|---|---|
| 1D thruster (double integrator with duty-cycle thrust) | `cubesat_sim/thruster1d.py` | reduced-order model along **a**; exact when the attitude is aligned and fixed [V] |
| Attitude only (rigid body and four wheels) | `cubesat_sim/attitude/` | literature benchmark and historical tests; the integrated plant reproduces it when the thruster is off [V] |
| Integrated | `cubesat_sim/integrated/` | the model of the approved project |
