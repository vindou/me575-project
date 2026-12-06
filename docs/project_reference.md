# Project reference: 6U CubeSat with four reaction wheels and one thruster

Technical consolidation of the full-scope recovery (stages R1 to R5). This is the
team's reference for writing the final 5–8 page IEEE report. **It is not the report.**
It collects what was built, what was measured, why the controllers behaved as they did,
which figures and tables to use, and what is still open.

It replaces the reference of the translational-only study, which is kept unchanged as
[project_reference_translational_only.md](project_reference_translational_only.md).

**All verification in this project is numerical simulation.** No hardware exists. No
result is a statement about flight readiness, and none is a statement about
six-degree-of-freedom controllability.

## How to use this document

- **Writing a report section:** Section 11 (outline) points to the equations, findings,
  figures and bibliography keys for each section.
- **Explaining why something happened:** Section 9 (comparison by cause) and Section 12
  (questions and answers).
- **Quoting a number:** take it from Section 8 and cite the file named under "Sources"
  there. Every number in Section 8 is in a generated table or JSON file.
- **Checking what still holds from the earlier study:** Section 13.

### Evidence labels

| Label | Meaning |
|---|---|
| [A] | assumption or engineering choice of this project |
| [V] | verified numerically by a test in the test suite or by an analysis script |
| [E] | result of a numerical experiment (simulation dataset) |
| [P] | taken from a publication |
| [U] | unverified |

## Principal findings

All from numerical simulation of the eight frozen designs [E], unless labelled otherwise.

1. **The integrated task is feasible with four wheels and one thruster, within limits
   set by the actuators.** All eight designs complete the nominal maneuver (20° slew,
   1 m, −10 mN) within 600 s. The spacecraft is pushed back about 1 m while it slews
   before any design can thrust [V].
2. **Only the PID meets every objective in the nominal maneuver** (settling 141 s,
   2.5 mm, lateral speed 0.14 mm/s). LQR, MPC and MPPI settle with a steady position
   offset of 6 to 19 mm, because they have no integral action and no disturbance
   estimate.
3. **Integral action decides disturbance rejection.** Under a constant torque the PID
   holds zero attitude error up to 20 µN·m; the others show an offset proportional to
   the torque (3.8 to 31 arcsec per µN·m for LQR, 11 to 14 for MPC, 118 to 141 for
   MPPI). Under a larger force the same holds for position.
4. **The optimizing controllers thrust before the axis is aligned** and leave lateral
   speed of 1.4 to 6.2 mm/s that no controller removes afterwards (it would take a
   deliberate re-pointing); PID and LQR gate the
   thruster and stay below 0.6 mm/s.
5. **On 32 held-out scenarios** both PID designs and the ensemble MPC settle all of
   them; LQR settles two thirds; MPPI about one in nine. No MPC or MPPI design meets all
   objectives in any of them.
6. **Ensemble tuning bought robustness, not capability.** It removed the large
   overshoots of the nominal designs and raised the MPC from 84 % to 100 % settled, at
   the cost of nominal speed (PID 141 s → 302 s). It did not help LQR or MPPI settle
   more scenarios.
7. **Three things no design does, for two different reasons.** Stopping without an
   opposing force (0 mN: no design is bounded) and removing lateral velocity are
   excluded by the prescribed task: the attitude reference is fixed and no controller
   plans a reorientation. They are not excluded by the spacecraft (Section 3.4: by
   analysis a thrust reversal takes at least 360 s at 0.5 deg/s; not simulated). Holding
   attitude against a constant torque indefinitely is excluded by the modelled actuator
   set [V] (wheels full after about 1750 s at 10 µN·m; nothing unloads momentum).
8. **Large slews fail because of the rate limit combined with the benchmark force.** At 45° the push-back is about 4.6 m and
   the overshoot 2 to 8 m; at 90° and 150° no design is bounded within 600 s.
9. **2 Hz is adequate, with a factor of two in hand for the ensemble designs.** The
   linear sampled-data limits of the PID and LQR loops (0.92 to 4.45 s) agree with the
   simulations [V]; beyond the axial limit the clipped thrust gives a bounded limit
   cycle, not divergence [V].
10. **Computation is not the constraint on this host**: medians of 0.1 ms (PID, LQR),
    11 to 13 ms (MPC), 91 to 93 ms (MPPI) against a 500 ms interval. These are
    measurements on one shared host, not real-time guarantees. More horizon made MPC and
    MPPI worse without retuning; more MPPI samples barely changed the position error.
11. **The MPC is the design most dependent on its model**: half the inertia gives a peak
    rate of 5.6 deg/s against a 0.5 deg/s limit; 1 mm/s velocity noise makes the nominal
    MPC unbounded.
12. **MPPI tuning was unsuccessful outside the nominal scenario** under the available
    compute (ensemble design: 1 of 16 validation scenarios settled). This is reported as
    it is.

The ranking PID > LQR ≈ MPC > MPPI that these findings suggest is a ranking of these
tuned, disturbance-blind designs under unequal search budgets. It is not a ranking of
the methods.

## Contents

1. Project overview and scope
2. Literature and physical parameters
3. System model and analysis
4. Controllers
5. Tuning
6. Stability analysis
7. Experimental methodology
8. Results
9. Controller comparison by cause
10. Figure and table catalog
11. Suggested final report outline
12. Technical questions and answers
13. Reused, reproduced and superseded results
14. Unsuccessful outcomes, limitations and open questions
15. Reproduction
16. Resource index

## 1. Project overview and scope

### 1.1 Physical system and control objective

A 6U CubeSat, 11 kg, modelled as one rigid body in free space with five actuators:

- **four reaction wheels** in a pyramid, which give three-axis torque by exchanging
  angular momentum with the body;
- **one thruster fixed in the body**, which pushes along the body +z axis only, between
  0 and 100 mN.

The task: point the thrust axis along a given inertial axis **a** and move a given
distance along **a**, against a constant force that no controller is told about. The
nominal maneuver removes a 20° attitude error and moves 1 m against −10 mN.

The two problems are coupled in one direction: the attitude decides where the thrust
goes. What follows from that depends on the level at which it is asked
([integrated_model.md](integrated_model.md), Section 4, and Section 3.4 below):

1. **Actuator.** The thrust is unilateral in the body frame: 0 to 100 mN along body +z
   [V].
2. **One instant.** The translation is instantaneously underactuated: at a given
   attitude the force lies on one ray, so the spacecraft cannot at that instant brake
   along the thrust direction or push sideways [V].
3. **The prescribed task.** Every controller regulates to one fixed attitude reference
   that keeps the thrust axis on **a**, and none plans a reorientation. Within this
   task the spacecraft must point before it can move, thrust delivered off the axis
   leaves a lateral velocity that is not corrected, and deceleration comes only from
   the external force. The −10 mN force is a **hypothetical benchmark condition** [A]
   that makes a position step a well-posed task under this prescription; it is not an
   orbital environment force.
4. **The spacecraft over a maneuver.** Because the wheels can point the thrust axis
   anywhere, braking burns and lateral corrections are possible by reorientation. This
   was analysed (a thrust reversal takes at least 360 s at the 0.5 deg/s limit) and
   **not demonstrated**: no controller here does it and no such maneuver was simulated.

A fourth limit is in the wheels: they cannot change the total angular momentum, so a
constant external torque fills them in finite time, and the model has no device to
unload them.

### 1.2 Scope discrepancy and recovery

The approved project has both subsystems. Phases 1 to 4A studied the thruster alone
on a one-axis model with the attitude assumed fixed and aligned; the attitude model that
existed earlier in the repository was removed in Phase 1, and the two had never been
coupled ([recovery_plan.md](recovery_plan.md), Section 0). The recovery:

| Stage | Content | Commit |
|---|---|---|
| R1 | attitude package restored (with Albert's feedback-linearization LQR and its tests); integrated plant written and verified | `2065c85` |
| R2 | four controller families for the integrated plant, with derivations | `9f8fbac` |
| R3 | requirements frozen; integrated objective, ensembles, two search rounds; eight frozen designs | `8128935`, `12df46c`, `227754a` |
| R4 | corrected experiments 3A, 3B, 3C; analysis; audit; figures | `3f98d19` |
| R5 | this reference, README, manifest, recovery report | see [recovery_report.md](recovery_report.md) |

The translational-only study is kept in full (code, designs, datasets, documents). Its
plant is the reduced-order model of the integrated system along **a**, and the
integrated closed loop reproduces its nominal PID and LQR results exactly from an
aligned rest state [V] (Section 13).

### 1.3 What is and is not in the model

In: rigid-body rotation with wheel momentum, translation in three dimensions, actuator
limits (wheel torque, wheel momentum, thrust range), external force and torque, sensor
noise, plant mismatch (mass, inertia, effectiveness, thrust-line offset).

Not in [A]: orbital dynamics, gravity gradient and other environment torques as models,
momentum unloading, flexible modes, propellant mass change, thruster minimum impulse
bit, thrust misalignment in angle, wheel friction and speed limits other than the
momentum limit, estimators (the controllers read the noisy state directly), computation
delay in the loop.

## 2. Literature and physical parameters

Full text: [literature_review.md](literature_review.md). Part I of the review is
organized around the integrated spacecraft (spacecraft class, dynamics and wheel
arrays, hardware, propulsion, controller foundations, parameter provenance, claim-to-source
table, recommended references); Part II keeps the survey of propulsion, positioning
performance and disturbance forces of the translational study. Bibliography:
[references.bib](references.bib) (publication fields only). What was read of each
source: [source_verification.md](source_verification.md).

### 2.1 What the literature establishes, and what it does not

- **The spacecraft class exists in the literature.** A spacecraft with one unilateral
  body-fixed thruster and three-axis attitude control is treated as underactuated in
  translation, and its translation is controlled through the attitude
  [@hakima2020concurrent; @oland2013underactuated; @muralidharan2017concurrent;
  @wu2009integrated]. Two strategies are published: steering the thrust axis towards a
  desired force direction while thrusting [@hakima2020thesis], and slewing before each
  thrust, as flown on CanX-4 and CanX-5 (up to 180° in 60 s, thrust withheld above 6°
  pointing error) [@roth2016canx45; @bonin2015canx45].
- **Braking by reorientation is documented practice** for this class: the CanX-4/-5
  design contains an arresting burn obtained by slewing the thrust axis against the
  velocity [@eyer2009thesis].
- **This project implements neither strategy.** Its attitude reference is prescribed
  and constant. That is why braking in the experiments depends on the hypothetical
  opposing force (Section 3.4).
- **Not in any source read:** a controllability theorem for translation through
  attitude; a configuration with four wheels, a 6U bus and a 100 mN thruster; a
  slew-rate limit of 0.5 deg/s.

### 2.2 Parameter provenance

Classes: **L** literature or hardware specification; **D** derived; **S**
literature-informed selection; **H** hypothetical benchmark condition; **U** unsupported
or unverified. The complete table is in the review, Section 7.

| Parameter | Value | Class | Basis |
|---|---|---|---|
| Mass | 11 kg | S | below the 12.00 kg typical maximum of a 6U [@cds_rev14_1]; flown 6U 10.2 kg [@pong2018asteria] |
| Inertia | diag(0.1192, 0.0917, 0.0458) kg·m² | D from a U assumption | uniform box 0.1 × 0.2 × 0.3 m; the 6U envelope is 100.0 × 226.3 × 366.0 mm [@cds_rev14_1] and no source supports a uniform box; inertia varied 0.5 to 2.0 in the experiments |
| Wheel arrangement | four-wheel pyramid, 35.26° from the body xy plane, azimuths 45°, 135°, 225°, 315° | L (geometry), S (use on a 6U) | geometry [@navabi2018modares]; optimal angle [@markley2010envelopes]; A Aᵀ = (4/3) I [V] |
| Wheel torque limit | 4 mN·m | L | BCT RWp015 [@bct_rw_2025; @nasa_soa_gnc] |
| Wheel momentum capacity | 15 mN·m·s | L | BCT RWp015 [@bct_rw_2025; @nasa_soa_gnc]; the manufacturer pairs this class with a 3U and 50 mN·m·s with a 6U [@bct_adcs_2025] |
| Thrust maximum | 100 mN along body +z, through the centre of mass | S | thrust class flown on 6U spacecraft [@ecaps_100mn; @vacco_argomoon; @mcelrath2023lfl] |
| Continuously variable thrust | 0 to 100 mN | S (averaging), U (as hardware) | average of pulsed thrust [@song1999pwpf; @mcelrath2023lfl]; real thrusters have a minimum impulse bit of about 5 mN·s [@ecaps_100mn] |
| External force | −10 mN along **a** | **H** | hypothetical benchmark condition; two to five orders of magnitude above orbital disturbance forces (review, Section 15) |
| Slew-rate limit | 0.5 deg/s | U | no source; published rates for this size are 3 to 10 deg/s [@roth2016canx45; @bct_adcs_2025] |
| Prescribed constant attitude reference | thrust axis on **a** | S (task definition) | narrower than published practice (Section 2.1) |
| Controller update interval | 0.5 s | S | project choice; sensitivity measured (Section 8.13) |
| Integration step | 0.05 s, RK4 | S, [V] | convergence tested |
| Objective values (pointing, position, velocity, lateral speed, overshoot) | [requirements.md](requirements.md) | H or U | benchmark objectives; no source |

Two consequences for how the results are read:

- **The 0.5 deg/s limit drives every statement about slew time.** It is this project's
  assumption and is conservative by a factor of 6 to 20 against published rates. The
  push-back during the slew, the failure of large slews and the 360 s reversal time
  would all change with it.
- **The steady-state accuracy rests on the average-thrust model.** With one pulse per
  0.5 s interval and a 5 mN·s minimum impulse bit, the smallest non-zero average thrust
  is 10 mN, the level that holds position against the benchmark force (by arithmetic).
  Millimetre-level position results are results of the averaged model.

### 2.3 Method references

| Method | Source |
|---|---|
| Rigid body with wheel momentum, quaternion kinematics | [@markley2014fundamentals] |
| Wheel array geometry and envelopes | [@markley2010envelopes], [@hablani1993sizing] |
| Feedback-linearization attitude law with LQR outer loop | [@navabi2017fl], [@navabi2018modares]; theory [@khalil2002nonlinear]; implemented by Albert in `cubesat_sim/attitude/controller.py` |
| Quaternion-error feedback (family of the attitude PID) | [@wie1985quaternion], [@wen1991attitude]; slew-rate limiting [@wie2002rapid] |
| PID, anti-windup | [@astrom2008feedback] |
| LQR, Bryson weights | [@anderson1990optimal], [@bryson1975applied] |
| MPC | [@rawlings2017mpc]; L-BFGS [@liu1989limited], [@nocedal2006numerical] |
| MPPI | [@williams2017mppi], [@williams2018information] |
| Pointing gate before thrusting | CanX-4/-5 [@roth2016canx45] |
| Guidance from a desired force to an attitude reference (**not implemented**) | [@hakima2020thesis], [@eyer2009thesis] |

Several of these sources were read at abstract level only; the review (Sections 6, 8
and 9) says which, and which claims may be attached to each.

## 3. System model and analysis

Full text: [integrated_model.md](integrated_model.md). Code: `cubesat_sim/integrated/plant.py`.

### 3.1 Equations of motion

State x = [r, v, q, ω, h]: inertial position and velocity, attitude quaternion (scalar
last, body to inertial), body rate in the body frame, four wheel momenta. Seventeen
numbers, sixteen degrees of freedom. Command u = [u_w (4), u_F].

    ṙ = v
    m v̇ = R(q) b_T F + F_ext
    q̇ = ½ q ⊗ [ω, 0]
    J ω̇ = −ω × (J ω + A h) + A u + r_T × (b_T F) + τ_ext
    ḣ = −u

A is the 3×4 matrix of wheel spin axes, b_T the thrust direction in the body, r_T the
point where the thrust acts (zero in the nominal plant).

### 3.2 Actuator limits

    F   = η_T F_max clip(u_F / F_max, 0, 1)
    u_i = η_w,i · block(clip(u_w,i, −u_max, u_max), h_i)

`block` zeroes a wheel torque that would push |h_i| past h_max. These limits are **hard**
and are enforced by the plant for every controller. Nothing else is enforced: the body
rate limit is a soft requirement.

### 3.3 Wheel set [V]

- rank A = 3, A⁺ = ¾ Aᵀ, null vector n = ½ [1, −1, 1, −1].
- Torque authority: 9.24 mN·m about each body axis, 6.53 mN·m in the worst direction.
- Momentum capacity: 34.6 mN·m·s about each body axis.
- Time for a constant torque to fill empty wheels (about body x): 34 641 s at 1 µN·m,
  17 321 s at 2 µN·m, 3 464 s at 10 µN·m.

Source: `results/integrated/analysis/analysis.md`.

### 3.4 Actuator authority and controllability

Full text: [integrated_model.md](integrated_model.md), Section 4.

| Level | Statement | Status |
|---|---|---|
| Unilateral body-frame thrust | F b_T with 0 ≤ F ≤ F_max; no force along −b_T or across b_T | actuator property [V] |
| Instantaneous underactuation | at attitude q the force set is the segment R(q) b_T [0, F_max]: one input for three translational degrees of freedom | model property [V] |
| Authority under the prescribed attitude reference | axial acceleration (F cos θ + F_d)/m ≥ F_d/m; braking only from F_d; lateral velocity not corrected | property of the task and of the four controller families, none of which generates attitude references |
| Maneuver-level reachability through reorientation | the wheels can point the thrust axis in any direction, so thrust can be delivered opposite to the velocity or across **a** | property of the spacecraft; by analysis only, **not demonstrated** |

Local linear rank test at an aligned rest state, 12 states [r, v, θ, ω] [V]:

| Model | Rank of the controllability matrix |
|---|---|
| attitude, 6 states, 3 torques | 6 of 6 |
| integrated, thruster off | 8 of 12 (axial position and velocity, attitude and rate) |
| integrated, linearized about a constant 10 mN thrust | 12 of 12 |

With thrust on, tilting the thrust axis reaches the lateral states, at an acceleration
of F sin θ / m. The rank test assumes a two-sided, unbounded input, so rank 12 is
consistent with maneuver-level reachability but does **not** prove it for the one-sided,
bounded thruster.

Time cost of reorientation (by analysis; nothing here was simulated):

| Quantity | Value | Basis |
|---|---|---|
| Thrust reversal (180°) at the R4 limit of 0.5 deg/s | ≥ 360 s | 180 / 0.5; wheel ramps of 0.16 s neglected |
| Thrust reversal limited by the wheel set only | about 12 to 15 s | idealized single-axis rest-to-rest slew, 9.24 mN·m and 34.6 mN·m·s, empty wheels; ignores gyroscopic coupling and settling; R4 is a project requirement [A], not a hardware limit |
| Rest-to-rest translation with zero external force, any strategy respecting R4 | ≥ 360 s | zero net impulse needs thrust directions that do not fit in an open hemisphere, so the thrust axis sweeps at least 180° |
| Burn, 180° slew, burn for 1 m with zero external force | about 361 s (two 0.31 s burns, coast at 2.8 mm/s) | point-mass calculation |
| Push-back during a 360 s unpowered reversal with the −10 mN force | 58.9 m, 0.33 m/s | F_d t²/(2m); the reason a reversal is not useful in the benchmark condition |
| Lateral deceleration at a 5° tilt with the axial force balanced | 0.080 mm/s² (6.2 mm/s removed in 78 s) | \|F_d\| tan θ / m; pointing error 5° during the correction, against a 30 arcsec objective |

### 3.5 Reduced-order models [V]

- Thruster off: the integrated plant equals the attitude-only plant (test).
- Attitude fixed on **a**: the axial motion equals the 1D plant of the translational
  study, m p̈ = F + F_d (test), and the closed loop with the historical axial gains
  reproduces the historical PID and LQR runs with zero position difference
  (`results/integrated/reduced_order_check.md`).

### 3.6 Time scales and the 2 Hz update rate

- A 20° slew at 0.5 deg/s takes at least 40 s. During that time, with the thruster off,
  the −10 mN force moves the spacecraft 0.73 m backwards and gives it 36 mm/s.
- The translation that follows takes about 71 s at best (49 s from rest). The combined
  maneuver takes about 111 s if the thruster waits for alignment (T_char).
  The objective uses T_char = T_slew + T_trans as its time scale.
- One update interval at full wheel torque changes the body rate by up to 5.8 deg/s
  about body z, more than eleven times the slew-rate limit. A controller that saturates
  the wheels can break the rate limit within one interval at 2 Hz.

So 2 Hz is usable but not generous for the attitude loop ([requirements.md](requirements.md),
Section 5). Section 8.13 gives the measured sensitivity to the update interval.

### 3.7 Disturbance and measurement models

External force along **a** or any inertial direction and body torque: constant,
sinusoidal, pulse, random (`integrated/wrench.py`). Sensors: additive white noise and
bias on position, velocity, rate and wheel momentum, a small random rotation on the
attitude, one sample per controller update (`integrated/sensors.py`). There is no
estimator: every controller reads the noisy state directly [A].

## 4. Controllers

Full text and derivations: [integrated_controllers.md](integrated_controllers.md). Code:
`cubesat_sim/integrated/controllers/`.

### 4.1 Common rules

Every controller commands all five actuators at every update from the measured state
[r, v, q, ω, h], the nominal model and the reference. None receives the external force
or torque, the true plant parameters, the noise levels or any future information. All
update at 2 Hz with commands held between updates.

| Family | Attitude | Translation | Coupling |
|---|---|---|---|
| PID | quaternion-error PID, slew-rate error limit | axial PID | pointing gate |
| LQR | feedback-linearization LQR | discrete axial LQR | pointing gate |
| MPC | one nonlinear problem over all five actuators | same | model and cost |
| MPPI | one sampling problem over all five actuators | same | model and cost |

PID and LQR are two decoupled loops joined by a gate. MPC and MPPI are joint designs.

### 4.2 PID

Attitude: e_R = 2 vec(q⁻¹ ⊗ q_ref) (short rotation), limited in norm to L;

    τ = J (k_p e_s + k_i I − k_d ω),      u_w = A⁺ τ

with gains from the pole placement (s² + 2ζω_n s + ω_n²)(s + α):
k_d = 2ζω_n + α, k_p = ω_n² + 2ζω_n α, k_i = ω_n² α. L = k_d ω_max / k_p makes a large
slew proceed at about ω_max. The integrator is frozen while the error is limited or a
wheel command saturates. **This is a PID law** (integral state on the rotation error);
with α = 0 it reduces to the historical PD law, which the tests check.

Translation: u_F = K_p e + K_i ∫e + K_d ė with conditional-integration anti-windup, the
axial PID of the translational study. The integral state removes the steady offset from
the unknown force.

### 4.3 LQR: feedback linearization, not ordinary linear state feedback

Attitude: Albert's law after [@navabi2017fl]. With the vector part q_v as output,

    q̈_v = D(x) + E(x) T_C,    E = ½ M J⁻¹,    M = q_4 I + [q_v]×
    T_C = 2 J M⁻¹ (v − D),    v = −K_1 sat_L(q_v − q_v,ref) − K_2 q̇_v

K_1, K_2 come from the continuous Riccati equation of the double integrator. The law is
**nonlinear in the state**: it uses the measured ω and h and the nominal J and A to
cancel the plant's nonlinear terms. The double-integrator behaviour and the LQR
optimality hold only for an exact model, without saturation, in continuous time. Here
the torque is held for 0.5 s, the inertia may be wrong and the wheels have limits, so
the cancellation is approximate and **LQR optimality is not claimed** for the closed
loop. The integrated controller returns the same wheel torques as Albert's function
[V]. Added for this system: the q_4 ≥ 0 representative, the error limit for the slew
rate, refusal of a reference at the singularity (180° from the inertial frame).

Translation: discrete LQR of the 1D double integrator (zero-order hold, Bryson weights).
It has no integral state, so a constant force F_d leaves a steady offset F_d / K_p.

### 4.4 Pointing gate (PID and LQR)

Thrust is passed only while the measured thrust axis is within `thrust_gate_deg` of
**a**; otherwise it is zero and the position integrator is frozen. A wide gate starts
the translation early and leaves lateral velocity; a narrow gate waits while the
external force pushes the spacecraft back.

### 4.5 MPC and MPPI: shared plan, model and cost

Plan: N intervals of 0.5 s, four normalized wheel torques in [−1, 1] and a duty cycle in
[0, 1] per interval. Model: the nominal integrated plant, nonlinear, with its actuator
limits and **no external force or torque**. Cost (dimensionless):

    stage    = q_att |e_R|²/s_θ² + q_rate |ω|²/s_ω² + q_pos e_p² + q_vel e_v² + q_lat |v_lat|²/s_v²
             + w_rate relu(|ω|²/ω_max² − 1)² + w_mom Σ relu(|h_i|/h_warn − 1)²
    terminal = the same terms with terminal weights
    input    = r_wheel |w|² + r_thrust d²

Hard and soft, explicitly:

| Constraint | Kind in MPC and MPPI |
|---|---|
| wheel torque, thrust range | **hard**: every plan is inside them by construction, and the plant enforces them |
| wheel momentum limit | **hard in the plant and in the prediction model**; the warning level 0.8 h_max is a **soft penalty** |
| slew rate 0.5 deg/s | **soft penalty** only; the results report the excess |
| lateral velocity | **soft penalty** (q_lat); the only place where these controllers see the cost of off-axis thrust |

### 4.6 MPC

Nonlinear shooting with L-BFGS (optax) on the rollout cost, a fixed number of iterations
per update, warm start from the shifted plan. Bounds by a tanh parameterization, so
every iterate is feasible. Two details matter for the results:

- **Variable scaling (`wheel_scale`).** The cost is about 10⁵ times more sensitive to a
  wheel variable than to the thrust variable. Without a preconditioner a few L-BFGS
  iterations never move the thrust.
- **Null-space projection.** The plan is projected onto the range of Aᵀ so that the
  optimizer does not accumulate wheel momentum along the null vector.

No terminal constraint, terminal set, state-constraint handling or stability proof. No
stability or recursive-feasibility guarantee is claimed.

### 4.7 MPPI

For a fixed number of rounds per update: sample K plans around the current one
(Gaussian noise at a few knots, interpolated; separate standard deviations for wheels
and thrust; wheel noise projected onto the range of Aᵀ), roll them out, weight them by a
softmax of the costs normalized by the median-to-minimum spread, average. The noise
shrinks geometrically over the rounds. This is an annealed importance-sampling optimizer
in the MPPI family; it is **not** the path-integral control law of [@williams2017mppi]
(normalized cost, several rounds, no control-cost correction, clipped samples).

## 5. Tuning

Full text: [integrated_tuning.md](integrated_tuning.md). Requirements:
[requirements.md](requirements.md). Results in numbers:
`results/integrated/tuning/summary.md`.

### 5.1 Requirements, frozen before tuning

| # | Quantity | Requirement | Kind |
|---|---|---|---|
| R1 | wheel torque | ≤ 4 mN·m per wheel | hard (plant) |
| R2 | wheel momentum | ≤ 15 mN·m·s per wheel | hard (plant) |
| R3 | thrust | 0 to 100 mN | hard (plant) |
| R4 | body rate during a slew | ≤ 0.5 deg/s | soft, measured |
| R5 | wheel momentum warning level | ≤ 0.8 h_max | soft, measured |
| R6 | attitude settling band | ≤ 60 arcsec and ≤ 0.01 deg/s, held 10 s | evaluation |
| R7 | translation settling band | ≤ 20 mm and ≤ 2 mm/s, held 10 s | evaluation |
| R8 | steady pointing | RMS ≤ 30 arcsec, last 60 s | objective |
| R9 | steady rate | RMS ≤ 0.01 deg/s, last 60 s | objective |
| R10 | steady position | RMS ≤ 10 mm, last 60 s | objective |
| R11 | steady velocity | RMS ≤ 1 mm/s, last 60 s | objective |
| R12 | overshoot | ≤ 5 % of the displacement | objective |
| R13 | residual lateral speed | ≤ 1 mm/s at the end | objective |

A run is **settled** if both bands (R6, R7) are entered and held. It **meets the
objectives** if it is settled, R4 is exceeded by no more than 0.05 deg/s and R8 to R13
hold. These are benchmark choices of this project [A], not mission requirements.

### 5.2 Objective

One objective for every controller: thirteen dimensionless terms (five for the
translation, six for the attitude, the lateral speed, and the settling time of the later
subsystem with a penalty of 5 if either does not settle). Time-based terms are scaled by
T_char of the scenario. Over a set of runs, J = 0.7 × mean + 0.3 × CVaR(worst 20 %). A
design cannot score well by serving one subsystem only.

### 5.3 Scenario sets and families

| Family | Tuned on | Selected on |
|---|---|---|
| nominal | the nominal combined maneuver (300 s) | the same maneuver and a 1500 s regulation run |
| ensemble | 16 training scenarios (400 s) | 16 validation scenarios and 4 regulation scenarios (1500 s) |

The ensembles vary the true mass and inertia (±10 %), thrust and wheel effectiveness
(±10 %), the axial force (−15 to −5 mN), a constant body torque (0 to 2 µN·m), the
displacement (0.5 to 2 m), the initial velocity, attitude error (0 to 30°), body rate
and wheel momentum, the direction of **a** and four sensor-noise levels. Held-out sets
(32 scenarios of 400 s, 4 of 3000 s) were generated before tuning and never read by a
search.

### 5.4 Search

Random sampling of the settings, staged scoring on a growing part of the training set,
refinement around the best candidate, selection among finalists on the validation and
regulation sets. PID and LQR: 3 600 candidates each. MPC and MPPI: about 100 to 200
candidates per round, because one of their runs costs several hundred times more. This
difference in search effort is a property of the study.

MPC and MPPI had a second round after a defect of the first round was diagnosed on
training data (Section 8.1). The frozen design is the selection of the round with the
lower combined validation and regulation score.

### 5.5 Frozen designs

`config/integrated/control/nominal.yaml`, `ensemble.yaml`; hashes in
`config/integrated/control/frozen.json`; `python experiments/freeze_designs.py --check`
verifies them against the search reports. No experiment retunes anything.

| Design | Search report | SHA-256 of the settings (first 16) | Validation J | Settled (validation) |
|---|---|---|---|---|
| PID nominal | `nominal` | `6c51deb05241adf9` | 2.80 | 1/1 |
| LQR nominal | `nominal` | `510e7232fb329a56` | 4.19 | 1/1 |
| MPC nominal | `nominal_r2` | `f2b4217b97c2489a` | 5.20 | 1/1 |
| MPPI nominal | `nominal_r2` | `bafe2983622fd0f1` | 10.44 | 1/1 |
| PID ensemble | `ensemble` | `53338b562e556b28` | 7.52 | 16/16 |
| LQR ensemble | `ensemble` | `d349db1664e232d0` | 9.80 | 11/16 |
| MPC ensemble | `ensemble_r2` | `693ccd6a5c6b599c` | 11.91 | 16/16 |
| MPPI ensemble | `ensemble_r2` | `4ef21f189c901d2a` | 24.57 | 1/16 |

The selected settings of each design are listed in
`results/integrated/tuning/summary.md` under "Selected settings". Both MPC designs use a
10 s horizon and 40 iterations; both MPPI designs use a 10 s horizon, 1024 samples,
8 rounds and 2 knots, the limits of the search.

## 6. Stability analysis

Source: `experiments/integrated_analysis.py`, `results/integrated/analysis/analysis.md`.

### 6.1 What is analytical [V]

For the frozen PID and LQR designs, at an aligned rest state, with zero-order hold at
0.5 s: eigenvalues of the sampled closed loop of the attitude dynamics (three axes) and
of the axial double integrator; the range of loop-gain factors and the largest update
interval that keep them inside the unit circle; the worst spectral radius when the
principal moments and the wheel effectiveness are wrong by ±10 % and ±30 % and the
principal axes are rotated by 20°. For the feedback-linearization law the last item
covers the imperfect cancellation to first order.

| Design | Loop | Spectral radius | Stable gain factor | Largest stable update interval | Radius at 0.8 h_max | Worst radius, ±10 % | ±30 % |
|---|---|---|---|---|---|---|---|
| nominal PID | attitude | 0.9742 | 0.079 to 6.84 | 3.44 s | 0.9761 | 0.9748 | 0.9753 |
| nominal PID | axial | 0.9997 | up to 3.59 | 1.80 s | | | |
| nominal LQR | attitude | 0.8881 | up to 8.91 | 4.45 s | 0.8893 | 0.9425 | 0.9625 |
| nominal LQR | axial | 0.9845 | up to 1.97 | 0.99 s | | | |
| ensemble PID | attitude | 0.9423 | 0.072 to 3.09 | 1.55 s | 0.9475 | 0.9451 | 0.9474 |
| ensemble PID | axial | 0.9999 | up to 1.84 | 0.92 s | | | |
| ensemble LQR | attitude | 0.6820 | up to 3.13 | 1.57 s | 0.6905 | 0.8467 | 0.9021 |
| ensemble LQR | axial | 0.9874 | up to 2.00 | 1.00 s | | | |

Reading the table:

- All eight loops are locally stable at 2 Hz, with gain margins of a factor 1.8 to 8.9.
- The attitude PID has a lower gain limit (conditionally stable): its integral state
  needs enough proportional gain. A wheel effectiveness below about 8 % of nominal would
  destabilize it; the experiments go down to 25 %.
- The axial loops are the ones closest to their limits: three of four lose stability
  at an update interval near 1 s. Section 8.13 checks this in simulation.
- The feedback-linearization law is the most sensitive to inertia error (0.68 becomes
  0.90 at ±30 %), as expected of a law that cancels model terms; it stays stable.
- The axial spectral radii of the PID designs are within 3×10⁻⁴ of 1. That is the slow
  integrator pole, not a stability margin problem; it is why the PID removes the offset
  slowly.

### 6.2 What is not analytical

- The statements are local. They say nothing about large slews, the error limit, the
  gate, saturation or the one-sided thruster.
- The axial loop is linear only while 0 < F < F_max. At the −10 mN equilibrium the duty
  cycle is 10 %, so small deviations are inside the linear range.
- MPC and MPPI have no fixed gain. Their closed-loop behaviour is known only from the
  numerical experiments [E].

Everything else about closed-loop behaviour here is numerical evidence, not proof.

## 7. Experimental methodology

Full text, written before the runs: [recovery_methodology.md](recovery_methodology.md).

### 7.1 Rules

1. Eight frozen designs; no experiment retunes anything.
2. One factor at a time around the nominal combined maneuver, unless stated.
3. Same scenarios and same noise realizations for every design; three noise
   realizations per condition.
4. MPPI is stochastic: two controller seeds per condition (three in its own sensitivity
   experiments). Tables give medians; the outcome of a design in a condition is the
   **worst** outcome among its runs.
5. Nested outcome classes: invalid → valid but not bounded → bounded → settled →
   objectives met.
6. Unsuccessful runs stay in the tables. A missing settling time is shown as missing.
7. Conditions outside the tuning ranges are extrapolation and are marked.
8. Timing: one host, one process, one controller at a time; wall-clock measurements,
   not real-time guarantees, and not comparable with any other host or with the
   translational study.

### 7.2 Experiments

| Set | Experiment | Factor |
|---|---|---|
| 3A | A0 nominal: combined, attitude only, translation only, off-axis | none; two durations each |
| 3A | A1 force | constant axial force, −40 to 0 mN |
| 3A | A2 torque | constant body torque, 0 to 50 µN·m |
| 3A | A3 force and torque | 3 × 3 grid |
| 3A | A4 sinusoidal torque | frequency, 0.003 to 0.3 Hz at 5 µN·m |
| 3A | D plant | mass, inertia scale, principal-axis rotation, thrust and wheel effectiveness, thrust-line offset |
| 3A | F long duration | 3000 s at 0, 2, 10 µN·m |
| 3B | G sensor noise | attitude, rate, position, velocity noise, one at a time |
| 3B | H combined noise | all four, 0 to 4 × the tuning maximum |
| 3B | J generalization | initial attitude error to 150°, displacement 0.1 to 4 m, initial rate, initial wheel momentum |
| 3B | L, L2 held-out ensembles | 32 scenarios of 400 s; 4 of 3000 s |
| 3C | timing benchmark | latency of every design; variants of horizon, iterations, samples |
| 3C | O update interval | 0.1 to 5 s |
| 3C | P, Q MPC horizon and iterations | 5 to 60 s; 1 to 50 |
| 3C | R, S, T MPPI samples, rounds, horizon | 32 to 1024; 1 to 16; 5 to 40 s |

Definitions: `config/integrated/experiments/`. Datasets: `results/integrated/phase3*/`.

### 7.3 Reduced compared with the translational study

Fewer levels per factor, three noise realizations, two MPPI seeds, no separate pulse,
multi-rate or temperature experiments. Not done at all: correlated noise, bias sweeps,
wheel failures, thrust misalignment in angle, time-varying references.

### 7.4 Checks

`experiments/integrated_audit.py`: all planned runs present and unique, failed and
non-finite runs accounted for, actuator limits respected in every run, frozen hashes
unchanged, control files identical to the search reports. Output:
`results/integrated/audit.md`. Test suite: [verification.md](verification.md).

## 8. Results

The same text and tables as [recovery_results.md](recovery_results.md), renumbered.
**Numerical simulation results only.**

### 8.0 Data, checks and conventions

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

### 8.1 Tuning results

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
  offset (Section 8.5 and 8.6).

### 8.2 Combined maneuver (20 deg slew, 1 m step, −10 mN force)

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
  axial integral action; the offset balances the constant force (Section 8.5). The LQR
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

### 8.3 Attitude-only and translation-only cases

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

### 8.4 Off-axis case (45 deg slew)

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

### 8.5 Constant axial force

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

### 8.6 Constant body torque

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
  the ensemble MPPI settles so few ensemble scenarios (Sections 8.1 and 8.11) **[U]**.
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

### 8.7 Sinusoidal torque (5 µN·m amplitude)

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

### 8.8 Plant variations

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
  constant torque while thrusting (10 mN × 2 mm = 20 µN·m) and behaves as in Section 8.6.
  PID designs are unaffected (at most 0.17 arcsec). LQR nom is bounded with 115, 459,
  1150 arcsec; LQR ens 14, 56, 140; MPC 59 to 550; **both MPPI designs are not bounded at
  2 and 5 mm**.
- Wheel effectiveness ×0.25: the ensemble MPPI is not bounded; everything else settles.

### 8.9 Sensor noise, one sensor at a time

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

### 8.10 Other maneuvers

Source: `pivots.md`, J (600 s runs); Figure 5. **[E]**

- **Slew angle.** Up to 20 deg all designs behave as in the nominal case. At 45 deg the
  push-back during the slew produces overshoot of 190 to 806 %; LQR, MPC and MPPI settle
  within 600 s, the nominal PID is bounded and the ensemble PID is not bounded at 600 s
  (they settle later, Section 8.4). **At 90 and 150 deg no design is bounded within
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

### 8.11 Test ensemble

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

### 8.12 Update latency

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

### 8.13 Update interval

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

### 8.14 MPC horizon and iterations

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
  including the design values (attitude error 47 to 70 arcsec), in line with Section 8.9.

### 8.15 MPPI samples, rounds and horizon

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

## 9. Controller comparison by cause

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

The offsets per mN in the third row are the nominal-force values of Section 8.5 divided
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

## 10. Figure and table catalog

Everything here is generated; nothing was edited by hand. Figures exist as PDF (for the
report), PNG and SVG under `results/integrated/report/figures/`; tables as CSV and
Markdown under `results/integrated/report/tables/`. The generator is
`experiments/integrated_report.py`; the catalog it writes is
`results/integrated/report/report.md`.

### 10.1 Figures

| Figure | Content | Dataset | Use in the report | Main message |
|---|---|---|---|---|
| `fig1_nominal_combined` | attitude error, axial position, thrust, largest wheel momentum and lateral speed against time, eight designs | A0 combined | Results, first figure | push-back during the slew, then the approach; who thrusts before alignment; who has an offset |
| `fig2_disturbances` | settling time and steady errors against constant force (left) and constant torque (right), with peak wheel momentum | A1, A2 | Results, disturbance rejection | integral action decides both; momentum grows with torque for everyone |
| `fig3_plant_robustness` | outcome class of every design for each changed plant parameter | D | Results, robustness | mostly insensitive; MPC and inertia; MPPI and thrust-line offset |
| `fig4_sensor_noise` | steady errors against the noise level of each sensor | G | Results, noise | linear in attitude and rate noise; velocity noise breaks position hold |
| `fig5_generalization` | settling time and overshoot against slew angle and displacement | J | Results or discussion | large slews fail because of the rate limit and the benchmark force; ensemble designs handle larger steps |
| `fig6_computation` | latency of the designs; pointing against update interval; position error against MPC and MPPI budgets | benchmark, O, P, Q, R, S | Results, computation | all far below 0.5 s on this host; more horizon is not better without retuning |

With eight pages at most, Figures 1, 2 and 6 carry the argument; 3 can be replaced by one
sentence and two numbers, 4 and 5 by a short table.

Figures of the model and the controllers (block diagram, wheel geometry) do not exist in
generated form; the report needs one schematic drawn by hand [U].

### 10.2 Tables

| Table | Content | Section here |
|---|---|---|
| `results/integrated/tuning/summary.md` | objective values, settled counts, search cost, selected settings | 8.1 |
| `tables/nominal_combined`, `nominal_attitude`, `nominal_translation`, `nominal_off_axis` | nominal metrics of the eight designs at two durations | 8.2 to 8.4 |
| `tables/outcomes` | outcome counts per experiment and design | all of 8 |
| `tables/test_ensemble` | held-out ensemble statistics | 8.11 |
| `tables/timing`, `timing_variants` | latency of the designs and of budget variants | 8.12 |
| `tables/levels_<experiment>` | per-level medians, long format | 8.5 to 8.15 |
| `results/integrated/report/pivots.md` | the same per level and design, one row per level | 8.5 to 8.15 |
| `results/integrated/analysis/analysis.md` | wheel set, controllability ranks, sampled-data stability | 3, 6 |
| `results/integrated/analysis/checks.md` | limit cycle beyond the axial limit; push-back formula | 8.2, 8.13 |
| `results/integrated/reduced_order_check.md` | the integrated loop reproduces the 1D results | 13 |
| `results/integrated/audit.md` | integrity of the 21 datasets | 7.4 |

Suggested report tables: (1) parameters (Section 2.2); (2) nominal combined maneuver
(Section 8.2); (3) held-out ensemble with latency in the last column (Sections 8.11 and
8.12).

## 11. Suggested final report outline

Five to eight IEEE pages. The outline says what each section needs and where it is in
this reference. It is a suggestion, not a draft.

| Report section | Length | Content | Where to find it |
|---|---|---|---|
| Abstract | 150 words | system, four controllers, nominal and ensemble tuning, the three or four principal findings | Principal findings |
| I. Introduction | ½ page | small spacecraft with wheels and one thruster; coupled pointing and translation; question: how do classical, optimal and predictive controllers compare at equal information and limits; the spacecraft class in the literature | 1.1, 2.1 |
| II. Model | 1 page | state, equations, wheel pyramid, limits, the four levels of actuator authority, local controllability ranks, parameter table with provenance | 3.1 to 3.5, 2.2 |
| III. Controllers | 1 to 1½ pages | common rules; PID; feedback-linearization attitude law with LQR gains and axial LQR; pointing gate; MPC and MPPI with shared model and cost | 4 |
| IV. Tuning and method | ½ to 1 page | frozen requirements, one objective, nominal and ensemble families, search budgets, outcome classes, experiments | 5, 7 |
| V. Results | 2 to 2½ pages | nominal maneuver (Fig. 1, table); force and torque (Fig. 2); robustness and noise (text, small table); held-out ensemble (table); computation (Fig. 6) | 8 |
| VI. Discussion | ½ to 1 page | comparison by cause; what ensemble tuning bought; what the prescribed task excludes and what the actuator set excludes; limitations | 9, 14 |
| VII. Conclusion | ¼ page | findings; next steps (attitude-reference generation for braking and lateral correction, disturbance estimation in MPC, momentum management) | Principal findings, 14.3 |
| References | about 20 | `docs/references.bib`; recommended selection in [literature_review.md](literature_review.md), Section 10 | 2 |

Statements the report must make in so many words:

- all verification is numerical;
- the −10 mN force is a hypothetical benchmark condition;
- the "LQR" is a feedback-linearization law with LQR-designed gains, not linear state
  feedback on the nonlinear plant;
- the thrust is unilateral in the body frame and the translation is instantaneously
  underactuated; the controllers regulate to a fixed attitude reference and do not
  plan reorientations, so in the experiments braking comes only from the hypothetical
  force and lateral velocity is not corrected;
- braking and lateral correction by reorientation were analysed (at least 360 s for a
  thrust reversal at 0.5 deg/s) and not demonstrated;
- nothing unloads wheel momentum;
- the 0.5 deg/s slew-rate limit, the inertia and the objective values are assumptions
  of this project without a source, and the continuous thrust is the average of a
  pulsed thruster;
- latencies are measurements on one shared host, not real-time guarantees;
- the ranking of the controllers is a ranking of these tuned designs under unequal
  search budgets and without disturbance estimation in LQR, MPC and MPPI.

Statements the report must not make: that the spacecraft cannot brake or cannot remove
lateral velocity (it can in principle, by reorientation); that maneuver-level
controllability or reorientation-based braking was demonstrated; six-degree-of-freedom
controllability; novelty of the methods; flight readiness; that MPC
or MPPI "cannot" reject constant disturbances (these implementations were not given the
means); that a longer horizon is harmful in general; a comparison of latencies with the
translational study.

Authorship: the attitude dynamics, the feedback-linearization LQR law and the attitude
tests were contributed by Albert (branch `albert-dev`, restored in R1); the report
should say so in the contribution statement.

## 12. Technical questions and answers

**Why is the thruster not enough to control position?** It pushes one way along one
body axis, so at any instant the translation has one one-sided input for three degrees
of freedom. In the task of this project the attitude reference is fixed with the thrust
axis on the positioning axis; under that prescription the thruster can only accelerate
the spacecraft forwards, and the constant opposing force is the brake. The spacecraft is
not limited to that: turning the thrust axis around gives a braking burn, and tilting it
while thrusting reaches the lateral directions (local rank 12 of 12 with thrust on,
Section 3.4 [V]). No controller here does either, and neither was simulated.

**Could the spacecraft stop without the −10 mN force?** In principle yes, by a 180° slew
and a braking burn. With the 0.5 deg/s limit that takes at least 360 s (by analysis,
Section 3.4), so a 1 m rest-to-rest move would take about 361 s instead of the 49 s that
the benchmark force allows. It was not simulated; in the 0 mN experiment every design
keeps the fixed attitude reference and none is bounded (Section 8.5) [E].

**Can the lateral velocity be removed?** Not by these controllers. It would take a
deliberate tilt of the thrust axis while thrusting, which leaves the prescribed
attitude reference and breaks the pointing objective for the duration (Section 3.4, by
analysis).

**Why does every design go backwards first?** The thruster waits for the pointing error
to fall (gate, or cost), and the −10 mN force acts meanwhile: F_d t²/(2m), 0.92 m after
45 s (Section 8.2) [V].

**Why does only the PID meet the objectives in the nominal maneuver?** It is the only
design with integral action on position. The others hold the constant force with a
steady position error of 6 to 19 mm; the objective is 10 mm. The nominal MPC is below
10 mm but leaves 1.4 mm/s lateral speed (objective 1 mm/s) (Section 8.2) [E].

**Could LQR, MPC or MPPI be given integral action or a disturbance estimate?** Yes, and
that is the obvious next step. It was not done: the controllers of this study are
disturbance-blind by the rules fixed before tuning, and the comparison is of the
controllers as specified (Section 4.1) [A].

**Why is MPPI so sensitive to torque?** Its tuned cost and sampling give the softest
effective attitude loop: 118 to 141 arcsec of offset per µN·m against 3.8 to 31 for the
LQR designs (Section 8.6) [E]. Why the search preferred such a loop was not analysed
[U]; a stiffer loop would have needed more samples or rounds than the search allowed.

**Why did ensemble tuning not fix LQR and MPPI?** The tuning ensemble contains constant
torques and larger forces. A structure without integral action can trade attitude offset
against position offset through its gains but cannot remove both (Section 8.11) [E].

**Is 2 Hz fast enough?** For the frozen PID and LQR designs the linear sampled-data
limits are 0.92 to 1.80 s for the axial loops and 1.55 to 4.45 s for the attitude loops,
and the simulations agree (Sections 6.1, 8.13) [V]. The ensemble designs have only a
factor of two in the axial loop. For MPC and MPPI there is no analysis; in simulation
they settle the nominal maneuver up to 1 s (the ensemble MPC is bounded, not settled, at
1 s) [E].

**What happens beyond the axial limit?** Not divergence: the thrust is clipped at zero
and the loop settles into a bounded limit cycle (Section 8.13) [V].

**Why does a longer MPC horizon make things worse?** In this experiment only the
horizon changed; iteration limit and weights stayed at the values tuned for 10 s
(Section 8.14) [E]. The explanation (harder optimization at fixed iterations, changed
stage-to-terminal balance) is untested [U].

**Is the feedback-linearization law robust to inertia error?** The linearized sampled
loop stays stable for ±30 % error in the principal moments and wheel effectiveness
(spectral radius 0.68 → 0.90 for the ensemble design) [V], and the simulations with
inertia ×0.5 to ×2 and axes rotated by 40° settle [E] (Sections 6.1, 8.8).

**Why is the MPC the one that fails with half the inertia?** It applies planned wheel
torques open loop over each update interval from a model with twice the true inertia;
the rate limit is a penalty, not a constraint. Peak rate 5.6 deg/s (Section 8.8) [E].

**How long can the spacecraft hold attitude under a constant torque?** Until the wheels
are full: capacity over torque. With 10 µN·m the limit is reached after roughly 1750 s
of a 3000 s run; nothing in the system unloads momentum (Section 8.6) [E].

**Do the hard limits hold in every run?** Yes: 2432 runs, none with thrust, wheel torque
or wheel momentum outside its limit; the plant enforces them (Section 7.4) [V]. The
slew-rate limit is soft and is exceeded by MPC and MPPI by 1 to 6 % nominally.

**Can the latencies be quoted?** As measurements on one shared x86 host, with medians
0.1 ms (PID, LQR), 11 to 13 ms (MPC) and 91 to 93 ms (MPPI) and no update above 0.5 s.
Not as guarantees, not for flight hardware, not against the translational study
(Section 8.12) [E].

**What do the historical 1D results still mean?** They are exact for a spacecraft whose
attitude is perfect and aligned, and optimistic for the real system (Section 13) [V].

## 13. Reused, reproduced and superseded results

Source: `results/MANIFEST.md`.

| Earlier result | Status | Evidence |
|---|---|---|
| 1D plant and its analysis (equilibrium thrust, minimum time, reachability; `docs/physical_model.md`) | **reused** as the reduced-order model along the positioning axis at a fixed aligned attitude | `tests/test_integrated_plant.py` [V] |
| Nominal PID and LQR runs of the translational study | **reproduced** exactly by the integrated closed loop with the same axial gains from an aligned rest state | `results/integrated/reduced_order_check.md` [V] |
| Attitude model, feedback-linearization LQR and attitude tests (Albert) | **restored**, tests passing; attitude-only benchmark after Navabi and Hosseini regenerated | `tests/attitude/`, `results/attitude_benchmark/` [V] |
| Search code, ensemble method, experiment runner, metrics, audit pattern | **reused** with a new objective, new scenario sets and new metrics | `docs/integrated_tuning.md`, `docs/recovery_methodology.md` |
| Thruster-only designs in `config/control/` | **superseded** for the approved system; kept as the designs of the historical study | `config/integrated/control/` |
| Phase 2A family comparison, Phase 3A, 3B, 3C results | **valid only for the 1D model**; repeated in reduced form for the integrated model | Section 8 |
| Phase 3C latencies | **not comparable** (different controllers, different host) | Section 8.12 |
| 1D sampled-data analysis of the axial loop | **reused**: it applies to the axial loop of the integrated PID and LQR designs | `results/integrated/analysis/analysis.md` [V] |
| Phase 4A project reference | **superseded** by this document; kept as `docs/project_reference_translational_only.md` | |

Not repeated for the integrated model: sinusoidal and pulse force experiments,
initial-velocity sweeps, expanded envelopes, long noisy runs, multi-rate designs.

Nothing was deleted. All earlier branches, commits, datasets and documents are in the
repository as they were.

## 14. Unsuccessful outcomes, limitations and open questions

### 14.1 Unsuccessful and unfavourable outcomes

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

### 14.2 Limitations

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
  "objectives met" cannot be reached (attitude-only case, Section 8.3).
- **Run length matters for the class**: several "bounded" outcomes are slow convergence
  (ensemble PID at 300 s, PID under large force), not failure. The tables give the
  duration.
- **Single realizations**: disturbance and plant experiments are one deterministic run
  per level for PID, LQR and MPC and two seeds for MPPI. Differences of a few percent
  between neighbouring levels should not be interpreted.
- **Unequal search effort** between controller families (Section 8.1), and an MPPI search
  restricted in horizon, samples and rounds.
- **Timing**: one host, shared, empirical; see Section 8.12.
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

### 14.3 Open questions

0. **Attitude-reference generation and slew-burn guidance.** A guidance layer that
   turns a desired force direction into an attitude reference would give the spacecraft
   braking burns and lateral corrections, and would remove the dependence on the
   hypothetical opposing force. This is the structure used in the underactuated
   spacecraft literature (Section 2.1) [@hakima2020thesis; @eyer2009thesis]. Nothing of this kind was built; the time bounds
   of Section 3.4 are the only results.
1. **Disturbance estimation for LQR, MPC and MPPI** (integral states or an estimator of
   force and torque). The largest expected improvement, and the comparison the present
   results cannot make.
2. **Momentum management.** Any constant torque ends the mission at saturation; a
   magnetorquer model or thrust-vector offset would be needed to unload.
3. **Large slews under the bias force.** A strategy that plans the push-back (or a
   reference trajectory instead of a step) is needed above about 30°.
4. **MPPI with a larger budget or a different parameterization.** The frozen designs sit
   at the search limits (10 s, 8 rounds); 16 rounds and a 5 s horizon both looked better
   in the nominal scenario and were not searched.
5. **Why the axial LQR offset scales with the update interval** (Section 8.13).
6. **Retuned horizons** for MPC: whether a longer horizon helps once the weights and the
   iteration limit are tuned with it.
7. **Hard slew-rate constraint in MPC** instead of a penalty.
8. **Estimator in the loop**: controllers read noisy states directly; velocity noise is
   the critical channel.
9. **Timing on a representative processor**, with worst-case analysis.

## 15. Reproduction

Environment: Python 3.14 for development and tests (`requirements.txt`); the experiment
hosts ran Python 3.12 with JAX on the CPU in double precision.

    python -m pytest                                      # fast tests
    python -m pytest -m "slow or not slow"                # all tests

    # scenario sets (recorded in config/integrated/ensembles/)
    python experiments/make_ensembles.py config/integrated/ensembles/recovery.yaml
    python experiments/make_ensembles.py config/integrated/ensembles/nominal.yaml

    # searches (resumable; MPC and MPPI take hours on 12 cores)
    python experiments/tune_ensemble.py config/integrated/tuning/nominal.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/ensemble.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/nominal_r2.yaml --no-write
    python experiments/tune_ensemble.py config/integrated/tuning/ensemble_r2.yaml --no-write
    python experiments/freeze_designs.py                  # control files and frozen.json
    python experiments/freeze_designs.py --check          # verify them against the reports
    python experiments/tuning_summary.py

    # analysis and benchmarks that need no search
    python experiments/integrated_analysis.py             # authority, controllability, sampled-data stability
    python experiments/attitude_benchmark.py              # Navabi and Hosseini benchmark
    python experiments/reduced_order_check.py             # the integrated loop reproduces the 1D results

    # experiments (hours on 12 cores, mostly MPC and MPPI; resumable)
    python experiments/run_experiment.py config/integrated/experiments/*.yaml --workers 12 --no-figures
    # timing: alone on one machine; never compare hosts
    python experiments/integrated_benchmark.py
    python experiments/integrated_audit.py                # dataset integrity
    python experiments/integrated_report.py               # tables, figures, catalog
    python experiments/integrated_pivots.py               # level-by-design tables (report/pivots.md)

Notes:

- The frozen control files, scenario sets and search reports are in the repository;
  every step after the searches can be run directly.
- Searches and experiments are resumable through a run cache keyed by settings, scenario
  and seeds. The cache and the trajectories are not in git; `runs.csv`, `summary.csv`,
  specifications and provenance are.
- Simulations are deterministic on one machine. Across machines or library versions,
  floating-point differences can change which candidate wins a close search and can move
  MPPI results slightly.
- Timing must be run alone on one machine and never compared across hosts.
- Tests: `python -m pytest` (fast) and `python -m pytest -m "slow or not slow"` (all);
  counts and durations in [verification.md](verification.md).

## 16. Resource index

### Documents

| File | Content |
|---|---|
| [recovery_plan.md](recovery_plan.md) | scope discrepancy and plan of the recovery |
| [recovery_report.md](recovery_report.md) | what the recovery did, stage by stage; decisions; limitations |
| [requirements.md](requirements.md) | frozen requirements, objectives, outcome classes, suitability of 2 Hz |
| [integrated_model.md](integrated_model.md) | equations, wheel set, actuator authority at four levels, reductions |
| [integrated_controllers.md](integrated_controllers.md) | the four controller families with derivations |
| [integrated_tuning.md](integrated_tuning.md) | objective, ensembles, searches |
| [recovery_methodology.md](recovery_methodology.md) | experiment definitions and rules |
| [recovery_results.md](recovery_results.md) | results with all level tables quoted |
| [architecture.md](architecture.md) | code structure |
| [verification.md](verification.md) | test suite and what it covers |
| [literature_review.md](literature_review.md) | literature basis of the integrated spacecraft, parameter provenance, claim-to-source table, recommended references |
| [references.bib](references.bib) | BibTeX database, publication fields only |
| [source_verification.md](source_verification.md) | what was read of each source; inaccessible sources |
| [project_reference_translational_only.md](project_reference_translational_only.md) and `phase*.md`, `nominal_results.md`, `tuning_methodology.md`, `ensemble_tuning.md`, `physical_model.md`, `controller_derivations.md` | historical translational-only study |
| `../results/MANIFEST.md` | which result folder belongs to which model |

### Code

| Path | Content |
|---|---|
| `cubesat_sim/integrated/plant.py`, `wrench.py`, `sensors.py`, `sim.py`, `scenario.py` | integrated plant, actuator mapping, measurement, simulation loop, scenarios |
| `cubesat_sim/integrated/controllers/` | PID, LQR, MPC, MPPI for the integrated plant |
| `cubesat_sim/integrated/objective.py`, `metrics.py`, `ensembles.py`, `benchmarking.py` | tuning objective, run metrics and outcome classes, scenario sets, timing |
| `cubesat_sim/attitude/` | attitude-only model and Albert's feedback-linearization LQR |
| `cubesat_sim/thruster1d.py`, `cubesat_sim/controllers/` | historical 1D plant and thruster-only controllers |
| `cubesat_sim/ensemble_tuning.py`, `experiments.py` | search and experiment runners shared by both studies |
| `experiments/` | scripts: `make_ensembles`, `tune_ensemble`, `freeze_designs`, `tuning_summary`, `run_experiment`, `integrated_analysis`, `integrated_checks`, `integrated_benchmark`, `integrated_audit`, `integrated_report`, `integrated_pivots`, `reduced_order_check`, `attitude_benchmark` |
| `tests/test_integrated_*.py`, `tests/attitude/` | tests of the integrated and attitude code |

### Configuration

| Path | Content |
|---|---|
| `config/integrated/plant/cubesat_6u.yaml` | physical parameters |
| `config/integrated/scenarios/` | nominal combined, attitude-only, translation-only, off-axis |
| `config/integrated/control/nominal.yaml`, `ensemble.yaml`, `frozen.json` | the eight frozen designs and their hashes |
| `config/integrated/tuning/` | objective and the four search definitions |
| `config/integrated/ensembles/` | tuning, validation, regulation and test scenario sets |
| `config/integrated/experiments/` | the 21 experiment definitions |

### Results

| Path | Content |
|---|---|
| `results/integrated/tuning/` | search reports, `summary.md` |
| `results/integrated/analysis/` | `analysis.md`, `checks.md` |
| `results/integrated/phase3a/`, `phase3b/`, `phase3c/` | datasets (`runs.csv`, `summary.csv`, `spec.yaml`, `provenance.json`) |
| `results/integrated/phase3c/benchmark/` | timing (`designs.csv`, `variants.csv`, `environment.json`) |
| `results/integrated/report/` | figures, tables, `pivots.md`, `report.md` |
| `results/integrated/audit.md` | dataset audit |
| `results/attitude_benchmark/` | attitude-only literature benchmark |
| `results/` other folders | historical translational-only results |

### Branches

`full-cubesat-recovery` holds all recovery work. Stage snapshots:
`recovery-r1-plant-integration`, `recovery-r2-controllers`, `recovery-r3-tuning`,
`recovery-r4-experiments`. Historical: `main`, `phase1-1d-thruster` to
`phase4a-consolidation`, `albert-dev` (remote). Commit hashes:
[recovery_report.md](recovery_report.md).
