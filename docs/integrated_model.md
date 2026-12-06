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
| Mass m | 11 kg | project assumption within the 6U range [A] |
| Inertia J | diag(0.1192, 0.0917, 0.0458) kg·m² | uniform box 0.1 × 0.2 × 0.3 m at 11 kg, calculated [A] |
| Wheel axes | pyramid, 35.26° from the body xy plane, azimuths 45°, 135°, 225°, 315° | four-wheel pyramid as in Navabi and Hosseini [P]; the angle gives A Aᵀ = (4/3) I |
| Wheel torque limit u_max | 4 mN·m | BCT RWp015 [P] |
| Wheel momentum capacity h_max | 15 mN·m·s | BCT RWp015 [P] |
| Thrust at full duty F_max | 100 mN | project assumption [A] |
| Thrust direction b_T | body +z (long axis) | project assumption [A] |
| Thrust offset r_T | 0 | project assumption [A] |

Properties of the wheel set [V]:

- rank A = 3; the pseudoinverse is A⁺ = ¾ Aᵀ; A A⁺ = I.
- Null vector n = ½ [1, −1, 1, −1]: wheel torques along n produce no body torque and
  only move momentum between the wheels.
- The minimum-norm allocation u = A⁺ τ never excites the null direction.

## 4. What the actuators can and cannot do

- The wheels give full three-axis torque, limited in size and in stored momentum. They
  exchange momentum with the body and cannot change the total angular momentum. A
  constant external torque therefore fills the wheels in a finite time, and nothing in
  this model can empty them (no magnetorquers or thrusters for unloading are modelled).
- The thruster pushes along one body direction only, and only forwards. Along the
  positioning axis the spacecraft can accelerate but cannot brake; braking comes from
  the external force.
- There is no lateral force. Thrust delivered while the thrust axis is off the
  positioning axis leaves a lateral velocity. The only way to change the lateral
  velocity afterwards is to tilt the thrust axis on purpose while thrusting, which costs
  pointing accuracy and is limited to a lateral acceleration of F sin θ / m.
- Rotation about the thrust axis (roll) has no effect on the translation.

These limits are structural. No controller in this project removes them, and no result
is a statement about six-degree-of-freedom controllability.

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
