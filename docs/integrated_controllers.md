# Controllers of the integrated model: design and derivations

Four controller families command the integrated spacecraft
(`docs/integrated_model.md`). Each one commands all four reaction wheels and the
thruster at every update, from the measured state [r, v, q, ω, h], the nominal model and
the reference. None receives the external force or torque, the true plant parameters or
any future information. All run at T_c = 0.5 s with the commands held between updates
(`docs/requirements.md`, Section 5).

Code: `cubesat_sim/integrated/controllers/`. Tests: `tests/test_integrated_controllers.py`.
Citation keys refer to `docs/references.bib`; `docs/literature_review.md`, Section 6,
says how far each source was read and what this project does differently.

| Family | Attitude part | Translation part | How the two are coupled |
|---|---|---|---|
| PID | quaternion-error PID with slew-rate error limit | axial PID of the 1D study | pointing gate on the thrust |
| LQR | feedback-linearization LQR (Albert's law, after Navabi and Hosseini) | discrete LQR of the 1D study | pointing gate on the thrust |
| MPC | one nonlinear optimization over all five actuators (L-BFGS shooting) | same problem | through the prediction model and cost |
| MPPI | one sampling optimization over all five actuators | same problem | through the prediction model and cost |

The first two are decoupled designs joined by a gate. The last two are joint designs.
This difference is part of what the experiments compare.

**Scope: regulation to a prescribed attitude reference.** All four families regulate to
one constant attitude reference q_ref, which puts the thrust axis on the positioning
axis (`docs/integrated_model.md`, Section 5). None of them contains an
attitude-reference generator or a maneuver planner. The PID and LQR never ask for
another attitude. The MPC and MPPI optimize wheel torques and thrust over a 10 s
horizon with a cost that penalizes every departure from q_ref, so a reorientation for a
braking burn (at least 360 s at the rate limit) is outside what they can plan.
Consequently, in every experiment the thruster only accelerates the spacecraft along
the positioning axis, deceleration comes from the external force, and lateral velocity
is not corrected. These are properties of the prescribed task and of these
architectures, not of the spacecraft: `docs/integrated_model.md`, Section 4, separates
the unilateral thrust, the instantaneous underactuation, the authority under the fixed
reference and the maneuver-level reachability through reorientation, which was
analysed and not demonstrated. In the underactuated-spacecraft literature the missing
piece is a guidance layer that converts a desired inertial force into an attitude
reference and a thrust magnitude [@hakima2020thesis; @eyer2009thesis]; nothing of that kind is implemented
here.

## 1. Shared pieces

**Attitude error.** q_e = q⁻¹ ⊗ q_ref, taken the short way round (sign chosen so the
scalar part is non-negative), and e_R = 2 vec(q_e). For small errors e_R is the rotation
vector from the body to the reference, in the body frame.

**Allocation.** A body torque τ is turned into wheel torques by u_w = A⁺ τ with
A⁺ = ¾ Aᵀ. This is the minimum-norm solution and has no component along the null vector
of A, so it never moves momentum between wheels without turning the body.

**Axial state.** p = **a**·r and v_a = **a**·v. Along the positioning axis, with the
thrust axis aligned, the model is the 1D double integrator m p̈ = F of the earlier
phases.

**Pointing gate (PID and LQR).** The thrust command is passed only while the measured
thrust axis is within `thrust_gate_deg` of **a**; otherwise it is zero and the position
integrator is frozen. The gate is the only link between the two loops. A wide gate
starts the translation early and leaves lateral velocity; a narrow gate waits, while the
external force pushes the spacecraft back. Withholding thrust until the thrust axis is
on target is flown practice: CanX-4 and CanX-5 did not execute a thrust above 6°
pointing error or 0.3 deg/s [@roth2016canx45].

## 2. PID family

### Attitude law

    e_s = e_R limited in norm to L
    τ   = J (k_p e_s + k_i I − k_d ω)
    I  ← I + T_c e_R     only while |e_R| ≤ L and no wheel command is at its limit

The gains are per unit inertia and are multiplied by the nominal J. For the local model
J θ̈ = τ the closed loop has the characteristic polynomial s³ + k_d s² + k_p s + k_i. The
design places its roots at (s² + 2ζω_n s + ω_n²)(s + α):

    k_d = 2ζω_n + α,   k_p = ω_n² + 2ζω_n α,   k_i = ω_n² α

The tuned parameters are ω_n, ζ and α. This is a PID law: it has an integral state on
the rotation error. Its proportional and derivative part is quaternion-error feedback
with rate damping [@wie1985quaternion; @wen1991attitude]; the stability results of
those papers are for continuous-time laws without an integrator and are not claimed
here. With α = 0 it reduces to the PD law of the historical attitude
controller, and the tests check that equality.

**Slew-rate limit.** With the error limited to L = k_d ω_max / k_p, the commanded torque
during a large slew is J (k_p L − k_d ω), which is zero at |ω| = ω_max. A large slew
therefore proceeds at about ω_max instead of at a rate proportional to the error
(limiting the attitude-error term for this purpose is known from [@wie2002rapid]; the
limiter here was derived for this law). This
is a design feature of the law, not a guarantee: the plant does not enforce the rate.

**Anti-windup.** The integrator is frozen while the error is being limited or a wheel
command is at its limit.

The gyroscopic torque ω × (Jω + A h) is not cancelled; the PID treats it as a
disturbance.

### Translation law

The axial PID of the 1D study, u_F = K_p e + K_i ∫e + K_d ė with conditional-integration
anti-windup. The integral state is what removes the steady offset caused by the unknown
constant force.

## 3. LQR family

### Attitude law: feedback-linearization LQR

This is Albert's controller (`cubesat_sim/attitude/controller.py`: `fl_terms`,
`lqr_double_integrator`), which follows the input-output feedback linearization of
Navabi and Hosseini [@navabi2017fl; @navabi2018modares]; the theory is in
[@khalil2002nonlinear]. It is used here unchanged in its core; the tests check that the
integrated controller returns the same wheel torques as Albert's function.

Output: the vector part q_v of the quaternion. Differentiating the kinematics twice with
the nominal model gives

    q̈_v = D(x) + E(x) T_C,     E = ½ M J⁻¹,   M = q_4 I + [q_v]×

where T_C is the body control torque and D collects the gyroscopic and kinematic terms.
The law

    T_C = 2 J M⁻¹ (v − D)

cancels D and inverts E, which leaves q̈_v = v: three decoupled double integrators. The
outer loop is the LQR of that double integrator,

    v = −K_1 sat_L(q_v − q_v,ref) − K_2 q̇_v

with K_1, K_2 from the continuous-time Riccati equation for weights Q = diag(q_e, q_e,
q_e, q_r, q_r, q_r) and R = I. The tuned parameters are q_e and q_r.

**This is not ordinary linear state feedback.** The law is nonlinear in the state: it
uses the measured ω and h and the nominal J and A to cancel the plant's nonlinear terms.
The double-integrator behaviour, and with it the LQR optimality, holds only if the model
is exact, no actuator saturates and the law runs in continuous time. Here the torque is
held for T_c, the true inertia may differ from the nominal one, and the wheels have
limits. Under those conditions the cancellation is approximate and the LQR property is
not claimed. Section 6 gives the local sampled-data analysis with mismatch.

Adaptations for the integrated system:

- The measured quaternion is replaced by its representative with q_4 ≥ 0. The law is
  singular at q_4 = 0, a 180° rotation from the inertial frame, and the controller
  refuses a reference there.
- The error is limited to the norm L = K_2 (ω_max / 2) / K_1 so that a large slew
  proceeds at about ω_max (since q̇_v ≈ ω / 2). Albert's original has no limit.
- The error is the component difference of quaternions, as in the paper, not the error
  quaternion used by the PID.

### Translation law

The discrete LQR of the 1D study: exact zero-order-hold model of the double integrator,
discrete Riccati equation, Bryson weights, u_F = −K ([p, v_a] − [p_ref, 0]). It has no
integral state, so a constant force F_d leaves a steady offset of F_d / K_p. That is a
property of the law, known from the 1D study, and is reported, not hidden.

## 4. Prediction model and cost of MPC and MPPI

Both use the same plan, model and cost (`controllers/horizon.py`).

**Plan.** N intervals of length T_c. In each, four normalized wheel torques in [−1, 1]
and a duty cycle in [0, 1].

**Model.** The nominal integrated plant, nonlinear, with its actuator limits and with no
external force or torque, integrated by RK4. Because the model has no opposing force,
its prediction of the axial motion is wrong in a known way: in the model, zero thrust
means coasting, while the true spacecraft is pushed back.

**Cost** (every term dimensionless):

    J = T_c Σ stage(x_k) + terminal(x_N) + T_c Σ input(P_k)

    stage    = q_att |e_R|²/s_θ² + q_rate |ω|²/s_ω² + q_pos e_p² + q_vel e_v²
             + q_lat |v_lat|²/s_v²
             + w_rate relu(|ω|²/ω_max² − 1)² + w_mom Σ_i relu(|h_i|/h_warn − 1)²
    terminal = the same terms with terminal weights
    input    = r_wheel |w|² + r_thrust d²

- v_lat is the velocity component perpendicular to **a**. The q_lat term is the only
  place where these controllers see the cost of off-axis thrust.
- The wheel torque and thrust limits are **hard**: every plan is inside them by
  construction, and the plant enforces them again.
- The slew-rate and wheel-momentum terms are **soft penalties**. They discourage rates
  above ω_max and momenta above 0.8 h_max. They do not prevent them, and the results
  report the excess.

## 5. MPC and MPPI

### MPC: nonlinear shooting with L-BFGS

At every update the plan is optimized from the measured state by L-BFGS (optax)
[@liu1989limited; @nocedal2006numerical] on the rollout cost, the first interval is applied, and the shifted plan warm-starts the next
update. The iteration count is fixed, so the computation per update is bounded by
construction; the result after that many iterations is used whether or not it has
converged.

- **Bounds without a constrained solver.** Wheel settings are w = tanh(s_w z) and the
  duty cycle is a clipped, shifted tanh of its variable, so every iterate is feasible.
- **Scaling.** With s_w = 1 the cost is about 10⁵ times more sensitive to a wheel
  variable than to the thrust variable, and a few L-BFGS iterations never move the
  thrust. s_w = 0.005 is a preconditioner that makes the two comparable. It does not
  limit the wheel torque.
- **Null-space projection.** The plan is projected onto the range of Aᵀ. Without it the
  optimizer leaves a small torque along the null vector of A, which accumulates as wheel
  momentum.

This is a nonlinear MPC [@rawlings2017mpc] without terminal constraint, terminal set or stability proof,
and without constraint handling for the states. No stability or recursive-feasibility
guarantee is claimed.

### MPPI: annealed sampling

At every update, for a fixed number of rounds: sample K plans around the current one
(Gaussian noise at a few knots, interpolated; separate standard deviations for wheels
and thrust; wheel noise projected onto the range of Aᵀ), roll them out on the nominal
model, weight them by a softmax of their costs normalized by the median-to-minimum
spread, and average. The noise shrinks geometrically over the rounds.

As in the 1D study this differs from the canonical MPPI of Williams et al.
[@williams2017mppi; @williams2018information]: normalized
cost spread, several annealed rounds per update, no control-cost correction term, and
clipping of the samples. It is an annealed importance-sampling optimizer in the MPPI
family, not the path-integral control law, and is described as such.

## 6. What can be said about stability

`experiments/integrated_analysis.py` (output in `results/integrated/analysis/`) gives
local, linear results for the frozen PID and LQR designs at an aligned rest state:

- the eigenvalues of the sampled closed loop of the attitude dynamics (zero-order hold
  at T_c, three axes, with stored wheel momentum), and of the axial double integrator;
- the range of loop-gain factors and the largest update interval for which they stay
  inside the unit circle;
- the worst spectral radius over ±10 % and ±30 % errors of the principal moments, a 20°
  rotation of the principal axes and the same error in wheel effectiveness. For the
  feedback-linearization law this covers the imperfect cancellation to first order.

Limits of these statements:

- They are local. They say nothing about large slews, the error limit, the gate,
  saturation or the one-sided thruster.
- They concern regulation about the fixed attitude reference. They say nothing about
  reachability of the translation through reorientation (`docs/integrated_model.md`,
  Section 4.4).
- The axial loop is linear only while the thrust stays strictly between 0 and F_max.
  With a constant opposing force the equilibrium duty cycle is 10 %, so small deviations
  are inside the linear range; large ones are not.
- For MPC and MPPI there is no fixed gain to analyse. Their closed-loop behaviour is
  known only from the numerical experiments.

Everything else about closed-loop behaviour in this project is numerical evidence from
simulation, not proof.
