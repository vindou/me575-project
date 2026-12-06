# Physical model

This document describes the plant implemented in `cubesat_sim/thruster1d.py`, its
equilibrium and feasibility properties, and the status of every parameter. The
literature behind the parameter assessment is in [literature_review.md](literature_review.md)
(citation keys refer to [references.bib](references.bib)).

Labels: **[LITERATURE]** value from a cited source; **[ASSUMPTION]** engineering
assumption of the project; **[HYPOTHETICAL]** benchmark condition that is not physically
derived; **[DERIVED]** computed from the other values.

> **Scope note (documentation revision after the full-scope recovery).** This document
> describes the one-dimensional point-mass model of the translational study. That model
> has no attitude, so within it the opposing force is the only way to decelerate. This
> is a property of the reduced model and of a fixed thrust direction, not of the
> integrated spacecraft, which can in principle reverse its thrust direction by
> reorientation ([integrated_model.md](integrated_model.md), Section 4).

## 1. Governing equations

A 6U CubeSat is modeled as a point mass moving along one axis. The state is
$\mathbf{x} = [p,\ v]^\top$ (position in m, velocity in m/s):

$$\dot p = v, \qquad m\,\dot v = F_{\mathrm{applied}} + F_d(t, \mathbf{x})$$

A controller requests a force $u$ (N). The thruster pushes in $+p$ only:

$$D = \operatorname{clip}\!\left(\frac{u}{F_{\max}},\,0,\,1\right), \qquad
F_{\mathrm{applied}} = \eta\, D\, F_{\max}$$

$D$ is the duty cycle and $\eta$ the thrust effectiveness ($\eta = 1$ nominally). The
thrust is the continuous average over a duty cycle; valve switching is not modeled. The
plant applies the limit itself, whatever the controller requests.

This is not an orbital-mechanics or attitude model: there is no gravity gradient,
Coriolis coupling, thrust-vector pointing or propellant mass change
([literature_review.md](literature_review.md), Section 19).

### State-space form

Inside the limits ($0 < u < F_{\max}$, $\eta = 1$) the plant is the double integrator with
an input disturbance:

$$\dot{\mathbf{x}} = A\mathbf{x} + B\,(u + F_d), \qquad
A = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}, \qquad
B = \begin{bmatrix} 0 \\ 1/m \end{bmatrix}$$

With the input held for a time $T$ (zero-order hold) the exact discrete model is

$$\mathbf{x}_{k+1} = A_d \mathbf{x}_k + B_d\,(u_k + F_d), \qquad
A_d = \begin{bmatrix} 1 & T \\ 0 & 1 \end{bmatrix}, \qquad
B_d = \begin{bmatrix} T^2/(2m) \\ T/m \end{bmatrix}$$

(`zoh_matrices`; checked in the tests against the matrix exponential).

### Numerical integration

The simulator advances the true state with a fixed-step RK4 (`rk4_step`, step
$\Delta t = 0.05$ s) while the command and the external force are held over the step.
For piecewise-constant forces the motion is piecewise quadratic and RK4 reproduces it to
rounding error, so the integration adds no discretization error in the present scenarios
(tests compare with $v(t) = v_0 + (F_{\mathrm{applied}}+F_d)t/m$ and
$p(t) = p_0 + v_0 t + (F_{\mathrm{applied}}+F_d)t^2/(2m)$ to $10^{-12}$). The external
force is sampled at the start of each plant step and held, so a time-varying force is
represented as a staircase with step $\Delta t$.

### Force command, duty cycle and parameter changes

The controller output is a force in newtons, not a duty cycle. The true plant converts
it with its own $F_{\max}$. This choice fixes what each kind of plant uncertainty means:

| Change in the true plant | Effect |
|---|---|
| $F_{\max}$ (maximum actuator force) | Moves the saturation point only. A request below the true $F_{\max}$ is delivered exactly. A controller designed for a larger nominal $F_{\max}$ will request forces that are clipped. |
| $\eta$ (commanded-to-applied effectiveness) | Scales every delivered force, $F_{\mathrm{applied}} = \eta\,\mathrm{clip}(u, 0, F_{\max})$: a loop-gain error. The request at which $D = 1$ does not move; the largest thrust becomes $\eta F_{\max}$. |
| $m$ (mass) | Scales the acceleration per newton: also a loop-gain error, and it changes the acceleration limits. |
| $F_d$ (environment) | Changes the hold thrust and the braking authority; it is not a plant parameter and is configured separately. |

The reported duty cycle and saturation flags are those of the true plant.

## 2. Parameters

Baseline configuration (`config/plant/cubesat_6u.yaml`,
`config/scenarios/nominal_*.yaml`). These values are provisional project assumptions and
were not changed in this phase.

| Parameter | Value | Label | Literature assessment (details in literature_review.md, Section 16) |
|---|---:|---|---|
| Mass $m$ | 11 kg | ASSUMPTION | Plausible for a 6U (CubeSat Design Specification typical maximum 12 kg) |
| Maximum thrust $F_{\max}$ | 0.1 N | ASSUMPTION | Plausible as one 0.1 N-class monopropellant thruster or several cold-gas thrusters; high for one cold-gas thruster |
| Continuous throttle 0 to $F_{\max}$ | — | ASSUMPTION | Not supported as hardware at this thrust level; acceptable as a duty-cycle average |
| One thruster, one direction | — | ASSUMPTION | Unusual; surveyed vehicles carry 8 to 12 thrusters |
| External force $F_d$ | −0.01 N constant | HYPOTHETICAL | Not an orbital environment force (see Section 4) |
| Initial state | 0 m, 0 m/s | HYPOTHETICAL | — |
| Reference | 1 m, 0 m/s | HYPOTHETICAL | Scale of a final approach or inspection repositioning |
| Plant step $\Delta t$ | 0.05 s | ASSUMPTION | Of the order of a valve response time |
| Duration | 300 s | ASSUMPTION | About 6 minimum-time maneuvers |

Candidate values for later revisions are listed in literature_review.md, Section 17. They
can be adopted by editing the plant and scenario files; no code depends on the numbers.

## 3. Equilibrium and feasibility

All quantities below are [DERIVED]; the functions are in `thruster1d.py` and are
exercised by `tests/test_plant.py`.

### Stationary equilibrium

At a constant position, $v = 0$ and $\dot v = 0$, so

$$F_{\mathrm{eq}} = -F_d$$

Because $0 \le F_{\mathrm{applied}} \le \eta F_{\max}$, a stationary equilibrium exists
only if

$$-\eta F_{\max} \le F_d \le 0$$

and the hold command is $u_{\mathrm{eq}} = -F_d/\eta$. Every position is an equilibrium
position: the plant has no restoring force, so position is set by the controller alone.

The net acceleration is $a = (F_{\mathrm{applied}} + F_d)/m \in [F_d/m,\ (\eta F_{\max}+F_d)/m]$.
Acceleration of both signs is available only in the strict interior

$$-\eta F_{\max} < F_d < 0$$

At the boundary $F_d = 0$ the mass can be held but never decelerated: any forward
velocity is permanent. At $F_d = -\eta F_{\max}$ it can be held only at full thrust and
never accelerated forward.

### Baseline numbers

| Quantity | Expression | Value |
|---|---|---:|
| Hold thrust | $-F_d$ | 10 mN ($D = 0.1$) |
| Forward acceleration (full thrust) | $a_f = (F_{\max}+F_d)/m$ | $8.18\times10^{-3}$ m/s² |
| Braking deceleration (zero thrust) | $a_b = -F_d/m$ | $9.09\times10^{-4}$ m/s² |
| Authority asymmetry | $a_f/a_b$ | 9 |
| Stopping distance from speed $v$ | $v^2/(2a_b)$ | $550\,v^2$ m (0.495 m from 30 mm/s) |
| Minimum rest-to-rest time for 1 m | $v_{pk}/a_f + v_{pk}/a_b$, $v_{pk} = \sqrt{2d/(1/a_f+1/a_b)}$ | 49.4 s (switch at 4.94 s, $v_{pk}$ = 40.4 mm/s) |
| Thrust impulse over a run that ends at rest | $-F_d\,T$ | 3.0 N s for 300 s |

The last row follows from the momentum balance
$\int_0^T F_{\mathrm{applied}}\,dt = -F_d T + m\,(v(T) - v(0))$: with a constant,
state-independent force every controller that ends at rest uses the same total impulse.
Impulse therefore does not discriminate between controllers in the nominal scenario;
what differs is how the thrust is distributed in time (control energy, thrust variation).

### Consequences for control

1. **Braking is passive and weak.** Deceleration comes only from $F_d$ and is 9 times
   weaker than forward acceleration. The time-optimal maneuver thrusts for 4.9 s (0.10 m
   of travel) and coasts for 44.5 s. A controller must stop thrusting long before the
   target: from velocity $v$ it needs $550 v^2$ m to stop.
2. **Overshoot is expensive to undo.** Returning from an overshoot $\delta$ takes at
   least $\sqrt{2\delta/a_b}$ with zero thrust (10.5 s for 50 mm) and the mass arrives
   with speed $\sqrt{2\delta a_b}$.
3. **The feasible region depends on the disturbance, which the controllers do not
   know.** A controller that plans with a disturbance-free model (MPC, MPPI here)
   believes that zero thrust means coasting at constant speed, i.e. that it has no
   braking at all, and that no thrust is needed to hold position. Both beliefs are wrong
   on the true plant, in opposite directions: the first makes the plans cautious, the
   second leaves a steady-state offset (controller_derivations.md, Sections 4 and 5).
4. **Linear designs are valid only locally.** PID and LQR gains are designed for the
   unsaturated double integrator. Around the hold point the thrust has a margin of
   $-F_d$ downward and $F_{\max}+F_d$ upward before it clips, so the linear analysis
   holds for deviations $|\Delta u| < \min(-F_d,\ F_{\max}+F_d) = 10$ mN: with a position
   gain of 1 N/m that is a 10 mm neighbourhood. A 1 m step is far outside it.

### Controllability versus reachability

The unconstrained linear model is controllable: $\operatorname{rank}[B\ \ AB] = 2$ (and
$\operatorname{rank}[B_d\ \ A_dB_d] = 2$ for every $T > 0$). This is a statement about
the pair $(A, B)$ with unbounded inputs of both signs. It does not carry over to the
real plant:

- With $0 \le F_{\mathrm{applied}} \le F_{\max}$ and $F_d = 0$ the velocity can never
  decrease. States with $v < v_0$ are unreachable, and from $v > 0$ no state at rest
  behind the current position is reachable. The system is not controllable in any
  practical sense although the rank condition holds.
- With $-F_{\max} < F_d < 0$ the net acceleration takes both signs, and every state is
  reachable from every other in finite time (bang-coast arcs), but the time is governed
  by the weak side $a_b$. The set of states from which the target can be reached
  **without overshoot** is $\{(p, v): v \ge 0,\ p_{\mathrm{ref}} - p \ge v^2/(2a_b)\}$
  together with the states behind it; a state inside the braking parabola will overshoot
  whatever the controller does.
- Small-signal behaviour around a hold point in the interior is that of the linear
  model, which is why the linear designs behave as designed near the reference.

## 4. The opposing force

A constant −10 mN force on an 11 kg spacecraft is an acceleration of
$9.1\times10^{-4}$ m/s². The literature review (Section 5) finds that this is two to five
orders of magnitude larger than aerodynamic drag at 400 to 500 km or solar radiation
pressure on a 6U, and that holding against it would cost 36 N s per hour. It would
correspond to drag near 140 to 160 km altitude, to a radial offset of roughly 240 m in
relative orbital motion (where the force would not be constant), to a planar air-bearing
table tilted by about 0.005°, or to an opposing actuator fault.

The force is therefore documented as a **[HYPOTHETICAL] benchmark condition**, not as an
environment model. Its role is structural: the single thruster cannot brake, and $F_d$
is the only source of deceleration. Without it (or a second thruster) the regulation
problem is not well posed: any overshoot is permanent. The value −10 mN places the hold
point at $D = 0.1$, well inside the actuator range, and yields the 9:1 asymmetry that
makes the benchmark demanding.

The controllers are not told this force (controller_derivations.md, Section 1).

## 5. Limitations

The main limitations (literature_review.md, Section 19, gives the full list and sources):
no relative orbital dynamics; no attitude dynamics or thrust-vector pointing; no pulse
modulation, minimum impulse bit or valve delay; constant mass; a single axis; a
unilateral thruster where flight systems use opposed thrusters; no sensor model in the
nominal scenario (the measurement interface exists and defaults to the true state); the
external force is an idealized constant.
