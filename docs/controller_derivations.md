# Controller derivations

This document derives the four controllers **as implemented** in
`cubesat_sim/controllers/`. Notation: nominal mass $m$, nominal thrust limit $F_{\max}$,
reference $\mathbf{x}_{\mathrm{ref}} = [p_{\mathrm{ref}},\ v_{\mathrm{ref}}]^\top$,
measured state $\mathbf{y} = [\hat p,\ \hat v]^\top$, controller update interval $T_c$,
plant step $\Delta t$, external force $F_d$. The plant is described in
[physical_model.md](physical_model.md). Numbers for the tuned designs are in
[nominal_results.md](nominal_results.md). Citation keys refer to
[references.bib](references.bib).

## 1. Common setting

**Information.** Every controller is built from the nominal model $(m, F_{\max})$, the
reference and its own settings, and at run time receives only the time, the measured
state and its own internal state. No controller receives $F_d$, a hold-thrust
feedforward, a disturbance estimate, the true plant parameters or the true state when a
measurement model is active. The only disturbance rejection mechanism in the comparison
is the integral term of the PID. LQR has no integral state, and MPC and MPPI predict with
a disturbance-free model.

**Execution.** A controller is evaluated every $T_c = n\,\Delta t$ ($n$ a positive
integer). The simulator holds its command $u$ for the $n$ plant steps in between
(zero-order hold), and the plant applies
$F_{\mathrm{applied}} = \eta\,\mathrm{clip}(u, 0, F_{\max})$. The controller command is
not limited by the controller itself, except that MPC and MPPI can only produce commands
in $[0, F_{\max}]$ by construction.

**Interface.** `u, state = controller(t, y, state)`; internally
`update(spec, params, t, y, state) -> (u, state, diagnostics)` where `spec` holds the
static sizes and `params` the numbers (see [architecture.md](architecture.md)).

## 2. PID

### Control law

$$e = p_{\mathrm{ref}} - \hat p, \qquad \dot e = v_{\mathrm{ref}} - \hat v$$

$$u = K_p e + K_i I + K_d \dot e, \qquad I(t) = \int_0^t e\,d\tau$$

The derivative term uses the measured velocity; position is never differentiated
numerically.

### Closed-loop characteristic polynomial

With the unsaturated plant $m\ddot p = u + F_d$, constant references and
$\dot I = e$, differentiating once gives

$$m\,\dddot p + K_d\,\ddot p + K_p\,\dot p + K_i\,p = K_i\,p_{\mathrm{ref}} + \dot F_d$$

so the characteristic polynomial is

$$m s^3 + K_d s^2 + K_p s + K_i = 0$$

### Gain synthesis by pole placement

Placing all three poles at $s = -p_c$ requires
$m(s+p_c)^3 = m s^3 + 3mp_c s^2 + 3mp_c^2 s + mp_c^3$, hence

$$K_d = 3mp_c, \qquad K_p = 3mp_c^2, \qquad K_i = mp_c^3$$

(`pid_gains`; `pole_rad_s` in the settings). Manual $K_p, K_i, K_d$ are accepted
instead; the tuned designs use manual gains found by the search.

### Routh–Hurwitz conditions

For $a_3 s^3 + a_2 s^2 + a_1 s + a_0$ with $a_3 = m > 0$ the Routh array has first
column $m,\ K_d,\ (K_dK_p - mK_i)/K_d,\ K_i$. The unsaturated continuous loop is
asymptotically stable if and only if

$$K_d > 0, \qquad K_i > 0, \qquad K_d K_p > m K_i$$

(which implies $K_p > 0$). For the triple-pole design $K_dK_p = 9m^2p_c^3 > m^2p_c^3$.
`routh_hurwitz_stable` evaluates this and the result is stored in the design metadata.

### Disturbance rejection

The transfer function from $F_d$ to position is
$P(s)/F_d(s) = s / (m s^3 + K_d s^2 + K_p s + K_i)$. Its zero at the origin gives zero
steady-state error for a constant $F_d$ whenever the loop is stable and the equilibrium
is feasible ($0 < -F_d < F_{\max}$): at rest $e = 0$ and the integral holds

$$K_i I_\infty = -F_d$$

The controller is not given this value; the integral state starts at zero and
accumulates it. For a sinusoidal force of frequency $\omega$ the position amplitude is
$|F_d|\,\omega / |m(j\omega)^3 + K_d(j\omega)^2 + K_pj\omega + K_i|$.

How fast the integral reaches $-F_d/K_i$ is set by the slowest closed-loop pole. With a
small $K_i$ one real pole lies near $s \approx -K_i/K_p$, and the integral then needs a
time of order $K_p/K_i$ to adapt to a changed force. A step response can nevertheless
end with almost no error if the error accumulated during the transient,
$\int_0^{t} e\,d\tau$, happens to equal $-F_d/K_i$; this is a property of one particular
step and force, not of the controller (see nominal_results.md, Section 4).

### Discrete implementation

At each controller update $k$ (every $T_c$), with the integral state $I_k$:

$$u_k = K_p e_k + K_i I_k + K_d \dot e_k$$

$$I_{k+1} = \begin{cases} I_k & \text{if } (u_k \ge F_{\max} \text{ and } e_k > 0) \text{ or } (u_k \le 0 \text{ and } e_k < 0) \\ I_k + T_c\,e_k & \text{otherwise} \end{cases}$$

The command uses the integral before the update (forward-Euler integration with the
controller interval $T_c$, not the plant step). $u_k$ is held for $T_c$.

The sampled loop is the cascade of the exact plant discretization
$\mathbf{x}_{k+1} = A_d\mathbf{x}_k + B_d u_k$ with this integrator; the continuous pole
locations are approximated when $p_cT_c \ll 1$. The discrete loop loses stability for
large derivative gain: the velocity sub-loop alone, $v_{k+1} = (1 - K_dT_c/m)v_k$,
requires $K_dT_c/m < 2$, i.e. $K_d < 44$ N s/m at $T_c = 0.5$ s.

### Anti-windup: conditional integration

The integral is frozen at an update where the command is at or beyond a limit **and**
the error pushes it further out. $F_{\max}$ here is the nominal limit, the only one the
controller knows.

- Upper limit ($u \ge F_{\max}$, $e > 0$): during a long full-thrust phase the integral
  does not grow, so the thrust is released when the proportional and derivative terms
  call for it.
- Lower limit ($u \le 0$, $e < 0$): after an overshoot the thruster cannot pull back
  and the plant coasts at zero thrust. Without the freeze the integral would wind
  negative for as long as the mass is past the reference and delay the thrust that must
  catch it on the way back.

The freeze applies only while the command is saturated. In the unsaturated part of the
transient the integral accumulates normally, including while $e > 0$ during the
approach; conditional integration limits windup, it does not remove the integral's
contribution to overshoot. `tests/test_pid.py` verifies both limits against the same
controller without anti-windup.

### Effects of the unilateral actuator

The linear design assumes a symmetric, unbounded actuator. On the plant, (i) a 1 m step
saturates the command at $F_{\max}$ for any $K_p > 0.1$ N/m, (ii) negative commands are
clipped to zero so the designed damping force $-K_d v$ is not available beyond the
hold thrust, and deceleration is limited to $a_b = -F_d/m$. The pole locations describe
only the final approach, where $|u + F_d| < \min(-F_d,\ F_{\max}+F_d)$.

## 3. LQR

### Model

Continuous nominal model $\dot{\mathbf{x}} = A\mathbf{x} + Bu$ with
$A = \begin{bmatrix} 0&1\\0&0 \end{bmatrix}$, $B = \begin{bmatrix} 0\\1/m \end{bmatrix}$.
Because the command is held for $T_c$, the design uses the exact zero-order-hold model

$$\mathbf{x}_{k+1} = A_d\mathbf{x}_k + B_du_k, \qquad
A_d = e^{AT_c} = \begin{bmatrix} 1&T_c\\0&1 \end{bmatrix}, \qquad
B_d = \int_0^{T_c} e^{A\tau}B\,d\tau = \begin{bmatrix} T_c^2/(2m)\\ T_c/m \end{bmatrix}$$

($A^2 = 0$, so $e^{AT_c} = I + AT_c$ exactly.)

### Controllability and existence conditions

$$\mathcal{C} = [B_d\ \ A_dB_d] = \frac{T_c}{m}\begin{bmatrix} T_c/2 & 3T_c/2 \\ 1 & 1 \end{bmatrix},
\qquad \det\mathcal{C} = -\frac{T_c^3}{m^2} \ne 0$$

so $(A_d, B_d)$ is controllable for every $T_c > 0$. With $R > 0$, $Q \succeq 0$,
$(A_d, B_d)$ stabilizable and $(Q^{1/2}, A_d)$ detectable, the discrete algebraic
Riccati equation has a unique stabilizing solution $P \succeq 0$ [@anderson1990optimal].
$A_d$ has a double eigenvalue at 1 with eigenvector $[1, 0]^\top$, so detectability
requires that $Q$ weight the position ($Q_{11} > 0$); a velocity-only $Q$ is rejected.
The synthesis checks the rank of $\mathcal{C}$, detectability (PBH test), $R > 0$ and
$Q = Q^\top \succeq 0$.

### Objective and solution

With $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}_{\mathrm{ref}}$ (a constant position
reference with $v_{\mathrm{ref}} = 0$ is an equilibrium of the nominal model with
$u = 0$, so the regulator applies to $\mathbf{e}$ directly):

$$J = \sum_{k=0}^{\infty}\left(\mathbf{e}_k^\top Q\mathbf{e}_k + R\,u_k^2\right)$$

$$P = A_d^\top PA_d - A_d^\top PB_d\,(R + B_d^\top PB_d)^{-1}B_d^\top PA_d + Q$$

$$K = (R + B_d^\top PB_d)^{-1}B_d^\top PA_d, \qquad u_k = -K(\mathbf{y}_k - \mathbf{x}_{\mathrm{ref}})$$

$P$ is computed once at synthesis with `scipy.linalg.solve_discrete_are`; nothing is
solved at run time. The synthesis then verifies the relative Riccati residual
($< 10^{-8}$) and that the eigenvalues of $A_d - B_dK$ lie strictly inside the unit
circle, and stores $A_d$, $B_d$, $Q$, $R$, $P$, $K$, the eigenvalues and the residual in
the design metadata. Note that $J$ is a sum over steps, not an integral: the same $Q$
and $R$ give a stiffer loop at a shorter $T_c$.

**Weights.** $Q$ and $R$ can be given directly, or by Bryson's rule
[@bryson1975applied] from three scales:
$Q = \operatorname{diag}(1/p_s^2,\ 1/v_s^2)$, $R = 1/F_s^2$, which makes the three terms
dimensionless. The tuned designs use this form with $F_s = F_{\max}$.

### Unconstrained solution versus the implemented law

$u = -K\mathbf{e}$ is optimal for the unconstrained nominal model. The implemented
closed loop is

$$F_{\mathrm{applied}} = \eta\,\mathrm{clip}\big(-K(\mathbf{y} - \mathbf{x}_{\mathrm{ref}}),\ 0,\ F_{\max}\big)$$

which coincides with the LQR law only while $0 \le -K\mathbf{e} \le F_{\max}$. Outside
that band the optimality and the eigenvalue analysis do not apply. With
$K = [K_p,\ K_v]$ the thrust is zero on the side $K_v v > K_p(p_{\mathrm{ref}} - p)$ of
the switching line, so the approach consists of full thrust, coasting, and a linear
final phase. Coasting from speed $v$ needs $v^2/(2a_b)$ to stop, while the law stops
thrusting at distance $(K_v/K_p)\,v$ from the reference; overshoot is avoided only if
$K_v/K_p \gtrsim v/(2a_b)$ at the speed reached, i.e. a ratio of roughly 15 to 20 s here.
The tuning has to find gains with this ratio; the Riccati solution knows nothing of it.

### Steady-state error under an unknown constant force

There is no integrator. Suppose the loop settles at rest at an interior equilibrium
($0 < -F_d < F_{\max}$, $\eta = 1$, perfect measurement). Then $v = 0$ and the applied
thrust must equal $-F_d$:

$$K_p\,(p_{\mathrm{ref}} - p_{ss}) = -F_d \quad\Longrightarrow\quad
p_{\mathrm{ref}} - p_{ss} = -\frac{F_d}{K_p}$$

The mass stops short of the reference (for $F_d < 0$) by $|F_d|/K_p$. The relation is
exact for the sampled loop because the equilibrium has constant thrust. With thrust
effectiveness $\eta$ the offset is $-F_d/(\eta K_p)$; a mass error does not change it.
The design metadata stores $1/K_p$ (m per N); the offset itself is not stored because
the controller does not know $F_d$. The relation is verified numerically for several
forces (`tests/test_lqr.py`, `experiments/investigate.py`). It does not apply when
$F_d = 0$ (no equilibrium is enforced; an overshoot is permanent) or when
$-F_d \ge F_{\max}$.

Reducing the offset requires a larger $K_p$, which requires a proportionally larger
$K_v$ to avoid overshoot, and at a given $T_c$ the sampled loop bounds how large the
gains can become. This is the trade the tuning resolves.

## 4. MPC

### Prediction model

The plan is a sequence of duty cycles $d_0,\dots,d_{N-1} \in [0, 1]$, each held for one
update interval, with $u_k = F_{\max}d_k$ and $N = T_h/T_c$ ($T_h$: `horizon_s`). The
prediction model is the nominal plant with **no external force**, integrated exactly:

$$p_{k+1} = p_k + T_cv_k + \frac{T_c^2}{2m}u_k, \qquad v_{k+1} = v_k + \frac{T_c}{m}u_k,
\qquad \mathbf{x}_0 = \mathbf{y}$$

The prediction interval equals the execution interval, so the plan's first element is
exactly what the simulator holds.

### Finite-horizon problem

$$J(d;\mathbf{y}, d_{-1}) = T_c\sum_{k=1}^{N-1}\left[q_p\,\bar e_{p,k}^2 + q_v\,\bar e_{v,k}^2\right]
+ T_c\sum_{k=0}^{N-1}\left[r_u\,d_k^2 + r_{\Delta}\,(d_k - d_{k-1})^2\right]
+ q_{pf}\,\bar e_{p,N}^2 + q_{vf}\,\bar e_{v,N}^2$$

$$\bar e_{p,k} = \frac{p_k - p_{\mathrm{ref}}}{L_p}, \qquad \bar e_{v,k} = \frac{v_k - v_{\mathrm{ref}}}{L_v},
\qquad \min_d J \quad\text{subject to}\quad 0 \le d_k \le 1$$

- All terms are dimensionless: errors are divided by the scales $L_p$
  (`position_scale_m`, default 1 m) and $L_v$ (`velocity_scale_m_s`, default 0.05 m/s),
  and the input is the duty cycle $u/F_{\max}$.
- The stage sums are multiplied by $T_c$ so that they approximate time integrals and the
  weights keep their meaning when $T_c$ changes. The terminal term is not.
- The input penalty is on $d_k^2$. It is not centred on the hold thrust: the controller
  is not told it.
- $d_{-1}$ is the duty cycle applied in the previous interval; the rate weight
  $r_\Delta$ (`r_control_rate`) defaults to 0 and is 0 in the tuned designs.
- The terminal cost is a weighted terminal state error. It is not the Riccati cost-to-go
  and there is no terminal constraint.

The predicted states are affine in $d$ and the cost is a sum of squares, so the problem
is a convex, box-constrained linear least-squares problem with a unique optimum when
$r_u > 0$. `mpc.reference_solution` solves it exactly with `scipy.optimize.lsq_linear`;
it is used only to check the solver.

### Bounded parameterization

The constraint is removed by a change of variables, as in the original implementation,
so that an unconstrained quasi-Newton method can be used:

$$d(z) = \operatorname{clip}\!\left((1+2\varepsilon)\,\frac{1+\tanh z}{2} - \varepsilon,\ 0,\ 1\right)$$

With $\varepsilon = 0$ this is the sigmoid $\tfrac12(1+\tanh z)$ proposed in the task
statement. $d = 0$ (coasting) and $d = 1$ are then reached only as $|z| \to \infty$, and
$\partial d/\partial z = \tfrac12\operatorname{sech}^2 z$ vanishes there: an interval
that should coast keeps a small residual thrust, and one that has saturated is slow to
leave the limit. The warm start is clipped to $|z| \le z_{\mathrm{clip}}$ (default 3,
i.e. $d \ge 2.5\times10^{-3}$) to bound the second effect.

With a margin $\varepsilon > 0$ (`squash_margin`) the sigmoid is stretched to the range
$[-\varepsilon, 1+\varepsilon]$ and clipped, so both limits are reached **exactly** at
the finite value $|z| = z_e = \operatorname{artanh}\frac{1}{1+2\varepsilon}$ (1.20 for
$\varepsilon = 0.1$). The price is a dead zone: beyond $z_e$ the gradient is exactly
zero, so a variable that a line-search step carries past $z_e$ is no longer driven
back by its own gradient during that solve. After each update the warm start is therefore clipped to
$|z| \le z_{\lim} = \min(z_{\mathrm{clip}},\ 0.98\,z_e)$, which returns every variable
to where it can move again. The applied command uses the unclipped solution, so zero
thrust is applied exactly.

In both cases the problem is non-convex in $z$ although convex in $d$; a stationary
point with every variable strictly inside the live region is the constrained optimum.
Neither value of $\varepsilon$ is better in general: $\varepsilon$ is treated as a solver
setting and included in the tuning search ($\{0, 0.02, 0.1\}$; the default is 0.1). The
measured effect on solver accuracy is in nominal_results.md, Section 5.

### Optimization

At each update the cost $f(z) = J(d(z); \mathbf{y}, d_{-1})$ is minimized with
`optax.lbfgs` (limited-memory BFGS with a line search [@nocedal2006numerical]); the
gradient $\nabla f$ comes from reverse-mode automatic differentiation through the
rollout (`jax.grad`; checked against central finite differences in the tests). The
iteration budget is `first_iterations` for the first (cold-started) update and
`iterations` afterwards. The loop also stops when $\max_k|\partial f/\partial z_k| \le$
`gradient_tolerance` (default 0, i.e. only when the gradient is exactly zero, which
happens when every interval is at a limit).

**Truncation.** The iteration budget is fixed, so an update returns the iterate reached
within the budget, not necessarily the optimum; the warm start carries the remaining
error to the next update. The implemented controller is therefore the truncated solver
together with its warm start, and `iterations` changes the closed loop, not only the
computing time. The cost near the optimum is flat in some directions (small $r_u$), so a
small cost gap can coexist with a noticeable error in the first duty cycle. The gap to
the exact optimum is measured in nominal_results.md, Section 5.

### Receding horizon and warm start

1. Solve from the warm start $z^{\mathrm{warm}}$ with the measured state.
2. Apply $u = F_{\max}\,d(z_0)$; the simulator holds it for $T_c$.
3. Warm start for the next update: shift by one interval and repeat the last element,
   $z^{\mathrm{warm}} \leftarrow \operatorname{clip}([z_1,\dots,z_{N-1},z_{N-1}],\ \pm z_{\lim})$.

The cold start is a constant plan with duty cycle `initial_duty` (0.5).

**Failure handling.** If the final cost or any $z_k$ is not finite (for example after a
non-finite measurement), the update discards the solution, keeps the warm-start plan,
applies its first element and reports `status = 1`. `status = 2` marks an update whose
final cost is above its starting cost. The diagnostics recorded at every update are the
final and starting cost, the gradient norm, the iterations used, the status and the
plan; `mpc.solve_trace` returns the cost per iteration and the predicted states for
analysis.

### Prediction-model mismatch

The true plant has $F_d < 0$; the model has none. Two consequences follow directly.

*Braking is invisible to the model.* In the model zero thrust means constant velocity,
so velocity can only increase. Every planned thrust adds velocity that the model cannot
remove, and all later predicted states pay for it. The optimizer therefore accelerates
only as far as the weights justify a permanent drift. On the true plant the mass
decelerates by itself, the measured velocity at the next update is lower than predicted,
and the controller thrusts again. The closed loop is stable in the runs made, but slower
than a controller that knew it could brake.

*Hold thrust is invisible to the model.* At rest at the reference the model's optimal
plan is zero thrust. On the true plant the mass then falls back until the first planned
thrust equals $-F_d$. Let $u_0^\star(p)$ be the first thrust of the optimal plan at rest
at position $p$ with $d_{-1}$ at the hold value. The closed loop rests at the position
$p_{ss}$ that solves

$$u_0^\star(p_{ss}) = -F_d$$

which is short of the reference. Linearizing, $p_{\mathrm{ref}} - p_{ss} \approx -F_d/K_{\mathrm{hold}}$
with $K_{\mathrm{hold}} = -\partial u_0^\star/\partial p$: the receding-horizon law acts
like a proportional gain against the constant force, exactly as LQR does, and the offset
is set by the cost weights and the horizon. Larger position weights relative to the
velocity and terminal-velocity weights increase $K_{\mathrm{hold}}$. This is the
standard offset of MPC without a disturbance model [@rawlings2017mpc]; removing it would
need a disturbance estimate or integral state, which the comparison rules exclude.
`experiments/investigate.py` computes $p_{ss}$ from this condition and compares it with
the simulation.

*Without any external force* ($F_d = 0$) the plant truly cannot brake. A horizon shorter
than the travel time then leads the optimizer to accelerate, because no overshoot is
visible inside the horizon, and the overshoot that follows is permanent
(`tests/test_mpc.py`, nominal_results.md Section 5).

## 5. MPPI

MPPI uses the same plan, prediction model, cost $J$ and limits as MPC (`horizon.py`);
only the optimizer differs. The plan is $V = [d_0,\dots,d_{N-1}]$ in duty-cycle units.

### One update

For rounds $i = 0,\dots,n-1$ ($n$ = `first_iterations` at the first update,
`iterations` afterwards):

1. **Sampling.** Draw $K$ candidate plans

   $$V^{(j)} = \operatorname{clip}\big(V + \epsilon^{(j)},\ 0,\ 1\big), \qquad j = 0,\dots,K-1,\qquad \epsilon^{(0)} = 0$$

   Sample 0 is the unperturbed plan. For $j \ge 1$, $\epsilon^{(j)} = M w^{(j)}$ with
   $w^{(j)} \sim \mathcal{N}(0, \sigma_i^2 I_{n_k})$, where $M \in \mathbb{R}^{N\times n_k}$
   linearly interpolates from $n_k$ knots (`noise_knots`) to the $N$ intervals. With
   $n_k = N$, $M = I$ and the noise is independent in each interval; fewer knots give
   temporally smooth perturbations.

2. **Rollout and cost.** $S_j = J(V^{(j)}; \mathbf{y}, d_{-1})$ for all samples in
   parallel (`jax.vmap`) with the exact disturbance-free model. A non-finite cost is
   replaced by $+\infty$ (weight 0).

3. **Weighting.**

   $$w_j = \frac{\exp\!\big(-(S_j - S_{\min})/(\tau\,\Delta S)\big)}{\sum_l \exp\!\big(-(S_l - S_{\min})/(\tau\,\Delta S)\big)},
   \qquad \Delta S = \max\big(\operatorname{median}(S) - S_{\min},\ \delta\big)$$

   Subtracting $S_{\min}$ keeps the exponent at most 0, and the softmax is evaluated in a
   numerically stable form. $\delta$ is a small floor (relative to $|S_{\min}|$) so that
   equal costs give uniform weights. $\tau$ is `temperature`.

4. **Update.** $V \leftarrow \operatorname{clip}\big(\sum_j w_jV^{(j)},\ 0,\ 1\big)$.

**Annealing.** $\sigma_i = \sigma_0\,\rho^{\,i/(n-1)}$ with $\sigma_0$ = `noise_sigma`
and $\rho$ = `final_sigma_fraction`: the sampling width shrinks geometrically from
$\sigma_0$ to $\rho\sigma_0$ over the rounds of one update.

**Receding horizon.** Apply $u = F_{\max}V_0$, then warm-start the next update with the
shifted plan $[V_1,\dots,V_{N-1},V_{N-1}]$. The cold start is a constant plan at
`initial_duty` (0). If the plan is not finite the warm-start plan is kept.

**Random numbers.** The key is part of the controller state. It starts from the
controller stream of the seed, `fold_in(key(seed), 1)`, and is split once per round.
Measurement noise and stochastic disturbances use streams 2 and 3 of their own seeds, so
the three are independent even for equal integer seeds, and a run is reproducible from
the configuration and seed.

### Relation to canonical MPPI

Canonical MPPI [@williams2017mppi; @williams2018information] is derived for stochastic
dynamics with control noise of covariance $\Sigma$: the optimal control is the
expectation of the sampled controls under weights
$\exp(-\tfrac1\lambda\tilde S_j)$, where $\tilde S_j$ includes the state cost and the
term $\lambda\,v_t^\top\Sigma^{-1}\epsilon_t$ that accounts for the control cost and the
change of sampling distribution, and $\lambda$ is tied to the control cost weight. One
sampling pass is made per control step. The implementation here differs:

| Aspect | Canonical MPPI | Implemented |
|---|---|---|
| Temperature | fixed $\lambda$ in cost units | dimensionless $\tau$, multiplied by the per-round spread $\operatorname{median}(S) - S_{\min}$ |
| Rounds per update | one | several, with annealed $\sigma$ |
| Weights | state cost plus the $\lambda v^\top\Sigma^{-1}\epsilon$ correction | total trajectory cost $J$ (state, input and terminal terms); no correction term |
| Actuator limits | usually clipping inside the dynamics | samples clipped before the rollout; the average is over clipped samples and clipped again |
| Nominal sample | not necessarily included | always included ($\epsilon^{(0)} = 0$) |
| Smoothing | often a filter on the plan | optional knot interpolation of the noise |

It is therefore an annealed, cost-normalized importance-sampling optimizer of the
deterministic problem of Section 4, in the MPPI family, without the path-integral
optimality interpretation. The normalization makes the weighting invariant to the scale
and offset of the cost, which matters because $J$ falls by orders of magnitude between
the start of the maneuver and the hold.

### Properties specific to this plant

- **Clipping bias at zero thrust.** When the plan is at $d = 0$ (coasting, or holding in
  the model's view) the samples are $\max(\epsilon, 0)$: half of them are exactly zero
  and the rest are positive. The weighted average can only be $\ge 0$, so the applied
  thrust has a positive bias of the order of the final sampling width $\rho\sigma_0$
  unless the weights concentrate on the zero samples. The plant cannot remove the
  resulting velocity except through $F_d$.
- **Sampling noise in the applied command.** The applied thrust is a random variable
  with a spread of the order of $\rho\sigma_0F_{\max}$ around the optimizer's solution.
  It appears as thrust variation and, through $1/(ms^2)$, as a small position and
  velocity ripple. A smaller final width reduces it but slows the plan's ability to
  change within one update.
- **Steady-state offset.** The mechanism of Section 4 applies unchanged: the model has
  no hold thrust, so the loop rests where the mean applied thrust equals $-F_d$.

Per-update diagnostics are the cost of the final and of the warm-start plan, the
effective sample size $1/\sum_jw_j^2$ and the spread $\Delta S$ of the last round, and
the plan. Samples, costs, weights and predicted trajectories of every round are returned
by `mppi.sample_trace` for one state on request; they are not stored during a
simulation.

## 6. Stability: what is and is not established

| Statement | Status |
|---|---|
| PID, unsaturated continuous loop on the nominal mass | **Analytical.** Asymptotically stable iff $K_d, K_i > 0$ and $K_dK_p > mK_i$ (Routh–Hurwitz); checked at synthesis. |
| LQR, unsaturated sampled loop on the nominal model | **Analytical.** $A_d - B_dK$ has spectral radius $< 1$ by the Riccati theory; verified numerically at synthesis. |
| PID and LQR near a feasible interior equilibrium of the true plant | **Local.** The saturation is inactive for $|u + F_d| < \min(-F_d, F_{\max}+F_d)$, so the linear result holds in a neighbourhood of the hold point, for the true mass and effectiveness (which rescale the loop gain; stability under a given mismatch must be checked for that mismatch). For LQR the equilibrium is offset by $-F_d/K_p$. |
| Effect of sampling | PID gains are designed in continuous time and are valid for $p_cT_c \ll 1$; the sampled loop can be unstable for large $K_dT_c/m$. LQR is designed for the sampled model and is nominally stable at any $T_c$. |
| PID and LQR with saturation, large steps | **Empirical only.** No global result is claimed. The saturated double integrator with a one-sided actuator and an unknown bias is not covered by the linear analysis; integrator windup and overshoot are observed for some gains. |
| MPC | **Empirical only.** No terminal constraint or Riccati terminal cost is used and the prediction model omits $F_d$, so the standard conditions for nominal stability and recursive feasibility [@rawlings2017mpc] are not met and are not claimed. Input constraints are satisfied by construction, so feasibility of the optimization itself is trivial. Convergence to a bounded offset is observed in simulation. |
| MPPI | **Empirical only.** A stochastic optimizer with a finite sample; no stability, optimality or robustness guarantee is claimed. Behaviour is characterized statistically over seeds. |
| Robustness to noise, parameter error, disturbances | **Not established** in this phase; the interfaces for those experiments exist. |

## 7. Computational complexity

Let $n_x = 2$ states, $n_u = 1$ input, $N$ horizon steps, $I$ optimizer iterations (or
MPPI rounds) per update, $K$ MPPI samples, $M = 10$ the L-BFGS memory and $L$ the
average number of cost evaluations per L-BFGS line search.

| Controller | Synthesis (once) | Work per update | Memory per update |
|---|---|---|---|
| PID | $O(1)$ | $O(1)$: three multiplications and one integrator update | $O(1)$ |
| LQR | one DARE of order $n_x$, $O(n_x^3)$ | $O(n_xn_u)$: one inner product | $O(1)$ |
| MPC | $O(1)$ | $O\big(I\,[(1+L)\,c_gN + MN]\big)$: each iteration needs one cost-and-gradient evaluation (a forward and a reverse sweep over the rollout, cost $c_gN$), $L$ line-search evaluations and the two-loop recursion over $M$ stored pairs of length $N$ | $O(MN)$ for the L-BFGS history, $O(N)$ for the reverse sweep |
| MPPI | $O(1)$ | $O(I\,K\,N)$ rollout steps plus $O(IK\,n_k)$ random numbers and an $O(K)$ median per round | $O(KN)$ |

For this plant one rollout step is a handful of floating-point operations, so constant
factors and compilation overhead dominate at the sizes used. MPC's work per update
varies with the line search; MPPI's is fixed by $(I, K, N)$ and parallelizes over
samples. Halving $T_c$ at a fixed horizon $T_h$ doubles $N$ and the number of updates,
so the work per simulated second grows as $1/T_c^2$ for both predictive controllers.
Measured latencies are in nominal_results.md, Section 8.
