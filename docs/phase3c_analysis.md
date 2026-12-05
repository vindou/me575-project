# Phase 3C: analytical results used to explain the experiments

Code: `cubesat_sim/analysis.py` (section "Phase 3C"), `cubesat_sim/controllers/mpc.py`
(`reference_solution`), `cubesat_sim/benchmarking.py`. Everything in Sections 2 to 4
describes the **unsaturated** linear loop; the implemented loops clip the thrust at zero
and at $F_{\max}$. The linear results say where the rest equilibrium stops being
stable. They say nothing about what the saturated loop does afterwards; that is
taken from the simulations ([phase3c_results.md](phase3c_results.md)). Nothing here is a
stability guarantee for the saturated loop. Notation follows
[phase3a_analysis.md](phase3a_analysis.md) and [phase3b_analysis.md](phase3b_analysis.md).

## 1. Cost of one controller update

Let $N$ be the number of horizon steps, $I$ the iterations (MPC) or rounds (MPPI) of one
update, $K$ the MPPI samples.

| Controller | Work per update | Memory | Notes |
|---|---|---|---|
| PID | $O(1)$: one error, one integral update, one sum | $O(1)$ | |
| LQR | $O(1)$: one $1\times2$ product | $O(1)$ | Synthesis (Riccati equation, checks) once, offline |
| MPC | $O(I\,(c_\text{ls}\,N + m N))$ | $O(mN)$ | One L-BFGS iteration: a rollout and its reverse-mode gradient, $O(N)$ each; a line search that evaluates the objective $c_\text{ls} \ge 1$ times; the two-loop recursion over $m$ stored pairs, $O(mN)$ |
| MPPI | $O(I\,(K N + K\log K))$ | $O(KN)$ | One round: $K$ sampled plans ($K \times$ knots normal numbers, interpolated to $N$), $K$ rollouts of $N$ steps, a median ($K \log K$), a weighted mean |

$c_\text{ls}$ is not constant: it depends on the state and on the warm start, so the MPC
latency has a state-dependent part that the PID, LQR and MPPI latencies do not have. The
MPPI work is the same at every update. The gradient tolerance of the MPC designs is zero,
so $I$ is the budget unless the line search stalls.

At a fixed horizon $H$ in seconds, $N = H/T_c$. The work per update then grows as
$1/T_c$ and the work per second of control as $1/T_c^2$: halving the update interval
costs four times the computation for both predictive controllers.

These are operation counts. The measured latency adds a fixed cost per compiled call
(dispatch from Python, argument conversion), which dominates for PID and LQR. For the
predictive controllers the compiled update is vectorized and the CPU backend may use
several threads (no thread limit was set and the thread use was not measured), so the
latency need not grow in proportion to the operation count. The exponents in the results
are measured, not derived.

Utilization is $U = t_\text{eval}/T_c$. $U < 1$ at every update of a benchmark means that
the update was computed within its interval there. It is not a schedulability result:
the simulations apply the command at the instant of the measurement (zero computational
delay), and a real implementation would apply it up to $t_\text{eval}$ later.

## 2. Sampled loop with a held command

Error $e = p_\text{ref} - p$, velocity $v$, mass $m$, effectiveness $\eta$, period $T$,
command $u_k$ held over the period:

$$e_{k+1} = e_k - T v_k - \frac{T^2}{2m}(\eta u_k + F_d), \qquad
v_{k+1} = v_k + \frac{T}{m}(\eta u_k + F_d).$$

With $u_k = K_p e_k - K_v v_k$, $a = \eta K_p/m$ and $c = \eta K_v/m$,

$$A = \begin{pmatrix} 1 - \tfrac12 aT^2 & -T + \tfrac12 cT^2 \\ aT & 1 - cT \end{pmatrix},
\qquad \operatorname{tr}A = 2 - cT - \tfrac12 aT^2, \qquad
\det A = 1 - cT + \tfrac12 aT^2 .$$

The characteristic polynomial is $p(\lambda) = \lambda^2 - \operatorname{tr}A\,\lambda + \det A$.
Both roots are inside the unit circle if and only if (Jury)

$$p(1) = aT^2 > 0, \qquad p(-1) = 4 - 2cT > 0, \qquad \det A < 1 ,$$

that is

$$\boxed{T < \frac{2m}{\eta K_v}} \quad\text{and}\quad T < \frac{2K_v}{K_p}.$$

- At $T = 2m/(\eta K_v)$ one eigenvalue is exactly $-1$: the state alternates in sign from
  one update to the next (a period of two updates, the Nyquist frequency of the
  controller). Beyond it the eigenvalue is real and below $-1$.
- At $T = 2K_v/K_p$ a complex pair would leave the circle. For the four designs this
  limit is 45 to 69 s and never binds.

First-order picture. For $aT \ll c$ the slow root is $\lambda_s \approx 1 - (a/c)T$ and
the fast one $\lambda_f = \operatorname{tr}A - \lambda_s \approx 1 - cT = 1 - \eta K_v T/m$.
The estimate $1 - \eta K_vT/m$ reaches $-1$ at the same $T$ as the exact eigenvalue, so
it gives the stability limit exactly although it is only an estimate elsewhere.

Reading the limit in terms of physics: $\eta K_v T/m$ is the fraction of the velocity
that the velocity feedback removes in one update. Below 1 the velocity decays
monotonically; between 1 and 2 it changes sign at every update but shrinks; above 2 each
correction is more than twice the velocity and the loop alternates with growing
amplitude. The limit can be crossed by a longer interval, a lighter vehicle or a more
effective thruster, in the same way: **critical mass** $m^\ast = \eta K_v T/2$.

### 2.1 PID

The PID adds $K_i I_k$ with $I_{k+1} = I_k + T e_k$ and has $K_v = K_d$. In the
$z$-domain the held command acts on the error through
$-\dfrac{\eta T^2}{2m}\dfrac{z+1}{(z-1)^2}$ and on the velocity through
$\dfrac{\eta T}{m}\dfrac{1}{z-1}$, so the characteristic equation is

$$(z-1)^3 + cT\,(z-1)^2 + \tfrac12 aT^2\,(z+1)(z-1) + \frac{\eta K_i T^3}{2m}(z+1) = 0 .$$

Every term that contains $K_p$ or $K_i$ carries the factor $(z+1)$: the held-force
position response has a zero at $z = -1$. At $z = -1$ the equation reduces to
$-8 + 4cT = 0$. The PID therefore has an eigenvalue at $-1$ at exactly
$T = 2m/(\eta K_d)$, for any $K_p$ and $K_i$. (Checked numerically; the Phase 3C
methodology expected a small shift from the integral term, which does not exist.)

### 2.2 Limits of the four designs

Gains as designed at 2 Hz, nominal mass, $\eta = 1$:

| Design | $K_p$ (N/m) | $K_v$ (N s/m) | $T^\ast = 2m/K_v$ (s) | $2K_v/K_p$ (s) | $m^\ast/m_\text{nom}$ at 2 Hz |
|---|---|---|---|---|---|
| Nominal PID | 0.819 | 18.38 | 1.197 | 44.9 | 0.418 |
| Nominal LQR | 0.963 | 21.75 | 1.012 | 45.1 | 0.494 |
| Ensemble PID | 0.371 | 12.80 | 1.719 | 69.0 | 0.291 |
| Ensemble LQR | 0.660 | 22.12 | 0.994 | 67.0 | 0.503 |

The designs sit a factor 2.0 to 3.4 below their limit in update interval. The two LQR
designs are a factor two from it, which is a property of their weights (next section).

## 3. LQR synthesized again at each interval

With fixed weights $Q$, $R$, the discrete Riccati equation for the zero-order-hold model
at $T$ gives a gain $K(T)$. For both designs the control weight is small against the
velocity weight, and the optimal loop is close to deadbeat in velocity: the fast
eigenvalue is 0.02 (nominal) and 0.002 (ensemble) at 2 Hz, i.e.
$K_v(T)\,T/m_\text{nom} \approx 1$ at every interval. Consequences:

- **Stable at the nominal mass for every $T$**, by construction (the Riccati solution
  stabilizes its own model).
- **The gain falls as $1/T$.** $K_v$: 104 (nominal) and 188 (ensemble) N s/m at 0.05 s,
  21.7 and 22.1 at 0.5 s, 3.0 and 2.9 at 4 s. $K_p$ falls with it: 4.67 and 5.68 N/m at
  0.05 s, 0.963 and 0.660 at 0.5 s, 0.114 and 0.079 at 4 s.
- **The steady offset grows as $T$.** Without integral action the loop holds
  $e_\text{ss} = -F_d/(\eta K_p(T))$: 2.1 mm at 0.05 s, 10.4 mm at 0.5 s, 88 mm at 4 s
  for the nominal design against −10 mN. Above about 1 s the offset alone exceeds the
  20 mm settling band.
- **The mass margin is one half at every $T$.** A true mass $m$ flips the loop when
  $m < K_v(T)\,T/2$, i.e. $m/m_\text{nom} < K_v(T)T/(2m_\text{nom}) \approx 0.5$: 0.24
  to 0.49 for $T \le 0.5$ s and 0.50 to 0.54 for $T \ge 0.8$ s (nominal design). Slowing
  the update does not buy mass margin for this synthesis rule; it uses it up slightly.

The comparison across intervals is therefore a comparison of a *synthesis rule with
fixed weights*, which produces very different controllers at 0.05 s and at 4 s.

## 4. What the linear analysis does not say

Above the limit the linear loop alternates with growing amplitude. The plant clips the
thrust to $[0, F_{\max}]$, and the opposing force is constant, so the motion cannot grow
without bound in the simulated time; what the loop does instead is an empirical
question. Two regimes are found (results, Section 6):

- Just above the limit the applied thrust alternates between zero and a positive value.
  For the mean thrust to balance the opposing force, a pure alternation between $0$ and
  $u_\text{hi}$ needs $u_\text{hi} = 2\lvert F_d\rvert/\eta$ (20 mN at −10 mN): the
  amplitude of the applied-thrust oscillation is then set by the opposing force and not
  by the gains, with a standard deviation $\lvert F_d\rvert/\eta$ = 10 mN. The velocity
  ripple is $\lvert F_d\rvert T/m$ per update (about 1 mm/s at $T$ = 1.2 s), below the
  settling band, which is why such a run can still "settle".
- Far above the limit one zero-thrust update is not enough to undo the overcorrection;
  the thrust stays at zero for several updates, the period is longer than two updates,
  and the excursions grow with $\lvert\lambda_f\rvert$.

Local instability of the equilibrium and a bounded oscillation of the saturated loop are
both true of the same run. The first is predicted; the second is observed.

## 5. Receding-horizon cost, horizon and steady offset

The predictive controllers minimize, over duty cycles $d_0 \dots d_{N-1} \in [0, 1]$,

$$J = T_c \sum_{k=1}^{N-1}\Bigl(q_p \bar e_k^2 + q_v \bar v_k^2\Bigr)
 + T_c \sum_{k=0}^{N-1} r\, d_k^2 + q_{Tp}\,\bar e_N^2 + q_{Tv}\,\bar v_N^2 ,$$

with $\bar e = e/1\,\text{m}$, $\bar v = v/0.05\,\text{m/s}$ and a prediction model
without the external force. The stage sums are multiplied by $T_c$ and the terminal
terms are not, so:

- changing $T_c$ at a fixed $H$ leaves the stage part (a Riemann sum of the same
  integral) and the terminal part in the same proportion;
- changing $H$ does not: the stage part grows with $H$ and the terminal part stays.
  A longer horizon moves the terminal penalty later and makes it relatively weaker; a
  shorter horizon makes the terminal penalty dominate.

**Static law and offset.** At rest with error $e$, the first move of the optimum is a
function $d_0(e)$, increasing in $e$. Against a constant force the loop is at rest where
the thrust balances it,

$$F_{\max}\, d_0(e_\text{ss}) = -F_d/\eta .$$

`analysis.receding_horizon_offset` solves this with the exact optimum of the problem
(box-constrained least squares, `mpc.reference_solution`), independently of L-BFGS and of
sampling. $e_\text{ss}$ is the offset that a *perfect optimizer of this cost* holds: it is
a property of the cost, the horizon and the model, not of the optimizer. Any difference
between a simulated controller and this value is attributable to its optimization.

Why the offset grows with a long horizon: the model has no opposing force, so in the
prediction a small error can be closed with a small thrust applied for a long time. The
longer the horizon, the less thrust the plan needs now, the lower the static gain
$F_{\max}\,\mathrm d d_0/\mathrm d e$, and the larger the error needed to command the
holding thrust. Why it can also grow for a very short horizon: the plan has to bring the
predicted velocity near zero at the end of the horizon (terminal velocity weight), which
limits the thrust it may apply now.

**Braking.** The plan brakes by predicted zero thrust, but the model has no force that
decelerates the mass at zero thrust. In the prediction the mass coasts; in the plant it
decelerates at $\lvert F_d\rvert/m$. The predicted and the actual trajectory therefore
separate during braking, in the direction that makes the plan conservative when the
opposing force exists and optimistic when it is weaker than the tuning assumed.

## 6. Optimality gap

For a stored update with measured state $y$, plan cost $J_\text{run}$ (after the
iterations of that update, from the diagnostic record) and exact optimum $J^\ast(y)$,

$$g = \frac{J_\text{run} - J^\ast}{J^\ast} \ge 0 .$$

$g$ measures how far the iteration budget left the plan from the optimum *of the
controller's own problem*. It is not a measure of closed-loop quality: the problem has no
opposing force, and its optimum holds the offset of Section 5. A budget that leaves a
gap changes the controller that is actually applied, including its static law.

## 7. MPPI weights, effective sample size, annealing

One round draws $K$ plans around the current plan, evaluates their costs $S_i$ and
averages them with weights

$$w_i \propto \exp\!\Bigl(-\frac{S_i - S_{\min}}{\tau\,(\operatorname{median}S - S_{\min})}\Bigr),
\qquad \text{ESS} = \frac{1}{\sum_i w_i^2} \in [1, K].$$

- The temperature $\tau$ is relative to the spread of the sampled costs. The weights
  depend on the *ranks and relative gaps* of the costs, so the fraction of samples that
  carry weight is roughly independent of $K$, and the ESS grows in proportion to $K$.
  A lower $\tau$ concentrates the weight (ESS towards 1: the best sample wins); a higher
  $\tau$ averages more samples.
- The update is a weighted mean of clipped samples, not a minimizer. Where the cost is
  not symmetric around the current plan, the mean is displaced from the minimum, by an
  amount that depends on the sampling width and on $\tau$ and that does not vanish as
  $K \to \infty$ at fixed $\tau$ and width. More samples reduce the variance of the
  update; they do not remove this displacement.
- Annealing: round $i$ of $n$ samples with $\sigma_i = \sigma_0\, f^{\,i/(n-1)}$,
  $f$ = `final_sigma_fraction`. The ends $\sigma_0$ and $f\sigma_0$ are fixed, so the
  number of rounds sets the ratio between consecutive widths: 0.69 per round for 8
  rounds and 0.918 for 32 with the nominal design's $f$ = 0.071; one round uses
  $\sigma_0$ only. More rounds are both more computation and a finer schedule ending at
  the same small width, and each round starts from the mean of the previous one.

## 8. Three sources of a limitation

The results assign each limitation to one of three sources, by what would remove it:

| Source | Removed by | Evidence used |
|---|---|---|
| Computational | more iterations, samples or rounds, or a faster update, at a measured cost | the limitation shrinks along the sweep; the gap of Section 6; seed spread |
| Design | another cost, weight, horizon or gain (a new tuning, outside this phase) | the limitation is reproduced by the exact optimum of the same cost (Section 5), or follows from the gain (Sections 2, 3) |
| Structural or physical | another architecture or another vehicle | no integral action or disturbance model (offset); one-sided thrust; braking authority $\lvert F_d\rvert/m$; the sampled-data limit for a given gain |
