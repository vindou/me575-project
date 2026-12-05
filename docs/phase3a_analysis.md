# Phase 3A: analytical results used to explain the experiments

These derivations are implemented in
[`cubesat_sim/analysis.py`](../cubesat_sim/analysis.py) and checked against simulations
in [`tests/test_phase3a.py`](../tests/test_phase3a.py). The comparison with the
experiments is in [phase3a_results.md](phase3a_results.md).

Everything except Sections 1 to 3 describes the **unsaturated loop around an interior
equilibrium**. Those results are local: they predict small-signal behaviour and the
steady state, and say nothing about large maneuvers, which are dominated by the
one-sided thrust limit. No global stability claim is made anywhere.

Notation: position $p$, velocity $v$, error $e = p_\text{ref} - p$, true mass $m$,
nominal mass $m_0 = 11$ kg, thrust command $u$, applied thrust
$F = \eta\,\mathrm{clip}(u, 0, F_{\max})$, largest thrust $F_\text{cap} = \eta F_{\max}$,
external force $F_d$ (negative when it opposes the thrust), controller period
$T = 0.5$ s, plant step $\Delta t = 0.05$ s.

## 1. Acceleration authority and feasibility

$$m\ddot p = F + F_d, \qquad 0 \le F \le F_\text{cap}
\quad\Longrightarrow\quad
a_{\min} = \frac{F_d}{m} \le \ddot p \le a_{\max} = \frac{F_\text{cap} + F_d}{m}.$$

- An equilibrium ($\ddot p = 0$ with an admissible thrust) exists iff
  $-F_\text{cap} \le F_d \le 0$; the holding thrust is $F = -F_d$.
- Acceleration is available in both directions iff $a_{\min} < 0 < a_{\max}$, i.e.
  $-F_\text{cap} < F_d < 0$. At $F_d = 0$ nothing can decelerate the mass; at
  $F_d = -F_\text{cap}$ nothing can accelerate it forward. At either boundary an error of
  the wrong sign can never be removed.
- The thruster brakes only by switching off. The braking deceleration
  $a_b = \lvert F_d\rvert / m$ is set by the environment and not by the controller, and it
  is unknown to the controller.

At the nominal point $a_f = a_{\max} = 8.18$ mm/s² and $a_b = 0.909$ mm/s²: the
authority is asymmetric by a factor of 9.

## 2. Minimum-time rest-to-rest maneuver

With bounded acceleration $-a_b \le \ddot p \le a_f$ the time-optimal move over a
distance $d$ from rest to rest is full thrust followed by zero thrust (bang-coast; the
symmetric case is the classical double-integrator problem, Athans and Falb 1966, Section
7-2; the asymmetric bounds change only the algebra). Equating the distance of the two
phases, $v_p^2/(2a_f) + v_p^2/(2a_b) = d$:

$$v_p = \sqrt{\frac{2d}{1/a_f + 1/a_b}}, \qquad
t_s = \frac{v_p}{a_f}, \qquad
T^\star = v_p\left(\frac{1}{a_f} + \frac{1}{a_b}\right) = \sqrt{2d\left(\frac{1}{a_f} + \frac{1}{a_b}\right)}.$$

The thrust is cut when the remaining distance equals the stopping distance,

$$e_c = \frac{v_p^2}{2a_b} = d\,\frac{a_f}{a_f + a_b} = d\,\frac{F_\text{cap} + F_d}{F_\text{cap}}.$$

Nominal values ($d$ = 1 m, $F_d$ = −10 mN): $v_p$ = 40.5 mm/s, $t_s$ = 4.9 s,
$T^\star$ = 49.4 s, $e_c$ = 0.9 m. Almost the whole maneuver is the coast. Because
$1/a_b \gg 1/a_f$, $T^\star \approx \sqrt{2 d m / \lvert F_d\rvert}$: the minimum time
grows as $\lvert F_d\rvert^{-1/2}$ and as $m^{1/2}$.

## 3. Stopping distance, committed overshoot and the equivalent design force

From a state with remaining error $e > 0$ and forward velocity $v > 0$ the mass travels
at least

$$d_\text{stop} = \frac{m v^2}{2\lvert F_d\rvert}$$

before it stops, whatever the controller does. If $d_\text{stop} > e$, an overshoot of at
least $d_\text{stop} - e$ is already unavoidable (`analysis.coast_overshoot`). A
controller avoids overshoot only if it stays below the *braking curve*
$v \le \sqrt{2\lvert F_d\rvert e / m}$, which depends on the two quantities it does not
know, $F_d$ and $m$.

**A profile designed for one force, run at another.** Suppose a controller produces the
bang-coast profile of Section 2 for a design force $F_0$ and mass $m_0$: it cuts the
thrust at $e_c = d\,(F_\text{cap} + F_0)/F_\text{cap}$ with speed
$v_p^2 = 2 e_c \lvert F_0\rvert / m_0$. If the true force is $F_d$ and the true mass $m$,
and the short acceleration phase is taken as unchanged, the stopping distance from the
cut is $e_c\,\frac{\lvert F_0\rvert}{\lvert F_d\rvert}\frac{m}{m_0}$, so

$$\frac{\text{overshoot}}{d} \approx
\frac{F_\text{cap} + F_0}{F_\text{cap}}
\left(\frac{\lvert F_0\rvert}{\lvert F_d\rvert}\,\frac{m}{m_0} - 1\right)
\quad\text{if positive, else } 0. \tag{1}$$

A weaker opposing force and a larger mass act the same way: both reduce
$a_b = \lvert F_d\rvert/m$. For a stronger force or a smaller mass the profile stops
short of the target and the remaining distance is covered slowly by the linear part of
the control law: no overshoot, but a longer settling time.

**Equivalent design force.** Any maneuver can be assigned the force for which its peak
speed $v_p$ would be the time-optimal one, by solving Section 2 for $a_b$:

$$\frac{1}{a_b} = \frac{2d}{v_p^2} - \frac{1}{a_f}, \qquad F_\text{eq} = -m_0 a_b .$$

$F_\text{eq}$ summarizes how aggressively a design brakes: it will overshoot roughly
when $\lvert F_d\rvert\, m_0/m < \lvert F_\text{eq}\rvert$, by the amount of Eq. (1) with
$F_0 = F_\text{eq}$.

## 4. Steady state against a constant force

**LQR** ($u = K_p e - K_v v$, no integrator). At rest $\eta K_p e = -F_d$:

$$e_\text{ss} = -\frac{F_d}{\eta K_p}, \qquad 0 < -F_d < F_\text{cap}. \tag{2}$$

The offset is proportional to the force, inversely proportional to the effectiveness,
and independent of the mass and of the thrust limit. It exceeds the 20 mm settling band
for $\lvert F_d\rvert > 0.02\,\eta K_p$: 19.3 mN for the nominal design ($K_p$ = 0.963
N/m) and 13.2 mN for the ensemble design ($K_p$ = 0.660 N/m).

**MPC and MPPI** predict with the nominal model, which has no external force. At rest
the optimizer sees a mass that would stay where it is without thrust, and chooses a
thrust only because the position error is penalized. The command at rest is therefore a
function of the error alone, $u = \phi(e)$, the *static law* of the design, and the
steady error against a constant force solves

$$\eta\,\phi(e_\text{ss}) = -F_d . \tag{3}$$

$\phi$ has no closed form, but it is a property of the frozen design and can be
evaluated without simulating a closed loop (`phase3a_analysis.static_law`: the
controller is called repeatedly at a fixed state until its warm start has converged).
For MPPI the same reasoning applies to the mean command; its realized command also
carries sampling noise.

**PID.** At an equilibrium $e = 0$ and the integral term carries the whole holding
thrust, $\eta K_i I = -F_d$. The offset is zero for every feasible force, but the
integral state has to travel to its new value, which takes the slow mode of Section 5.
The implemented integrator is conditional: it is frozen while the command is saturated
in the direction of the error. During the positioning maneuver it therefore accumulates
only in the unsaturated part, and the value it holds when the maneuver ends depends on
the maneuver. The error seen in a finite window after the maneuver is
$(F_\text{hold} - \eta K_i I_\text{end}) / (\eta K_p)$ decaying with the slow mode; it can
be of either sign and is small only when the maneuver happens to leave
$K_i I \approx -F_d$.

## 5. Local modes

**Continuous-time PID loop.** With $u = K_p e + K_i \int e - K_d v$:

$$m s^3 + \eta K_d s^2 + \eta K_p s + \eta K_i = 0 .$$

Routh–Hurwitz (Franklin, Powell and Emami-Naeini 2015, Section 3.6.3): all coefficients
positive and $\eta K_d K_p > m K_i$, i.e.

$$m < m_\text{crit} = \frac{\eta K_d K_p}{K_i}.$$

| | Nominal | Ensemble |
|---|---|---|
| poles (rad/s) | −1.63, −0.0450, −0.000800 | −1.13, −0.0290, −0.000702 |
| time constants | 0.6 s, 22 s, 1250 s | 0.9 s, 34 s, 1424 s |
| $m_\text{crit}$ | 23 400 kg | 18 700 kg |

The slow pole is close to $-K_i/K_p$ (time constants 1274 and 1460 s) because the three
poles are widely separated, but it is a root of the cubic, not that ratio. A heavier
mass does not destabilize the continuous loop for any plausible value.

**Discrete-time loops.** The implemented controllers hold their command for $T$. With
the exact zero-order-hold plant and $z = (e, v, I)$ for PID, $z = (e, v)$ for LQR:

$$z_{k+1} = A z_k + E F_d,\qquad
A_\text{PID} = \begin{pmatrix}1 & -T & 0\\ 0 & 1 & 0\\ T & 0 & 1\end{pmatrix}
+ \eta\begin{pmatrix}-T^2/2m\\ T/m\\ 0\end{pmatrix}\begin{pmatrix}K_p & -K_d & K_i\end{pmatrix},$$

$$A_\text{LQR} = \begin{pmatrix}1 & -T\\ 0 & 1\end{pmatrix}
+ \eta\begin{pmatrix}-T^2/2m\\ T/m\end{pmatrix}\begin{pmatrix}K_p & -K_v\end{pmatrix}.$$

$A_\text{LQR}$ with the true mass and the fixed nominal gain is
$A_{\text{true},d} - B_{\text{true},d} K_\text{nom}$ in error coordinates. The loop gain
enters only through $\eta/m$.

The discrete loops have a failure mode the continuous analysis does not show. The
velocity feedback acts through $\eta K_v T/m$ per update. The fast eigenvalue is
approximately $1 - \eta K_v T/m$; it moves toward $-1$ as the mass *decreases* (or the
effectiveness increases) and crosses it near

$$\frac{\eta K_v T}{m} \approx 2 \quad\Longrightarrow\quad
\frac{m}{m_0} \approx \frac{\eta K_v T}{2 m_0}.$$

Beyond that the linear loop is unstable with a mode that alternates sign at every update
(period $2T$ = 1 s at $T$ = 0.5 s). Exact crossings from the eigenvalues of $A$
(`analysis.flip_mass`): mass ratio 0.494 (nominal LQR), 0.503 (ensemble LQR),
0.418 (nominal PID), 0.291 (ensemble PID). In the implemented loop the thrust cannot go
below zero or above the limit, so the growth stops: the expected behaviour below the
crossing is a bounded alternation of the thrust, not divergence. This is a statement
about the local linear loop; what the saturated loop does is measured (Experiment D and
the exploratory run X1).

## 6. Response to a sinusoidal force

**Continuous approximations.** For the PID and LQR loops

$$\frac{E(s)}{F_d(s)}\bigg|_\text{PID} = \frac{-s}{m s^3 + \eta(K_d s^2 + K_p s + K_i)},\qquad
\frac{E(s)}{F_d(s)}\bigg|_\text{LQR} = \frac{-1}{m s^2 + \eta(K_v s + K_p)} .$$

Asymptotes of the gain $\lvert G\rvert$ (m/N), with $\omega = 2\pi f$:

| Range | PID | LQR |
|---|---|---|
| $\omega \ll K_i/K_p$ | $\omega/(\eta K_i)$, falls to zero | — |
| $K_i/K_p \ll \omega \ll K_p/K_d$ | $1/(\eta K_p)$ | $1/(\eta K_p)$ |
| $K_p/K_d \ll \omega \ll \eta K_d/m$ | $1/(\eta K_d\,\omega)$ | $1/(\eta K_v\,\omega)$ |
| $\omega \gg \eta K_d/m$ | $1/(m\omega^2)$ | $1/(m\omega^2)$ |

The integrator helps only below $f = K_i/(2\pi K_p)$ = 0.125 mHz (nominal) and 0.109 mHz
(ensemble), periods of more than two hours. Above it the PID is a PD loop. The corner
$K_p/K_d$ is 7.1 mHz (nominal PID), 4.6 mHz (ensemble PID), 7.1 mHz (nominal LQR) and
4.7 mHz (ensemble LQR). Lower position gains mean a larger low-frequency gain: the
ensemble designs are predicted to be *more* sensitive to slow periodic forces.

**Exact sampled-data response** (`analysis.disturbance_response`). The simulator holds
the force over each plant step and the command over each controller period. For
$F_d(t_i) = \operatorname{Im}(e^{j\omega t_i})$ on the plant grid, the state at the
controller instants is $z_k = \operatorname{Im}(Z e^{j\omega kT})$ with

$$Z = \left(e^{j\omega T} I - A\right)^{-1}\Gamma(\omega), \qquad
\Gamma(\omega) = \sum_{i=0}^{n-1} S^{\,n-1-i} g\, e^{j\omega i \Delta t},$$

where $n = T/\Delta t$, and $S$, $g$ are the exact motion of $(e, v)$ over one plant step
under a constant force. The error between controller instants follows from the held
command; the fundamental of the error on the plant grid is the average of the
sub-step phasors referred to a common time. $\lvert X\rvert$ is the predicted
$G_d$ and $\arg X$ the predicted phase, in the convention of
`metrics.harmonic_response`. The test suite checks this prediction against the
simulator at 1 mN to 0.2 % in gain and 0.3° in phase.

**Validity.** The prediction holds while the thrust stays strictly inside its limits.
The quasi-static thrust is $-F_d(t)$, so for $F_d = -10\ \text{mN} + A_d \sin\omega t$ it
stays positive for $A_d < 10$ mN at low frequency. At $A_d \ge 10$ mN the thrust
reaches zero, the loop is open for part of each period and the response is no longer a
scaled copy of the linear one. Because the nonlinearity is the saturation of the
actuator, the fundamental of the response is what a describing-function analysis would
use (Slotine and Li 1991, Chapter 5); here it is measured, not predicted, and
$G_d = A_e/A_d$ is reported per amplitude. It is not a transfer function.

## 7. Force pulse

A pulse $F$ of duration $\tau$ that the controller does not counteract changes the
momentum by $F\tau$: $\Delta v = F\tau/m$ (`analysis.pulse_velocity_change`). The
controllers do counteract it, so the observed velocity change is smaller; $F\tau/m$ is
an upper bound when the thrust is free to respond and the exact value when it is
saturated for the whole pulse.

For the unsaturated PD part of the loop ($K_d$ or $K_v$ for the velocity gain) the
inertia term is negligible on the time scale $K_d/K_p \approx 22$ to 34 s
($m/K_d \approx 0.6$ s), and the deflection follows

$$K_d\,\dot{\delta} + K_p\,\delta \approx F
\quad\Longrightarrow\quad
\delta_\text{peak} \approx \frac{\lvert F\rvert}{\eta K_p}\left(1 - e^{-\tau K_p/K_d}\right). \tag{4}$$

Short pulses ($\tau \ll K_d/K_p$) act as impulses, $\delta_\text{peak} \approx
\lvert F\rvert\tau/(\eta K_d)$: the peak depends only on the impulse $F\tau$. Long pulses
approach the quasi-static deflection $\lvert F\rvert/(\eta K_p)$, which for LQR is the
change of the offset of Eq. (2). Equation (4) needs the net force to stay inside
$(-F_\text{cap}, 0)$ and the thrust unsaturated.

When the pulse removes the braking authority (net force $\ge 0$) the thrust goes to zero
and the mass is in free motion: it gains $\Delta v = F_\text{net}\tau/m$ and, after the
pulse, can be stopped only by the −10 mN force, over a distance
$m\,\Delta v^2/(2\lvert F_d\rvert)$ in addition to the distance travelled during the
pulse. The resulting excursion is a property of the physics, not of the controller.

## References

Athans and Falb (1966), Franklin, Powell and Emami-Naeini (2015) and Slotine and Li
(1991) are in [references.bib](references.bib) with the sources against which their
bibliographic data were checked. The derivations above do not depend on results from
those books beyond the standard statements cited.
