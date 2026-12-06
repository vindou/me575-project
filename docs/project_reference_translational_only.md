> **HISTORICAL DOCUMENT: translational-only study (Phases 1 to 4A).**
> This reference describes the one-axis thruster model only. The approved project also
> has four reaction wheels for attitude control, which this study did not model; the
> attitude orientation that sets the thrust direction was assumed fixed and aligned. The
> current reference for the full system is [project_reference.md](project_reference.md).
> The numbers below are valid results **for the one-dimensional model** and are kept
> unchanged; `results/MANIFEST.md` says which of them the integrated study reproduces,
> which it supersedes and which remain valid only as reduced-order results. The file was
> named `docs/project_reference.md` until the full-scope recovery
> (`docs/recovery_plan.md`).
>
> **Reading note (added in the documentation revision after the recovery).** Statements
> below that "the thruster cannot brake" and that the opposing force is "the only
> braking" hold for this fixed-attitude, one-axis model. They are not limits of the
> integrated spacecraft, which can in principle reverse its thrust direction by
> reorientation ([integrated_model.md](integrated_model.md), Section 4).

# Project reference: one-axis CubeSat positioning with one-directional thrust

Technical consolidation of Phases 1 to 3C (Phase 4A). This is the team's reference for
writing the final 5–8 page IEEE report. **It is not the report.** It collects, in one
place, what was built, what was measured, why the controllers behaved as they did, which
figures and tables to use, and what is still open.

State of the repository described here: branch `phase4a-consolidation`, on top of commit
`60e0e41` (Phase 3C). No experiment was run, no controller retuned and no code changed
for this document.

## How to use this document

- **Writing a report section:** go to Section 10 (outline), which points to the
  equations, findings, figures and bibliography keys for each section.
- **Explaining why something happened:** Section 8 (comparison by cause) and Section 11
  (questions and answers).
- **Quoting a number:** take it from Section 7 and cite the table file named under
  "Sources" there. Before quoting from an older phase document, check Section 12.
- **Choosing figures:** Section 9.
- **Finding a file:** Section 13.

### Evidence labels

Where the status of a statement matters, it carries one of these labels:

| Label | Meaning |
|---|---|
| **[A]** | Analytical derivation (for the linear, unsaturated loop unless stated) |
| **[V]** | Verified numerically: a prediction and a saved simulation result agree, or a number was re-read from a saved table |
| **[E]** | Empirical observation from simulation only; finite duration, no proof |
| **[P]** | Plausible explanation, consistent with the data but not tested in isolation |
| **[U]** | Unresolved |

Three warnings that apply throughout:

1. The −10 mN opposing force is a **hypothetical benchmark condition**, not an
   environment model (Section 2.1).
2. All "stability" results are linear and local, or finite-time observations
   (Section 5.7). All timing results are measurements on two general-purpose computers,
   not real-time guarantees (Section 7.11).
3. `results/phase3a/canonical/` supersedes `results/phase2a/evaluation/` (Section 6.9).

### Principal findings

1. **The plant dictates the maneuver.** With one-sided thrust, braking comes only from
   the opposing force. All four nominally tuned controllers converge to the same
   minimum-time full-thrust-then-coast trajectory (settling 47–48 s against a 49.4 s
   bound).
2. **Integral action is the architectural difference that matters.** LQR, MPC and MPPI,
   implemented without it, hold offsets of 10.4, 10.2 and 16.8 mm that are predicted
   exactly ($-F_d/(\eta K_p)$; exact optimum of the horizon cost). Only the PID meets the
   10 mm target, slowly (1250 s mode).
3. **LQR and MPC are the same controller here** wherever the thrust limits are inactive;
   prediction does not help braking because the model omits the braking force.
4. **Nominal tuning leaves zero braking margin.** Overshoot is committed at peak speed
   and equals stopping distance minus distance left (within 5 % in 107 of 109
   conditions): 88–91 % at half the force, 6 % per 10 % excess mass, 35 % at 1.5 m.
5. **Ensemble tuning buys margin with speed and position gain.** No overshoot over wide
   ranges, mean objective 2–4 times lower on held-out scenarios; but a three- to
   four-fold slower nominal maneuver, larger LQR/MPC offsets, and only 52–65 % of
   individual scenarios improved.
6. **Noise loads the actuator before the tracking**, and clipping at zero thrust turns
   zero-mean noise into a position bias. The PID's anti-windup rule makes that bias
   permanent.
7. **A held command is stable only for $T < 2m/(\eta K_v)$.** Confirmed against 240
   simulated cells; independent of computing time. Beyond it the one-sided actuator
   produces a bounded 0 / 20 mN alternation that the tracking objectives do not detect.
8. **Computation is not the limit at 2 Hz** (≤ 1.8 % of the interval, measured). More
   iterations, samples or horizon do not improve a converged optimizer solving a problem
   whose model is incomplete.

## Contents

1. [Project overview](#1-project-overview)
2. [Literature and physical parameters](#2-literature-and-physical-parameters)
3. [System modeling and analysis](#3-system-modeling-and-analysis)
4. [Controller synthesis](#4-controller-synthesis)
5. [Stability analysis](#5-stability-analysis)
6. [Experimental methodology](#6-experimental-methodology)
7. [Experimental results and discussion](#7-experimental-results-and-discussion)
   - 7.1 Nominal controller comparison
   - 7.2 Nominal against ensemble tuning
   - 7.3 Constant force
   - 7.4 Sinusoidal force
   - 7.5 Transient recovery (force pulse)
   - 7.6 Mass and actuator uncertainty
   - 7.7 Long-duration regulation
   - 7.8 Position and velocity measurement noise
   - 7.9 Displacement and initial-condition generalization
   - 7.10 Combined uncertainty
   - 7.11 Computational benchmarking
   - 7.12 Update frequency
   - 7.13 MPC horizon and iterations
   - 7.14 MPPI samples and other parameters
8. [Overall controller comparison](#8-overall-controller-comparison)
9. [Figure and table catalog](#9-figure-and-table-catalog)
10. [Suggested final report outline](#10-suggested-final-report-outline)
11. [Technical questions and answers](#11-technical-questions-and-answers)
12. [Known inconsistencies, unsupported claims and unresolved questions](#12-known-inconsistencies-unsupported-claims-and-unresolved-questions)
13. [Resource index](#13-resource-index)
- [Appendix: notation](#appendix-notation)

## 1. Project overview

### 1.1 Physical system and control objective

A 6U CubeSat is modeled as a point mass moving along one axis. A single thruster pushes
in the $+p$ direction only, with a force between 0 and $F_{\max}$ = 0.1 N. A constant
external force $F_d$ = −10 mN opposes the motion. The task is a **1 m rest-to-rest
position step**, then holding the position.

Four controllers are compared on this plant: **PID**, **LQR**, **MPC** (gradient-based,
single shooting) and **MPPI** (sampling-based). All receive position and velocity; none
is told the external force.

Benchmark targets (chosen by the team, not mission requirements; `config/tuning/objective.yaml`):
steady-state RMS position error ≤ 10 mm, steady-state RMS velocity ≤ 1 mm/s, overshoot
≤ 5 % of the displacement, settling time ≤ 120 s.

### 1.2 Scope and motivation

The plant is deliberately minimal, a double integrator with a one-sided bounded input,
so that the differences between controllers can be explained from first principles. What
makes it non-trivial is the actuator: **the thruster cannot brake**. All deceleration
comes from the external force, which is nine times weaker than full thrust. Most results
of this project follow from three facts:

1. braking authority is $|F_d|/m$ and no controller can exceed it;
2. holding position needs a constant 10 mN of thrust, which a controller without integral
   action can only produce from a standing position error;
3. a command is held for one update interval, which limits the usable velocity gain.

Out of scope by decision: orbital dynamics, attitude, propellant mass change, valve
dynamics or pulse-width modulation, state estimation, measurement filters, integral or
disturbance-estimating extensions of LQR/MPC/MPPI, hardware experiments.

### 1.3 Project phases

| Phase | Content | Main documents |
|---|---|---|
| 1 | Plant, four controllers, nominal tuning, nominal comparison | [physical_model.md](physical_model.md), [controller_derivations.md](controller_derivations.md), [tuning_methodology.md](tuning_methodology.md), [nominal_results.md](nominal_results.md) |
| 2A | Ensemble (robust) tuning of all four controllers | [ensemble_tuning.md](ensemble_tuning.md), [phase2a_results.md](phase2a_results.md) (numbers partly superseded, see §12) |
| 2B | Declarative experiment framework, metrics, statistics | [experiments.md](experiments.md), [experiment_metrics.md](experiment_metrics.md) |
| 3A | Canonical family comparison; constant, sinusoidal and pulse forces; mass and thrust uncertainty; long runs | [phase3a_methodology.md](phase3a_methodology.md), [phase3a_analysis.md](phase3a_analysis.md), [phase3a_results.md](phase3a_results.md) |
| 3B | Measurement noise; maneuver generalization; combined uncertainty | [phase3b_methodology.md](phase3b_methodology.md), [phase3b_analysis.md](phase3b_analysis.md), [phase3b_results.md](phase3b_results.md) |
| 3C | Timing, update interval and sampled-data stability, MPC and MPPI sensitivity | [phase3c_methodology.md](phase3c_methodology.md), [phase3c_analysis.md](phase3c_analysis.md), [phase3c_results.md](phase3c_results.md) |

Total closed-loop runs in the Phase 3 datasets: 3 808 (3A, including 1 040 canonical),
12 696 (3B), 2 105 (3C). No numerical failure in any of them.

## 2. Literature and physical parameters

Source: [literature_review.md](literature_review.md), [references.bib](references.bib).
The bibliography records how well each source was checked (V1 = value read in the
document, V2 = extracted from a fetched page, V3 = search snippet or record only). **No
value in the model is taken from a source; the sources show only that the values are
plausible.**

### 2.1 Parameters, sources, status

| Quantity | Value | What the literature supports (bib key) | Status |
|---|---|---|---|
| Mass | 11 kg | 6U typical maximum 12 kg (`cds_rev14_1`); ASTERIA 10.2 kg without propulsion (`eoportal_asteria`); 6U with propulsion 13.5–14 kg (`nasa_lunar_flashlight`, `wikipedia_marco`) | assumption, plausible |
| Maximum thrust | 0.1 N | 0.1 N green-monopropellant thrusters (`nasa_soa_propulsion`); MarCO 4 × 25 mN cold gas (`vacco_marco_mips`); CanX-4/5 12.5–50 mN (`roth2016canx45`) | assumption, plausible as a thruster class; high for one cold-gas thruster |
| Continuous throttling 0 to $F_{\max}$ | modeled | proportional thrust reported only up to 10 mN; real thrusters pulse (minimum impulse bit 0.5 mN s, valve < 20 ms; `vacco_marco_mips`) | **not supported as hardware**; read it as a duty-cycle average |
| Single one-directional thruster | modeled | flown systems carry 8 to 12 thrusters (`vacco_marco_mips`, `nasa_cpod`, `banker2019seeker`); closest analogue is one thrust axis that is slewed (`roth2016canx45`) | assumption, unusual |
| Opposing force | −10 mN, constant | drag at 400 km is 5.5 to 16 µN, solar pressure below 0.5 µN (derived with `ecss_e_st_10_04c`, `orekit_srp`) | **hypothetical**: 164 to 17 000 times drag at 400 km |
| Maneuver | 1 m step from rest | docking and inspection scales (`bualat2021astrobee`, `idss_idd_revF`) | hypothetical, reasonable scale |
| 10 mm steady-state target | objective | about 1 cm docking tolerance (`bualat2021astrobee`); 10 mm metrology (`spheres_factsheet`) | order of magnitude supported |
| Settling 120 s, overshoot 5 %, 1 mm/s | objective | none found | team-chosen |
| Ensemble ranges (mass ±10 %, force ±50 %, effectiveness 0.9–1.1, noise up to 5 mm and 0.5 mm/s, initial velocity ±10 mm/s, step 0.5–2 m) | [config/ensembles/phase2a.yaml](../config/ensembles/phase2a.yaml) | none | team-chosen |

What the −10 mN would correspond to physically (derived in the literature review, not
claimed): drag near 140–160 km altitude, an air-bearing table tilted by 0.0053°, forced
station-keeping at a radial offset, or an opposing actuator fault. Holding against it
costs 3 N s per 300 s.

### 2.2 Method references

LQR and the discrete Riccati equation: `anderson1990optimal`. MPC stability conditions
and offset without a disturbance model: `rawlings2017mpc`. L-BFGS and line search:
`nocedal2006numerical`. MPPI: `williams2017mppi`, `williams2018information`. PID,
windup, Routh criterion, zero-order-hold equivalents: `astrom2008feedback`,
`franklin2015feedback`. Time-optimal double integrator: `athans1966optimal`. Relative
orbital motion background: `clohessy1960terminal`.

Cautions recorded in the bibliography itself (carry them into the paper):
`bryson1975applied` is cited for Bryson's rule, but that the rule appears in that book is
unconfirmed; the two MPPI papers were not read in full, so do not attribute specific
formulas to them; `athans1966optimal` is unconfirmed for the asymmetric-bound case;
`wikipedia_marco` is a tertiary source.

## 3. System modeling and analysis

Code: [cubesat_sim/thruster1d.py](../cubesat_sim/thruster1d.py),
[cubesat_sim/sim.py](../cubesat_sim/sim.py). Detailed text: [physical_model.md](physical_model.md).

### 3.1 Equations of motion

State $x = [p,\ v]^\top$ (position in m, velocity in m/s), command $u$ (requested force,
N):

$$\dot p = v, \qquad m\,\dot v = \eta\,\mathrm{sat}_{[0,F_{\max}]}(u) + F_d(t).$$

- $m$ = 11 kg, $F_{\max}$ = 0.1 N ([config/plant/cubesat_6u.yaml](../config/plant/cubesat_6u.yaml)).
- $\eta$ = thrust effectiveness (1 nominally): scales the delivered force.
- $F_d$ = −0.01 N constant in the nominal scenario
  ([config/scenarios/nominal_matched.yaml](../config/scenarios/nominal_matched.yaml)).
- The plant applies the limit, whatever the controller requests. "Duty cycle" means
  $u/F_{\max}$ clipped to [0, 1]; it is a continuous average. No valve, pulse or minimum
  impulse is modeled.

Every scenario holds two plants: the **nominal plant** (11 kg, 0.1 N), from which
controllers are built, and the **true plant**, which is simulated. Uncertainty
experiments change only the true plant.

### 3.2 State space and discretization

Inside the limits and with $\eta = 1$:

$$\dot x = A x + B\,(u + F_d),\qquad A = \begin{bmatrix}0 & 1\\ 0 & 0\end{bmatrix},\quad B = \begin{bmatrix}0\\ 1/m\end{bmatrix}.$$

Exact zero-order-hold model for a command held over $T$:

$$x_{k+1} = A_d x_k + B_d (u_k + F_d),\qquad A_d = \begin{bmatrix}1 & T\\ 0 & 1\end{bmatrix},\quad B_d = \begin{bmatrix}T^2/(2m)\\ T/m\end{bmatrix}.$$

For $T$ = 0.5 s: $B_d = [0.011364,\ 0.045455]^\top$.

Simulation: fixed-step RK4 with plant step $\Delta t$ = 0.05 s, command and external
force held over each step (exact for piecewise-constant forces). The controller runs
every $T_c$ (a whole multiple of $\Delta t$; 0.5 s in the two main design families) and
the simulator holds its command in between. Double precision throughout.

### 3.3 Actuator constraint and equilibrium

$0 \le F \le \eta F_{\max}$. To hold any position the thrust must cancel the external
force:

$$F_{\rm eq} = -F_d = 10\ \text{mN}\quad(\text{duty } 0.1).$$

An equilibrium exists only if $-\eta F_{\max} \le F_d \le 0$. With $F_d > 0$ (a force
pushing forward) no thrust can hold the position; with $F_d = 0$ the thruster can hold
but can never remove velocity.

The linear model is valid only while the command stays inside the limits: thrust
deviations from the hold value must stay below $\min(-F_d,\ F_{\max}+F_d)$ = 10 mN. With
a position gain near 1 N/m that is a 10 mm error. **The loop leaves its linear range for
any error above about a centimeter.**

### 3.4 Controllability

The unconstrained linear pair is controllable: $\mathrm{rank}[B,\ AB] = 2$ and
$\det[B_d,\ A_dB_d] = -T^3/m^2 \neq 0$ for every $T > 0$. This says little in practice.
With the input constraint, velocity can be reduced only at the rate $|F_d|/m$, so what
matters is the set of states from which the target can be reached **without overshoot**:

$$\{\,v \ge 0,\quad p_{\rm ref} - p \ \ge\ v^2/(2a_b)\,\}.$$

### 3.5 Braking authority, stopping distance, minimum time

$$a_f = \frac{\eta F_{\max} + F_d}{m} = 8.18\times10^{-3}\ \text{m/s}^2,\qquad a_b = \frac{-F_d}{m} = 9.09\times10^{-4}\ \text{m/s}^2,\qquad a_f/a_b = 9.$$

Stopping distance from speed $v$ with zero thrust:

$$d_{\rm stop} = \frac{v^2}{2a_b} = \frac{m v^2}{2|F_d|} = 550\,v^2\ \text{m}\quad(0.495\ \text{m from } 30\ \text{mm/s}).$$

Minimum-time maneuver (full thrust, then coast to rest exactly at the target), for
distance $d$ and initial speed $v_0$:

$$v_{pk} = \sqrt{\frac{2d + v_0^2/a_f}{1/a_f + 1/a_b}},\qquad t_{\rm switch} = \frac{v_{pk}-v_0}{a_f},\qquad T^\star = t_{\rm switch} + \frac{v_{pk}}{a_b}.$$

For the nominal 1 m step: $t_{\rm switch}$ = 4.94 s, $T^\star$ = **49.44 s**,
$v_{pk}$ = 40.45 mm/s. Ten percent of the distance is covered under thrust and ninety
percent while coasting.

Consequences used throughout:

- **Unavoidable overshoot.** If the stopping distance exceeds the distance left, the
  overshoot is at least $\max(0,\ m v_0^2/(2|F_d|) - d)$, whatever the controller.
- **Recovery from overshoot is slow.** Returning from an overshoot $\delta$ takes
  $\sqrt{2\delta/a_b}$: 10.5 s for 50 mm.
- **Impulse cannot rank controllers.** Any run that starts and ends at rest uses
  $\int F\,dt = -F_d T$ = 3.000 N s over 300 s. All eight designs measure 3.000 N s.

Functions: `equilibrium`, `acceleration_authority`, `stopping_distance`,
`minimum_time_maneuver` in [thruster1d.py](../cubesat_sim/thruster1d.py); further
closed-form tools in [cubesat_sim/analysis.py](../cubesat_sim/analysis.py).

### 3.6 Why the opposing force is needed

Without it a one-directional thruster can never reduce velocity: a rest-to-rest move is
impossible and any overshoot is permanent. The constant −10 mN is the only braking
authority in the problem. It is a benchmark condition, not an environment model
(Section 2.1). Its value puts the hold point at 10 % duty, well inside the actuator
range, and creates the 9 : 1 asymmetry between acceleration and braking.

### 3.7 Measurement and disturbance models

Measurements ([cubesat_sim/measurements.py](../cubesat_sim/measurements.py)):
$\hat p = p + b_p + n_p$, $\hat v = v + b_v + n_v$. Nominal scenario: exact. Noise
experiments: zero-mean white Gaussian noise, one independent sample per controller
update, no bias. A sample depends only on the seed and the time, so every controller
sees the same noise sequence on the same scenario. There is no estimator or filter;
metrics always use the true state and the applied thrust.

Disturbances ([cubesat_sim/disturbances.py](../cubesat_sim/disturbances.py)): constant,
step, pulse, piecewise, sinusoid, multisine, white and correlated random forces, and
sums of these. They act on the true plant only.

### 3.8 Modeling simplifications and limitations

One axis; point mass; constant mass; no orbital dynamics (Clohessy–Wiltshire terms
omitted); no attitude coupling; ideal thruster apart from its limits (no minimum impulse,
valve delay or quantization); full-state measurement; zero computational delay (the
command is available at the sampling instant); a constant opposing force of hypothetical
size. Results are properties of this model.

## 4. Controller synthesis

Detailed derivations: [controller_derivations.md](controller_derivations.md). Code:
[cubesat_sim/controllers/](../cubesat_sim/controllers/). This section describes the
algorithms **as implemented**.

### 4.1 Common structure

Interface: `u, state, diag = update(spec, params, t, y, state)`, built only through
`build_controller(name, nominal_model, reference, config, seed)`
([controllers/__init__.py](../cubesat_sim/controllers/__init__.py),
[base.py](../cubesat_sim/controllers/base.py)). A controller is built from the nominal
mass and $F_{\max}$, the reference and its settings. There is no argument through which
the external force, a feedforward or the true plant could reach it.

Constraint handling differs by design:

| Controller | How the thrust limits are handled |
|---|---|
| PID | command not limited; the plant clips; the integrator is frozen while clipped (anti-windup) |
| LQR | command not limited; the plant clips; nothing else |
| MPC | decision variables mapped into [0, 1] by a squashing function, so every plan is feasible |
| MPPI | every sampled plan and the averaged plan are clipped to [0, 1] |

### 4.2 PID ([pid.py](../cubesat_sim/controllers/pid.py))

$$e = p_{\rm ref} - \hat p,\qquad u = K_p e + K_i I + K_d\,(v_{\rm ref} - \hat v),\qquad I \leftarrow I + T_c\,e.$$

- The derivative term uses the **measured velocity**, not a differentiated position. No
  derivative filter.
- Integral: forward Euler at the update interval; the command uses the integral before
  it is updated; initial value 0. No feedforward: the integral must itself find
  $K_i I_\infty = -F_d/\eta$.
- **Anti-windup by conditional integration**: the integral is not updated at an update
  where the unsaturated command is at or above $F_{\max}$ with $e > 0$, or at or below 0
  with $e < 0$ (nominal limits). No back-calculation, no clamp.
- Gains were found by search (Section 4.7), not pole placement.
- Continuous-loop characteristic polynomial $m s^3 + K_d s^2 + K_p s + K_i$;
  Routh–Hurwitz: $K_d, K_i > 0$ and $K_d K_p > m K_i$, checked at construction.

### 4.3 LQR ([lqr.py](../cubesat_sim/controllers/lqr.py))

Discrete infinite-horizon LQR on the exact zero-order-hold model at the controller's own
interval:

$$J = \sum_k \big(e_k^\top Q e_k + R u_k^2\big),\qquad e = x - x_{\rm ref},\qquad u = -K e = K_p(p_{\rm ref}-\hat p) + K_v(v_{\rm ref}-\hat v).$$

- Weights by Bryson's rule: $Q = \mathrm{diag}(1/p_s^2,\ 1/v_s^2)$, $R = 1/F_s^2$ with
  $F_s$ = 0.1 N; the search chooses $p_s$ and $v_s$.
- $P$ from `scipy.linalg.solve_discrete_are`; $K = (R + B_d^\top P B_d)^{-1} B_d^\top P A_d$.
  Checked at construction: controllability, detectability, spectral radius of
  $A_d - B_dK$ below 1, Riccati residual below $10^{-8}$.
- **No integral state, no feedforward, no hold-thrust term.** Under a constant unknown
  force the loop rests at

$$p_{\rm ref} - p_{ss} = \frac{-F_d}{\eta K_p}.$$

- The cost is a sum over steps, so the same weights give a stiffer loop at a shorter
  interval (this matters in Section 7.12).
- A fixed-gain mode (apply a given $K$ at any interval) exists for the Phase 3C
  stability diagnostic only.

### 4.4 Shared prediction model and cost of MPC and MPPI ([horizon.py](../cubesat_sim/controllers/horizon.py))

Plan: $N = H/T_c$ duty cycles $d_0..d_{N-1} \in [0,1]$, $u_k = F_{\max} d_k$.

Prediction model: nominal mass and $F_{\max}$, exact zero-order-hold step, **no external
force and no effectiveness**:

$$p_{k+1} = p_k + T_c v_k + \frac{T_c^2}{2m}u_k,\qquad v_{k+1} = v_k + \frac{T_c}{m}u_k,\qquad x_0 = \hat x.$$

Cost (dimensionless):

$$J = T_c\sum_{k=1}^{N-1}\big(q_p \tilde e_{p,k}^2 + q_v \tilde e_{v,k}^2\big) + T_c\, r_u \sum_{k=0}^{N-1} d_k^2 + q_{pf}\,\tilde e_{p,N}^2 + q_{vf}\,\tilde e_{v,N}^2,$$

with $\tilde e_p = (p - p_{\rm ref})/1\ \text{m}$ and $\tilde e_v = (v - v_{\rm ref})/0.05\ \text{m/s}$.
The input term penalizes duty itself (not its deviation from the hold value). A rate term
exists in the code with weight 0 in every frozen design. No terminal constraint; the
terminal cost is a weighted error, not a Riccati cost-to-go.

Two consequences:

1. Because the model has no opposing force, the plan believes that zero thrust means
   constant velocity. While a plan coasts over a horizon $H$ its position prediction is
   wrong by $|F_d|H^2/(2m)$ (182 mm over 20 s).
2. At rest, holding position needs 10 mN, which the cost charges for and the model sees
   no reason to apply. The loop comes to rest where the **first move of the optimal plan
   equals $-F_d$**, at a nonzero error. This is the *structural offset*; it is computed
   exactly by `analysis.receding_horizon_offset`.

### 4.5 MPC ([mpc.py](../cubesat_sim/controllers/mpc.py))

- Single shooting; decision variables $z \in \mathbb{R}^N$ with
  $d(z) = \mathrm{clip}\big((1+2\varepsilon)\tfrac{1+\tanh z}{2} - \varepsilon,\ 0,\ 1\big)$.
  With $\varepsilon = 0$ the limits are approached asymptotically; with $\varepsilon > 0$
  exact zero and full thrust are reachable.
- Optimizer: L-BFGS from `optax.lbfgs()` with library defaults (memory 10, zoom line
  search), gradient by reverse-mode differentiation through the rollout. The L-BFGS
  memory is rebuilt at every update.
- Budget: `iterations` per update (`first_iterations` at the first). The gradient
  tolerance is 0, so the loop stops early only at an exactly zero gradient.
- Warm start: previous plan shifted by one step and clipped in $z$. Cold start: 50 %
  duty.
- If the result is not finite, the warm-start plan is kept (never observed in the
  experiments).
- Reference for verification, not used in the loop: `mpc.reference_solution`, the exact
  optimum of the same problem by box-constrained linear least squares.

### 4.6 MPPI ([mppi.py](../cubesat_sim/controllers/mppi.py))

Same plan, model and cost as the MPC; only the optimizer differs. One update performs
$n$ rounds of:

1. **Sample.** Gaussian perturbations at a few knots along the horizon, linearly
   interpolated to all $N$ steps: $V_j = \mathrm{clip}(V + \epsilon_j,\ 0,\ 1)$,
   $j = 1..K$ (sample 0 is the unperturbed plan).
2. **Evaluate** the cost $S_j$ of each sampled plan (vectorized).
3. **Weight.** $w_j \propto \exp\!\big(-(S_j - S_{\min})/(\lambda\,\Delta)\big)$ with
   $\Delta = \mathrm{median}(S) - S_{\min}$. The temperature $\lambda$ is dimensionless
   because the costs are normalized by their own spread.
4. **Average.** $V \leftarrow \mathrm{clip}(\sum_j w_j V_j,\ 0,\ 1)$.

The sampling width shrinks geometrically within one update from $\sigma_0$ to
$f\sigma_0$ and restarts at the next update. The plan is then shifted as a warm start.
The random key is part of the controller state; a controller seed fixes the sequence.

This is an annealed, cost-normalized importance-sampling optimizer of the deterministic
MPC problem. It is in the MPPI family but **omits the control-cost correction term of
the published algorithm** and makes no path-integral optimality claim. Describe it that
way in the paper.

Property specific to this plant: at zero duty the clipped samples are $\max(\epsilon, 0)$,
so the average is biased upward by an amount of the order of the final sampling width.
The MPPI command is a weighted average and is never exactly at a limit, which is why its
saturation counters read zero.

### 4.7 Nominal tuning (Phase 1)

Documents: [tuning_methodology.md](tuning_methodology.md). Code:
[cubesat_sim/tuning.py](../cubesat_sim/tuning.py). Settings:
[config/tuning/matched.yaml](../config/tuning/matched.yaml),
[config/tuning/objective.yaml](../config/tuning/objective.yaml).

Each controller is tuned by seeded staged random search on the **single nominal
scenario** (the true plant with its −10 mN force; the tuner sees the force only through
the response). The same objective is used for all four:

$$J = \frac{\mathrm{IAE}}{S_{\rm IAE}} + \frac{e_{ss,\rm rms}}{S_e} + \frac{v_{ss,\rm rms}}{S_v} + \frac{\text{overshoot}}{S_o} + \begin{cases} t_s/S_t & \text{settled}\\ 5 & \text{not settled}\end{cases} + \frac{1}{2}\cdot\frac{1}{2}\Big(\frac{\int F^2dt}{S_E} + \frac{\sum|\Delta F|}{S_\Delta}\Big)$$

with scales $S_{\rm IAE}$ = 60 m s, $S_e$ = 10 mm, $S_v$ = 1 mm/s, $S_o$ = 5 %,
$S_t$ = 120 s, $S_E$ = 0.3 N² s, $S_\Delta$ = 1 N. A run that is non-finite, violates
the thrust limits or exceeds 10 m of error is infeasible and cannot be selected.

Search: stage 1 samples the full ranges (log-uniform), later stages sample ranges shrunk
around the best candidate. Budgets: PID 606 candidates, LQR 600, MPC 500, MPPI 200 (each
on 3 seeds). "Matched" means all controllers update at 2 Hz. A "multirate" family (PID
and LQR at 20 Hz, MPC at 1 Hz, MPPI at 2 Hz) was also tuned and is used only for
side comparisons.

### 4.8 Ensemble tuning (Phase 2A)

Documents: [ensemble_tuning.md](ensemble_tuning.md). Code:
[cubesat_sim/ensembles.py](../cubesat_sim/ensembles.py),
[cubesat_sim/ensemble_tuning.py](../cubesat_sim/ensemble_tuning.py). Settings:
[config/tuning/ensemble_matched.yaml](../config/tuning/ensemble_matched.yaml),
[config/tuning/ensemble_objective.yaml](../config/tuning/ensemble_objective.yaml),
[config/ensembles/phase2a.yaml](../config/ensembles/phase2a.yaml).

The same controllers, with unchanged formulations, are re-tuned over a set of scenarios
drawn by scrambled Sobol sampling from seven ranges:

| Variable | Range | Nominal |
|---|---|---|
| True mass | 9.9 to 12.1 kg | 11 |
| Constant force | −15 to −5 mN | −10 |
| Step | 0.5 to 2.0 m | 1 |
| Thrust effectiveness | 0.9 to 1.1 | 1 |
| Initial velocity | −10 to +10 mm/s | 0 |
| Position noise (std) | 0 to 5 mm | 0 |
| Velocity noise (std) | 0 to 0.5 mm/s | 0 |

| Set | Scenarios | Duration | Role |
|---|---|---|---|
| train | 32 (first is the nominal scenario) | 300 s | ranks candidates |
| validation | 32 | 300 s | selects among finalists |
| regulation | 8 | 3000 s | long-run score in the selection |
| test | 64 | 300 s | **held out**, never read by the tuner |
| regulation test | 8 | 6000 s | held out |

Per-run objective: the same six terms, with the tracking and settling scales tied to
each scenario's own minimum time ($S_{\rm IAE} = 1.2\,d\,T^\star$, $S_t = 2.5\,T^\star$),
so that a long or weakly braked maneuver is not penalized for being physically slow.
Aggregate over a set:

$$J_{\rm ens} = 0.7\,\mathrm{mean}(J_i) + 0.3\,\mathrm{CVaR}_{20\%}(J_i),$$

where CVaR is the mean of the worst 20 % of runs. Selection minimizes
$J_{\rm ens}(\text{validation}) + J_{\rm reg}(\text{regulation})$. Search: staged random
search with successive screening on 8, 16 and 32 training scenarios; candidates
evaluated: PID 1307, LQR 1301, MPC 381, MPPI 129. The nominal design is always a pinned
finalist.

### 4.9 Frozen designs

Two families are frozen and never modified afterwards:
[config/control/matched.yaml](../config/control/matched.yaml) (**nominal family**) and
[config/control/ensemble_matched.yaml](../config/control/ensemble_matched.yaml)
(**ensemble family**). All update at 2 Hz ($T_c$ = 0.5 s).

| | Nominal family | Ensemble family |
|---|---|---|
| **PID** $K_p$ / $K_i$ / $K_d$ | 0.8187 N/m / 6.428×10⁻⁴ N/(m s) / 18.38 N s/m | 0.3707 / 2.539×10⁻⁴ / 12.80 |
| PID continuous time constants | 0.62 s, 22.2 s, **1251 s** | 0.88 s, 34.5 s, **1424 s** |
| **LQR** Bryson scales $p_s$ / $v_s$ | 15.57 mm / 0.706 mm/s | 6.72 mm / 0.203 mm/s |
| LQR gain $K_p$ / $K_v$ | 0.9634 N/m / 21.75 N s/m | 0.6599 N/m / 22.12 N s/m |
| LQR closed-loop eigenvalues | 0.9776, 0.0230 | 0.9850, 0.0020 |
| LQR offset at −10 mN | 10.38 mm | 15.15 mm |
| **MPC** horizon / iterations / $\varepsilon$ | 20 s (40 steps) / 50 / 0 | 40 s (80 steps) / 50 / 0.02 |
| MPC $q_v$ / $r_u$ / $q_{pf}$ / $q_{vf}$ ($q_p$ = 1) | 6.66×10⁻³ / 1.03×10⁻³ / 0.777 / 4.36 | 2.43×10⁻² / 1.21×10⁻⁴ / 16.9 / 0.094 |
| MPC structural offset at −10 mN | 10.17 mm | 14.93 mm |
| **MPPI** horizon / samples / rounds / knots | 30 s (60 steps) / 512 / 8 / 4 | 20 s (40 steps) / 512 / 16 / 8 |
| MPPI $\sigma_0$ / final fraction / temperature | 0.109 / 0.071 / 5.07×10⁻³ | 0.195 / 0.018 / 2.29×10⁻³ |
| MPPI $q_v$ / $r_u$ / $q_{pf}$ / $q_{vf}$ | 3.66×10⁻³ / 2.96×10⁻⁴ / 3.61 / 0.209 | 0.140 / 1.53×10⁻⁴ / 82.5 / 51.4 |
| MPPI structural offset of its cost (exact optimum) | 9.96 mm | 14.07 mm |

Full-precision values are in the two YAML files. The multirate family
([config/control/multirate.yaml](../config/control/multirate.yaml)): PID 1.228 / 5.72×10⁻⁴ /
27.27 at 20 Hz; LQR $K$ = [4.645, 103.7] at 20 Hz (offset 2.15 mm); MPC 20 s horizon at
1 Hz (offset 19.5 mm); MPPI identical to the nominal family.

Two things to notice, because later results depend on them:

- **Both LQR designs have $K_v \approx 22$ N s/m, i.e. $K_v T_c/m \approx 1$.** The
  second closed-loop eigenvalue is nearly zero: the loop is close to deadbeat in
  velocity. This leaves a gain margin of about two (Section 5).
- **Ensemble tuning lowered the position gain relative to the damping** (PID $K_p$ −55 %;
  LQR $K_p$ −31 % at the same $K_v$; MPC and MPPI velocity weights 4 to 40 times higher).
  This is the whole mechanism of Section 7.2.

## 5. Stability analysis

Derivations: [controller_derivations.md](controller_derivations.md),
[phase3a_analysis.md](phase3a_analysis.md), [phase3c_analysis.md](phase3c_analysis.md).
Code: [cubesat_sim/analysis.py](../cubesat_sim/analysis.py). Tests:
[tests/test_phase3a.py](../tests/test_phase3a.py), [tests/test_phase3c.py](../tests/test_phase3c.py).

**Scope of every statement in this section.** The analysis is linear and local: it
describes the loop around the hold point while the thrust stays strictly between 0 and
$\eta F_{\max}$ (errors below about 10 mm, Section 3.3). No global stability result
exists for any of the four controllers with the saturating one-sided actuator. MPC and
MPPI have no stability proof at all. "Bounded" and "settled" are flags over a finite
simulated time, not stability statements.

### 5.1 PID, continuous time **[A]**

With $e = p_{\rm ref} - p$ and the thrust unsaturated, the closed-loop characteristic
polynomial is

$$m s^3 + \eta K_d s^2 + \eta K_p s + \eta K_i = 0.$$

Routh–Hurwitz: stable if and only if all gains are positive and
$\eta K_d K_p > m K_i$, i.e. $m < m_{\rm crit} = \eta K_d K_p / K_i$.

| | Nominal PID | Ensemble PID |
|---|---|---|
| Poles (rad/s) | −1.63, −0.0450, −0.000800 | −1.13, −0.0290, −0.000702 |
| Time constants | 0.6 s, 22 s, **1250 s** | 0.9 s, 34 s, **1424 s** |
| $m_{\rm crit}$ | 23 413 kg | 18 678 kg |

The continuous criterion is never the binding one (the mass limit is three orders of
magnitude away). The slow pole is the integrator: it is close to, but not equal to,
$-K_i/K_p$ (1274 s and 1460 s); the long runs measure 1250.4 s and 1424.0 s
(Section 7.7).

### 5.2 LQR and PID as sampled-data loops **[A]**

The command is held over $T$. With $z = (e, v)$:

$$z_{k+1} = \left[\begin{pmatrix}1 & -T\\ 0 & 1\end{pmatrix} + \eta\begin{pmatrix}-T^2/2m\\ T/m\end{pmatrix}\begin{pmatrix}K_p & -K_v\end{pmatrix}\right] z_k + (\text{force term}).$$

Write $a = \eta K_p T^2/m$ and $b = \eta K_v T/m$. The characteristic polynomial is
$z^2 - (2 - a/2 - b)\,z + (1 - b + a/2)$. The Jury conditions give

$$a > 0,\qquad b < 2,\qquad a/2 < b,$$

that is,

$$\boxed{\,T < \frac{2m}{\eta K_v}\quad\text{and}\quad T < \frac{2K_v}{K_p}\,}$$

- The first limit is where a real eigenvalue passes through −1 (a *flip*, or
  period-doubling, instability: the command alternates in sign about its mean at every
  update). The fast eigenvalue is approximately $1 - \eta K_v T/m$.
- The same first limit holds for the PID with $K_d$ in place of $K_v$, for any $K_p$
  and $K_i$ (checked against the eigenvalues of the 3×3 sampled PID loop in the tests).
- The second limit is 45 s or more for all four designs and never matters.
- The loop gain enters only through $\eta/m$. **A lighter spacecraft, a more effective
  thruster and a longer update interval are the same thing to the fast mode.**

| | Nominal PID | Nominal LQR | Ensemble PID | Ensemble LQR |
|---|---|---|---|---|
| $K_v$ or $K_d$ (N s/m) | 18.38 | 21.75 | 12.80 | 22.12 |
| Flip limit $T^\ast = 2m/K_v$ at 11 kg | 1.197 s | 1.012 s | 1.719 s | 0.994 s |
| Margin at the designed $T_c$ = 0.5 s | 2.4 | 2.0 | 3.4 | 2.0 |
| Critical mass ratio at 0.5 s | 0.418 | 0.494 | 0.291 | 0.503 |
| Discrete eigenvalues at 11 kg, 0.5 s | spectral radius 0.99960 | 0.9776, 0.0230 | 0.99965 | 0.9850, 0.0020 |

The LQR designs have a gain margin of almost exactly two because the Riccati solution
with these weights places the fast eigenvalue near zero ($K_v T_c/m \approx 1$, a
deadbeat velocity loop). This is a property of the chosen weights, not of LQR in general.

### 5.3 Effect of mass and of the update interval

- **Mass** (Experiments D, X1, Section 7.6). The slow modes hardly move with mass (PID
  slow time constant 1250.44 to 1250.46 s for mass ratios 0.5 to 2). The fast eigenvalue
  does: nominal LQR −0.977 at ratio 0.5, +0.023 at 1.0, +0.523 at 2.0; ensemble LQR
  **−1.011 at ratio 0.5**, i.e. linearly unstable at half mass at its own design rate.
- **Update interval** (Experiments O1 to O4, Section 7.12). With gains fixed at their
  2 Hz values, lengthening the interval beyond $T^\ast$ destabilizes the loop. An LQR
  re-synthesized for each interval keeps $K_vT/m \approx 1$, so it is stable at nominal
  mass for every interval but still unstable at half mass for long intervals. The limit
  moves with the design; it does not disappear.
- The limit is reached at a computational utilization of $10^{-5}$: it is a sampled-data
  property, unrelated to computing time.

### 5.4 What happens beyond the limit: saturation and oscillation **[E]**

The linear model predicts unbounded growth. The simulated loop does something else,
because the thrust cannot go below zero:

- **Just beyond the limit:** the applied thrust alternates between 0 and about
  $2|F_d|$ = 20 mN at every update. Its mean still balances the opposing force, so the
  position stays within millimeters. Velocity ripple is $|F_d|T/m$ peak to peak
  (0.9 mm/s at 5.5 kg). Such runs are classified "settled" and often "objectives met".
- **Far beyond the limit** (eigenvalue from −1.7 to −16): a slower, larger saturated
  oscillation; 24 of 101 unstable cells leave the bounds, with errors up to 1.2 m.
- The amplitude of either oscillation is set by the actuator bound and is **not
  predicted** by the linear analysis **[U]**.

Numerical check (Experiment O3/O4; 240 cells = 8 intervals × 5 masses × PID, fixed-gain
LQR, re-synthesized LQR × 2 families; one noise-free run each): the linear limit
separates cells with a sustained command oscillation from cells without one in
**240 of 240** cells; the closest cells are within 0.3 to 3 % of the limit on either
side. Caveat that must be reported: the detection criterion recorded before the runs
(lag-one autocorrelation of the command below −0.5) agrees in only 194 cells, because far
above the limit the oscillation is not period-two. The 240/240 figure uses a criterion
defined after seeing the data (sustained, non-decaying oscillation). The prediction was
not changed; the detector was.

### 5.5 Other saturation effects

- **Loss of braking authority** (net force $\ge 0$): the thrust is at zero and the motion
  is free. Every controller gives the same excursion (Section 7.5). Not a stability
  question; a physical limit.
- **Integrator windup.** The PID uses conditional integration. It prevents windup during
  the full-thrust phase of the step. It does **not** prevent two other effects:
  (i) during a long, unsaturated return after an excursion the integral keeps
  integrating a large error (recovery 1173 s after a +50 mN × 30 s pulse; Section 7.5);
  (ii) under measurement noise that clips the command at zero, the integrator updates
  only on a biased subset of samples and settles at a permanently biased value
  (Section 7.8).
- **Sinusoidal force of 20 mN amplitude:** the net force is positive for a third of each
  period; the loop is open during that time and the response is a saturated periodic
  motion, not a linear gain (Section 7.4).

### 5.6 MPC and MPPI: empirical only **[E]**

- No terminal constraint or terminal cost with a stability property is used; the
  prediction model omits the opposing force. The standard nominal-stability arguments
  for MPC (`rawlings2017mpc`) do not apply.
- What exists is a **numerically linearized local law**: finite differences of the
  converged command around rest give $K_p$ = 0.984 N/m, $K_v$ = 22.13 N s/m (nominal
  MPC) and 0.659, 22.17 (ensemble MPC). The velocity gain equals the LQR value at every
  horizon tested (21.7 to 22.2 N s/m), so the MPC inherits the LQR's flip limit of about
  1.0 s and its critical mass ratio of 0.503 to 0.504. Observed onset of alternation:
  between mass ratios 0.50 and 0.55, as predicted.
- MPPI local gains (0.559, 12.3 nominal; 0.477, 14.7 ensemble) are lower, and no sharp
  onset is observed: the nominal MPPI shows no alternation down to mass ratio 0.25, the
  ensemble MPPI a gradual increase of thrust activity below 0.45. At a 2 s update
  interval both MPPI designs show a period-two component (lag-one autocorrelation −0.49
  to −0.85) while not settled.
- All 18 609 Phase 3 runs returned finite values and respected the thrust limits.

### 5.7 Analytical guarantees against numerical observations

| Statement | Status |
|---|---|
| Continuous PID loop stable for $m < \eta K_dK_p/K_i$ | analytical, linear, unsaturated |
| Sampled PID / LQR loop stable iff $T < 2m/(\eta K_v)$ and $T < 2K_v/K_p$ | analytical, linear, unsaturated; confirmed by eigenvalues (tests) and by 240 simulated cells |
| LQR closed loop stable on the nominal model at 0.5 s | analytical (spectral radius 0.978 / 0.985), checked at construction |
| Steady offsets, harmonic response, pulse peak, noise covariance | analytical for PID and LQR; match simulation to 3–4 digits where unsaturated |
| Bounded alternation instead of divergence beyond the flip limit | **observed only**; one noise-free run per cell |
| MPC local stability, flip limit | **inferred** from a finite-difference gain; observed onset consistent |
| MPPI stability | **observed only** |
| Any behavior with the thrust at a limit | **observed only** |
| Hard real-time feasibility | **not established**; timing is empirical (Section 7.11) |

## 6. Experimental methodology

Documents: [experiments.md](experiments.md), [experiment_metrics.md](experiment_metrics.md),
the three `phase3?_methodology.md` files (each frozen in a commit **before** its runs),
[verification.md](verification.md).

### 6.1 Design families

| Family | File | Tuned on | Rate |
|---|---|---|---|
| Nominal | [config/control/matched.yaml](../config/control/matched.yaml) | the single nominal scenario | 2 Hz, all four |
| Ensemble | [config/control/ensemble_matched.yaml](../config/control/ensemble_matched.yaml) | 32 training scenarios, selected on 32 + 8 | 2 Hz, all four |
| Multirate (side comparison) | [config/control/multirate.yaml](../config/control/multirate.yaml) | nominal scenario | PID, LQR 20 Hz; MPC 1 Hz; MPPI 2 Hz |

Eight designs (4 controllers × 2 families) are used in every Phase 3 experiment. They
were frozen before Phase 3; file hashes are checked by every audit. Nothing was retuned.
In Phase 3C a row at any other setting is a **sensitivity variant**, not a design.

### 6.2 Experiment framework

One declarative YAML file per experiment (`config/experiments/phase3a|3b|3c/*.yaml`),
executed by [experiments/run_experiment.py](../experiments/run_experiment.py). Each
dataset folder `results/phase3?/<name>/` holds `runs.csv` (one row per run: factors,
seeds, status, outcome class, all metrics), `summary.csv`, `conditions.json`,
`designs.json`, `spec.yaml`, `provenance.json` (commit, design hashes, versions).
A per-phase analysis script writes `report/numbers.json`, `report/tables/*.csv|.tex`
and `report/figures/*`. Failed or unsettled runs stay in every table and denominator.

### 6.3 Scenarios and ranges

Base scenario for everything: 1 m step from rest, 11 kg, −10 mN, exact measurements,
plant step 0.05 s, 2 Hz control.

| ID | Experiment | Factor levels | Duration | Runs |
|---|---|---|---|---|
| – | Canonical family comparison | nominal scenario; validation 32; test 64; regulation test 8 × 6000 s | 300 s | 1040 |
| A | Constant force | −120 … +5 mN (17 levels) | 600 s | 272 |
| B / B2 / B3 | Sinusoidal force | 1–20 mN × 2 mHz–0.5 Hz in regulation (B) and during the step (B2); 5 mN at 0.1–1 mHz (B3) | 4000 / 600 / 60 000 s | 492 / 492 / 32 |
| C | Force pulse | −120 … +50 mN × 2–100 s, at 600 s | 2000 s | 444 |
| D / X1 | True mass | ratio 0.5–2.0 (D); 0.25–0.65 (X1, exploratory, added after D) | 600 s | 192 / 120 |
| E / E2 | Thrust limit, effectiveness | ratio 0.08–1.5 each; 3 × 2 × 3 interaction with force | 600 s | 400 / 216 |
| F | Long duration | force, mass, force step at 6000 s | 12 000 s | 108 |
| G / H / I | Position / velocity / joint noise | 0–100 mm; 0–4 mm/s; 6 × 6 grid; 20 realizations | 600 s | 1600 / 1800 / 4000 |
| N1 / N2 | Low mass with noise; long low-noise check | | 600 / 12 000 s | 640 / 240 |
| J / J2 / K | Displacement; displacement × force; initial velocity | 0.1–5 m; 4 × 6; ±40 mm/s and short steps | 900 / 1200 / 900 s | 108 / 288 / 180 |
| L / M | Combined uncertainty | 128 Sobol scenarios inside the training ranges; 256 over expanded ranges | 300 / 900 s | 1280 / 2560 |
| N | Timing benchmark | 12 designs + 112 variants, 2 hosts × 2 sessions | – | – |
| O1–O6 | Update interval | 0.05–4 s; stability map 8 intervals × 5 masses; with noise; multirate | 300–600 s | 613 |
| P1–P2 | MPC horizon | 5–80 s | | 108 |
| Q1–Q3 | MPC iterations | 1–100 warm; 1–20 first update | | 132 |
| R1–R2 | MPPI samples | 64–2048 | | 660 |
| S1–S5 | MPPI horizon, rounds, temperature | 5–60 s; 1–32; ×0.25–4 | | 592 |

Ensemble training ranges (Section 4.8) are marked as shaded bands in the figures.
Anything outside them is extrapolation for the ensemble family; **everything except the
nominal scenario is extrapolation for the nominal family**.

### 6.4 Metrics

Code: [cubesat_sim/metrics.py](../cubesat_sim/metrics.py). All metrics use the **true
state** and the **applied thrust**. Error $e = p_{\rm ref} - p$ (positive = short of the
target).

| Metric | Definition |
|---|---|
| Overshoot | largest excursion past the reference, as % of the step |
| Settling band | $\lvert e\rvert  \le 20$ mm **and** $\lvert v\rvert  \le 2$ mm/s (fixed; does not scale with the step) |
| Settling time | time after which the band is never left; defined only if then held for ≥ 10 s to the end of the run |
| Steady window | last 60 s (last 300 s in long runs); noise experiments use 300–600 s |
| Bias / fluctuation / RMS | mean, standard deviation and RMS of $e$ in the window (RMS² = bias² + fluctuation²) |
| Steady RMS velocity | RMS of $v$ in the window |
| IAE | $\int \lvert e\rvert \,dt$ over the run |
| Impulse, control energy | $\int F\,dt$, $\int F^2 dt$ |
| Thrust variation | $\sum \lvert F_k - F_{k-1}\rvert $ of the applied thrust (N); windowed version in mN/s |
| Saturation time | time with the **command** $\le 0$ or $\ge F_{\max}$ (always zero for MPPI, whose command is an average; uninformative there) |
| Harmonic gain $G_d$ | fitted error amplitude at the forcing frequency / force amplitude (an empirical ratio, not a transfer function) |
| Return / recovery time | after a pulse: time to return to the pre-pulse error / to the settling band |
| Braking onset | peak forward speed, its time, distance left to the reference there |
| Optimality gap (MPC) | (plan cost − exact optimum) / exact optimum |
| Effective sample size (MPPI) | $1/\sum w_j^2$ |
| Utilization $U$ | update latency / update interval |
| Objective $J$ | the six-term tuning objective (Sections 4.7, 4.8); depends on run length, so compare within one experiment only |

### 6.5 Outcome classes

Nested; each requires the one before ([cubesat_sim/stats.py](../cubesat_sim/stats.py)):

1. **invalid**: non-finite or thrust outside limits (never occurred);
2. **unbounded** ("left bounds"): $|e| > 10$ m at any time or $> 0.1$ m in the steady
   window. This means a large excursion not yet recovered, not numerical divergence;
3. **bounded, not settled**;
4. **settled**;
5. **objectives met**: settled, steady RMS error ≤ 10 mm, steady RMS velocity ≤ 1 mm/s,
   overshoot ≤ 5 %.

Known weaknesses of these classes (state them in the paper wherever a rate is quoted):

- They do not look at the actuator. A run whose thrust alternates 0 / 20 mN every update
  can be "objectives met".
- LQR, MPC and MPPI rest at 10 to 18 mm, between the 10 mm objective and the 20 mm band.
  Small changes flip their class. Many "settled" rates are statements about a bias next
  to a threshold.

### 6.6 Noise, disturbances, seeds and replication

- Measurement noise: zero-mean white Gaussian, one sample per controller update,
  independent channels, no bias, no filter. Levels are absolute standard deviations.
- A noise sample depends only on (seed, time). All eight designs see the same realization
  on the same condition (common random numbers), which makes paired comparison valid.
- Three independent random streams per run: measurement noise, disturbance, controller
  (MPPI sampling).
- Noise experiments: 20 realizations per condition (10 in N1, 5 in the 3C noise checks).
  MPPI: 1 to 5 controller seeds, averaged within a realization first (nested
  aggregation), so MPPI counts once per condition.
- Deterministic controllers on noise-free conditions: **one run, no interval**.
- Statistics: Student-t 95 % interval for means; Wilson interval for rates; bootstrap
  (2000 resamples) for medians; paired differences per scenario with a sign test;
  CVaR = mean of the worst 20 %. No multiple-comparison correction.
- Held-out discipline: the tuner cannot read the test sets; a test checks that the sets
  share no seed or scenario.

### 6.7 Computational benchmarking

Script: [experiments/phase3c_benchmark.py](../experiments/phase3c_benchmark.py). One
Python process, CPU, float64, `time.perf_counter` stopped after the result is
materialized; a 300 s closed-loop trajectory with a pulse and a noisy pass; up to 1500
updates per design. Primary host: Apple M2 laptop (not idle). Second host: shared Linux
server, reported separately, never pooled. Two sessions per host to measure
repeatability. **The simulation never includes computational delay.** No worst-case
execution time or real-time property is claimed.

### 6.8 Verification and testing

- Test suite: 565 tests (542 fast + 23 slow), all passing at the Phase 3C commit
  (542 passed in 226 s; 565 passed in 321 s; recorded in [verification.md](verification.md)).
- Independent references used by the tests: closed-form motion and exact
  zero-order-hold step for the plant; Riccati residual and analytical offset for LQR
  (agreement to $10^{-11}$); an exact box-constrained least-squares solution of the MPC
  problem; statistics against closed forms.
- Dataset audits per phase (`results/phase3?/audit.md`): expected against actual runs,
  unique ids, statuses, non-finite values, factor levels, seeds, design-file hashes.
  No problem in 11 + 10 + 18 datasets.
- Old-against-new code check: 448 noise-free runs are bit-identical between the Phase 2A
  code and the current code.
- Not covered: the analysis scripts have no unit tests of their own; no real-time
  property; no filters; figures are checked for being drawn, not for appearance.

### 6.9 Canonical and historical data

Phase 2B replaced the noise generator. The Phase 2A family evaluation was therefore
regenerated: **`results/phase3a/canonical/` is canonical; `results/phase2a/evaluation/`
is historical and must not be quoted.** Noise-free numbers are identical; numbers on
sets with noise moved slightly (e.g. ensemble LQR settled 56 → 52 of 64 on the test set).
[phase2a_results.md](phase2a_results.md) still quotes the historical values
(Section 12).

## 7. Experimental results and discussion

Each subsection gives: purpose; conditions; key numbers; explanation; limitations;
sources. "nom" and "ens" mean the nominal and ensemble families. All offsets are positive
when the spacecraft rests short of the target.

### 7.1 Nominal controller comparison

**Purpose.** Baseline: the four nominally tuned controllers on the scenario they were
tuned for.

**Conditions.** Nominal scenario, 300 s, noise-free, one run (MPPI: 5 seeds).

**Results** (`results/phase3a/canonical/summary.json`):

| Metric | PID | LQR | MPC | MPPI |
|---|---|---|---|---|
| Settling time (s); minimum possible ≈ 49.4 to the reference | 48.30 | 46.95 | 47.20 | 47.14 |
| Overshoot (%) | 0 | 0 | 0 | 0 |
| Steady error (mm) | 0.48 | 10.38 | 10.17 | 16.81 |
| Peak speed (mm/s); optimum 40.45 | 39.73 | 40.13 | 40.34 | 39.82 |
| IAE (m s) | 19.12 | 21.04 | 20.57 | 22.26 |
| Impulse (N s) | 3.000 | 3.000 | 3.000 | 3.000 |
| Thrust variation (N) | 0.110 | 0.110 | 0.110 | 0.261 |
| Time at full thrust / at zero thrust (s) | 4.5 / 42.0 | 4.5 / 44.0 | 3.0 / 43.5 | 0 / 0 (see 6.4) |
| $J$ | 0.850 | 1.861 | 1.834 | 2.578 |
| Outcome | objectives met | settled | settled | settled |

**Explanation.**

- *All four fly the same maneuver.* Full thrust for about 5 s, zero thrust for about
  43 s while the opposing force brakes, then 10 mN to hold. This is the minimum-time
  profile of Section 3.5 (settling/T* = 0.95 to 0.98; the band is entered just before
  the target is reached). Four different architectures tuned on the same objective
  converge to the same trajectory because the trajectory is dictated by the plant. **[V]**
- *They differ only in the steady state.* PID: integral action, error → 0 (0.48 mm at
  300 s is an unfinished 1250 s transient). LQR: $-F_d/K_p$ = 10.38 mm exactly. MPC:
  10.17 mm, the structural offset of its cost (Section 4.4), with the optimizer converged
  (gap < $10^{-9}$). MPPI: 16.81 mm, of which 9.96 mm is the structural offset of its
  cost and the rest is the sampler's own bias (Section 7.14).
- LQR and MPC miss "objectives met" only because 10.4 and 10.2 mm are just above the
  10 mm threshold.
- *Why the PID looks so good here.* The search found gains for which the integral
  charged during this particular 1 m transient nearly equals the 10 mN hold thrust. This
  is tuning to one scenario, not fast disturbance rejection: at −20 mN the same PID has
  7.0 mm error at 300 s, and 5.5 mm at 600 s.

**Limitations.** One scenario, no noise, no mismatch. The ranking does not survive a
change of force, mass or step (Sections 7.3, 7.6, 7.9).

**Sources.** Table above; Phase 1 version with identical numbers for PID/LQR/MPC in
[nominal_results.md](nominal_results.md) and `results/nominal_matched/` (its $J$ uses
slightly different scales: 0.858 / 1.869 / 1.842 / 2.572). Figures:
`results/nominal_matched/figures/response.png`, `steady_state.png`;
`results/phase3a/canonical/figures/trajectory_train-anchor.png`. Offset checks:
`results/investigations/nominal_matched/report.md`.

### 7.2 Nominal against ensemble tuning

**Purpose.** Does tuning over a range of scenarios give designs that work over that
range, and what does it cost?

**Conditions.** Both families on the nominal scenario, 32 validation and 64 held-out
test scenarios (300 s, seven variables varied together, one noise realization each) and
8 held-out 6000 s regulation scenarios. Canonical dataset, 1040 runs. Replicated
independently in Experiment L (Section 7.10).

**Results.**

Nominal scenario (nom → ens): settling 48.3 → 143.2 s (PID), 47.0 → 177.3 s (LQR),
47.2 → 173.9 s (MPC), 47.1 → 184.6 s (MPPI); peak speed 40 → 26–30 mm/s; LQR offset
10.38 → 15.15 mm, MPC 10.17 → 15.12 mm (converged values at 600 s); $J$ 0.85 / 1.86 /
1.83 / 2.58 → 2.24 / 3.73 / 3.73 / 4.21. The ensemble designs never coast: they throttle
through the whole approach.

Held-out test set (64 scenarios; scenario-level; `canonical_families.csv`):

| | Mean $J$ [95 % CI] | CVaR (worst 20 %) | Worst run | Overshoot median / p90 / max (%) | Settled | Objectives met | Steady RMS error, median (mm) |
|---|---|---|---|---|---|---|---|
| PID nom | 12.3 [7.7, 16.8] | 36.9 | 109 | 19 / 98 / 179 | 95 % | 41 % | 2.6 |
| PID ens | 3.8 [3.3, 4.3] | 6.7 | 11.9 | 0.07 / 1.1 / 41 | 97 % | 72 % | 6.1 |
| LQR nom | 13.2 [8.7, 17.6] | 37.1 | 105 | 19 / 99 / 177 | 95 % | 14 % | 10.0 |
| LQR ens | 6.0 [5.4, 6.7] | 10.2 | 14.4 | 0 / 4.8 / 51 | **81 %** | 16 % | 14.4 |
| MPC nom | 12.7 [8.6, 16.9] | 35.0 | 105 | 19 / 100 / 179 | 100 % (raw flag; 95 % nested, see §12) | 16 % | 9.9 |
| MPC ens | 6.1 [5.4, 6.7] | 10.1 | 13.8 | 0 / 7.0 / 54 | **81 %** | 13 % | 14.6 |
| MPPI nom | 14.7 [10.7, 18.8] | 34.8 | 117 | 19 / 99 / 185 | 56 % | 2 % | 19.8 |
| MPPI ens | 7.2 [6.4, 8.0] | 11.1 | 17.1 | 0 / 19 / 70 | 59 % | 5 % | 18.0 |

Paired per scenario (ens − nom, `canonical_paired.csv`): mean $\Delta J$ −8.5 (PID),
−7.2 (LQR), −6.7 (MPC), −7.5 (MPPI), all intervals excluding zero; **median** $\Delta J$
−3.8, −1.4, −1.3, −3.5, all intervals **including** zero; scenarios improved 59 %, 52 %,
52 %, 61 % (sign test not significant).

Regulation test (8 × 6000 s): $J$ nom → ens: PID 0.31 → 0.27; LQR 1.29 → 4.15; MPC
1.27 → 4.17; MPPI 5.02 → 4.94. Ensemble LQR and MPC are worse in 8 of 8 scenarios and
hold the band in 6 of 8 instead of 8 of 8.

**Explanation.**

- *What ensemble tuning changed* (Section 4.9): less position gain relative to damping.
- *Why that removes overshoot.* A linear law $u = K_p e - K_v v$ cuts thrust when the
  remaining distance is $(K_v/K_p)\,v$. The distance needed to stop is $m v^2/(2|F_d|)$.
  They are equal at

  $$v^\ast = \frac{2|F_d|K_v}{mK_p}.$$

  Nominal designs: $v^\ast$ = 40–41 mm/s, exactly the peak speed of their 1 m maneuver:
  **zero margin by construction**. Ensemble designs: $v^\ast$ = 56–63 mm/s against a
  peak speed of 26–30 mm/s. With weaker braking (lower $|F_d|$, higher mass) or more
  speed (longer step, initial velocity) the nominal designs are committed to overshoot;
  the ensemble designs have margin. **[A] + [V]** (Section 7.9).
- *Why the mean improves and the median does not.* The nominal family is excellent
  near the nominal scenario and very bad in the tail (overshoot above 50 % in 18 of 64
  scenarios; worst scenario `test-047`: −5.35 mN, 1.7 m, +9 mm/s, overshoot 177–185 %).
  Ensemble tuning removes the tail and pays a small loss everywhere else. It buys tail
  safety, not a better typical case.
- *Why LQR and MPC settle less often after ensemble tuning.* A lower $K_p$ means a
  larger offset $-F_d/(\eta K_p)$: 15.15 mm at −10 mN, and above the 20 mm band for
  $|F_d|/\eta > 13.2$ mN (nominal LQR: 19.3 mN). The training range reaches 15 mN. The
  selection rule accepted this because the overshoot gain was ten times larger in $J$.
- *Why the PID gains everything.* It has no offset to enlarge. A lower $K_p$ costs it
  only a longer integrator transient.

**Limitations.** One noise realization per scenario; $J$ is the objective the ensemble
family was tuned on; "settled" for LQR/MPC/MPPI depends on a 15–18 mm offset beside a
20 mm band; the search record (`results/phase2a/tuning/`) was computed with the old noise
generator and was not regenerated.

**Sources.** `results/phase3a/canonical/` (`summary.json`, `tables.md`);
`results/phase3a/report/tables/canonical_families.csv`, `canonical_paired.csv`; figures
`results/phase3a/report/figures/canonical_test.png`,
`results/phase3a/canonical/figures/trajectory_train-anchor.png`,
`distribution_overshoot_test.png`, `trajectory_regulation_test-anchor.png`;
[phase3a_results.md](phase3a_results.md) §2–3; [ensemble_tuning.md](ensemble_tuning.md).

### 7.3 Constant force

**Purpose.** What happens when the constant force is not the −10 mN assumed in tuning.

**Conditions.** Experiment A: 17 force levels from −120 to +5 mN, 600 s, noise-free
(MPPI 5 seeds). Feasible interior: −100 < $F_d$ < 0. Ensemble training range −15 to
−5 mN.

**Results** (`results/phase3a/report/tables/A_constant_force.csv`):

Steady bias (mm; *italic* = not settled):

| $F_d$ (mN) | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| −30 | 13.6 | *40.9* | *31.1* | *45.5* | *30.5* | *44.8* | *64.8* | *57.0* |
| −20 | 5.5 | *21.8* | *20.8* | *30.3* | *20.3* | *29.9* | *39.5* | *36.1* |
| −15 | 1.7 | 12.3 | 15.6 | *22.7* | 15.3 | *22.5* | *27.9* | *26.6* |
| −10 | 0.4 | 2.6 | 10.4 | 15.2 | 10.2 | 15.1 | 16.8 | 17.7 |
| −5 | 3.5 | −4.9 | 5.2 | 7.6 | 5.1 | 7.7 | 8.3 | 9.0 |

Overshoot (%) / settling time (s):

| $F_d$ (mN) | Nominal PID / LQR / MPC / MPPI | Ensemble PID / LQR / MPC / MPPI |
|---|---|---|
| −15 | 0 / 92–122 s (MPPI not settled) | 0 / 192 s (PID); others not settled |
| −10 | 0 / 47–48 s | 0 / 143–182 s |
| −7.5 | 27–30 % / 96–127 s | 0–0.25 % / 132–158 s |
| −5 | 88–91 % / 160–202 s | 0–0.6 % (MPPI 5.6 %) / 87–116 s |
| −2.5 | 267–276 % / 340–389 s | 68–109 % / 224–285 s |
| −1 | 810–827 %, left bounds | 313–417 %, left bounds |

**Explanation.**

- *Stronger force: offset.* LQR: $e_{ss} = -F_d/(\eta K_p)$, i.e. 1.038 mm/mN (nom) and
  1.515 mm/mN (ens). Measured = predicted to four digits from −80 to −5 mN. **[A]+[V]**
  It leaves the 20 mm band beyond −19.3 mN (nom) and −13.2 mN (ens): **the ensemble LQR
  and MPC do not settle at −15 mN, inside their own training range.** MPC: the
  off-line static law predicts the nominal MPC offset to < 0.001 mm and the ensemble MPC
  offset within 0.25 mm. MPPI: 1.7–2.2 mm/mN, measured only **[E]**.
- *PID.* No steady offset for any feasible force; the 600 s values are the unfinished
  integrator transient, proportional to how far the integral still has to travel
  (ensemble PID at −20 mN: 21.8 mm at 600 s, 0.008 mm at 12 000 s).
- *Weaker force: overshoot.* Braking comes only from the force. Nominal designs cut
  thrust with about 0.90 m to go, right for −10 mN. Predicted overshoot
  $0.90\,(10\ \text{mN}/|F_d| - 1)$ m: 30, 90, 270, 360, 810 % at −7.5, −5, −2.5, −2,
  −1 mN; measured 27–30, 88–91, 267–276, 356–368, 810–827 %. All four architectures
  coincide because the outcome is fixed by the speed at thrust cut-off. **[A]+[V]**
- *Ensemble designs* peak at 26–30 mm/s, which corresponds to a profile designed for
  −4.0 to −5.1 mN. So they are free of overshoot down to −5 mN and overshoot below that.
- At $F_d \ge 0$ nothing brakes: every design drifts away. At $F_d \le -100$ mN nothing
  can advance.

**Limitations.** One displacement; 600 s is short against the PID slow mode; no noise,
so one number per cell; "left bounds" at −1 mN means not yet returned.

**Sources.** `A_constant_force.csv`, `A_braking.csv`, `numbers.json` (`A.mpc_static`);
figures `A_force_sensitivity.png`, `A_static_law.png`, `A_force_trajectories.png`,
panels (a), (b) of `summary_composite.png` (all under
`results/phase3a/report/figures/`); [phase3a_results.md](phase3a_results.md) §4.

### 7.4 Sinusoidal force

**Purpose.** Disturbance rejection against a periodic force; whether integral action
helps; when linear analysis stops applying.

**Conditions.** $F_d(t) = -10\ \text{mN} + A_d \sin(2\pi f t)$. B: regulation, $A_d$ =
1–20 mN, $f$ = 2 mHz–0.5 Hz, 4000 s. B3: 5 mN at 0.1–1 mHz, 60 000 s. B2: same grid
during the step. Gain $G_d$ = error amplitude / force amplitude from a fit over the last
five periods. Linear reference for PID and LQR: exact sampled-data frequency response
(`analysis.disturbance_response`).

**Results** (`B_sinusoid_regulation.csv`, `B3_low_frequency.csv`):

$G_d$ (m/N) at 2 mN (prediction in parentheses for PID and LQR):

| $f$ | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| 0.1 mHz (5 mN) | 0.77 | 1.84 | 1.04 | 1.52 | 1.02 | 1.50 | 1.98 | 1.75 |
| 2 mHz | 1.19 (1.20) | 2.50 (2.53) | 1.00 (1.00) | 1.40 (1.40) | 0.98 | 1.37 | 1.97 | 1.64 |
| 10 mHz | 0.72 (0.72) | 1.16 (1.16) | 0.61 (0.61) | 0.66 (0.66) | 0.60 | 0.67 | 1.24 | 0.85 |
| 0.1 Hz | 0.087 (0.087) | 0.119 (0.119) | 0.074 (0.074) | 0.072 (0.072) | 0.073 | 0.076 | 0.153 | 0.092 |
| 0.5 Hz | 0.012 | 0.012 | 0.012 | 0.012 | 0.012 | 0.011 | 0.012 | 0.012 |

- Measured / predicted gain for PID and LQR over all cells with $A_d \le 10$ mN: 0.974
  to 1.014; phase within 0.7°.
- At 20 mN: no design is bounded at or below 10 mHz (error amplitude 0.2 to 8 m); all are
  bounded from 50 mHz and meet the objectives at 0.2 Hz. Thrust is zero for 53–76 % of
  the time at low frequency.
- B2 (during the step): nominal designs overshoot 13–15 % at only 2 mN, 10 mHz, and
  96–100 % at 10 mN; ensemble designs 0 % and 13–30 %.

**Explanation.**

- Continuous approximations:

  $$\frac{E}{F_d}\bigg|_{\rm PID} = \frac{-s}{m s^3 + \eta(K_d s^2 + K_p s + K_i)},\qquad \frac{E}{F_d}\bigg|_{\rm LQR} = \frac{-1}{m s^2 + \eta(K_v s + K_p)}.$$

  Plateau $1/K_p$ at low frequency, roll-off as $1/(K_v\omega)$ above $K_p/K_v$
  (about 5–7 mHz), then $1/(m\omega^2)$. **[A]+[V]**
- *Integral action helps only below its corner* $K_i/(2\pi K_p)$ ≈ 0.12 mHz (a period of
  over two hours). Above it the PID is a PD loop with plateau $1/K_p$, which is *higher*
  than the LQR's because the PID's $K_p$ is lower. Nominal PID beats nominal LQR only at
  0.1 mHz; the ensemble PID is worse than the ensemble LQR at every tested frequency.
  The PID still has zero mean error; LQR/MPC/MPPI keep their constant offsets.
- *Ensemble designs are more sensitive at low frequency* (lower $K_p$) and equal above
  20 mHz. Exception: MPPI, where the order is reversed **[U]**.
- *MPC ≈ LQR within 2 %. MPPI ≈ 2 × LQR* at low frequency, consistent with its lower
  local gain (0.56 against 0.96 N/m).
- *20 mN is a different regime.* The net force is positive for a third of each period;
  the thrust is zero and the spacecraft is pushed past the target with nothing to stop
  it. Momentum gained scales as $A_d/(mf)$, hence the recovery at high frequency. This
  is the actuator, not the controller. The linear gain is wrong there by a factor of 141
  to 368 at 2 mHz.

**Limitations.** One phase and onset time (B2 depends on the phase at braking); $G_d$ is
not a transfer function; no noise; PID excursion at 20 mN is 30–36 % smaller than
MPC/MPPI at 10–20 mHz, observed and not explained **[U]**.

**Sources.** Tables `B_sinusoid_regulation.csv`, `B_summary.csv`, `B3_low_frequency.csv`,
`B2_sinusoid_maneuver.csv`; figures `B_gain.png`, `B_phase.png`, `B_responses.png`,
`B2_overshoot_map.png`; [phase3a_results.md](phase3a_results.md) §5;
[phase3a_analysis.md](phase3a_analysis.md) §6.

### 7.5 Transient recovery (force pulse)

**Purpose.** How far a pulse moves the regulated spacecraft, how it recovers, and what
changes when the pulse exceeds the actuator authority.

**Conditions.** Experiment C: rectangular pulse of −120 to +50 mN for 2–100 s added to
−10 mN at 600 s; 2000 s runs. Net force during the pulse decides the regime: −130 mN
(no forward authority), −60 … −5 mN (interior), 0 (boundary), +10 and +40 mN (no braking
authority).

**Results** (`C_pulse_recovery.csv`; 30 s pulses):

| Pulse (mN) | Peak deviation (mm): PID nom / LQR nom / MPC nom / MPPI nom | LQR ens / PID ens | Recovery to band (s): PID nom / LQR nom / MPC nom / MPPI nom / PID ens |
|---|---|---|---|
| −50 | 45 / 38 / 38 / 102 | 45 / 79 | 18 / 31 / 30 / 74 / 49 |
| −20 | 18 / 15 / 15 / 37 | 18 / 31 | 0 / 11 / 10 / 53 / 20 |
| +10 | 16 / 14 / 14 / 21 | 14 / 22 | 0 / 0 / 0 / 0 / 0 |
| +20 | 845.5 / 845.5 / 845.5 / 845.1 | 845.5 / 845.6 | 121 / 120 / 77 / 77 / 150 |
| +50 | 8250 / 8250 / 8250 / 8249 | 8250 / 8250 | **1173** / 330 / 320 / 341 / **none** |

**Explanation.**

- *Inside authority.* Inertia is negligible on the loop time scale $K_v/K_p$ (22–34 s),
  so $K_v\dot\delta + K_p\delta \approx F$:

  $$\delta_{\rm peak} \approx \frac{|F|}{\eta K_p}\Big(1 - e^{-\tau K_p/K_v}\Big).$$

  Measured within about 1 % for PID and LQR for 2–30 s pulses (5 % at 100 s). **[A]+[V]**
  MPC equals LQR; MPPI deviates 1.7–2.7 times more (lower local gain); ensemble designs
  more than nominal (lower $K_p$).
- *Return against recovery.* LQR/MPC/MPPI return to their offset operating point
  (10–18 mm), close to the band edge, so recovery *to the band* takes long even for small
  pulses. The PID is centered in the band and recovers at once.
- *Beyond authority.* With net force ≥ 0 the thrust is zero and the motion is free:
  $\Delta v = F_{\rm net}\tau/m$ (27.3 and 109 mm/s; measured 27.7 and 109.5). The
  excursion is **the same for every controller**: 0.845 m and 8.25 m. No controller with
  this actuator could do better during the pulse. **[A]+[V]**
- *PID recovery after loss of authority is 3 to 4 times slower than the others, or does
  not complete.* During the long return the command is not saturated in the direction
  that freezes the integrator, so the integral accumulates the large negative error
  (integral term reported from +9.7 to −21.1 mN; trajectory-derived, not in a table) and
  must then unwind through the 1250 s mode. **[E]+[P]**
- MPC and MPPI recover faster than PID and LQR after +20 mN (77–87 s against 120–150 s):
  they return at full thrust.

**Limitations.** One pulse time, during regulation; rectangular pulses; no noise; the PD
formula applies to PID and LQR only; the whole-run class "unbounded" is misleading for
100 s pulses (the designs return in 950–1230 s).

**Sources.** `C_pulse_recovery.csv`; figures `C_responses.png`, `C_recovery_curves.png`,
`C_peak_vs_impulse.png`, panel (d) of `summary_composite.png`;
[phase3a_results.md](phase3a_results.md) §6. Phase 3C repeats the +20 mN × 10 s pulse
for every MPC horizon: 100 mm (99.7–104 mm) regardless of horizon.

### 7.6 Mass and actuator uncertainty

**Purpose.** Robustness to plant parameter variation: true mass, true maximum thrust,
true thrust effectiveness. Controllers always assume 11 kg, 0.1 N, $\eta$ = 1.

**Conditions.** D: mass ratio 0.5–2.0. X1 (exploratory, added after D): 0.25–0.65.
E: thrust-limit ratio 0.08–1.5; effectiveness 0.08–1.5. E2: interaction with force.
600 s, noise-free. Ensemble training: mass ±10 %, effectiveness 0.9–1.1; the limit was
never varied in tuning.

**Results.**

Mass (`D_mass.csv`): overshoot (%) / settling time (s)

| $m/m_0$ | PID nom | LQR nom | MPC nom | MPPI nom | Ensemble (all four) |
|---|---|---|---|---|---|
| 0.5 | 0.4 / 85 | 0 / 105 | 0 / 104 | 0 / 125 | 0 / 144–184 |
| 1.0 | 0 / 48 | 0 / 47 | 0 / 47 | 0 / 47 | 0 / 143–182 |
| 1.1 | 5.5 / 76 | 5.4 / 72 | 6.3 / 68 | 6.6 / 69 | 0 / 144–182 |
| 1.3 | 19.8 / 114 | 19.6 / 110 | 20.3 / 88 | 20.0 / 89 | 0 / 144–181 |
| 2.0 | 63 / 179 | 63 / 178 | 64 / 146 | 60 / 170 | 0 / 115–162 |

Offsets do not depend on mass (LQR 10.38 / 15.15 mm at every level).

Low mass (`X1_low_mass.csv`): thrust variation over the run jumps from about 0.1 N to
about 20 N (the thrust alternating 0 ↔ 20 mN every update) at:

| Design | Predicted critical mass ratio | Alternates at | Does not at |
|---|---|---|---|
| PID nom | 0.418 | 0.40 | 0.45 |
| PID ens | 0.291 | 0.25 | 0.30 |
| LQR nom | 0.494 | 0.45 | 0.50 (slightly raised) |
| LQR ens | 0.503 | 0.50 | 0.55 |
| MPC nom / ens | 0.503 / 0.504 | 0.50 / 0.45 (partial at 0.50) | 0.55 |
| MPPI nom | none | no sharp onset | – |
| MPPI ens | none | gradual below 0.45 | – |

Thrust limit (`E_limit.csv`): every design settles for ratios 0.15–1.5 with the same
steady bias; only the time changes (nominal PID 48 s at 1.0, 56 s at 0.9, 80 s at 0.5,
121 s at 0.15). At 0.08 (8 mN available against 10 mN) nothing can hold.

Effectiveness (`E_effectiveness.csv`): LQR bias $= -F_d/(\eta K_p)$ to four digits at
every level (20.8 / 30.3 mm at $\eta$ = 0.5; 6.9 / 10.1 mm at 1.5). Lowest $\eta$ still
settled: PID nom 0.3; PID ens, LQR nom, MPC nom 0.7; LQR ens, MPC ens 0.8; both MPPI
0.9. For $\eta$ > 1 the nominal designs overshoot (LQR 9.6 %, MPC 11.1 % at 1.5);
ensemble designs ≤ 0.45 %.

**Explanation.**

- *Heavier than modeled.* Braking deceleration is $|F_d|/m$. The nominal designs cut
  thrust where 11 kg would stop; a heavier spacecraft needs proportionally more
  distance. About 6 % overshoot per 10 % of excess mass. A mass 10 % high acts like a
  force 9 % weak. **[A] qualitative + [V]**
- *Lighter than modeled.* Nominal designs brake early and creep in: slower, no overshoot.
- *Ensemble designs are flat from 0.5 to 2.0 times the mass:* their margin (Section 7.2)
  covers it. This is far beyond the ±10 % they were tuned on.
- *Below about half the mass the loop is beyond its flip limit* (Section 5.2): fast
  eigenvalue $\approx 1 - \eta K_v T/m$ passes −1. The observed onset lies between
  neighboring levels of the sweep for PID, LQR and MPC. **[A]+[V]** Growth is stopped by
  the zero-thrust bound, leaving a 0 / 20 mN alternation with the right mean.
- *The outcome classes do not see it.* These runs stay "settled"; several are
  "objectives met", some *only* because the alternation happens to pull the RMS error
  below 10 mm (nominal LQR: 9.4 mm at ratio 0.45 against 10.4 mm at 1.0). Always read
  thrust variation next to the class.
- *Thrust limit* matters only while the command is saturated, i.e. during the first
  seconds of the step. It does not enter the steady state.
- *Effectiveness is a gain on the controller output.* In steady state it is
  indistinguishable from scaling the force by $1/\eta$ (−10 mN at $\eta$ = 0.5 gives
  the same bias as −20 mN at $\eta$ = 1, verified in both tables). For $\eta$ > 1 only
  the acceleration phase is faster (braking is by the external force), so designs with
  zero braking margin overshoot.

**Limitations.** One displacement and force; constant parameters; the formula
$0.9(m/m_0 - 1)$ over-predicts the mass overshoot (9 / 27 / 90 % against 5.5 / 20 / 63 %)
because the acceleration phase also changes, so the mass law is qualitative only; no local
model of MPPI; X1 is exploratory (not in the frozen plan); limit-cycle amplitude not
predicted.

**Sources.** Tables `D_mass.csv`, `X1_low_mass.csv`, `E_limit.csv`,
`E_effectiveness.csv`, `E2_thrust_force.csv`, `numbers.json` (`D.modes`, `X1`); figures
`D_mass_sensitivity.png`, `D_local_modes.png`, `X1_low_mass_sensitivity.png`,
`X1_low_mass_thrust.png`, `E_effectiveness_sensitivity.png`, `E_limit_sensitivity.png`,
panels (e), (f) of `summary_composite.png`; [phase3a_results.md](phase3a_results.md)
§7–8. With noise at low mass: Experiment N1 (Section 7.8).

### 7.7 Long-duration regulation

**Purpose.** Behavior over times much longer than the maneuver: does the error keep
changing, and at what rate?

**Conditions.** Experiment F: 12 000 s, noise-free; nominal case, four other forces, two
masses, and a step of the force by ±5 mN at 6000 s. Also the 8 × 6000 s regulation test
set of the canonical dataset (with noise).

**Results** (`F_long_duration.csv`): mean error (mm) in time windows

| Design, case | 540–600 s | 2700–3000 s | 5700–6000 s | 6300–6600 s | 11 700–12 000 s |
|---|---|---|---|---|---|
| PID nom, −10 mN | 0.376 | 0.061 | 0.0055 | 0.0034 | 0.00005 |
| PID ens, −10 mN | 2.59 | 0.52 | 0.064 | 0.042 | 0.0009 |
| PID ens, −20 mN | 21.8 | 4.40 | 0.54 | 0.35 | 0.008 |
| PID nom, step to −15 mN | 0.376 | 0.061 | 0.0055 | 4.43 | 0.059 |
| LQR nom, −10 mN | 10.380 | 10.380 | 10.380 | 10.380 | 10.380 |
| LQR ens, step to −15 mN | 15.154 | 15.154 | 15.154 | 22.731 | 22.731 |
| MPPI nom, −10 mN | 16.84 | 16.79 | 16.80 | 16.80 | 16.83 |

Fitted PID decay time constant: **1250.4 s (nom), 1424.0 s (ens)** in every case, before
and after the force step; predicted from the slowest eigenvalue 1250.4 and 1424.0 s
($K_p/K_i$ would give 1274 and 1460 s; the data distinguish them).

**Explanation.**

- *Only the PID has a slow state.* Its error is proportional to the distance the
  integral still has to travel, $(F_{\rm hold} - \eta K_i I)/(\eta K_p)$, and decays with
  the slowest closed-loop mode. **[A]+[V]**
- *"Not settled" for the PID is often a matter of run length:* ensemble PID at −20 mN is
  not settled at 600 s and meets the objectives at 12 000 s.
- *Force step.* The PID is displaced by about $\Delta F/K_p$ (5.8 and 12.6 mm) and
  decays again with the same mode; it never leaves the band. LQR/MPC/MPPI move to the new
  offset within tens of seconds and stay there forever (the ensemble LQR ends outside
  the band at −15 mN).
- LQR is a linear static law, MPC a nonlinear static law, MPPI a static law plus sampling
  noise. MPPI's randomness causes no slow wander (window means constant within ±0.06 mm;
  seed spread ≤ 0.17 mm).
- The slow pole is a result of the search (a very small $K_i$), **not a limit of PID
  control**. A faster integrator was never tested because retuning was out of scope.

**Limitations.** No noise in F; with noise the PID integral also integrates the clipping
bias (Section 7.8). PID statements hold while the thrust is unsaturated.

**Sources.** `F_long_duration.csv`; figures `F_error_time.png`, `F_pid_integral.png`,
`results/phase3a/canonical/figures/trajectory_regulation_test-anchor.png`;
[phase3a_results.md](phase3a_results.md) §9.

### 7.8 Position and velocity measurement noise

**Purpose.** What does measurement noise load first, the tracking or the actuator, and
where is settling lost?

**Conditions.** G: position noise 0–100 mm. H: velocity noise 0–4 mm/s. I: 6 × 6 joint
grid. 600 s runs, statistics over 300–600 s, 20 realizations per level, raw measurements
fed back (no filter). N2: 12 000 s runs at low noise (PID, LQR) to check the covariance
prediction. N1: noise at reduced mass. Ensemble training range: ≤ 5 mm, ≤ 0.5 mm/s.

**Results** (`G_position_noise.csv`, `H_velocity_noise.csv`; means of 20 realizations):

| Design | Level | Bias (mm) | Fluctuation (mm) | Settled | Thrust SD (mN) | Time at zero thrust |
|---|---|---|---|---|---|---|
| PID nom | none / 5 mm / 20 mm / 50 mm | 0.4 / 0.3 / −7.3 / −37.6 | 0.03 / 0.5 / 2.3 / 6.7 | 1 / 1 / 1 / 0 | 0 / 5.2 / 12.7 / 19.7 | 0 / 3 / 42 / 67 % |
| | 0.5 / 2 mm/s | −0.9 / −27.9 | 1.1 / 6.0 | 1 / 0.05 | 9.3 / 19.0 | 23 / 65 % |
| PID ens | 5 / 20 / 50 mm | 2.9 / 1.2 / −15.2 | 0.5 / 1.7 / 4.5 | 1 / 1 / 0.6 | 2.2 / 7.6 / 13.1 | 0 / 14 / 43 % |
| | 0.5 / 2 mm/s | 2.2 / −26.8 | 1.2 / 6.2 | 1 / 0.15 | 6.9 / 15.7 | 10 / 54 % |
| LQR nom | none / 5 / 10 / 20 / 50 mm | 10.4 / 10.1 / 8.2 / 0.8 / −32.9 | 0 / 0.5 / 1.1 / 2.4 / 7.0 | 1 / 1 / 1 / 1 / 0 | 0 / 6.2 / 9.7 / 14.1 / 21.2 | 0 / 7 / 26 / 48 / 71 % |
| | 0.5 / 2 mm/s | 7.4 / −27.8 | 1.2 / 6.4 | 1 / 0.1 | 10.5 / 20.5 | 31 / 69 % |
| LQR ens | 5 / 20 / 50 mm | 15.1 / 8.6 / −20.5 | 0.4 / 1.8 / 5.2 | 1 / 1 / 0.2 | 4.6 / 11.6 / 18.2 | 2 / 37 / 63 % |
| | 0.5 / 2 mm/s | 10.6 / −42.0 | 1.4 / 7.4 | 1 / 0 | 10.6 / 20.6 | 31 / 70 % |
| MPC nom | 0.5 / 2 mm/s | 7.2 / −0.2 | 1.1 / 2.6 | 1 / 0.4 | 10.5 / 15.9 | 30 / 43 % |
| MPPI nom | none / 5 / 10 / 20 mm | 16.8 / 18.1 / 20.0 / 21.4 | 0.05 / 0.6 / 1.1 / 2.3 | 1 / 1 / 0.25 / 0.10 | 0.3 / 2.3 / 4.5 / 7.1 | 0 % |
| | 0.5 mm/s | 20.4 | 1.1 | **0.10** | 4.7 | 0 % |
| MPPI ens | 5 mm / 0.5 mm/s / 2 mm/s | 17.9 / 17.3 / −0.1 | 0.4 / 1.2 / 4.0 | 1 / 0.85 / 0.75 | 3.6 / 7.8 / 14.0 | 0 % |

- Error fluctuation is almost the same for every design: about **0.1 mm per mm** of
  position noise and **2.4–3.0 mm per mm/s** of velocity noise.
- Command spread: **1.1–1.4 mN per mm** and **24–31 mN per mm/s** (nominal PID, LQR),
  against a hold thrust of only 10 mN.
- Covariance check (N2, 12 000 s, unclipped): simulated / predicted error SD, command SD,
  thrust variation and lag-one autocorrelation all within 0.99–1.01.
- Joint noise (I): error variances add (ratio to the sum 1.00–1.29 for PID and LQR);
  thrust variance is sub-additive (down to 0.62) once clipping starts.

**Explanation.**

- *Noise goes straight through the gains to the thruster.* $u = K_p\hat e - K_v\hat v$, so
  the direct term is

  $$\sigma_u^2 \ge K_p^2\sigma_p^2 + K_v^2\sigma_v^2,$$

  and the loop adds 19–43 %. With $K_v \approx 22$ N s/m, a velocity noise of
  0.5 mm/s alone gives $\sigma_u \approx$ 11 mN, the size of the hold thrust. The full
  stationary covariance follows from the discrete Lyapunov equation
  $P = APA^\top + B\Sigma B^\top$ of the sampled loop. **[A]+[V]**
- *The plant averages the noise.* Loop time constants are 22–33 s against a 0.5 s
  update, so the position hardly follows: tenfold attenuation of position noise. Tracking
  is **not** what fails first.
- *The actuator is what fails first.* The hold thrust is 10 mN above the lower limit and
  90 mN below the upper one. A command spread comparable with 10 mN is clipped at zero.
  The spectrum is not band-limited (lag-one autocorrelation −0.29 to −0.50: each update
  partly undoes the previous one), which is hard on a real valve.
- *Clipping creates a tracking bias from zero-mean noise.* A clipped Gaussian has a mean
  above its unclipped mean:

  $$\mathbb{E}[\max(0,u)] = \mu\,\Phi(\mu/\sigma_u) + \sigma_u\,\varphi(\mu/\sigma_u) > \mu.$$

  But in steady state the mean *applied* thrust must equal 10 mN (measured: 10.00 ±
  0.03 mN at every level). So the mean command $\mu = K_p\bar e$ must fall: the mean error
  moves from its offset toward zero and then negative (past the target), changing sign
  near $\sigma_u \approx \sqrt{2\pi}\,|F_d| \approx 25$ mN. Prediction for the nominal
  LQR: 7.8, −1.9, −48 mm at 10, 20, 50 mm; measured 8.2, 0.8, −33 mm. Right sign and
  onset; magnitude overestimated at high noise because the formula uses the unclipped
  $\sigma_u$. **[A] approximate + [V]**
- *A misleading side effect.* Moderate noise cancels part of the structural offset of
  LQR and MPC, so their RMS error *falls* and the nominal LQR's "objectives met" rate
  rises from 0 to 1 at 10–20 mm. This is an artifact of a one-sided actuator beside a
  threshold, not a benefit of noise.
- *The PID's integral does not remove the bias.* The anti-windup rule skips the integral
  update whenever the command is clipped, so the integral sees only samples with a
  positive command, which are biased toward positive measured error. It settles where
  *that* sample has zero mean; the true mean error is then negative, permanently.
  Diagnostic (one realization, 6000 s): nominal PID −10.8 mm at 20 mm noise and
  −43.9 mm at 50 mm over 3000–6000 s, against 0.1 and −0.1 mm with the anti-windup
  switched off. **[E]**, exploratory, found after the runs. The 300–600 s PID biases in
  the table are not yet stationary.
- *MPC against LQR.* Identical while unclipped. Under heavy velocity noise the MPC, which
  knows the limit, keeps its bias near zero (−0.2 mm against −28 mm at 2 mm/s) but still
  settles in only 40 % of realizations.
- *MPPI.* Least active actuator (lower local gains; never exactly zero thrust). The
  nominal MPPI's bias **grows** with noise (16.8 → 21.4 mm), crosses the band, and it
  loses settling at 0.5 mm/s, inside the training range (10 % settled). No analytical
  explanation **[U]**. Phase 3C shows that 16 refinement rounds instead of 8 restore
  settling at moderate noise (18 of 20), so it is linked to the sampler's bias.
- *Ensemble tuning under noise.* A lower $K_p$ helps the PID's actuator (thrust SD 2.2
  against 5.2 mN at 5 mm). For the LQR, $K_v$ did not change, so nothing is gained under
  velocity noise. Error fluctuation is the same or slightly larger.
- *Low mass with noise (N1).* Near the flip limit the linear model predicts a diverging
  command spread (111 mN for the nominal LQR at half mass); the simulation gives 12.9 mN
  because of clipping. LQR and MPC settle in only 50–70 % of realizations at half mass.

**Limitations.** White Gaussian noise at the control rate; no filter or estimator (a
filter would change every result here); 20 realizations (a rate of 1.0 has a 95 % lower
bound of 0.84); 300–600 s window underestimates the stationary fluctuation by 9–15 %;
several "settled" rates hinge on an offset beside the 20 mm band.

**Sources.** Tables `G_position_noise.csv`, `H_velocity_noise.csv`, `I_joint_noise.csv`,
`N1_low_mass_noise.csv`, `N2_noise_long.csv` in `results/phase3b/report/tables/`;
`results/phase3b/report/pid_clipping_diagnostic.json`; figures
`report_1_noise_sensitivity.png`, `report_2_control_activity.png`, `I_map_*.png`;
[phase3b_results.md](phase3b_results.md) §3–6, §12; [phase3b_analysis.md](phase3b_analysis.md).

### 7.9 Displacement and initial-condition generalization

**Purpose.** Do designs tuned for a 1 m step from rest work for other steps and initial
velocities?

**Conditions.** J: steps 0.1–5 m. J2: 4 steps × 6 forces. K: initial velocity ±40 mm/s
on 1 m, plus short steps where overshoot is physically unavoidable. Noise-free, one run
per cell. Ensemble training: 0.5–2 m, ±10 mm/s.

**Results** (`J_displacement.csv`, `J2_displacement_force.csv`, `K_initial_velocity.csv`):

| Step (m) | Overshoot nom: PID / LQR / MPC / MPPI (%) | Overshoot ens (%) | Peak speed, LQR nom / ens (mm/s) | Minimum-time peak (mm/s) |
|---|---|---|---|---|
| 0.1–1 | 0 | 0 | 3.9–40.1 / 2.5–28.3 | 12.8–40.5 |
| 1.5 | 35.7 / 34.9 / 35.8 / 38.5 | ≤ 0.4 | 57.3 / 41.2 | 49.5 |
| 2 | 67.9 / 66.8 / 67.9 / 70.6 | ≤ 0.5 | 73.6 / 54.1 | 57.2 |
| 3 | 122 / 122 / 123 / 122 | 17.8 / 25.2 / 28.2 / 38.6 | 104 / 78.0 | 70.1 |
| 5 | 199 / 197 / 199 / 199 | 73.6 / 84.1 / 85.6 / 99.9 | 156 / 123 | 90.5 |

Initial velocity, 1 m step: nominal designs overshoot 57–92 mm at **both** +40 and
−40 mm/s; ensemble designs 0 everywhere. Unavoidable cases: every design equals the
physical lower bound $m v_0^2/(2|F_d|) - \Delta p$ within 0.03 mm (245, 380, 630 mm).

**Explanation.**

- *Committed overshoot.* At the moment of peak speed, with $d_{\rm left}$ still to go:

  $$\text{overshoot} \ge \frac{m v_{pk}^2}{2|F_d|} - d_{\rm left}.$$

  This predicts the measured overshoot within 5 % in 107 of 109 conditions (the two
  exceptions are ensemble-PID integral effects). **[A]+[V]**
- *Linear laws scale the wrong way.* Peak speed of every design grows almost linearly
  with the step; the minimum-time peak grows as $\sqrt{\Delta p}$. A linear law starts
  braking at distance $(K_v/K_p)v$, linear in speed; the distance needed is quadratic.
  They cross at $v^\ast = 2|F_d|K_v/(mK_p)$: 40–41 mm/s (nominal), 56–63 mm/s (ensemble).
  Hence overshoot above about 1 m (nominal) and about 2.3 m (ensemble). **[A]+[V]**
  (distance left at peak speed equals $(K_v/K_p)v_{pk}$ within 5 % for all four
  architectures).
- *MPC and MPPI brake like the linear law*, although they could in principle plan the
  stop. Two reasons are available: their model contains no opposing force, so the plan
  does not know what will brake it (established, Section 4.4); and a horizon too short to
  contain the stop (conjecture; Phase 3C shows the nominal MPC with a 60 s horizon has no
  overshoot at 2 m, which supports it, but with weights not re-tuned). **[P]**
- *Negative initial velocity overshoots too.* The nominal designs accelerate longer and
  arrive faster (43.3 against 39.7 mm/s). With zero margin, any extra speed overshoots.
- *Weaker force:* peak speed hardly depends on the force, so the stopping distance grows
  as $1/|F_d|$ (same result as Section 7.3).
- *Small steps and the PID.* The ensemble PID takes 363 s to settle a 0.1 m step: the
  integral must build the 10 mN hold thrust through its slow mode, and a short maneuver
  does not pre-charge it.

**Limitations.** Deterministic single runs; the settling band does not scale with the
step; one force level in J and K.

**Sources.** Tables above in `results/phase3b/report/tables/`; figures
`report_3_maneuver_generalization.png`, `J_trajectories.png`, `J2_committed_overshoot.png`;
[phase3b_results.md](phase3b_results.md) §7–9.

### 7.10 Combined uncertainty

**Purpose.** All uncertain quantities varied together: an independent replication of the
family comparison inside the training ranges (L), and a stress test outside them (M).

**Conditions.** L: 128 new Sobol scenarios inside the ensemble training ranges, 300 s.
M: 256 scenarios over expanded ranges (mass 7.7–14.3 kg, force −25 to −2 mN, step
0.25–5 m, effectiveness 0.7–1.3, initial velocity ±30 mm/s, noise to 20 mm and 2 mm/s),
900 s. One noise realization per scenario. The expanded ranges are arbitrary stress
values.

**Results** (`L_summary.csv`, `L_paired.csv`, `M_summary.csv`, `M_paired.csv`):

| | L: mean $J$ nom → ens | L: CVaR | L: settled | L: scenarios improved | M: settled nom → ens | M: bounded | M: scenarios improved |
|---|---|---|---|---|---|---|---|
| PID | 12.3 → 3.8 | 36.9 → 6.5 | 0.97 → 0.98 | 59 % | 0.62 → 0.66 | 0.88 → 0.96 | 88 % |
| LQR | 13.2 → 5.9 | 37.0 → 9.6 | 0.97 → **0.85** | 55 % | 0.43 → **0.31** | 0.88 → 0.95 | 73 % |
| MPC | 12.8 → 5.9 | 35.0 → 9.8 | 1.00 → **0.85** | 55 % | 0.45 → **0.37** | 0.88 → 0.95 | 73 % |
| MPPI | 15.0 → 7.2 | 35.5 → 10.8 | 0.53 → 0.58 | 65 % | 0.26 → 0.38 | 0.89 → 0.95 | 77 % |

- L reproduces the canonical test-set result (Section 7.2) on twice as many new
  scenarios: mean and tail roughly halved or better; only 55–65 % of scenarios improve;
  median change for LQR and MPC not distinguishable from zero; ensemble LQR and MPC have
  a larger steady error in 90–97 % of scenarios (+5 mm median) and settle less often.
- M: every design degrades strongly. Settled 26–62 % (nominal), 31–66 % (ensemble);
  4–12 % of scenarios leave the bounds.

**Explanation.** The single-factor mechanisms recombine; subsets of M
(`M_subsets.csv`) show each one:

| Subset of M | Mechanism | Evidence |
|---|---|---|
| $\lvert F_d\rvert  < 5$ mN (33 scenarios) | braking distance | bounded rate 0.42 (nominal), 0.64–0.70 (ensemble); median overshoot 400 % against 170–220 % |
| $\lvert F_d\rvert /\eta > 19.3$ mN (63) | structural offset beyond the band | settled: LQR 0.13 / 0.03, MPC 0.11 / 0.03, MPPI 0 / 0, **PID 0.67 / 0.71** |
| $13.2 < \lvert F_d\rvert /\eta \le 19.3$ mN (68) | offset beyond the band for the ensemble LQR only | settled: LQR 0.57 → 0.24, MPC 0.47 → 0.18 |
| $\sigma_v > 1$ mm/s (128) | clipping bias, band exits | settled 0.17–0.45 for all |

The two thresholds 13.2 and 19.3 mN, predicted from $20\ \text{mm} \times K_p$, separate
the settled rates as expected. **[V]** One scenario has an unstoppable initial velocity:
every design overshoots by the same 45.5 %.

**Limitations.** One realization per scenario; $J$ is the tuning objective of the
ensemble family; in M the paired $\Delta J$ excludes scenarios where the nominal design
left the bounds (this favors the nominal family); mechanism labels of individual
scenarios are a rule-based heuristic.

**Sources.** Tables `L_*.csv`, `M_*.csv`; figures `report_4_combined_uncertainty.png`,
`M_paired_objective.png`, `M_poor_scenarios.png`;
[phase3b_results.md](phase3b_results.md) §10–11.

### 7.11 Computational benchmarking

**Purpose.** Cost of one controller update, how it scales, and whether computation
limits any design at its rate.

**Conditions.** Section 6.7. Numbers below: primary host (laptop), first session, unless
stated.

**Results** (`results/phase3c/report/tables/N_designs.csv`; ms):

| Design | Compile (one time) | Median | p99 | Max | Max / interval | Inside compiled loop |
|---|---|---|---|---|---|---|
| PID nom | 32 | 0.016 | 0.024 | 0.082 | 1.6×10⁻⁴ | 0.0013 |
| LQR nom | 17 | 0.010 | 0.015 | 0.121 | 2.4×10⁻⁴ | 0.0011 |
| MPC nom | 657 | 0.97 | 1.36 | 3.59 | 0.0072 | 0.57 |
| MPPI nom | 384 | 4.00 | 5.31 | 8.47 | 0.017 | 4.00 |
| MPC ens | 663 | 1.53 | 5.85 | 6.37 | 0.013 | 1.35 |
| MPPI ens | 817 | 7.53 | 8.03 | 8.79 | 0.018 | 7.56 |

- At 2 Hz every design used at most 1.8 % of its interval in every measured update, on
  both hosts.
- The PID and LQR figures are almost entirely Python call overhead (1 µs in the compiled
  loop).
- Scaling exponents (median time against size, upper half of the range): MPPI samples
  0.89, MPPI rounds 0.99, horizon steps 0.3–0.4 for both predictive controllers, MPC
  iterations 1.3–1.6 (50 → 100 iterations costs 4.4 times).
- MPC time depends on the state (ensemble MPC: 3.5 ms accelerating, 1.25 ms regulating);
  MPPI time does not.
- Second host: medians 1.4–2.0 times larger; tails much larger (p99 11–34 ms). The MPPI
  at 20 Hz misses its interval in 51–81 % of updates there, and in 0.5 % (ensemble) on
  the laptop.
- Repeatability: medians within 0.98–1.05 between sessions; 99th percentiles within a
  factor 0.69–5.3. One isolated 841 ms stall was recorded (ensemble MPC, 100 iterations).

**Explanation.**

- PID and LQR are a handful of multiplications. MPC performs up to 50 L-BFGS iterations,
  each with a rollout and its gradient over 40–80 steps. MPPI performs 8–16 rounds of 512
  rollouts.
- MPPI cost is proportional to samples × rounds, as the operation count says. The
  horizon exponent is far below 1 because a fixed per-update cost dominates at these
  small sizes; on the second host it is 1.2. Exponents are host properties.
- For this plant at 2 Hz **no controller is limited by computation**.

**Limitations.** Two general-purpose hosts, Python dispatch, unknown thread use, about
1200–1800 updates per design. **These are measurements, not bounds: no worst-case
execution time, no hard real-time claim, nothing about a flight processor.** Do not pool
or compare the two hosts as equivalent. Causes of the super-linear iteration cost and of
the slow MPPI cold update (19 ms) were not isolated **[U]**.

**Sources.** `results/phase3c/benchmark*/`; tables `N_designs.csv`, `N_phases.csv`,
`N_variants.csv`, `N_scaling.csv`, `N_repeat.csv`, `N_host2.csv`; figure
`fig1_computational_resources.png`; [phase3c_results.md](phase3c_results.md) §3–4.

### 7.12 Update frequency

**Purpose.** Effect of the controller update interval, separated from computation.

**Conditions.** O1/O2: intervals 0.05–4 s (MPPI to 2 s), frozen settings otherwise; the
LQR is re-synthesized per interval with the same weights; PID gains unchanged; MPC and
MPPI keep horizon in seconds, iterations, samples. O3/O4: stability map (Section 5.4).
O5: with low noise. One noise-free run per cell (MPPI 2 seeds).

**Results** (`O_update_interval.csv`; nominal case; outcome, $J$, offset):

| $T_c$ (s) | PID nom | LQR nom (re-synthesized) | MPC nom | MPPI nom (error / exact-optimum offset) |
|---|---|---|---|---|
| 0.05 | met, 0.94 | met, 1.02, 2.1 mm | met, **15.7, chatter** | met, 2.21, 9.0 / 2.3 mm |
| 0.1 | met, 0.93 | met, 1.07, 2.9 mm | met, **11.8, chatter** | met, 2.03, 9.8 / 2.7 mm |
| 0.2 | met, 0.90 | met, 1.25, 4.6 mm | met, 1.29, 4.6 mm | settled, 2.08, 11.3 / 4.0 mm |
| 0.5 (designed) | met, 0.81 | settled, 1.88, 10.4 mm | settled, 1.85, 10.2 mm | settled, 2.64, 16.8 / 10.0 mm |
| 1 | met, 1.41 | not settled, 20.6 mm | not settled, 20.4 mm | not settled, 25.6 / 19.7 mm |
| 2 | settled, 16.6, **47 % overshoot, alternates** | not settled, 42.0 mm | not settled, 41.3 mm | not settled, 39.1 / 38.3 mm |
| 4 | left bounds | not settled, 87.5 mm | not settled, 86.7 mm | – |

**Explanation.**

- *PID: a stability limit at the slow end.* Gains are fixed, so the loop is unchanged
  from 0.05 to 1 s and unstable beyond $T^\ast = 2m/K_d$ = 1.20 s (nominal), 1.72 s
  (ensemble). **[A]+[V]** This is the "reducing the update frequency can destabilize"
  result. It occurs at a utilization of $10^{-5}$.
- *LQR: an offset at the slow end, not an instability.* The cost is a sum over steps, so
  with fixed weights the synthesis gives $K_p \propto 1/T_c$ approximately (4.67 N/m at
  0.05 s, 0.96 at 0.5 s, 0.11 at 4 s) while keeping $K_vT_c/m \approx 1$. The loop is
  always stable at nominal mass; the offset $|F_d|/K_p$ is proportional to the interval
  and matches the formula at every interval. Faster than 2 Hz, the LQR meets the
  objectives it misses at 2 Hz. **[A]+[V]**
- *MPC: follows the LQR from 0.2 s up; at 0.05–0.1 s the optimizer no longer converges.*
  The horizon has 200–400 steps and the budget is still 50 iterations: optimality gap
  $1.4\times10^{-4}$ and $4.7\times10^{-3}$ (against < $10^{-9}$), thrust variation 0.14
  and 0.21 N/s, zero thrust 30–43 % of the time. A **computational** limit created by the
  faster rate. (Inferred from the gap; not re-run with more iterations.)
- *MPPI.* At slow rates it approaches the exact-optimum offset (few steps: the sampler
  solves the problem). At fast rates the exact offset falls to 2 mm but the MPPI error
  stops at 9–12 mm: the sampler's bias dominates. Small gain for 14 to 46 times the
  computation.
- *Faster is not free under noise (O5).* A re-synthesized fast LQR has higher gains
  ($K_v$ = 77.6 N s/m at 0.1 s): thrust variation is 12–14 times that at 0.5 s, and $J$
  is 8.7 against 2.6 although the error is smaller. The designed 2 Hz is near the best
  $J$ for the nominal PID, LQR and MPC under low noise.
- *Stability map:* Section 5.4.

**Limitations.** One factor at a time; no re-tuning at each rate (only LQR
re-synthesis); zero computational delay assumed at every rate; one run per cell.

**Sources.** Tables `O_update_interval.csv`, `O_stability_map.csv`,
`O5_update_interval_noise.csv`, `O6_multirate.csv`; figure
`fig2_update_interval_stability.png`; [phase3c_results.md](phase3c_results.md) §5–6;
[phase3c_analysis.md](phase3c_analysis.md).

### 7.13 MPC horizon and iterations

**Purpose.** Does more prediction or more optimization improve the MPC?

**Conditions.** P1: horizon 5–80 s at 0.5 s and 50 iterations. Q1: warm-start budget
1–100 iterations. Q2: first-update budget. Weights never re-tuned. Reference: exact
optimum of the same horizon problem (`analysis.receding_horizon_offset`,
`mpc.reference_solution`).

**Results** (`P_mpc_horizon.csv`, `Q_mpc_iterations.csv`; nominal case):

| Horizon (s) | Nominal design: outcome, $J$, offset sim / exact (mm) | Ensemble design: outcome, $J$, overshoot, offset sim / exact (mm) |
|---|---|---|
| 5 | not settled, 14.2, 61.4 / 60.2 | settled, 89.8, 395 %, 2.5 / 2.5 |
| 10 | settled, 5.00, 18.58 / 18.58 | settled, 47.1, 209 %, 4.4 / 4.4 |
| 20 | **frozen**, 1.89, 10.17 / 10.17 | settled, 10.9, 43 %, 8.1 / 8.1 |
| 40 | settled, 3.26, 13.25 / 13.25 | **frozen**, 3.84, 0 %, 15.13 / 14.93 |
| 80 | not settled, 8.78, 24.61 / 24.60 | not settled, 9.81, 0 %, 30.7 / 27.8 |

| Iterations | Nominal: outcome, $J$, offset (mm), steady gap | Ensemble: outcome, $J$, offset (mm), gap |
|---|---|---|
| 1 | not settled, 8.03, 21.7, 0.24 | left bounds, 21.2, 137, 0.30 |
| 5 | settled, 2.76, 13.5, 0.086 | not settled, 9.75, 36.1, 0.056 |
| 10 | settled, 2.46, 11.4, 0.0089 | not settled, 8.55, 24.6, 0.022 |
| 20 | settled, 1.92, 10.22, 1.8×10⁻⁴ | settled, 4.58, 18.9, 0.0085 |
| 50 (frozen) | settled, 1.894, 10.17, < 10⁻⁹ | settled, 3.84, 15.13, 1.2×10⁻⁵ |
| 100 | settled, 1.894, 10.17, < 10⁻⁹ | settled, 3.74, 14.93, < 10⁻⁹ |

**Explanation.**

- *The offset belongs to the cost, not the optimizer.* Simulated = exact-optimum offset
  to four digits wherever the optimizer converges. **[V]**
- *A longer horizon is not more foresight.* (i) The model has no opposing force: while a
  plan coasts, its predicted position is wrong by $|F_d|H^2/(2m)$ (11 mm at 5 s, 182 mm
  at 20 s). A longer horizon looks further with a model that is more wrong further out.
  (ii) The horizon acts as one more weight: it changes the local position gain (0.17 N/m
  at 5 s, 0.98 at 20 s, 0.75 at 40 s) and hence the offset. (iii) The velocity gain, and
  so the stability limit, does not change. The designed horizon is best in the nominal
  case because the weights were tuned for it. **[V]+[P]**
- *The best horizon depends on the scenario.* At −5 mN the frozen nominal design (20 s)
  overshoots 90 % while its 10 s and 60 s variants meet the objectives; at 2 m it
  overshoots 68 % and the 60 s variant none.
- *No horizon helps against a pulse beyond authority:* 100 mm deviation at every horizon.
- *More iterations: diminishing returns, then none.* Under-convergence appears as extra
  steady offset (the warm-started iterate lags the optimum in the same direction every
  update), not as noise. 20 iterations are within 1.6 % of 50 at half the time (nominal).
  50 → 100 changes nothing and costs 4.4 times. The budget needed grows with the number
  of steps (40 steps: 20–50; 80 steps: 50–100; 200–400 steps: more than 50).
- *More accurate is not better.* In the weak-force case the nominal design overshoots
  72–90 % at every budget. Optimizing harder makes the plan a more exact solution of the
  wrong problem.
- The first (cold) update budget hardly matters.

**Limitations.** One factor at a time, no re-tuning ("a 60 s horizon is worse" means
with weights tuned for 20 s); one run per cell; three scenarios.

**Sources.** Tables `P_mpc_horizon.csv`, `P2_mpc_horizon_noise.csv`,
`Q_mpc_iterations.csv`, `Q2_*.csv`, `Q3_*.csv`; figure `fig3_predictive_tradeoffs.png`
(panels on horizon and optimality gap); [phase3c_results.md](phase3c_results.md) §7–8.

### 7.14 MPPI samples and other parameters

**Purpose.** Which MPPI settings control its error: samples, rounds, horizon,
temperature?

**Conditions.** R1: samples 64–2048 (5 seeds). S1: horizon 5–60 s. S2: rounds 1–32.
S3: temperature × 0.25–4. R2/S4/S5: same with noise (20 realizations). Other settings
frozen.

**Results** (`R_mppi_samples.csv`, `S2_mppi_iterations.csv`; nominal design, nominal
case):

| Samples | $J$ | Steady error (mm) (seed SD) | Effective sample size | Median latency (ms) |
|---|---|---|---|---|
| 64 | 4.70 (4 of 5 settle) | 19.45 (0.19) | 2.1 | 0.58 |
| 256 | 2.71 | 17.23 (0.07) | 6.2 | |
| 512 (frozen) | 2.635 | 16.81 (0.05) | 11.8 | 4.00 |
| 2048 | 2.569 | 16.48 (0.02) | 45.7 | 13.7 |
| exact optimum of the cost | | 9.96 | | |

| Rounds | $J$ | Steady error (mm) | Latency (ms) |
|---|---|---|---|
| 1 | 8.19 (not settled) | 24.8 | 0.56 |
| 8 (frozen) | 2.64 | 16.8 | 4.00 |
| 16 | 2.36 | 14.2 | 7.92 |
| 32 | 2.31 | 12.5 | 15.8 |

- Horizon: the designed 30 s is the only level that settles fast without overshoot
  (5–20 s overshoot 73–294 %; 40–60 s do not settle). The most sensitive setting.
- Temperature: $J$ 2.63–2.89 over a factor of 16. Matters little.
- Ensemble design: needs ≥ 256 samples to settle; effective sample size 1.2–2.9 (one
  rollout carries most of the weight).
- Moderate noise (2 mm, 0.2 mm/s): the frozen nominal MPPI settles in 1 of 20
  realizations; 2048 samples give 2 of 20; 16 rounds give 18 of 20; 32 rounds 20 of 20.

**Explanation.**

- *MPPI's error has three parts.* (i) The structural offset of its cost, shared with
  what an exact optimizer would give (9.96 mm). (ii) A **bias of the sampler** (about
  6.5 mm at the frozen settings). (iii) Random scatter between seeds (0.05 mm).
- *Samples reduce (iii) and barely touch (ii).* The seed spread falls tenfold from 64 to
  2048 samples; the error levels off at 16.5 mm. **[V]**
- *Rounds reduce (ii).* The sampler does a fixed number of refinement steps with a
  shrinking search width, from a warm start; it stops short of the optimum by a similar
  amount in the same direction at every update. More rounds move it closer (12.5 mm at
  32). Near zero duty, clipping of the samples adds an upward bias of the order of the
  final search width. **[V]** for the trend, **[P]** for the mechanism; not derived.
- *Why this matters in closed loop:* the MPPI offset sits beside the 20 mm band, so a
  2–4 mm change of bias decides most of its "settled" counts in every experiment.
- *Cost of the gain.* 512 → 2048 samples: $J$ −2.5 % for 3.4 times the time. 8 → 32
  rounds: $J$ −12 % for 4 times.

**Limitations.** One factor at a time; fixed anneal end points (changing rounds changes
the width ratio between rounds); fixed knot count (long horizons get a coarser plan);
3–5 seeds; no re-tuning.

**Sources.** Tables `R_mppi_samples.csv`, `R2_*.csv`, `S1_mppi_horizon.csv`,
`S2_mppi_iterations.csv`, `S3_mppi_temperature.csv`, `S4_*.csv`, `S5_*.csv`,
`tradeoff.csv`; figure `fig3_predictive_tradeoffs.png`;
`results/phase2a/mppi_sampling_check.md` (earlier one-seed check, same conclusion);
[phase3c_results.md](phase3c_results.md) §9–11.

**Performance against computation** (all of 7.11–7.14; `tradeoff.csv`). In the nominal
case, among the configurations tested, no MPC or MPPI configuration is nondominated in
(CPU time, $J$) for either family: the PID has the lowest $J$ at 60 to 750 times less
computation. This holds for this plant, these costs, one scenario and one host; neither
constraint handling beyond clipping nor reference preview, where predictive control could
pay off, was tested.

## 8. Overall controller comparison

Seven effects are separated here because they are easy to confuse. For each: what the
evidence shows, and for which controllers.

### 8.1 Controller architecture

| | PID | LQR | MPC | MPPI |
|---|---|---|---|---|
| Integral action | yes | no | no | no |
| Steady offset at −10 mN (nom / ens) | 0 (after a 1250–1424 s transient) | 10.4 / 15.2 mm | 10.2 / 15.1 mm | 16.8 / 17.7 mm |
| Knows the thrust limits | only for anti-windup | no | yes (in the plan) | yes (clipped samples) |
| Knows the opposing force | no | no | no | no |
| Local law near the hold point | linear | linear | ≈ the LQR's | lower gains, plus sampling noise |
| Stability analysis available | linear, analytical | linear, analytical | local, numerical | none |
| Cost per update (laptop) | 16 µs | 10 µs | 1.0–1.5 ms | 4.0–7.5 ms |

- **Integral action is the one architectural difference that matters in regulation.** It
  is why only the PID reaches "objectives met" in a large share of scenarios (41–72 %
  against 2–16 % on the test set) and why only the PID survives a changed force or
  effectiveness (M: 0.67–0.71 settled against ≤ 0.13). The offsets of LQR, MPC and MPPI
  were a design decision of this project (no integral or disturbance-estimate
  extensions), not a property of those methods.
- **LQR and MPC are the same controller here** in every unsaturated situation: same
  trajectory, offsets within 2 %, same disturbance gain, same noise response, same flip
  limit. Reason: the MPC minimizes a quadratic cost on a linear model, so wherever the
  constraint is inactive its solution is a linear feedback, and the tuner drove both to
  the same local gains ($K_v \approx 22$ N s/m). The MPC differs only when the limits are
  active in the plan: faster full-thrust recovery after a large excursion (77 against
  120 s), smaller clipping bias under heavy velocity noise.
- **Prediction did not help braking**, because the model omits the only thing that
  brakes.
- **MPPI is an approximate solver of the MPC problem.** Its extra offset and lower local
  gains are the sampler's bias (Section 7.14). Side effects: the calmest actuator under
  noise, the largest offset, and "settled" counts decided by a bias beside the band.

### 8.2 Tuning (nominal against ensemble)

Same architectures, different numbers. Ensemble tuning lowered position gain relative to
damping. Consequences, all traced in Section 7:

| Benefit | Cost |
|---|---|
| Braking margin: $v^\ast$ 56–63 against 40–41 mm/s | Settling 143–185 s against 47–48 s at the nominal point |
| No overshoot for force down to −5 mN, mass to 2×, step to 2 m, $v_0$ to ±40 mm/s | Larger offset for LQR/MPC: 15.2 against 10.4 mm; band reached at 13.2 instead of 19.3 mN |
| Mean $J$ 2–4 times lower, CVaR 3–6 times lower on held-out sets | Only 52–65 % of scenarios improve; median not significant |
| More runs stay bounded outside the ranges (+6 to +8 points) | LQR/MPC settle less often (81 against 95–100 %); worse in 8 of 8 regulation runs |
| PID actuator calmer under position noise | Higher low-frequency disturbance gain (PID 2.5 against 1.2 m/N) |

The differences between families are larger than the differences between architectures
in most maneuver metrics; the differences between architectures dominate in regulation.

### 8.3 Actuator constraints

- One-sided thrust makes braking authority an environmental quantity ($|F_d|/m$) that no
  controller sets or knows. Overshoot is committed at peak speed.
- Beyond authority (net force ≥ 0, or pulse larger than the thrust range) every
  controller gives the identical excursion.
- The hold point is 10 mN from the lower limit: the linear range is ±10 mN, i.e. about
  ±10 mm of error or ±0.5 mm/s of velocity noise.
- The zero-thrust bound turns linear instability into a bounded 0 / 20 mN alternation,
  and turns zero-mean noise into a tracking bias.

### 8.4 Model mismatch

- Force, mass and effectiveness enter the maneuver only through braking
  ($|F_d|/m$) and the steady state only through $F_d/\eta$.
- Mass and effectiveness enter stability through $\eta K_v T/m$.
- The MPC/MPPI prediction model is mismatched *by design* (no opposing force); this is
  the origin of their offset and of the horizon behavior.

### 8.5 Measurement noise

- Common to all: tenfold attenuation in position, direct amplification into the
  command, no band-limiting.
- Differences come from gains (not architecture): high $K_v$ → more thrust activity.
- Architecture enters twice: the PID's anti-windup makes its clipping bias permanent;
  the MPPI's bias grows with noise.

### 8.6 Sampled-data dynamics

- A held command limits $K_v T/m$ to below 2. Both LQR designs sit at 1 (margin 2), the
  PIDs at 0.84 and 0.58.
- Applies to PID, LQR and (through its local gain) MPC. Unrelated to computation.
- A faster rate lets a re-synthesized LQR use more gain (smaller offset) but amplifies
  noise.

### 8.7 Computational limitations

- None at the designed 2 Hz on either host.
- They appear only in variants: MPC below 20 iterations or at 10–20 Hz with 50
  iterations; MPPI below 256 samples, below 8–16 rounds, or at 20 Hz on the slower host.
- They show up as extra offset or chatter, not as divergence.

### 8.8 What should not be generalized

- "PID is best" holds for this plant, these targets, and these formulations of LQR, MPC
  and MPPI without integral action. An LQR or MPC with an integral state or a disturbance
  estimate was not built.
- The nominal PID's small error at 300 s is a tuning coincidence with the 1 m maneuver.
- Timing is host-specific.
- The opposing force is hypothetical; so are the stress ranges of Experiment M.
- Every "settled" rate of LQR, MPC and MPPI depends on the 20 mm band chosen by the team.

## 9. Figure and table catalog

All figures already exist in the repository as PDF (for LaTeX), SVG and PNG; the
previews below are the PNG files. No new composite figure was made: the existing
composites already cover each report section. Recommendation key: **MAIN** = suggested
for the 5–8 page report; **SUPPORT** = keep in the repository and cite if asked.

A two-column IEEE paper of this length holds about six or seven figures if most are
single-column. The seven MAIN figures below are multi-panel; if space is short, drop
Fig. G first (its content fits in Table T2 and one sentence), then Fig. E.

### 9.1 Recommended set

| | Item | Report section | Path (PDF beside each PNG) |
|---|---|---|---|
| Fig. A | Nominal scenario, both families: error and thrust | Simulation study | `results/phase3a/canonical/figures/trajectory_train-anchor` |
| Fig. B | Held-out test set: mean, tail, settled rates | Simulation study / verification | `results/phase3a/report/figures/canonical_test` |
| Fig. C | Disturbance and plant robustness, six panels | System analysis: parameters, disturbances | `results/phase3a/report/figures/summary_composite` |
| Fig. D | Maneuver generalization and committed overshoot | System analysis: parameters; "why" | `results/phase3b/report/figures/report_3_maneuver_generalization` |
| Fig. E | Noise sensitivity | System analysis: measurement noise | `results/phase3b/report/figures/report_1_noise_sensitivity` |
| Fig. F | Update interval and sampled-data stability | System analysis: stability; execution time | `results/phase3c/report/figures/fig2_update_interval_stability` |
| Fig. G | Predictive controllers: horizon, iterations, samples, cost | System analysis: computational resources | `results/phase3c/report/figures/fig3_predictive_tradeoffs` |
| Table T1 | Plant parameters and frozen designs | Modeling / synthesis | Sections 2.1 and 4.9 of this document |
| Table T2 | Nominal comparison with update cost | Simulation study | Sections 7.1 and 7.11 |
| Table T3 | Analytical prediction against simulation | System analysis | Section 9.4 below |
| Table T4 | Nominal against ensemble tuning | Verification / discussion | Sections 7.2 and 8.2 |

### 9.2 Main figures

**Fig. A. Nominal scenario, both families.**
![Nominal scenario trajectories](../results/phase3a/canonical/figures/trajectory_train-anchor.png)

- *Shows:* error and applied thrust, 0–150 s, nominal family (left) and ensemble family
  (right).
- *Read from it:* nominal designs fly bang–coast–hold (100 mN for ≈ 5 s, zero for ≈ 43 s,
  then 10 mN) and coincide; ensemble designs give a short burst and then throttle with no
  coast, still 20–30 mm away at 150 s. Settling 47–48 s against 143–185 s.
- *Conditions / data:* 1 m step, −10 mN, no noise; `results/phase3a/canonical/`.
- *Caption:* "Position error and applied thrust on the nominal 1 m maneuver for the
  nominally tuned (left) and ensemble-tuned (right) controllers. The nominal designs
  reproduce the minimum-time full-thrust-then-coast profile; the ensemble designs approach
  at about two thirds of that speed."
- **MAIN.** It replaces a separate step-response figure.

**Fig. B. Held-out test set.**
![Canonical test set](../results/phase3a/report/figures/canonical_test.png)

- *Shows:* mean objective with 95 % interval, CVaR of the worst 20 %, settled rate (bars)
  and objectives-met rate (ticks), 64 held-out scenarios; open = nominal, filled =
  ensemble.
- *Read from it:* mean $J$ 12–15 → 3.8–7.2; CVaR 35–37 → 6.7–11.1; settled rate of LQR
  and MPC falls to 81 %; only the PID has a high objectives-met rate (41 → 72 %).
- *Caveat for the caption or text:* the "settled" bar of the nominal MPC (100 %) uses the
  raw flag and includes three late returns from > 170 % overshoot (Section 12).
- *Caption:* "Held-out test set of 64 scenarios with simultaneous variation of mass,
  force, displacement, thrust effectiveness, initial velocity and measurement noise:
  mean objective with 95 % confidence interval, mean of the worst 20 %, and fraction of
  scenarios settled (bars) and meeting all objectives (ticks)."
- **MAIN.**

**Fig. C. Disturbance and plant-robustness summary.**
![Phase 3A composite](../results/phase3a/report/figures/summary_composite.png)

- *Shows:* (a) steady offset against constant force; (b) overshoot against constant
  force; (c) disturbance gain against frequency at 2 mN; (d) peak deviation against 30 s
  pulse force; (e) overshoot against mass; (f) offset against thrust effectiveness.
- *Read from it:* offsets of LQR/MPC/MPPI proportional to $F_d/\eta$ (1.04 and
  1.52 mm/mN for the LQR); nominal overshoot 27–30 % at −7.5 mN, 88–91 % at −5 mN, 6 %
  per 10 % excess mass; identical excursions beyond authority (0.845 m, 8.25 m).
- *Data:* Experiments A, B, C, D, E, `results/phase3a/report/tables/`.
- *Caption:* "Disturbance and plant-parameter robustness of the eight designs.
  Controllers without integral action hold an offset proportional to $F_d/\eta$;
  nominally tuned designs overshoot whenever braking is weaker than assumed (smaller
  $|F_d|$ or larger mass); excursions beyond the actuator authority are the same for all
  controllers."
- **MAIN** (full width). The most compact carrier of the three "System Analysis"
  robustness subsections.

**Fig. D. Maneuver generalization.**
![Maneuver generalization](../results/phase3b/report/figures/report_3_maneuver_generalization.png)

- *Shows:* (a) overshoot and (b) peak speed against displacement with the minimum-time
  peak; (c) overshoot against initial velocity; (d) measured against committed overshoot
  for all displacement–force conditions.
- *Read from it:* nominal overshoot 35 % at 1.5 m and 199 % at 5 m, ensemble ≤ 0.5 % to
  2 m; peak speed linear in the step against $\sqrt{\Delta p}$ for the optimum; panel (d)
  on the equality line within 5 % in 107 of 109 conditions.
- *Data:* Experiments J, J2, K.
- *Caption:* "Maneuver generalization: (a) overshoot and (b) peak speed against
  displacement, with the minimum-time peak speed (dotted); (c) overshoot against initial
  velocity for the 1 m step; (d) measured overshoot against the overshoot committed at
  peak speed, $m v_{pk}^2/(2|F_d|) - d_{\rm left}$. Shaded: ensemble training range."
- **MAIN.** Panel (d) is the best single piece of evidence for *why* overshoot occurs.

**Fig. E. Noise sensitivity.**
![Noise sensitivity](../results/phase3b/report/figures/report_1_noise_sensitivity.png)

- *Shows:* RMS error (top) and settled fraction of 20 realizations (bottom) against
  position and velocity noise.
- *Read from it:* flat inside the training range; the RMS error of LQR/MPC *dips* at
  moderate noise (clipping cancels the offset) before rising; nominal MPPI loses settling
  first (0.10 at 0.5 mm/s).
- *Data:* Experiments G, H; 300–600 s window.
- *Caption:* "RMS tracking error over 300–600 s (top) and fraction of 20 noise
  realizations that settle (bottom) against position-noise (left) and velocity-noise
  (right) standard deviation. Shaded: ensemble training range; dotted: 10 mm objective
  and 20 mm settling band."
- **MAIN.** If one more half-column is available, pair it with
  `report_2_control_activity` (below), which shows the clipping directly.

**Fig. F. Update interval and sampled-data stability.**
![Update interval and stability](../results/phase3c/report/figures/fig2_update_interval_stability.png)

- *Shows:* fast eigenvalue against update interval; command histories below, at and
  above the limit; map of command lag-one autocorrelation over interval × mass with the
  predicted limit $T^\ast = 2m/(\eta K_v)$; nominal-case metrics against the interval.
- *Read from it:* limits 1.20 / 1.01 / 1.72 / 0.99 s; the predicted line separates
  oscillating from non-oscillating cells (240 of 240 with the post-hoc criterion); 0 / 20 mN
  alternation just beyond the limit.
- *Data:* Experiments O1, O3, O4.
- *Caption:* "Effect of the controller update interval. The sampled loop loses stability
  when the interval exceeds $2m/(\eta K_v)$ (lines), independent of computation time;
  beyond the limit the one-sided actuator bounds the oscillation to an alternation
  between zero and twice the hold thrust."
- **MAIN.** The stability figure of the report.

**Fig. G. Predictive-controller trade-offs.**
![Predictive trade-offs](../results/phase3c/report/figures/fig3_predictive_tradeoffs.png)

- *Shows:* MPC overshoot and offset against horizon with the exact-optimum offset;
  optimality gap against iteration budget; MPPI offset against samples; rounds,
  temperature; objective against CPU time with the nondominated set.
- *Read from it:* MPC offset equals the exact optimum at every horizon (10.17 mm at
  20 s, 24.6 mm at 80 s); gap < $10^{-9}$ at 50 iterations; MPPI error levels off at
  16.5 mm against 9.96 mm; no MPC or MPPI point on the ($\text{CPU}$, $J$) front.
- *Data:* Experiments P, Q, R, S, N.
- *Caption:* "Sensitivity of the predictive controllers. (a) MPC overshoot and (b) steady
  offset against horizon, with the offset of the exact optimum of the horizon problem;
  (c) gap to the exact optimum against iteration budget; (d) MPPI steady error against
  samples, with the exact optimum of its cost; (e) objective against MPPI rounds,
  temperature and samples; (f) objective against computation per second of control, with
  the nondominated set."
- **MAIN if space allows**, otherwise SUPPORT with the numbers of Sections 7.13–7.14
  quoted in text.

### 9.3 Supporting figures

| Figure | Demonstrates | Use |
|---|---|---|
| ![thumb](../results/phase3a/canonical/figures/trajectory_regulation_test-anchor.png) `results/phase3a/canonical/figures/trajectory_regulation_test-anchor` | 6000 s on a log time axis: PID error decays, LQR/MPC flat at 10 / 15 mm, MPPI at 17–18 mm beside the 20 mm band | Best alternative to Fig. A if the offsets need a picture |
| `results/nominal_matched/figures/steady_state` | last 60 s of the nominal run; offsets 0.5 / 10.2 / 10.4 / 16.7 mm | single-column alternative |
| `results/phase3a/report/figures/B_gain` | disturbance gain against frequency with sampled-data prediction, all amplitudes, incl. 20 mN | SUPPORT; panel (c) of Fig. C carries the main point |
| `results/phase3a/report/figures/F_error_time` | PID exponential decay (1250 / 1424 s) over 12 000 s, before and after a force step | SUPPORT |
| `results/phase3a/report/figures/X1_low_mass_sensitivity`, `X1_low_mass_thrust` | onset of thrust alternation at the predicted mass ratio | SUPPORT; Fig. F covers the same mechanism against interval |
| `results/phase3a/report/figures/A_static_law` | MPC static law and predicted offset | SUPPORT |
| `results/phase3a/report/figures/C_responses` | pulse responses inside and beyond authority | SUPPORT |
| `results/phase3a/canonical/figures/distribution_overshoot_test` | overshoot distribution on the test set | SUPPORT for Fig. B |
| `results/phase3b/report/figures/report_2_control_activity` | thrust variation, time at zero thrust, thrust histories at 0.5 mm/s | SUPPORT; first candidate if an eighth figure fits |
| `results/phase3b/report/figures/report_4_combined_uncertainty` | $J$ distributions and rates for L and M | SUPPORT; Table T4 carries the numbers |
| `results/phase3b/report/figures/I_map_*`, `N1_low_mass_noise`, `M_poor_scenarios` | joint noise maps; noise at low mass; four representative stress scenarios | SUPPORT |
| `results/phase3c/report/figures/fig1_computational_resources` | latency distributions, scaling, utilization | SUPPORT; Table T2 carries the numbers |

### 9.4 Recommended tables

**Table T1. Plant and frozen designs.** Merge the first three rows of Section 2.1 with
the table of Section 4.9 (gains, horizons, samples). *Caption:* "Plant parameters and
frozen controller designs; all controllers update at 2 Hz." **MAIN** (compact form).

**Table T2. Nominal comparison with cost.** Section 7.1 table plus the median and maximum
latency of Section 7.11. *Caption:* "Nominal 1 m maneuver: performance of the nominally
tuned controllers and measured update time on one laptop CPU (empirical, not a
real-time bound)." **MAIN.**

**Table T3. Analytical prediction against simulation.** **MAIN.** Suggested content
(every row is from a saved table named in Section 7):

| Quantity | Prediction | Simulation | Valid while |
|---|---|---|---|
| Minimum time, peak speed | 49.44 s, 40.45 mm/s | settling 47.0–48.3 s, peak 39.7–40.3 mm/s (nominal designs) | – |
| LQR offset $-F_d/(\eta K_p)$ | 10.38 / 15.15 mm | equal to 4 digits, −80 to −5 mN, all $\eta$ | unsaturated |
| MPC offset (exact optimum of horizon problem) | 10.17 mm | 10.17 mm; equal at every horizon | optimizer converged |
| Overshoot at weaker force, $0.9(10\,\text{mN}/\lvert F_d\rvert  - 1)$ | 30 / 90 / 270 % | 27–30 / 88–91 / 267–276 % | nominal designs |
| Committed overshoot at peak speed | $m v_{pk}^2/(2\lvert F_d\rvert ) - d_{\rm left}$ | within 5 % in 107 of 109 conditions | – |
| Harmonic gain (sampled-data) | – | ratio 0.974–1.014, phase within 0.7° | $A_d \le 10$ mN |
| Pulse peak $\frac{\lvert F\rvert }{K_p}(1 - e^{-\tau K_p/K_v})$ | e.g. 38.2 mm | 38.5 mm; within ≈ 1 % | inside authority |
| Free excursion beyond authority | $\Delta v = F_{\rm net}\tau/m$ | 0.845 m, 8.25 m, same for all | – |
| PID slow mode | 1250.4 / 1424.0 s | 1250.4 / 1424.0 s | unsaturated |
| Noise covariance (Lyapunov) | – | ratio 0.99–1.01 | unclipped |
| Flip limit $T^\ast = 2m/(\eta K_v)$ | 1.20 / 1.01 / 1.72 / 0.99 s | 240 of 240 cells (post-hoc criterion; 194 with the pre-registered one) | linear onset only |
| Critical mass ratio at 2 Hz | 0.42 / 0.49 / 0.29 / 0.50 | onset between adjacent 0.05 levels | – |

*Caption:* "Analytical predictions for the unsaturated loop and for the physical limits
compared with simulation. Agreement is claimed only where the thrust stays inside its
limits."

**Table T4. Nominal against ensemble tuning.** Use the test-set table of Section 7.2
(mean $J$ with interval, CVaR, overshoot median/max, settled, objectives met) plus two
rows from Section 8.2 (settling at the nominal point; LQR offset). *Caption:* "Nominal
against ensemble tuning on 64 held-out scenarios: ensemble tuning lowers the mean and the
tail of the objective for every architecture, at the cost of a three- to four-fold slower
nominal maneuver and a lower settling rate for LQR and MPC." **MAIN.**

Supporting tables to keep in the repository: all CSV/LaTeX files under
`results/phase3a/report/tables/`, `results/phase3b/report/tables/`,
`results/phase3c/report/tables/` (each has a ready `.tex` version).

## 10. Suggested final report outline

Target 5–8 pages, IEEE two-column. The split of pages is a suggestion. Equation numbers
refer to this document's sections.

| § | Section (pages) | Essential equations | Findings to state | Figures / tables | Keep in repository | Bibliography keys |
|---|---|---|---|---|---|---|
| – | Abstract (< 200 words) | – | Four controllers on a double integrator with one-sided thrust; three governing facts (braking authority, hold thrust, held command); PID best because of integral action; ensemble tuning trades speed for margin; limits are analytical and confirmed | – | – | – |
| I | Introduction and literature (0.5–0.75) | – | Problem; why one-sided thrust is the interesting part; what is literature-supported and what is hypothetical (Section 2.1); scope | – | [literature_review.md](literature_review.md) | `cds_rev14_1`, `nasa_soa_propulsion`, `vacco_marco_mips`, `roth2016canx45`, `bualat2021astrobee`, `ecss_e_st_10_04c`, `clohessy1960terminal` |
| II | System modeling and analysis (0.75–1) | EOM (3.1); ZOH model (3.2); equilibrium thrust (3.3); $a_f$, $a_b$, stopping distance, $T^\star$ (3.5) | Uncontrolled braking; linear range ±10 mN; controllable but constrained; why the opposing force is needed (3.6) | Table T1 (plant part) | [physical_model.md](physical_model.md) | `athans1966optimal`, `franklin2015feedback` |
| III | Controller synthesis (1–1.25) | PID law (4.2); LQR cost and gain (4.3); horizon model and cost (4.4); MPPI weights (4.6); objective $J$ and $J_{\rm ens}$ (4.7, 4.8) | As implemented: anti-windup rule; no integral in LQR/MPC/MPPI; model without the opposing force; MPPI omits the control-cost correction; two tuning procedures; frozen designs | Table T1 (designs) | [controller_derivations.md](controller_derivations.md), [tuning_methodology.md](tuning_methodology.md), [ensemble_tuning.md](ensemble_tuning.md) | `astrom2008feedback`, `anderson1990optimal`, `bryson1975applied` (with caution), `rawlings2017mpc`, `nocedal2006numerical`, `williams2017mppi`, `williams2018information` |
| IV-A | Stability and stability robustness (0.75) | Routh condition (5.1); sampled-loop conditions and $T^\ast$ (5.2); offset $-F_d/(\eta K_p)$ | Margins 2.0–3.4 in $K_vT/m$; critical mass ratio; bounded alternation beyond the limit; MPC local gain; analytical vs observed (5.7) | Fig. F; Table T3 | [phase3c_analysis.md](phase3c_analysis.md) | `franklin2015feedback`, `astrom2008feedback`, `rawlings2017mpc` |
| IV-B | Robustness to plant parameter variations (0.5) | $v^\ast$ (7.2); committed overshoot (7.9) | Mass and effectiveness (7.6); displacement and initial velocity (7.9) | Fig. C (e, f); Fig. D | 3A/3B results §7–9 | – |
| IV-C | Robustness to disturbances and measurement noise (0.75) | disturbance transfer functions (7.4); pulse peak (7.5); $\sigma_u$ and clipped mean (7.8) | Constant, sinusoidal, pulse forces; integral corner 0.12 mHz; identical excursion beyond authority; noise loads the actuator first; clipping bias; PID anti-windup effect | Fig. C (a–d); Fig. E | 3A results §4–6, 3B results §3–6 | `slotine1991applied` (if describing-function remark is kept) |
| IV-D | Computational resources and execution time (0.5) | utilization $U$ | Costs; none limiting at 2 Hz; update-interval effects by controller; horizon, iterations, samples, rounds | Table T2; Fig. G (optional) | 3C results §3–11 | `nocedal2006numerical` |
| V | Simulation study and verification (0.75) | – | Nominal comparison (7.1); test suite and audits (6.8); prediction-vs-simulation agreement | Fig. A; Table T2; Table T3 | [verification.md](verification.md) | – |
| VI | Experimental verification (0.75) | – | **No hardware exists.** Present the held-out and stress-test Monte Carlo experiments as numerical experiments on a plant the controllers were not tuned for: test set (7.2), L and M (7.10). Say plainly that this substitutes for a hardware experiment | Fig. B; Table T4 | canonical dataset, 3B results §10–11 | – |
| VII | Conclusion and discussion (0.5) | – | Why each controller worked or not (Section 8); what cannot be generalized (8.8); limitations; what a next step would be (integral/disturbance-estimating LQR and MPC, a model with the opposing force, a filter, a revised anti-windup) | – | Section 12 here | – |
| – | References | – | 12–18 entries | – | [references.bib](references.bib) | – |

Notes for the writers:

- The instructor's emphasis is *why*. Sections 8 and 11 of this document are written for
  that. A good paragraph pattern: observation → governing equation → number that confirms
  it → what it does not cover.
- Section VI: confirm with the instructor that simulation-based verification is
  acceptable under "Experimental Verification". Do not present simulation as hardware.
- Report the hypothetical status of the −10 mN force once, early.
- Quote timing with the host named and the word "measured".
- Use canonical numbers (Section 6.9).

## 11. Technical questions and answers

**Q1. Why is the opposing force necessary?**
The thruster pushes one way only. Without an opposing force, velocity toward the target
can never be removed: a rest-to-rest move is impossible and any overshoot is permanent.
The −10 mN is the brake. It also sets the hold thrust (10 mN) and the 9 : 1 asymmetry
between acceleration (8.18 mm/s²) and braking (0.91 mm/s²). With $F_d = 0$ every
controller in every experiment drifts away (Experiment A at 0 mN).

**Q2. Why does only the PID remove the offset under a constant force?**
Holding position needs 10 mN. A static law $u = K_p e - K_v v$ at rest gives $u = K_p e$,
so it can supply 10 mN only with $e = 10\ \text{mN}/K_p$ (10.4 mm). The PID's integral
term supplies the hold thrust instead, so $e \to 0$. The integral converges with the
slowest closed-loop pole (1250 s here, because the search chose a very small $K_i$), so
"removes" means "eventually": 0.4 mm at 600 s for −10 mN but 5.5 mm for −20 mN.

**Q3. Why do the MPC and MPPI have an offset if they optimize a tracking cost?**
Their prediction model has no opposing force, and their cost charges for thrust. At rest
at the target, the model says zero thrust keeps the spacecraft there, so the optimal
plan is zero thrust; the real spacecraft is then pushed back. Equilibrium is reached at
the error where the first move of the optimal plan equals 10 mN. That error is a
property of the weights and horizon (10.17 mm; computed exactly and matched to four
digits). It is neither a solver error nor a tuning failure.

**Q4. Why do LQR and MPC behave almost identically?**
The MPC minimizes a quadratic cost on the same linear model. Whenever the thrust limits
are not active along the plan, the minimizer is a linear function of the state, i.e. a
linear feedback like the LQR's. The tuner, minimizing the same objective, drove both to
nearly the same local gains (0.98 against 0.96 N/m; 22.1 against 21.7 N s/m). They
differ only where the limits are active inside the plan: recovery from large excursions,
heavy noise. And the one thing prediction might have helped with, braking, it cannot,
because the model omits the braking force.

**Q5. Why did all four nominal controllers produce the same trajectory?**
Because the tuning objective rewards a fast, overshoot-free step and the plant admits
essentially one such trajectory: full thrust, then coast, timed so the opposing force
stops the spacecraft at the target ($T^\star$ = 49.4 s). Each tuner found gains that
reproduce it. The architecture decides only what happens after arrival.

**Q6. Why do the nominally tuned controllers overshoot when the force is weaker, the
mass larger or the step longer?**
They cut thrust at the remaining distance $(K_v/K_p)v$. The distance needed to stop is
$mv^2/(2|F_d|)$. The gains were tuned so these coincide at 40 mm/s, 11 kg, −10 mN: zero
margin. Halve the force and the stopping distance doubles (88–91 % overshoot at −5 mN);
add 10 % mass and it grows 10 % (5–7 % overshoot); lengthen the step and the peak speed
rises, so the braking allowance rises linearly with it while the distance needed rises
quadratically (35 % at 1.5 m). No controller knows the force, so none can plan the stop.

**Q7. Why does ensemble tuning reduce overshoot but worsen some regulation metrics?**
Without changing the formulation, the only way to gain braking margin is to approach
more slowly: less position gain relative to damping ($v^\ast$ rises from 40 to about
60 mm/s while the peak speed falls to 26–30 mm/s). That removes overshoot across the
training range. But the same lower $K_p$ (i) triples the settling time at the nominal
point, (ii) raises the offset $10\ \text{mN}/K_p$ of LQR and MPC from 10.4 to 15.2 mm, so
that forces above 13.2 mN push it out of the 20 mm band, and (iii) raises the
low-frequency disturbance gain $1/K_p$. One knob serves two purposes that conflict. The
PID escapes (ii) because its integral supplies the hold thrust.

**Q8. Why does the mean objective improve when only about half of the scenarios
improve?**
The nominal designs are slightly better in the many scenarios near the nominal one and
far worse in the few with weak braking (overshoot above 50 % in 18 of 64). Ensemble
tuning gives up a little in the first group and gains a lot in the second. Mean and CVaR
move; the median hardly does.

**Q9. Why does measurement noise produce actuator clipping and a tracking bias?**
The command is $K_p\hat e - K_v\hat v$. Noise in $\hat v$ of 0.5 mm/s times
$K_v \approx 22$ N s/m is 11 mN of command noise, as large as the 10 mN hold thrust. The
thrust cannot go below zero, so the low half of the command distribution is cut off and
the average applied thrust would exceed 10 mN. But steady state requires exactly 10 mN
on average. The loop restores this by lowering the mean command, i.e. by sitting at a
smaller (eventually negative) mean error. Zero-mean noise therefore shifts the mean
position. The position itself fluctuates little (0.1 mm per mm of noise) because the
22–33 s loop averages the 2 Hz noise.

**Q10. Why does the PID's integral not remove that bias?**
Its anti-windup rule freezes the integral whenever the command is clipped. Under noise,
the samples on which it does integrate are those with a positive command, which are
biased toward positive measured error. The integral settles where that biased sample
averages to zero; the true mean error is then negative and stays so (−10.8 mm at 20 mm
noise, against 0.1 mm with the rule switched off in a diagnostic run). An anti-windup
rule designed for a saturating step is the wrong rule for noise-induced clipping.

**Q11. Why can reducing the update frequency destabilize the loop?**
The command is held for $T$. During that time a velocity error $v$ produces a velocity
change $-(\eta K_v T/m)\,v$. If that factor exceeds 2, the correction overshoots by more
than the error and each update reverses a growing velocity error: an eigenvalue beyond
−1. Limit: $T < 2m/(\eta K_v)$, about 1.0–1.7 s for these designs. The same expression
explains the instability at low mass. It has nothing to do with computing time: at 2 s
the PID uses $10^{-5}$ of its interval.

**Q12. Why do unstable runs still "meet the objectives"?**
The linear growth is stopped by the zero-thrust bound. The thrust then alternates 0 / 20 mN
with the correct 10 mN mean, the velocity ripples by less than 1 mm/s and the position
by fractions of a millimeter. The objectives look only at position and velocity. A
metric set without an actuator term certifies a chattering thruster; read thrust
variation with every outcome class.

**Q13. Why does a faster update rate not always help?**
PID (fixed gains): nothing changes below 1 s. LQR (re-synthesized): gains rise as
$1/T$, the offset falls, but noise amplification rises with the gains (thrust variation
12–14 times at 0.1 s). MPC: the horizon has 5–10 times more steps and the same 50
iterations no longer converge; the command chatters. MPPI: the sampler's bias stops
improving near 9–12 mm while the cost grows 14–46 times.

**Q14. Why does more predictive optimization effort not necessarily improve
performance?**
Three separate reasons. (i) *The optimizer is already converged:* the frozen MPC is
within $10^{-9}$ of the exact optimum; 100 iterations instead of 50 change the fourth
digit of nothing. (ii) *The remaining error belongs to the problem, not the solution:*
the offset is the exact optimum's offset, and the weak-force overshoot is the same at
every budget, because the model lacks the opposing force. Solving the wrong problem more
accurately does not make it the right problem. (iii) *A longer horizon is a different
problem, not a better one:* it changes the effective gains (the weights were tuned for
one horizon) and extends a prediction whose error grows as $H^2$. For MPPI, more samples
reduce scatter but not the sampler's bias; more rounds do reduce it, at proportional
cost.

**Q15. Why is the MPPI offset larger than the MPC's although it minimizes a similar
cost?**
Its cost alone would give 9.96 mm. The sampler, with 8 rounds and a shrinking search
width from a warm start, stops short of the optimum by a similar amount each update, and
near zero duty the clipped samples bias the average upward. Result: 16.8 mm. 2048
samples give 16.5 mm; 32 rounds give 12.5 mm. The mechanism is supported by these trends
but was not derived.

**Q16. Why is thrust impulse not a performance metric here?**
Any run that starts and ends at rest under a constant force has
$\int F\,dt = -F_d T$ by momentum balance: 3.000 N s in 300 s for every controller.
Propellant use is fixed by the scenario.

**Q17. Why are excursions identical for all controllers when a pulse exceeds the
actuator range?**
With the net external force positive, the best any controller can do is zero thrust; the
motion is then free flight under the net force. All four do exactly that (0.845 m for
+20 mN × 30 s). Controllers differ only in the recovery afterwards.

**Q18. Does the sinusoidal test show that integral action rejects disturbances?**
Only below $K_i/(2\pi K_p) \approx 0.12$ mHz. From 2 mHz to 0.5 Hz the PID behaves as a
PD loop and its gain is higher than the LQR's because its $K_p$ is lower. The PID does
keep a zero mean error at all frequencies.

**Q19. Can the timing results be called real-time feasible?**
No. They are medians and percentiles of about 1500 updates on a laptop and a shared
server under a general-purpose operating system. They show ample margin at 2 Hz
(≤ 1.8 % of the interval) and nothing more; an isolated 841 ms stall was observed.

**Q20. What is proven and what is only observed?**
See the table in Section 5.7.

## 12. Known inconsistencies, unsupported claims and unresolved questions

Found by cross-checking the phase documents against code and saved numbers during this
consolidation. **None changes a conclusion.** This document uses the corrected values;
the phase documents were not edited (they are records of their phase). Fix or avoid
these when writing the paper.

### 12.1 Superseded or stale documents

| Where | Issue | Use instead |
|---|---|---|
| [phase2a_results.md](phase2a_results.md), whole document | Quotes `results/phase2a/evaluation/` (old noise generator) without saying it is superseded. E.g. ensemble LQR test $J$ 7.08 (canonical 7.27), settled 56 of 64 (52), regulation $J$ 4.60 / 4.63 (4.15 / 4.17), worst run "about 120" (105–117) | Section 7.2 here; `results/phase3a/canonical/` |
| [phase2a_results.md](phase2a_results.md) §3 | "For PID … the selected candidate is not the one with the best validation $J$" is false for the PID (it is best on training, validation and selection score). True for MPPI | – |
| [nominal_results.md](nominal_results.md) §6, §9 | Calls the MPPI offset "not explained" | Sections 7.14, Q15 |
| [literature_review.md](literature_review.md) | Some early statements predate final choices (settling band, propellant metric, noise levels, robustness ranges) | Section 2.1 and the YAML files |
| [architecture.md](architecture.md) | Module layout partly stale; describes a duration check not found in the code | Section 13 |
| [controller_derivations.md](controller_derivations.md) | Does not mention the LQR fixed-gain mode added in Phase 3C | Section 4.3 |
| [phase3b_methodology.md](phase3b_methodology.md) H4b | Pre-run text says the PID removes the clipping bias slowly; result: it does not (frozen record, kept) | Section 7.8 |
| [phase3c_methodology.md](phase3c_methodology.md) | Lag-one criterion for oscillation was the wrong detector (erratum in its §11) | Section 5.4 |
| README.md | The Phase 2A reproduction command would overwrite the historical folder; tuning time "about 1 h" (logged 32 min). (The stale sentence "The full Phase 3 matrices have not been run" was corrected in this phase.) | Section 13.6 |

### 12.2 Statements in the phase results that the saved numbers do not fully support

| Where | Statement | Saved numbers |
|---|---|---|
| 3A results §3, canonical table | Nominal MPC "settled 100 %" on the test set | Raw flag. Three runs return from 171–179 % overshoot and hold the band for the last 35–55 s while failing "bounded". Nested class: 61 of 64 (95 %), same as PID and LQR. Affects the right panel of `canonical_test` |
| 3A results §3 | Regulation test set has "no maneuver" | It contains 0.5–2 m steps; only the *score* ignores the maneuver |
| 3A results §3 | Ensemble LQR/MPC regulation change +1.69 / +1.73 quoted with a sign test only | Worse in 8 of 8 is correct; the t interval of the mean includes zero, the cluster-bootstrap interval does not |
| 3A results §4 | LQR bias equals prediction "at every interior level" | True from −80 to −5 mN; at −2 mN the 600 s run has not converged (1.58 against 2.08 mm; equal at 12 000 s) |
| 3A results §4 | MPPI unbounded only at −80 mN | Also at −50 mN (steady error > 0.1 m) |
| 3A results §1, §8 | "Ensemble designs stop settling at $\eta \le 0.7$" | Ensemble PID settles at 0.7 (fails at 0.5); ensemble MPPI already fails at 0.8 |
| 3A results §7 | LQR slow time constant quoted for mass ratio 0.5–2.0 | Ensemble LQR is linearly unstable at 0.5 (eigenvalue −1.011) |
| 3A results §7.3 | Velocity ripple "0.9 mm/s peak" | Peak to peak |
| 3B results §3 | "The upper limit is never reached" | True to 20 mm / 0.8 mm/s; 0.3–4 % of time at 50–100 mm and 2–4 mm/s |
| 3B results §13 (H4) | LQR and MPC thrust SD "within 5 %" | Nominal family only; ensemble up to 16 % at 1 mm (ensemble MPC has residual chatter of its own) |
| 3B results §9 | Nominal designs overshoot "nothing at ±10 mm/s" | Nominal MPPI 0.67 % at −10 mm/s |
| 3B results §3–4 | Ensemble MPPI settled at 0.5 mm/s: 0.85 in one table, 0.75 in another | Two MPPI seeds (G/H) against one (I) |
| Several | Rounding and wording trivia (27–29 % → 27–30 %; $10^{-11}$ → $10^{-10}$; broken sentence in 3A results §16; core-hours 18.7 against 18.9) | Use table values |

### 12.3 Numbers that depend on the source (choose one and say which)

| Quantity | Values | Reason |
|---|---|---|
| $J$ on the nominal scenario | 0.858 / 1.869 / 1.842 / 2.572 or 0.850 / 1.861 / 1.834 / 2.578 | Phase 1 fixed scales against scenario-relative scales |
| Nominal MPPI offset | 16.74 (seed 0), 16.80 ± 0.04 (10–20 seeds), 16.81 (canonical, 5 seeds) mm | seeds |
| Ensemble LQR / MPC offset at −10 mN | 15.49 / 15.46 mm (240–300 s) or 15.15 / 15.12 mm (600 s, converged) | window; the converged value equals $-F_d/K_p$ |
| Ensemble settling time at the nominal point | 143–185 s (300 s runs) or 143–182 s (600 s runs, MPPI seeds 0–4) | run length and seeds |
| Nominal peak speed | 40.4 or 40.5 mm/s in documents | 40.45 mm/s |
| Outcome classes | "four" or "five" | four levels plus "invalid" |

### 12.4 Unsupported or unverified items

- Bryson's rule is attributed to `bryson1975applied` without a confirmed location in the
  book. `athans1966optimal` is not confirmed for asymmetric bounds. The two MPPI papers
  were not read in full. Four bibliography entries are not cited in any document.
- Values read from stored trajectories with no table behind them: PID integral-term
  excursions during pulses (+9.7 → −21.1 mN), PID integral 9.26 / 9.62 mN in the nominal
  run, MPPI duty "within $10^{-9}$" of a limit, per-period ranges at 20 mN sinusoid.
- The analysis scripts have no unit tests; their numbers were checked by hand.
- The optax L-BFGS line search is used with library defaults (optax 0.2.8); the version
  is recorded, the settings are not pinned in the code.
- Ensemble tuning records were computed with the old noise generator and not regenerated.

### 12.5 Unresolved technical questions

1. **MPPI bias.** Why the sampler stops about 6.5 mm short of its cost's optimum, why
   its bias grows with measurement noise, and why its low-frequency sensitivity is
   reversed between families. Trends measured; no derivation.
2. **Amplitude of the saturated oscillation** beyond the flip limit; when it stays near
   the reference and when it leaves the bounds. Observed only.
3. **Why MPC and MPPI brake like a linear law.** The missing force in the model is
   established; the role of the horizon length is a conjecture with partial support.
4. **PID anti-windup under noise.** Cause identified by a diagnostic; no alternative rule
   tested (design freeze).
5. **Clipping-bias magnitude.** The formula uses the unclipped command spread and
   overestimates at high noise; no closed-loop treatment.
6. **Smaller PID excursion under a 20 mN sinusoid.** Observed, not analyzed.
7. **MPC at 10–20 Hz.** "Computational" is inferred from the optimality gap; the cure
   (more iterations) was not run.
8. **Timing.** Super-linear cost of MPC iterations (4.4 times for twice the budget) and
   the slow MPPI cold update: causes not isolated. Thread use not measured.
9. **No measurement filter, no delay, no thruster pulsing** were modeled; each would
   change the noise and update-rate results.
10. **Ensemble MPC residual chatter** at the 1 mN level at the frozen 50 iterations
    (gap $1.2\times10^{-5}$; removed at 100 iterations).

## 13. Resource index

For team members and for later agent queries. Paths are relative to the repository root.

### 13.1 Where to look first

| Question | Go to |
|---|---|
| Any consolidated result or explanation | this file, `docs/project_reference.md` |
| Exact number for the paper | `results/phase3{a,b,c}/report/numbers.json` and `report/tables/*.csv` |
| LaTeX-ready table | `results/phase3{a,b,c}/report/tables/*.tex` |
| Figure for the paper | `results/phase3{a,b,c}/report/figures/*.pdf`; `results/phase3a/canonical/figures/*.pdf` |
| Frozen controller settings | `config/control/matched.yaml`, `ensemble_matched.yaml`, `multirate.yaml` |
| What a controller really does | `cubesat_sim/controllers/{pid,lqr,mpc,mppi,horizon}.py` |
| Closed-form predictions | `cubesat_sim/analysis.py` (offsets, flip limits, disturbance and noise response, stopping distance) |
| Metric definitions | `cubesat_sim/metrics.py`, `cubesat_sim/stats.py`, `docs/experiment_metrics.md` |
| Bibliography | `docs/references.bib` (verification level in each entry's note) |

### 13.2 Code

| Path | Content |
|---|---|
| `cubesat_sim/thruster1d.py` | plant, equilibrium, authority, minimum-time maneuver |
| `cubesat_sim/sim.py` | RK4 loop, zero-order hold, multi-rate update |
| `cubesat_sim/measurements.py`, `noise.py`, `disturbances.py` | measurement model, time-indexed random streams, force models |
| `cubesat_sim/controllers/` | `base.py` interface, `pid.py`, `lqr.py`, `horizon.py` (shared model and cost), `mpc.py`, `mppi.py` |
| `cubesat_sim/tuning.py`, `ensembles.py`, `ensemble_tuning.py` | objective, scenario sets, nominal and ensemble search |
| `cubesat_sim/experiments.py`, `runner.py`, `evaluation.py` | declarative experiments, execution, cached evaluator |
| `cubesat_sim/benchmarking.py` | latency measurement |
| `experiments/run_experiment.py` | runs any `config/experiments/**.yaml` |
| `experiments/phase3{a,b,c}_analysis.py`, `phase3{a,b,c}_audit.py` | tables, figures, `numbers.json`; dataset audits |
| `experiments/phase3c_benchmark.py`, `phase3b_pid_clipping_diagnostic.py`, `mppi_sampling_check.py`, `investigate.py` | benchmark and diagnostics |
| `experiments/tune_controllers.py`, `tune_ensemble.py`, `evaluate_designs.py`, `make_ensembles.py` | tuning and family evaluation |
| `tests/` | 565 tests; `test_phase3a.py`, `test_phase3b.py`, `test_phase3c.py` cover the analysis helpers |

### 13.3 Configuration

| Path | Content |
|---|---|
| `config/plant/cubesat_6u.yaml`, `config/scenarios/nominal_matched.yaml` | plant and base scenario |
| `config/tuning/objective.yaml`, `ensemble_objective.yaml`, `matched.yaml`, `ensemble_matched.yaml` | objectives and search settings |
| `config/ensembles/phase2a.yaml`, `phase2a/*.yaml` | training, validation, regulation, test sets |
| `config/ensembles/phase3b.yaml`, `phase3b/*.yaml` | Experiment L and M scenario sets |
| `config/evaluation/phase3a_canonical.yaml` | canonical family comparison |
| `config/experiments/phase3a/`, `phase3b/`, `phase3c/` | one file per experiment (IDs of Section 6.3) |
| `config/control/phase3c/` | fixed-gain LQR diagnostic |

### 13.4 Datasets

| Path | Content | Status |
|---|---|---|
| `results/phase3a/canonical/` | family comparison, 1040 runs | **canonical** |
| `results/phase3a/<A…F, X1>/`, `results/phase3a/report/` | Phase 3A, 2768 runs | current |
| `results/phase3b/<G…N2>/`, `results/phase3b/report/` | Phase 3B, 12 696 runs | current |
| `results/phase3c/<O1…S5>/`, `benchmark*/`, `report/` | Phase 3C, 2105 runs, four benchmark sessions | current |
| `results/phase3{a,b,c}/audit.md` | audit reports | current |
| `results/nominal_matched/`, `results/nominal_multirate/`, `results/investigations/` | Phase 1 comparison and diagnostics | current (noise-free) |
| `results/tuning/`, `results/phase2a/tuning/` | search records | current; ensemble record uses the old noise generator |
| `results/phase2a/evaluation/` | Phase 2A family evaluation | **historical, do not quote** |
| `results/experiments/*_reduced/` | Phase 2B infrastructure checks | not results |

Trajectories (`trajectories/*.npz`) and per-run caches are not in git; rerun the
experiment to regenerate them.

### 13.5 Documents

| Document | Use |
|---|---|
| `docs/physical_model.md`, `controller_derivations.md` | derivations in full |
| `docs/tuning_methodology.md`, `ensemble_tuning.md` | tuning procedures |
| `docs/experiments.md`, `experiment_metrics.md` | framework and metric definitions |
| `docs/phase3{a,b,c}_methodology.md` | plans and hypotheses frozen before the runs |
| `docs/phase3{a,b,c}_analysis.md` | derivations used by each phase |
| `docs/phase3{a,b,c}_results.md` | full results of each phase (more tables than here) |
| `docs/nominal_results.md`, `phase2a_results.md` | early phases; see Section 12.1 before quoting |
| `docs/verification.md` | test and audit record |
| `docs/literature_review.md`, `references.bib` | sources |

### 13.6 Reproduction

    python -m pytest                                   # 542 fast tests
    python experiments/run_experiment.py config/experiments/phase3c/*.yaml --workers 12
    python experiments/phase3c_analysis.py             # tables, figures, numbers.json
    python experiments/evaluate_designs.py config/evaluation/phase3a_canonical.yaml

Do **not** run `experiments/evaluate_designs.py` with its default configuration: it
would overwrite the historical Phase 2A folder.

## Appendix: notation

| Symbol | Meaning | Value |
|---|---|---|
| $p$, $v$ | position, velocity | m, m/s |
| $e = p_{\rm ref} - p$ | tracking error (positive = short of target) | |
| $u$, $F$ | commanded and applied thrust | $0 \le F \le \eta F_{\max}$ |
| $m$, $m_0$ | true and nominal mass | 11 kg |
| $F_{\max}$ | maximum thrust | 0.1 N |
| $\eta$ | thrust effectiveness | 1 |
| $F_d$ | external force (negative opposes thrust) | −10 mN |
| $\Delta t$, $T_c$ (or $T$) | plant step, controller update interval | 0.05 s, 0.5 s |
| $a_f$, $a_b$ | forward and braking acceleration | 8.18, 0.909 mm/s² |
| $T^\star$, $v_{pk}$ | minimum maneuver time, peak speed | 49.44 s, 40.45 mm/s |
| $K_p$, $K_i$, $K_d$, $K_v$ | position, integral, derivative, velocity gains | Section 4.9 |
| $v^\ast = 2\lvert F_d\rvert K_v/(mK_p)$ | speed at which a linear law's braking allowance equals the stopping distance | 40–41 / 56–63 mm/s |
| $T^\ast = 2m/(\eta K_v)$ | flip (sampled-data) stability limit | 0.99–1.72 s |
| $H$, $N$ | prediction horizon (s, steps) | |
| $q_p, q_v, r_u, q_{pf}, q_{vf}$ | horizon cost weights | Section 4.9 |
| $K$, $n$, $\lambda$, $\sigma_0$ | MPPI samples, rounds, temperature, initial sampling width | |
| $\sigma_p$, $\sigma_v$, $\sigma_u$ | position-noise, velocity-noise and command standard deviations | |
| $J$, $J_{\rm ens}$ | per-run objective; 0.7 mean + 0.3 CVaR over a set | |
| CVaR | mean of the worst 20 % | |
| $G_d$ | error amplitude / force amplitude at the forcing frequency | m/N |
| $U$ | update latency / update interval | |
| nom, ens | nominal family, ensemble family | |
