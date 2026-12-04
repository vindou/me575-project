# Tuning methodology

All four controllers are tuned by the same procedure against the same objective on the
nominal scenario. The selected settings are stored in `config/control/matched.yaml` and
`config/control/multirate.yaml` and are **fixed designs**: later experiments load these
files and do not retune.

Code: `cubesat_sim/tuning.py`, `experiments/tune_controllers.py`. Settings:
`config/tuning/`. Records of every candidate: `results/tuning/<configuration>/<controller>.json`.

## 1. Objective

The objective is computed from the closed-loop metrics of one simulated run
(`metrics.py`). It is separate from the internal costs of LQR, MPC and MPPI.

$$J = \frac{\mathrm{IAE}}{S_{\mathrm{IAE}}}
+ \frac{e_{ss,\mathrm{rms}}}{S_e}
+ \frac{v_{ss,\mathrm{rms}}}{S_v}
+ \frac{\mathrm{overshoot}}{S_o}
+ \begin{cases} t_s / S_t & \text{settled} \\ 5 & \text{not settled} \end{cases}
+ 0.5\cdot\frac12\left(\frac{\int F^2dt}{S_E} + \frac{\sum|\Delta F|}{S_\Delta}\right)$$

Each term is a metric divided by a reference scale, so a term equals 1 when the metric
equals its scale.

| Term | Metric | Scale | Origin of the scale |
|---|---|---|---|
| tracking | IAE $=\int|e|\,dt$ | 60 m s | a constant-rate 1 m approach lasting 120 s |
| steady | RMS position error, last 60 s | 10 mm | benchmark objective |
| velocity | RMS velocity, last 60 s | 1 mm/s | benchmark objective |
| overshoot | overshoot / step size | 5 % | benchmark objective |
| settling | settling time | 120 s | benchmark objective |
| actuation | control energy $\int F^2dt$ | 0.3 N² s | the 3 N s hold impulse delivered on/off at $F_{\max}$ |
| | thrust variation $\sum|\Delta F|$ | 1 N | five full off–on–off cycles |

The benchmark objectives are engineering targets chosen for this project (ASSUMPTION).
They are not mission requirements and are not taken from the literature
([literature_review.md](literature_review.md) reports the performance ranges found
there). All weights are 1 except actuation (0.5), because no performance objective is
attached to actuation.

Settling requires $|e| \le 20$ mm and $|v| \le 2$ mm/s from the settling time to the
end of the run, and for at least 10 s. A run that never settles pays the constant 5 in
place of $t_s/S_t$ (a settled run pays at most $290/120 \approx 2.4$); its settling time is
reported as NaN, never as the simulation length.

Impulse is not in the objective. With a constant external force and a controller that
ends at rest, the momentum balance fixes the impulse at $-F_dT = 3$ N s for every
controller (to within $m\,v(T)$), so it cannot distinguish them. It is reported.

**Feasibility** is a requirement, not a penalty. A candidate can never be selected if
its settings are rejected by the controller's validation, any state or force is not
finite, the applied thrust leaves $[0, F_{\max}]$, or $|e|$ exceeds 10 m. A bounded run
that does not settle is feasible.

## 2. Search

Reproducible staged random search (`numpy.random.default_rng(0)`):

1. Explicit candidates, if any (for PID: six triple-pole designs).
2. Stage 1: independent draws from the full ranges (log-uniform for gains and weights,
   uniform choice for discrete settings).
3. Later stages: draws from ranges reduced to a fraction (`shrink`) of their
   logarithmic width, centred on the best candidate so far; discrete settings are fixed
   at the best value.

Every candidate, with its settings, metrics, objective terms and status, is recorded.
The update interval is fixed by the rate configuration and never searched.

Random search was chosen over a gradient or Bayesian method because the objective is
discontinuous (settling, the unsettled penalty), one evaluation is cheap for three of
the four controllers, and the same code then serves all four.

**Stochastic controller.** Each MPPI candidate is simulated with controller seeds 0, 1
and 2 and scored by the mean objective. The selected settings are then run on ten
held-out seeds (100–109), which play no part in the selection.

### Searched settings

| Controller | Fixed | Searched |
|---|---|---|
| PID | $T_c$, anti-windup on | $K_p \in [0.03, 5]$ N/m, $K_i \in [10^{-4}, 0.1]$ N/(m s), $K_d \in [0.5, 60]$ N s/m, plus pole-placement designs $p_c \in \{0.02,\dots,0.08\}$ rad/s |
| LQR | $T_c$, $F_s = F_{\max}$ | Bryson scales $p_s \in [3, 500]$ mm, $v_s \in [0.1, 50]$ mm/s |
| MPC | $T_c$, $q_p = 1$, 50 first iterations | horizon $\in \{10, 15, 20, 30, 40, 60\}$ s, iterations $\in \{5, 10, 20, 50\}$, squash margin $\varepsilon \in \{0, 0.02, 0.1\}$, $q_v$, $r_u$, $q_{pf}$, $q_{vf}$ |
| MPPI | $T_c$, $q_p = 1$, 40 first rounds | horizon (as MPC), samples $\in \{128, 256, 512\}$, rounds $\in \{4, 8\}$, noise knots $\in \{N, 4, 8\}$, $\sigma_0$, $\rho$, $\tau$, $q_v$, $r_u$, $q_{pf}$, $q_{vf}$ |

$q_p = 1$ is fixed for MPC and MPPI because only the ratios of the cost weights matter.
LQR has two free parameters for the same reason.

## 3. Budgets and outcome

| Configuration | Controller | $T_c$ [s] | Candidates | Simulations | Feasible | Settled | Recorded search time [s] | Selected $J$ |
|---|---|---|---|---|---|---|---|---|
| matched | PID | 0.5 | 606 | 606 | 597 | 325 | 1 | 0.858 |
| matched | LQR | 0.5 | 600 | 600 | 600 | 338 | 2 | 1.869 |
| matched | MPC | 0.5 | 500 | 500 | 500 | 293 | 180 | 1.842 |
| matched | MPPI | 0.5 | 200 | 600 | 200 | 76 | 1907 | 2.579 (mean of 3 seeds) |
| multirate | PID | 0.05 | 606 | 606 | 598 | 326 | 2 | 0.931 |
| multirate | LQR | 0.05 | 600 | 600 | 600 | 394 | 3 | 1.014 |
| multirate | MPC | 1.0 | 500 | 500 | 500 | 149 | 157 | 3.364 |
| multirate | MPPI | 0.5 | copied from matched | | | | | 2.579 |

Search times are wall-clock on the development laptop with other jobs running; they
indicate relative cost only. The infeasible PID candidates (9 and 8) diverged past 10 m.

MPPI held-out seeds (matched design, 10 seeds): $J = 2.587 \pm 0.005$, maximum 2.596,
settled in 10 of 10. The held-out mean is within 0.01 of the selection score, so the
selection is not an artefact of the three tuning seeds.

**Differences in tuning effort.** The budgets are not equal and the difference should be
kept in mind when comparing results:

- PID and LQR received about 600 candidates over 2 to 3 dimensions: these searches are
  dense.
- MPC received 500 candidates over 7 dimensions.
- MPPI received 200 candidates over 11 dimensions (600 simulations), limited by its
  simulation cost: its search took about ten times longer than the MPC search and a
  thousand times longer than the PID search. Its search is the sparsest, and only 76 of
  200 candidates settled. The MPPI result is the one most likely to improve with more
  tuning.
- MPPI was tuned once at $T_c = 0.5$ s and that design is used in both rate
  configurations.

**A change made during tuning.** The first MPC search allowed 5, 10 or 20 L-BFGS
iterations with the squash margin fixed at 0.1, and selected 20 iterations in both
configurations (matched: $J = 2.308$). A check against the exact optimum showed that at
20 iterations the solver had not converged in closed loop
([nominal_results.md](nominal_results.md), Section 5). The search space was widened to
50 iterations and to $\varepsilon \in \{0, 0.02, 0.1\}$ and the MPC search was repeated
with the same budget; that result is the one reported. The other controllers were not
given a second search.

## 4. Selected designs

Full precision in `config/control/*.yaml`.

### Matched configuration (all controllers at 2 Hz)

| Controller | Settings |
|---|---|
| PID | $K_p = 0.819$ N/m, $K_i = 6.43\times10^{-4}$ N/(m s), $K_d = 18.4$ N s/m, anti-windup on |
| LQR | $p_s = 15.6$ mm, $v_s = 0.706$ mm/s, $F_s = 0.1$ N $\Rightarrow K = [0.963,\ 21.7]$ |
| MPC | horizon 20 s (40 steps), 50 iterations, $\varepsilon = 0$, $q_v = 6.66\times10^{-3}$, $r_u = 1.03\times10^{-3}$, $q_{pf} = 0.777$, $q_{vf} = 4.36$ |
| MPPI | horizon 30 s (60 steps), 512 samples, 8 rounds, 4 noise knots, $\sigma_0 = 0.109$, $\rho = 0.0711$, $\tau = 5.07\times10^{-3}$, $q_v = 3.66\times10^{-3}$, $r_u = 2.96\times10^{-4}$, $q_{pf} = 3.61$, $q_{vf} = 0.209$ |

### Multirate configuration (PID, LQR 20 Hz; MPPI 2 Hz; MPC 1 Hz)

| Controller | Settings |
|---|---|
| PID | $K_p = 1.23$ N/m, $K_i = 5.72\times10^{-4}$ N/(m s), $K_d = 27.3$ N s/m, anti-windup on |
| LQR | $p_s = 15.7$ mm, $v_s = 0.705$ mm/s, $F_s = 0.1$ N $\Rightarrow K = [4.65,\ 104]$ |
| MPC | horizon 20 s (20 steps), 50 iterations, $\varepsilon = 0.1$, $q_v = 2.28\times10^{-3}$, $r_u = 6.76\times10^{-4}$, $q_{pf} = 0.158$, $q_{vf} = 3.94$ |
| MPPI | the matched design |

Objective terms of the selected designs:

| Configuration | Controller | tracking | steady | velocity | overshoot | settling | actuation | $J$ |
|---|---|---|---|---|---|---|---|---|
| matched | PID | 0.319 | 0.048 | 0.000 | 0 | 0.403 | 0.088 | 0.858 |
| matched | LQR | 0.351 | 1.038 | 0.000 | 0 | 0.391 | 0.089 | 1.869 |
| matched | MPC | 0.343 | 1.017 | 0.000 | 0 | 0.393 | 0.089 | 1.842 |
| matched | MPPI | 0.370 | 1.677 | 0.014 | 0 | 0.393 | 0.124 | 2.579 |
| multirate | PID | 0.321 | 0.129 | 0.001 | 0 | 0.393 | 0.088 | 0.931 |
| multirate | LQR | 0.317 | 0.215 | 0.000 | 0 | 0.392 | 0.089 | 1.014 |
| multirate | MPC | 0.371 | 1.954 | 0.000 | 0.455 | 0.485 | 0.099 | 3.364 |

The tracking, settling and actuation terms are nearly equal across controllers: every
tuned design executes almost the same full-thrust, coast, hold profile, which is close
to the minimum-time maneuver. The differences in $J$ are almost entirely the
steady-state position term.

## 5. What the tuning does and does not use

The tuner simulates the true-plant nominal scenario, so the closed-loop response it
scores includes the effect of the −10 mN force. No disturbance value, hold thrust or
feedforward is passed to or stored in any controller, and the selected settings contain
only gains, weights and solver settings.

The selected settings are nevertheless **adapted to the nominal force through the
response**, and this limits what the nominal comparison shows:

- The vehicle brakes only by the external force, so the correct moment to stop
  thrusting depends on its magnitude. The tuned gains encode that moment for −10 mN
  (for LQR, through the ratio $K_v/K_p \approx 22.6$ s at 2 Hz and 22.3 s at 20 Hz; for MPC and MPPI, through the
  velocity and terminal weights). With a weaker force every tuned design overshoots
  heavily; see the perturbation table in nominal_results.md, Section 7.
- The PID optimum has a very small integral gain ($K_p/K_i \approx 1270$ s at 2 Hz). Its
  near-zero nominal error relies on the integral accumulated during this particular 1 m
  transient being close to the value that holds −10 mN. It is a property of the tuned
  scenario, not disturbance rejection on the time scale of the run.

This is a consequence of tuning on a single scenario, which is what the task specifies.
Tuning over an ensemble of forces, masses and step sizes would remove it and is
recommended before the robustness experiments are interpreted as controller
comparisons (nominal_results.md, Section 9).

## 6. Reproducing

    python experiments/tune_controllers.py config/tuning/matched.yaml
    python experiments/tune_controllers.py config/tuning/multirate.yaml

The second command copies the MPPI design from the first one's output. `--controllers`
restricts the run to some controllers, `--no-write` leaves the control file unchanged.
The search is seeded; on a different machine or library version, floating-point
differences may change the winner among near-equal candidates.
