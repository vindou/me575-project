# Ensemble tuning methodology (Phase 2A)

Phase 1 tuned each controller on one scenario and found that the selected designs were
adapted to that scenario's braking force and step size
([nominal_results.md](nominal_results.md), Section 7). Phase 2A tunes the same four
controllers on an ensemble of operating conditions. The controllers, their information
and the nominal model are unchanged; only the way their settings are chosen changes.

Results are in [phase2a_results.md](phase2a_results.md).

Code: `cubesat_sim/ensembles.py`, `evaluation.py`, `tuning.py` (objective),
`ensemble_tuning.py` (search); `experiments/make_ensembles.py`, `tune_ensemble.py`,
`evaluate_designs.py`. Settings: `config/ensembles/`, `config/tuning/ensemble_*.yaml`,
`config/evaluation/phase2a.yaml`.

## 1. What is and is not changed

- **Controllers.** PID, conventional LQR, MPC and MPPI as derived in
  [controller_derivations.md](controller_derivations.md). No disturbance observer,
  feedforward, integral-augmented LQR, offset-free MPC or adaptation was added. A
  controller is still built by `build_controller` from the nominal mass (11 kg), the
  nominal thrust limit (0.1 N), the reference and its settings, and receives only the
  measured state.
- **Where the ensemble enters.** The tuner simulates the true plants of the ensemble and
  scores the responses. It selects gains, weights and solver settings. No force, mass,
  effectiveness or noise level of any scenario is passed to or stored in a controller;
  one fixed design is used for all scenarios.
- **Design families.** The Phase 1 designs are kept unchanged in
  `config/control/matched.yaml` and `multirate.yaml` (family *nominal*). The new designs
  are in `config/control/ensemble_matched.yaml` (family *ensemble*). Both are ordinary
  control files loaded through the same factory.
- **Rate.** All ensemble tuning uses the matched 2 Hz configuration. The multirate
  designs are untouched.

One implementation addition is not an algorithmic change: `sim.simulate_batch` runs
several scenarios in one compiled call. It uses the same `rollout` as `simulate`, and
the tests compare the two.

## 2. Scenario ensembles

### Variables and ranges

Each scenario draws seven quantities. All are properties of the true plant, the
environment or the task; none is known to a controller.

| Variable | Training range | Nominal | Label |
|---|---|---|---|
| True mass | 9.9–12.1 kg | 11 kg | ASSUMPTION (±10 %) |
| Constant opposing force | −15 to −5 mN | −10 mN | HYPOTHETICAL (±50 %) |
| Reference displacement | 0.5–2 m | 1 m | ASSUMPTION |
| True thrust effectiveness | 0.9–1.1 | 1 | ASSUMPTION (±10 %) |
| Initial velocity | −10 to +10 mm/s | 0 | ASSUMPTION |
| Position noise, standard deviation | 0–5 mm | 0 | ASSUMPTION |
| Velocity noise, standard deviation | 0–0.5 mm/s | 0 | ASSUMPTION |

The ranges are the provisional ones of the task statement. They are benchmark
assumptions, not operating requirements from the literature. Their suitability was
checked as follows (`config/ensembles/phase2a/summary.md`, computed for every scenario
of every set); no range was modified.

- **Every scenario has a feasible interior hold.** The hold thrust is between 4.8 % and
  16.3 % of the true thrust limit, so each scenario can accelerate and brake.
- **Every maneuver fits the 300 s run.** The scenario's minimum time $T^\star$ (full
  thrust, then coast; Section 3) is between 32 s and 93 s, median 56 s.
- **The initial velocity never makes the task infeasible.** Stopping from the largest
  approach speed takes at most 6.3 % of the displacement.
- **The force range is the dominant one.** Braking deceleration varies by a factor of
  3.7 over the ensemble (force by 3, mass by 1.22), and Phase 1 showed that braking is
  what the nominal designs were adapted to.
- **Noise.** Noise is white, drawn once per controller update (2 Hz). 5 mm position
  noise is a quarter of the 20 mm settling band; 0.5 mm/s is a quarter of the 2 mm/s
  band. Settling and all other metrics use the true state, so noise affects them only
  through the control action.

Limits of these choices: the force is constant within a run, all variables are sampled
independently and uniformly, measurement noise has no bias, delay or correlation, and
the mass and effectiveness ranges are narrow compared with the force range. Time-varying
disturbances and wider uncertainties belong to the Phase 3 experiments.

### Sampling

Scenarios are scrambled Sobol points (`scipy.stats.qmc.Sobol`) scaled to the ranges; a
Latin hypercube is available as an alternative. A Sobol sequence was chosen because any
prefix of it is itself well spread, which the staged search uses: the first 8 and the
first 16 training scenarios (the anchor and the first 7 or 15 Sobol points) are balanced
subsets, not arbitrary ones. Each set uses its
own seed, so the sets are independent scrambles.

Measurement and disturbance seeds are generated per scenario from the set's seed and
stored with the scenario.

### The sets

| Set | Scenarios | Duration | Seed | Role |
|---|---|---|---|---|
| `train` | 32 (anchor + 31) | 300 s | 20260101 | ranking of candidates in the search |
| `validation` | 32 | 300 s | 20260202 | selection among finalists |
| `regulation` | 8 (anchor + 7) | 3000 s | 20260303 | long-duration score in selection |
| `test` | 64 | 300 s | 20260404 | held out: evaluated after the designs are frozen |
| `regulation_test` | 8 (anchor + 7) | 6000 s | 20260505 | held out, long duration |

The **anchor** is the Phase 1 nominal scenario (11 kg, −10 mN, 1 m, no noise). It is the
first training scenario, so every candidate is always scored on it.

Each set is recorded as a file in `config/ensembles/phase2a/` listing every scenario's
values and seeds. `experiments/make_ensembles.py` regenerates the files exactly; a test
compares the recorded files with a fresh generation and checks that no two sets share a
seed, a scenario id, an operating point or a measurement seed.

### Pairing and independence of random numbers

- **Across controllers.** A scenario's measurement-noise sequence comes from its own
  recorded seed, so PID, LQR, MPC and MPPI see the same noise realization on the same
  scenario (tested). Differences between controllers on a scenario are therefore not
  caused by different noise draws.
- **MPPI sampling.** The controller seed is not part of a scenario. It is supplied by
  the evaluation and drives a separate random stream (Phase 1). Search, finalist,
  validation and test evaluations use different controller seeds (Section 4).
- **Held-out data.** The tuner accepts exactly three sets (train, validation,
  regulation) and its configuration names no test file. The test sets are read only by
  `experiments/evaluate_designs.py`, which changes no design.

## 3. Objective

### Per-run objective

The Phase 1 objective is kept, with the same six terms and weights for every controller.
For settings $\theta$ and scenario $s$:

$$J(\theta, s) = \frac{\mathrm{IAE}}{S_{\mathrm{IAE}}(s)}
+ \frac{e_{ss,\mathrm{rms}}}{S_e}
+ \frac{v_{ss,\mathrm{rms}}}{S_v}
+ \frac{\mathrm{overshoot}}{S_o}
+ \begin{cases} t_s / S_t(s) & \text{settled} \\ P_u & \text{not settled} \end{cases}
+ \frac12\cdot\frac12\left(\frac{\int F^2dt}{S_E(s)} + \frac{\sum|\Delta F|}{S_\Delta(s)}\right)$$

All metrics use the true state and the applied thrust
([nominal_results.md](nominal_results.md), Section 1).

### Normalization across scenarios

In Phase 1 the scales were constants chosen for a 1 m step, −10 mN and 300 s. With
different displacements, forces and durations a constant scale would make hard scenarios
look bad for every controller and let them dominate the tail. The time-related scales
are therefore tied to each scenario's own **minimum-time maneuver**: full thrust from
the initial velocity $v_0$ to a peak speed $v_1$, then coasting to rest at the
reference, for the true mass $m$, effectiveness $\eta$, force $F_d$ and displacement $L$:

$$a_f = \frac{\eta F_{\max} + F_d}{m}, \quad a_b = \frac{-F_d}{m}, \quad
v_1 = \sqrt{\frac{2L + v_0^2/a_f}{1/a_f + 1/a_b}}, \quad
T^\star = \frac{v_1 - v_0}{a_f} + \frac{v_1}{a_b}$$

| Term | Scale | Value at the anchor | Phase 1 value |
|---|---|---|---|
| tracking | $S_{\mathrm{IAE}} = 1.2\,L\,T^\star$ | 59.3 m s | 60 m s |
| steady | $S_e = 10$ mm | 10 mm | 10 mm |
| velocity | $S_v = 1$ mm/s | 1 mm/s | 1 mm/s |
| overshoot | $S_o = 5$ % of $L$ | 5 % | 5 % |
| settling | $S_t = 2.5\,T^\star$ | 123.6 s | 120 s |
| control energy | $S_E = F_{\max}\,|F_d|\,T$ | 0.3 N² s | 0.3 N² s |
| thrust variation | $S_\Delta = 1\ \mathrm{N}\cdot T/300\ \mathrm{s}$ | 1 N | 1 N |

$T$ is the simulated duration. With these definitions the objective at the anchor is the
Phase 1 objective to within 3 % in two scales, and a response that is the same multiple
of the minimum time scores the same on a short and on a long maneuver. The steady-state
error and residual velocity keep absolute scales (10 mm, 1 mm/s) because they are
accuracy targets that do not depend on the size of the maneuver. Overshoot is relative
to the displacement.

$T^\star$ uses the true parameters of the scenario. That is legitimate for an
evaluation; no controller receives it. The scales and $T^\star$ of every scenario are
computed by `tuning.scenario_scales`.

The physical metrics (millimetres, seconds, newtons) are stored for every run next to
the normalized terms, and the result tables report them.

Impulse is recorded and not optimized, as in Phase 1: it is fixed by the momentum
balance.

### Failures

- **Infeasible run:** controller settings rejected by validation, any non-finite state
  or force, applied thrust outside $[0, \eta F_{\max}]$, or $|e| > 10$ m. A candidate
  with **any** infeasible run on a set is infeasible on that set: its aggregate is
  undefined, it cannot advance to the next stage and it cannot be selected. It stays in
  the records with the status of each run.
- **Run that does not settle:** feasible, with the settling term replaced by the
  penalty $P_u = 5$. A settled run's settling term is at most $290\,\mathrm{s}/(2.5\,T^\star)$,
  which is below 3.7 for every scenario in the sets, so not settling always costs more
  than settling late. Unsettled runs remain in the mean and in the tail; they are
  counted and reported, never dropped.

Settling means $|e| \le 20$ mm and $|v| \le 2$ mm/s (true state) from the settling time
to the end of the run, for at least 10 s. The tolerances are stored with every scenario.

### Risk-sensitive aggregate

For a set of $n$ runs with values $J_1,\dots,J_n$ (every scenario, and for MPPI every
scenario–seed pair):

$$J_{\mathrm{ensemble}}(\theta) = (1-\lambda)\,\frac1n\sum_i J_i + \lambda\,\mathrm{CVaR}_\alpha, \qquad
\mathrm{CVaR}_\alpha = \frac1k\sum_{i=1}^{k} J_{(i)}, \quad k = \lceil \alpha n\rceil$$

where $J_{(1)} \ge J_{(2)} \ge \dots$ are the values in descending order. $\alpha$ is
the tail fraction: CVaR is the mean of the worst $\lceil\alpha n\rceil$ runs. The
settings are $\lambda = 0.3$ and $\alpha = 0.2$ (`risk` in
`config/tuning/ensemble_objective.yaml`); for 32 runs the tail is the worst 7. With
$\lambda = 0$ the aggregate is the mean. This is the plain empirical estimator; with 32
runs the tail term rests on 7 values and is correspondingly noisy.

### Long-duration regulation score

Phase 1 found a PID integral time constant of about 1250 s, far longer than the 300 s
run. A 300 s run therefore shows the maneuver and the first part of the regulation, and
cannot show where the loop finally rests. Two time scales are kept apart:

- **Maneuver scale (300 s):** the objective above.
- **Regulation scale (3000 s in selection, 6000 s in the held-out evaluation):** for
  each long run

  $$J_{\mathrm{reg}}(\theta, s) = \frac{e_{\mathrm{rms}}}{S_e} + \frac{v_{\mathrm{rms}}}{S_v}
  + \begin{cases} 0 & \text{band held to the end} \\ P_u & \text{otherwise} \end{cases}$$

  with the RMS values taken over the final 300 s, aggregated over the regulation set by
  the same mean–CVaR rule. 3000 s is 2.4 Phase 1 PID time constants; 6000 s is 4.8.

The evaluation also reports the RMS error in the windows 240–300 s, 2700–3000 s and
5700–6000 s of the same long runs, so that the finite-window accuracy of a 300 s run can
be compared with the later value.

**What these runs do not show.** A bounded error over 6000 s of simulation is evidence
about those 6000 s. It is not a proof of asymptotic stability or of disturbance
rejection, and none is claimed. The analytical statements remain those of
controller_derivations.md, Section 6: local results for the unsaturated PID and LQR
loops, nothing for MPC and MPPI. For LQR and MPC the resting error under a constant
force is known in closed form ($-F_d/(\eta K_p)$ and its MPC analogue) and the long runs
are a check of it; for the PID the error decays with the slow closed-loop pole and the
long runs show how much remains after a given time.

## 4. Search

The search extends the Phase 1 random search (`tuning.py`: same sampling, same range
shrinking). Each stage scores all of its candidates on the **same** scenarios.

| Stage | Candidates | Scored on |
|---|---|---|
| 1. Broad | explicit candidates and random draws from the full ranges | first 8 training scenarios |
| 2. Screen | best `keep` of stage 1 | first 16 training scenarios |
| 3. Full | best `keep` of stage 2 | all 32 training scenarios |
| 4. Refine | random draws from ranges shrunk around the best stage-3 candidate, screened on a prefix; the best `keep` scored on all 32 | training |
| 5. Finalists | best `finalists` by full-training objective | validation set; regulation set |
| 6. Selection | finalist with the smallest $J_{\mathrm{select}}$ | — |

$$J_{\mathrm{select}} = J_{\mathrm{ensemble}}^{\mathrm{validation}} + w_{\mathrm{reg}}\,J_{\mathrm{ensemble}}^{\mathrm{regulation}}, \qquad w_{\mathrm{reg}} = 1$$

A finalist that is infeasible on either set cannot be selected. The training objective
ranks; validation and regulation select; the test sets do neither.

**Explicit (pinned) candidates.** The Phase 1 design of each controller is the first
explicit candidate, and the PID also has six pole-placement designs. Pinned candidates
are scored at every training level and on the validation and regulation sets regardless
of rank, which gives the reference designs a complete record under the same objective.
They compete for selection on equal terms.

**Controller seeds (MPPI).** Search: seed 0. Finalists are re-scored on the training
set with seeds 0 and 1 and ranked by that. Validation: seeds 1000 and 1001. Held-out
test: seeds 2000 and 2001 (and 2000–2004 on the nominal scenario). The deterministic
controllers ignore the seed.

**Search spaces** contain the Phase 1 spaces, with these extensions:

- PID: $K_i$ lower bound $10^{-5}$ (was $10^{-4}$).
- MPPI: rounds per update $\in \{4, 8, 16\}$ (16 added); noise knots $\in \{2, 4, 8, 16\}$
  (one knot per interval removed, 2 and 16 added); final-width fraction up to 1 (was
  0.5); temperature down to $10^{-3}$ (was $5\times10^{-3}$). The reasons are in
  phase2a_results.md, Section 6. The MPPI algorithm itself is unchanged.

### Efficiency, caching, resumption

- **Evaluation layer.** `evaluation.Evaluator` takes requests (controller, settings,
  scenario definitions, controller seed) and returns per-run metrics. It is independent
  of the tuner and is also used by the evaluation script.
- **Parallel execution.** Runs are grouped into jobs of 8 and executed by a pool of
  worker processes (6 on the development laptop). On this CPU, batching scenarios inside
  one process with `jax.vmap` gives no speedup for MPC and MPPI, so processes are the
  parallelism for them; PID and LQR jobs are additionally batched with `simulate_batch`.
- **Compilation reuse.** Subset sizes are multiples of the job size, so each worker
  compiles one batch shape per controller structure.
- **Cache and resumption.** Every simulated run is appended to
  `results/phase2a/tuning/<name>/<controller>_runs.jsonl` under a hash of its complete
  definition. A search that is stopped and started again reads the file and simulates
  only what is missing; because the search is seeded, it reproduces the same candidates
  (tested by interrupting a search). Objectives are computed from the stored metrics, so
  changing weights or the risk parameters needs no new simulation.
- **Records.** `<controller>.json` holds every candidate with its origin, settings, the
  levels it reached, the aggregate and per-run objective and status at each level, the
  finalists, the selection scores and the expenditure (runs simulated, worker time,
  elapsed time). The per-run metrics are in the cache file.

## 5. Reproducing

    python experiments/make_ensembles.py                                  # scenario sets
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml
    python experiments/evaluate_designs.py                                # comparison, figures

`--controllers` restricts tuning to some controllers; `--no-write` leaves the control
file unchanged. The scenario sets and the tuned control file are in the repository, so
the first two steps can be skipped. Searches are seeded; on another machine or library
version floating-point differences can change the order of near-equal candidates.
