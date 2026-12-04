# Phase 2A results: ensemble-tuned designs

Method: [ensemble_tuning.md](ensemble_tuning.md). All numbers below are read from

- `results/phase2a/tuning/ensemble_matched/<controller>.json` (search records; every
  run in `<controller>_runs.jsonl.gz`),
- `results/phase2a/evaluation/summary.json` and `tables.md` (family comparison),
- `results/phase2a/mppi_sampling_check.md`.

`J` is the ensemble objective, $0.7\,\text{mean} + 0.3\,\text{CVaR}_{20\%}$ of the
per-run objective with scenario-relative scales; lower is better. "Nominal family" is
the Phase 1 design (`config/control/matched.yaml`), "ensemble family" the design
selected here (`config/control/ensemble_matched.yaml`). All controllers update at 2 Hz.

## 1. Summary

- On the held-out test set (64 operating points never used for tuning or selection) the
  ensemble designs lower `J` by a factor of 2.5 to 4.3 for every controller: PID
  20.2 → 4.67, LQR 21.0 → 7.08, MPC 19.9 → 7.10, MPPI 21.2 → 8.39. Validation and test
  values agree closely, so the selection did not overfit the validation set.
- The gain comes almost entirely from the tail and from one term: the nominal designs
  overshoot heavily when the braking force is weaker than the 10 mN they were tuned
  for (median overshoot 19–21 %, 90th percentile ≈ 100 %). The ensemble designs
  approach more slowly and nearly remove it (median ≤ 0.2 %).
- The price is paid on the nominal scenario and in settling: every ensemble design is
  worse there (`J` 0.85 → 2.24 for PID, 1.86 → 3.73 for LQR, 1.83 → 3.73 for MPC,
  2.58 → 4.21 for MPPI), with settling times of 143–184 s instead of 47–48 s.
- Run by run the improvement is not uniform. On the test set the ensemble design is
  better in 38 of 64 runs (PID), 33 of 64 (LQR, MPC) and 76 of 128 (MPPI). The mean
  improves because the bad runs of the nominal family are very bad.
- **Regression:** for LQR and MPC the ensemble designs are worse in long-duration
  regulation (`J` 1.29 → 4.60 and 1.28 → 4.63), and 3 of 8 held-out long runs never
  enter the 20 mm settling band. Their lower position gain enlarges the steady offset
  under the unknown force (median 10.5 → 15.4 mm). The selection saw this cost on the
  regulation set, where all 8 runs still settled.
- MPPI settles in only about half of the validation and test runs in both families,
  and its long-duration score is not improved by ensemble tuning. Its steady offset
  (median ≈ 18 mm) is close to the 20 mm band.
- Only the PID, the one controller with integral action, holds the reference without
  offset in long runs (median 0.5 mm in the last 300 s) in both families.

## 2. Selected designs

| | Nominal family (Phase 1) | Ensemble family (Phase 2A) |
|---|---|---|
| **PID** $K_p$, $K_i$, $K_d$ | 0.8187, 6.428e-4, 18.38 | 0.3707, 2.539e-4, 12.80 |
| **LQR** Bryson position, velocity | 15.57 mm, 0.706 mm/s | 6.72 mm, 0.203 mm/s |
| **MPC** horizon, iterations, squash margin | 20 s, 50, 0.0 | 40 s, 50, 0.02 |
| MPC $q_v$, $r$, $q_{tp}$, $q_{tv}$ | 6.66e-3, 1.03e-3, 0.777, 4.36 | 2.43e-2, 1.21e-4, 16.9, 0.0940 |
| **MPPI** horizon, samples, iterations, knots | 30 s, 512, 8, 4 | 20 s, 512, 16, 8 |
| MPPI $\sigma$, final fraction, temperature | 0.109, 0.0711, 5.07e-3 | 0.195, 0.0179, 2.29e-3 |
| MPPI $q_v$, $r$, $q_{tp}$, $q_{tv}$ | 3.66e-3, 2.96e-4, 3.61, 0.209 | 0.140, 1.53e-4, 82.5, 51.4 |

Common direction: lower proportional action relative to damping (PID: $K_p$ −55 %,
$K_d$ −30 %; MPC and MPPI: velocity weights 4 to 40 times higher), i.e. a slower,
more damped approach. The MPPI search used the widened sampling settings of Section 6
(16 iterations, 8 knots).

The formulations are unchanged: no integral state was added to LQR, MPC or MPPI, no
disturbance estimate or feedforward exists, and the controllers are built from the
nominal 11 kg, 100 mN model in every scenario.

## 3. Tuning outcomes

Stages: broad search on 8 training scenarios → best candidates on 16 → on all 32 →
local refinement (16, then 32) → finalists on the validation set (32) and the
regulation set (8 runs of 3000 s). Selection minimizes $J_\text{val} + J_\text{reg}$.
The Phase 1 design is always among the finalists as a pinned candidate. The PID search
also pinned six pole-placement designs.

| | PID | LQR | MPC | MPPI |
|---|---|---|---|---|
| Candidates | 1307 | 1301 | 381 | 129 |
| Best `J` on 8 / 16 / 32 training scenarios (broad) | 3.46 / 3.48 / 4.96 | 5.91 / 5.46 / 7.11 | 6.02 / 5.73 / 7.06 | 7.38 / 7.52 / 8.78 |
| Best `J` on 32 after refinement | 4.80 | 7.06 | 6.94 | 8.08 |
| Finalists (incl. pinned) | 15 | 9 | 6 | 5 |
| Selected: train `J` | 4.80 | 7.14 | 6.94 | 8.27 (2 seeds) |
| Selected: validation `J` | 4.49 | 6.82 | 6.86 | 8.32 |
| Selected: regulation `J` | 0.352 | 1.775 | 1.809 | 5.026 |
| Phase 1 design: train / validation / regulation `J` | 27.8 / 16.7 / 0.322 | 28.1 / 17.4 / 1.301 | 28.7 / 15.1 / 1.281 | 31.9 / 17.1 / 5.578 |
| Settled, selected design: train / validation / regulation | 31/32, 31/32, 8/8 | 29/32, 28/32, 8/8 | 29/32, 28/32, 8/8 | 40/64, 34/64, 5/8 |

Observations:

- **Subset scores are optimistic.** The best `J` on 8 or 16 scenarios is lower than on
  32 because the training set's hardest scenarios are not in the first subsets. The
  staged search is still useful (candidates are ranked, not scored, on subsets), but a
  subset score must not be reported as the ensemble score.
- **Refinement gained little** (PID 4.96 → 4.80, LQR 7.11 → 7.06, MPC 7.06 → 6.94,
  MPPI 8.78 → 8.08). The finalists of LQR and MPC lie within 2 % of each other in
  training `J`: the objective is flat near the optimum.
- **Selection changed the winner.** For PID and MPPI the selected candidate is not the
  one with the best validation `J`; the regulation score decided (MPPI: validation
  8.32 against a best of 8.09, regulation 5.03 against 5.60–5.74 for the others).
- **LQR and MPC converge to the same behaviour.** Their selected designs have nearly
  identical scores on every set (validation 6.82 and 6.86, test 7.08 and 7.10), as in
  Phase 1.
- No candidate was infeasible on the full training set; candidates that failed in the
  broad stage were rejected settings or diverging gains (PID: 393 of 1007, LQR: 300 of
  1001).

Figure: `results/phase2a/evaluation/figures/tuning_convergence`.

## 4. Nominal family against ensemble family

### Nominal scenario (1 m, −10 mN, no noise, nominal plant)

| Controller | Family | `J` | Steady-state RMS error [mm] | Settling [s] | Overshoot [%] |
|---|---|---|---|---|---|
| PID | nominal | 0.850 | 0.48 | 48.3 | 0 |
| PID | ensemble | 2.243 | 3.68 | 143.2 | 0 |
| LQR | nominal | 1.861 | 10.38 | 47.0 | 0 |
| LQR | ensemble | 3.725 | 15.49 | 177.3 | 0 |
| MPC | nominal | 1.834 | 10.17 | 47.2 | 0 |
| MPC | ensemble | 3.729 | 15.46 | 173.9 | 0 |
| MPPI | nominal (5 seeds) | 2.580 | 16.82 | 47.2 | 0 |
| MPPI | ensemble (5 seeds) | 4.214 | 17.84 | 184.0 | 0 |

Every ensemble design is worse on the scenario the nominal family was tuned for: three
to four times slower to settle, and with a larger offset for LQR and MPC. The PID
error of 3.68 mm is not an offset: its integrator is slower and has not finished after
300 s (see the long runs below).

### Validation (32) and held-out test (64) sets

| Controller | Family | Validation `J` | Test `J` | Test mean | Test CVaR | Test worst | Test settled |
|---|---|---|---|---|---|---|---|
| PID | nominal | 16.65 | 20.22 | 12.51 | 38.19 | 120.7 | 61/64 |
| PID | ensemble | 4.49 | 4.67 | 3.79 | 6.73 | 11.4 | 62/64 |
| LQR | nominal | 17.35 | 21.02 | 13.46 | 38.65 | 118.3 | 61/64 |
| LQR | ensemble | 6.82 | 7.08 | 5.88 | 9.87 | 13.7 | 56/64 |
| MPC | nominal | 15.15 | 19.90 | 12.92 | 36.20 | 119.9 | 64/64 |
| MPC | ensemble | 6.86 | 7.10 | 5.91 | 9.88 | 13.4 | 56/64 |
| MPPI | nominal | 17.08 | 21.16 | 14.92 | 35.74 | 127.7 | 70/128 |
| MPPI | ensemble | 8.32 | 8.39 | 7.19 | 11.19 | 16.6 | 75/128 |

Test-set medians (90th percentile, maximum):

| Controller | Family | Steady-state RMS error [mm] | Overshoot [%] | Settling, median [s] |
|---|---|---|---|---|
| PID | nominal | 2.55 (6.90, 524) | 19.3 (97.7, 185) | 109.5 |
| PID | ensemble | 5.64 (12.5, 24.9) | 0.19 (0.98, 38.4) | 143.4 |
| LQR | nominal | 10.1 (15.1, 507) | 19.2 (98.4, 184) | 121.3 |
| LQR | ensemble | 14.1 (21.2, 24.1) | 0.00 (5.63, 48.2) | 171.4 |
| MPC | nominal | 9.79 (14.3, 475) | 19.6 (100, 186) | 102.9 |
| MPC | ensemble | 14.1 (21.2, 24.0) | 0.00 (8.30, 51.8) | 159.8 |
| MPPI | nominal | 19.3 (28.4, 534) | 20.5 (101, 189) | 129.7 |
| MPPI | ensemble | 17.9 (26.1, 28.2) | 0.00 (20.0, 67.0) | 149.5 |

What changed, by objective term (test-set means): the overshoot term falls from about
7.0–7.2 to 0.4–1.0 for all controllers, the steady and velocity terms fall, the
tracking term falls slightly, and the settling term **rises** for PID, LQR and MPC
(1.08 → 1.21, 1.11 → 1.82, 0.81 → 1.77).

Improvements:

- Tail risk: test CVaR falls from 36–39 to 7–11 and the worst run from about 120 to
  11–17.
- Overshoot is nearly removed in the median and much reduced in the tail.
- The runs of the nominal family that end about 0.5 m from the target (maximum
  steady-state error 475–534 mm) do not occur with the ensemble family (maximum
  24–28 mm).

Regressions:

- Median steady-state error is larger for PID (2.6 → 5.6 mm; slower integrator within
  a 300 s run), LQR (10.1 → 14.1 mm) and MPC (9.8 → 14.1 mm).
- Median settling time is 20–55 % longer for every controller.
- Fewer runs settle for LQR and MPC (61 and 64 → 56 of 64). The unsettled runs are
  those whose offset exceeds the 20 mm band.
- In 26 of 64 test runs (PID), 31 (LQR, MPC) and 52 of 128 (MPPI) the ensemble design
  has the higher per-run objective. These are mostly operating points near the nominal
  one, where the nominal design's fast approach works.
- Thrust variation is higher for MPPI (median 1.44 → 3.23 N) and slightly higher for
  LQR and MPC.

Figures: `objective_*`, `distribution_*_test`, `trajectory_*` in
`results/phase2a/evaluation/figures/`.

### Long-duration regulation (held out, 8 runs of 6000 s)

| Controller | Family | `J` | Settled | RMS error 240–300 s [mm] | 2700–3000 s | 5700–6000 s |
|---|---|---|---|---|---|---|
| PID | nominal | 0.295 | 8/8 | 2.05 (7.38) | 0.78 (2.33) | 0.44 (2.35) |
| PID | ensemble | 0.242 | 8/8 | 8.63 (12.5) | 1.15 (3.23) | 0.55 (1.94) |
| LQR | nominal | 1.293 | 8/8 | 10.6 (14.6) | 10.5 (14.8) | 10.5 (14.8) |
| LQR | ensemble | 4.603 | 5/8 | 15.6 (21.8) | 15.4 (21.7) | 15.4 (21.5) |
| MPC | nominal | 1.276 | 8/8 | 10.4 (14.3) | 10.3 (14.5) | 10.3 (14.4) |
| MPC | ensemble | 4.626 | 5/8 | 15.7 (21.7) | 15.4 (21.7) | 15.4 (21.4) |
| MPPI | nominal | 5.019 | 5/8 | 17.7 (26.9) | 17.9 (27.1) | 17.9 (27.1) |
| MPPI | ensemble | 4.943 | 5/8 | 18.2 (25.4) | 18.1 (25.8) | 18.1 (25.5) |

Median over the runs (maximum in parentheses). The regulation `J` contains the
steady-state error, the residual velocity and a penalty for runs that are not settled
in the final window.

- LQR, MPC and MPPI hold a constant offset from 300 s to 6000 s: nothing drifts and
  nothing recovers. This is the structural offset of a controller without integral
  action under an unknown constant force, already reported in Phase 1.
- PID removes the offset; the ensemble PID does so more slowly (8.6 mm after 300 s,
  0.55 mm at the end).
- No run of any controller diverged or violated an actuator limit in 6000 s.
- The nominal family overshoots in some long runs (90th percentile ≈ 74 %) and then
  returns; the long-duration score does not penalize the transient, which is why the
  nominal LQR and MPC score better here.

## 5. Unexpected or unfavorable behaviour

1. **Ensemble tuning made LQR and MPC worse at regulation.** The risk-sensitive
   objective is dominated by overshoot under weak braking. The cheapest way to avoid
   it without changing the formulation is a lower position gain, which enlarges the
   offset $\approx -F_d / K_p$. From the nominal offsets, the effective position gain
   fell from about 0.96 N/m to about 0.65 N/m. With forces up to 15 mN the offset then
   exceeds the 20 mm band. A formulation with integral action or a disturbance
   estimate would not face this trade-off; adding one is outside this phase.
2. **The selection rule did not prevent it.** On the regulation set used for selection
   the ensemble LQR and MPC designs settled 8 of 8 runs, with a regulation `J` of 1.78
   and 1.81 against 1.30 and 1.28 for the Phase 1 designs. The weighted sum still
   preferred them because the validation gain (about 10) outweighs the regulation loss
   (about 0.5). On the held-out long runs, which contain stronger forces, 3 of 8 no
   longer settle and the loss grows to about 3.3. The regulation set of 8 runs was too
   small to show this tail.
3. **MPPI is the weakest design in both families** on the ensembles: about half of its
   runs do not settle, because its steady offset (median 18–19 mm) sits at the edge of
   the 20 mm band. More iterations and knots (Section 6) reduced the offset on the
   nominal scenario but did not change this picture on the ensemble.
4. **The nominal designs fail badly away from the nominal force.** Their test-set worst
   cases (per-run objective ≈ 120, final error ≈ 0.5 m) are runs with weak braking and
   an initial velocity toward the target: the approach is too fast to stop. This
   confirms the Phase 1 warning that those designs were fitted to one braking force.
5. **Half of the runs get worse.** Ensemble tuning here is a trade of typical-case
   speed for tail safety, not a uniform improvement.
6. **Stage scores on subsets rank well but are biased low** (Section 3).

## 6. MPPI sampling sufficiency

Phase 1 left one finding unexplained: MPPI held 16.7 mm short of the reference although
the exact optimizer of the same cost holds 9.96 mm. `experiments/mppi_sampling_check.py`
varies one sampling setting at a time on the nominal scenario (Phase 1 design, seed 0):

| Variant | Steady-state error [mm] | Settling [s] | Thrust variation [N] |
|---|---|---|---|
| Phase 1 design (512 samples, 8 iterations, 4 knots) | 16.74 | 47.2 | 0.247 |
| 1024 samples | 16.55 | 47.2 | 0.204 |
| 128 samples | 18.21 | 47.2 | 0.428 |
| 16 iterations | 14.30 | 47.0 | 0.266 |
| 32 iterations | 12.50 | 47.5 | 0.262 |
| 8 knots | 14.95 | 47.2 | 0.595 |
| 16 knots | 18.99 | 60.6 | 1.998 |
| one knot per interval | 51.48 | not settled | 4.044 |
| no annealing (final fraction 1) | 15.50 | 47.4 | 0.373 |
| temperature × 10 | 22.68 | not settled | 0.288 |
| temperature × 100 | 50.57 | not settled | 0.323 |
| exact optimizer of the same cost | 9.96 | | |

- The gap to the optimum is an **optimization gap**, not a sampling-noise gap:
  doubling the samples changes almost nothing, while more refinement iterations per
  update close it steadily (16.7 → 14.3 → 12.5 mm).
- A higher temperature (flatter weighting) moves the result away from the optimum.
- More knots give the plan more freedom but the same budget then explores it worse;
  with one knot per interval the controller no longer settles.
- 32 iterations cost about five times the run time of 8.

Consequence for the search space: iterations $\{4, 8, 16\}$, knots $\{2, 4, 8, 16\}$,
final width fraction up to 1, temperature down to $10^{-3}$. The selected ensemble
design uses 16 iterations and 8 knots. On the nominal scenario its offset is 17.8 mm,
not smaller than before, because its cost weights changed as well; the sampling check
explains the Phase 1 gap but the ensemble objective did not reward closing it.

The check uses one scenario and one seed; it identifies the mechanism and is not a
statistical statement.

## 7. Computational expenditure

| | Runs simulated | Worker time | Elapsed | Workers | Host |
|---|---|---|---|---|---|
| PID search | 17 064 | 215 s | 44 s | 6 | laptop (Apple silicon, macOS) |
| LQR search | 16 704 | 303 s | 58 s | 6 | laptop |
| MPC search | 4 944 | 6 329 s | 1 086 s | 6 | laptop |
| MPPI search | 2 040 | 12 678 s | 1 486 s | 12 | workstation (x86-64, Linux) |
| Family evaluation | 1 040 | not recorded per stage | about 20 min | 12 | workstation |

Per 300 s run: PID and LQR about 15 ms (batched), MPC about 1.3 s, MPPI about 6 s.
A 6000 s MPPI run takes a few minutes. All on CPU in double precision.

## 8. Limitations

- **Mixed hosts.** PID, LQR and MPC were tuned on the laptop, MPPI and the final
  evaluation on a Linux workstation, all from commit `69886b2`. Simulations are
  deterministic on one machine; across machines floating-point differences can change
  which of two near-equal candidates wins. The evaluation recomputed every number in
  Section 4 on one machine; PID and LQR values agree with an earlier laptop run to the
  printed digits.
- **MPPI budget.** 129 candidates with one search seed; the broad stage of 97
  candidates covers a 10-dimensional space thinly. The MPPI design is the least
  converged of the four.
- **Objective weights and selection rule** (λ = 0.3, worst 20 %, unsettled penalty,
  $J_\text{val} + J_\text{reg}$) are choices. Other weights move the trade between
  typical speed and tail safety; item 2 of Section 5 shows one consequence.
- **Scenario ranges are assumptions**, not mission data. The training ranges contain
  only constant forces, white noise and static plant errors.
- **Set sizes.** 32 training, 32 validation, 64 test, 8 + 8 long runs. CVaR over the
  worst 20 % of 32 runs is the mean of 7 runs; with 8 long runs it is the mean of 2.
- **One update rate** (2 Hz) and one nominal plant.
- The held-out sets were not used for any decision. They have now been looked at once;
  any further tuning that uses these results would need new held-out sets.

## 9. Carried into Phase 2B

- Scenarios are plain mappings; the evaluator (`evaluation.py`), the batch simulation
  and the metric functions do not depend on the tuner and are reused by the experiment
  framework.
- Environment seeds belong to the scenario, controller seeds to the request: paired
  comparisons across controllers and families come for free.
- Both families are ordinary control files. Later experiments must report them side by
  side, because neither dominates: nominal for speed near the design point and for LQR
  and MPC regulation, ensemble for tail safety.
- Long-duration behaviour needs more than 8 runs and should be reported separately
  from maneuver performance.

## 10. Reproduction

    python experiments/make_ensembles.py
    python experiments/mppi_sampling_check.py
    python experiments/tune_ensemble.py config/tuning/ensemble_matched.yaml
    python experiments/evaluate_designs.py --workers 12

The recorded searches are replayed from `results/phase2a/tuning/` without simulating.
The evaluation simulates 1040 runs unless its cache is present.
