# Recovery report: full-scope CubeSat model, controllers, tuning and experiments

What the recovery (stages R1 to R5) did, what it found, and what it decided on its own.
The technical consolidation for writing the final report is
[project_reference.md](project_reference.md); this document is the account of the work.

**All verification is numerical simulation.** There is no hardware in this project, and
no result here is a claim of flight readiness or of six-degree-of-freedom
controllability.

## 1. Branch and commits

Branch `full-cubesat-recovery`, started from `09a1058` (`phase4a-consolidation`). No
existing branch was reset, rebased, merged into, force-pushed or deleted; the historical
branch `albert-dev` was not merged, its attitude work was restored file by file with its
tests (Section 3).

| Stage | Commit | Content | Stage branch on the remote |
|---|---|---|---|
| plan | `0d5ee59` | recovery plan | – |
| R1 | `2065c85` | attitude package restored; integrated plant | `recovery-r1-plant-integration` |
| R2 | `9f8fbac` | four controller families for the integrated plant | `recovery-r2-controllers` |
| R3 | `8128935`, `12df46c`, `227754a` | requirements, objective, ensembles, searches, eight frozen designs | `recovery-r3-tuning` |
| R4 | `3f98d19` | corrected experiments 3A, 3B, 3C, benchmark, audit, tables, figures, results document | `recovery-r4-experiments` |
| R5 | the commit that adds this report | project reference, recovery report, README, manifest, verification record | not pushed |

The stage branches R1 to R4 were pushed with the authorization given for each. The
branch `full-cubesat-recovery` itself and the R5 commit are local only.

## 2. Scope discrepancy

The approved project is a 6U CubeSat with four reaction wheels (attitude) and one
unidirectional thruster (translation). Phases 1 to 4A studied the thruster alone on a
one-axis model with the attitude assumed fixed and aligned. The attitude model that had
existed in the repository was removed in Phase 1 (`5a5e3cd`), and the two models had
never been coupled: when both existed (`3242dbf`), the thrust acted on a separate
one-dimensional model. Recovery therefore meant restoring the attitude model **and**
building the coupling for the first time (`docs/recovery_plan.md`, Section 0).

## 3. Recovered components

| Component | Origin | What was done |
|---|---|---|
| Attitude dynamics, quaternion utilities, attitude-only simulation, MPC and MPPI for attitude | `main` history before Phase 1 | restored under `cubesat_sim/attitude/` with their tests |
| Feedback-linearization attitude law with LQR gains (after Navabi and Hosseini) and its benchmark | Albert, `albert-dev` (`f90a6f6`) | restored unchanged in behaviour, with its tests; used as the attitude law of the integrated "LQR" family |
| Attitude tests | both of the above | 159 items restored and passing (`tests/attitude/`) |
| Attitude-only literature benchmark | `albert-dev` | regenerated (`results/attitude_benchmark/`) |
| 1D thruster plant, its controllers, all Phase 1 to 4A results and documents | Phases 1 to 4A | kept unchanged; the plant is the reduced-order model of the integrated system |

## 4. Integrated model (R1)

One rigid body with state x = [r, v, q, ω, h] (17 stored components) and command
[four wheel torques, thrust]; fourth-order Runge–Kutta at 0.05 s. Four wheels in a
pyramid; thrust along body +z between 0 and 0.1 N; hard limits on wheel torque (4 mN·m),
wheel momentum (15 mN·m·s) and thrust; external force and torque; sensor noise; plant
mismatch in mass, inertia, effectiveness and thrust-line offset
(`docs/integrated_model.md`).

Verified by tests and by `experiments/integrated_analysis.py`: angular momentum
conservation, reduction to the 1D plant at a fixed aligned attitude, reduction to the
attitude-only model with the thruster off, wheel-set authority (9.24 mN·m per body axis,
6.53 mN·m in the worst direction; 34.6 mN·m·s per axis), local controllability (attitude
6 of 6; full state 8 of 12 without thrust and 12 of 12 at the equilibrium thrust).

Actuator structure: thrust acts along one body axis in one direction, so the
translation is instantaneously underactuated; nothing unloads wheel momentum. All
controllers hold a fixed attitude reference, so in the experiments braking exists only
through the external force and lateral velocity is not corrected. Turning the thrust
axis around to brake, or re-pointing to remove lateral velocity, is possible for the
spacecraft in principle and was not implemented or simulated
(`docs/integrated_model.md`, Section 4). No fictitious lateral actuator and no
momentum-unloading device was added.

## 5. Controllers (R2)

Four families, all at a 0.5 s update interval, all using the nominal model only and no
knowledge of the realized disturbances (`docs/integrated_controllers.md`):

- **PID**: quaternion PID with a slew-rate limit and anti-windup; axial PID; thruster
  gated on the pointing error. It is a PID (integral action in both loops), not a PD.
- **LQR**: Albert's feedback-linearization attitude law with LQR-designed gains, plus a
  discrete axial LQR and the same gate. It is not ordinary linear state feedback and is
  not described as such anywhere.
- **MPC**: shooting over a 10 s horizon with L-BFGS, wheel commands restricted to the
  torque-producing subspace, soft penalties for rate and momentum.
- **MPPI**: annealed sampling over the same model and cost.

Hard constraints (actuator limits) are enforced by the plant for every controller; the
slew-rate limit, the momentum warning level and the lateral-speed objective are soft and
are reported as such.

## 6. Tuning (R3)

Requirements were frozen before any search (`docs/requirements.md`). The 2 Hz update
rate of the earlier study was not carried over on trust: its suitability was checked
against the time scales of both loops (`docs/requirements.md`, Section 5) and later by
the sampled-data analysis and the update-interval experiment. One objective of thirteen
terms for all controllers, aggregated as 0.7 mean + 0.3 CVaR; one nominal and one
ensemble design per family; separate tuning, validation, regulation and test sets
(`docs/integrated_tuning.md`).

| Design | Validation J | Settled | Candidates | Worker time [h] |
|---|---|---|---|---|
| PID nominal | 2.80 | 1/1 | 3601 | 0.19 |
| LQR nominal | 4.19 | 1/1 | 3600 | 0.17 |
| MPC nominal | 5.20 | 1/1 | 363 | 1.56 |
| MPPI nominal | 10.44 | 1/1 | 361 | 8.59 |
| PID ensemble | 7.52 | 16/16 | 3601 | 0.88 |
| LQR ensemble | 9.80 | 11/16 | 3600 | 0.92 |
| MPC ensemble | 11.91 | 16/16 | 227 | 3.58 |
| MPPI ensemble | 24.57 | 1/16 | 177 | 18.73 |

MPC and MPPI needed a second search round; the first-round selections did not settle the
ensemble (0 of 16). The eight designs are frozen with SHA-256 hashes
(`config/integrated/control/frozen.json`); `experiments/freeze_designs.py --check`
verifies them against the search reports.

## 7. Verification

- Test suite: 795 tests, all passing after the last change (767 fast, 28 slow). The
  recovery added 230 (159 restored attitude tests, 71 for the integrated plant,
  controllers and tuning); no test of the translational-only study was changed, removed
  or loosened (`docs/verification.md`).
- Reduced-order check: the integrated closed loop with the axial gains of the
  translational study, from an aligned rest state, reproduces the stored nominal PID and
  LQR runs exactly (`results/integrated/reduced_order_check.md`).
- Sampled-data analysis of the frozen PID and LQR loops: all eight loops locally stable
  at 2 Hz; largest stable update intervals 0.92 to 4.45 s
  (`results/integrated/analysis/analysis.md`).
- Dataset audit: 21 datasets, 2432 runs, none failed, none non-finite, no actuator limit
  exceeded, angular momentum conserved in the runs without external torque, frozen
  designs identical to the search reports, tuning and test sets disjoint
  (`results/integrated/audit.md`).
- Explanatory checks: the push-back during the slew equals F_d t²/(2m); beyond the axial
  sampled-data limit the PID shows a bounded thrust limit cycle
  (`results/integrated/analysis/checks.md`).

The audit checks bookkeeping and limits. It does not compare the numbers quoted in the
documents with the datasets; those were transcribed from generated tables
(`results/integrated/report/`).

## 8. Experiments (R4)

Twenty-one experiments in three sets (`docs/recovery_methodology.md`): 3A nominal cases,
constant force, constant and sinusoidal torque, plant variations, long duration; 3B
sensor noise, generalization to other maneuvers, held-out test ensembles; 3C update
interval, MPC horizon and iterations, MPPI samples, rounds and horizon, and a timing
benchmark. Results with all tables: [recovery_results.md](recovery_results.md).

### Comparison in one table

| | PID nom | PID ens | LQR nom | LQR ens | MPC nom | MPC ens | MPPI nom | MPPI ens |
|---|---|---|---|---|---|---|---|---|
| Nominal maneuver, 300 s | objectives met | bounded (met at 600 s) | settled | bounded (settled at 600 s) | settled | settled | settled | settled |
| Settling time [s] | 141 | 302 | 122 | 313 | 173 | 190 | 179 | 174 |
| Position RMS [mm] | 2.5 | 3.6 (600 s) | 14.4 | 18.1 (600 s) | 6.0 | 11.8 | 18.6 | 14.9 |
| Lateral speed [mm/s] | 0.14 | 0.60 | 0.14 | 0.34 | 1.41 | 3.12 | 5.71 | 6.23 |
| Attitude offset per µN·m [arcsec] | 0 | 0 | 31 | 3.8 | 11 | 14 | 118 | 141 |
| Test ensemble settled [%] | 100 | 100 | 69 | 66 | 84 | 100 | 11 | 12 |
| Test ensemble, objectives met [%] | 38 | 53 | 0 | 9 | 0 | 0 | 0 | 0 |
| Median update latency [ms] | 0.13 | 0.11 | 0.12 | 0.13 | 11.4 | 12.6 | 90.9 | 93.1 |

### Explanations established

1. **Integral action.** Constant force and torque are the dominant uncertainties of the
   benchmark; only the PID has integrators for them. The other three hold a constant
   disturbance with a proportional offset (verified as proportionality in the force and
   torque sweeps).
2. **Push-back.** While the spacecraft slews with the thruster off, the constant force
   moves it back by F_d t²/(2m): 0.92 m in the nominal maneuver, 4.6 m for a 45° slew
   (formula checked against the simulation). Large slews therefore produce overshoots of
   meters, and 90° and 150° slews are not completed within 600 s by any design.
3. **Thruster gating.** PID and LQR do not thrust until aligned; MPC and MPPI weigh
   alignment in their cost, thrust earlier and leave lateral velocity that is not
   removed afterwards.
4. **Loop stiffness.** The tuned MPPI has the softest effective attitude loop: largest
   torque offset, smallest attitude-noise transmission. The ensemble LQR is the opposite.
5. **Sampled-data limits.** The update intervals at which the PID and LQR designs lose
   the attitude in simulation agree with the linear analysis; beyond the axial limit the
   one-sided thrust turns the instability into a bounded limit cycle.
6. **Model dependence of the MPC.** With half the inertia the nominal MPC reaches
   5.6 deg/s against a 0.5 deg/s soft limit.

Explanations that fit the data but were not tested are marked unverified in the results
document (why longer horizons degrade MPC and MPPI at fixed budgets; why the LQR axial
offset scales with the update interval; rectification of velocity noise by the one-sided
thruster; why the MPPI search preferred a soft attitude loop).

## 9. Reused and superseded results

| Earlier result | Status |
|---|---|
| 1D plant and its analysis | reused as the reduced-order axial model |
| Nominal 1D PID and LQR runs | reproduced exactly by the integrated loop |
| Albert's attitude model, feedback-linearization LQR and tests | restored and used |
| Search code, ensemble method, experiment runner, audit pattern | reused |
| Thruster-only designs, Phase 2A comparison, Phase 3A/3B/3C results | valid only for the 1D model (attitude perfect); superseded for the approved system |
| Phase 3C latencies | not comparable with the new ones (different controllers and host) |
| Phase 4A project reference | superseded; kept as `docs/project_reference_translational_only.md` |

Full list: `results/MANIFEST.md`.

## 10. Figures and datasets

- Datasets: `results/integrated/phase3a/`, `phase3b/`, `phase3c/` (21 folders with
  `runs.csv`, `summary.csv`, `spec.yaml`, `provenance.json`), timing in
  `results/integrated/phase3c/benchmark/`.
- Figures: six, as PDF, PNG and SVG, in `results/integrated/report/figures/`; catalog in
  `results/integrated/report/report.md` and in the project reference, Section 10.
- Tables: `results/integrated/report/tables/` and `results/integrated/report/pivots.md`.
- Not in the repository: run caches and trajectories (size). Tables regenerate from the
  committed `runs.csv`; the time-history figure needs the nominal experiments rerun.

## 11. Unsuccessful outcomes

Reported in full in [recovery_results.md](recovery_results.md), Section 8. The main ones:

- The MPPI designs are not competitive outside the nominal scenario (ensemble design:
  1 of 16 validation scenarios settled; 11 to 12 % of the test ensemble).
- No LQR, MPC or MPPI design meets all objectives in the nominal maneuver; no MPC or
  MPPI design does in any test scenario.
- First-round MPC and MPPI searches failed on the ensemble.
- No design can stop without an opposing force or complete a 90° slew within 600 s
  (limits of the fixed attitude reference, the 0.5 deg/s rate limit and controllers
  without maneuver planning, not of the spacecraft), or hold attitude after the wheels
  saturate (nothing unloads momentum).
- The MPC fails with half the inertia and with velocity noise of 1 mm/s (nominal design).
- Longer horizons degrade both MPC and MPPI at fixed budgets.

## 12. Limitations

- Numerical only; one rigid-body model family for both plant and controller model.
- The −10 mN force and the torque levels are hypothetical benchmark conditions, not an
  orbital environment; no orbital dynamics.
- No estimator: controllers read noisy states directly. No computation delay in the
  loop.
- LQR, MPC and MPPI have no integral action and no disturbance estimate, by the rules of
  the study; the comparison says nothing about versions that have.
- Unequal search effort across families; MPPI search restricted to a 10 s horizon, 1024
  samples and 8 rounds.
- One deterministic run per level in most experiments (two or three seeds for MPPI,
  three noise realizations).
- Latencies are wall-clock measurements on one shared host with another user's job
  present; they are not real-time guarantees and are not comparable with other hosts or
  with the earlier study.
- With a zero position step the overshoot metric is undefined, so the attitude-only case
  cannot be classed "objectives met".

## 13. Decisions made without guidance

Each of these was a choice the specification left open. They are listed so they can be
reversed.

1. **Restoring instead of merging.** The attitude code and Albert's controller were
   restored into `cubesat_sim/attitude/` from their commits; `albert-dev` was not merged.
2. **Wheel-space projection in MPC and MPPI**: wheel commands are planned in the
   three-dimensional torque-producing subspace; the null direction is not used.
3. **Thruster gate for PID and LQR** on the pointing error, with the gate angle as a
   tuned parameter.
4. **One objective for all controllers**, with the weights and scales in
   `config/integrated/tuning/objective.yaml`, and a penalty of 5 for runs that do not
   settle.
5. **Two search rounds for MPC and MPPI.** The first round's ranges were too wide; the
   second narrowed them. Both are kept.
6. **MPPI search restricted** to a 10 s horizon, 1024 samples, 8 rounds and 2 knots
   because of compute (18.7 worker-hours for the ensemble round as it is).
7. **Requirement text corrected**: the characteristic time of the combined maneuver was
   written as "about 80 s" and is 110.9 s by the stated definition.
8. **Update-interval level 4 s replaced by 5 s** before any run, because 4 s does not
   divide the 10 s MPC horizon grid.
9. **Baseline frequency 0.01 Hz** recorded in the sinusoidal-torque specification so the
   level table shows it; the runs were unaffected.
10. **Experiments run in parts on three hosts** and assembled through the content-keyed
    run cache; the final datasets were regenerated from the merged cache with no run
    re-simulated. When ensemble-MPPI runs were slow, the remaining work was rebalanced
    across hosts without changing any experiment.
11. **Reduced experiment sizes** compared with the translational study (fewer levels,
    three noise realizations, two MPPI seeds), and some experiments not repeated
    (`docs/recovery_methodology.md`, Section 4).
12. **Timing benchmark on a shared host** with another user's job present, recorded in
    `environment.json`, instead of waiting for an idle machine.
13. **Audit scope**: the methodology first said the audit compares document numbers with
    datasets; it does not, the text was corrected, and a momentum-conservation check was
    added.
14. **Outcome classes and classification objectives** as defined in
    `docs/requirements.md`, including the 1 mm/s lateral-speed objective, which no
    publication supports.
15. **Evidence labels** [A], [V], [E], [P], [U] as defined in `docs/requirements.md`;
    explanations not separately tested are labelled [U].
16. **Compact level tables** (`experiments/integrated_pivots.py`) added in R4 to quote
    results per level and design.

## 14. Reproduction

Commands are in `README.md` ("Reproduce the integrated study") and in the project
reference, Section 15. In short: tests; scenario sets; four searches;
`freeze_designs.py`; analysis and reduced-order check; `run_experiment.py` on the 21
experiment files; benchmark; audit; report; pivots. The frozen designs, scenario sets
and search reports are committed, so everything after the searches runs directly.

## 15. Where the reference is

[project_reference.md](project_reference.md): the consolidated technical reference for
writing the final IEEE report (model, controllers, tuning, stability, method, results,
comparison by cause, figure and table catalog, suggested outline, questions and answers,
limitations, reproduction, resource index). The final report itself was not written, as
instructed.

## 16. Documentation revision after the recovery (literature and interpretation)

Made after stages R1 to R5, on documentation only. No controller, frozen configuration,
dataset or number was changed.

**Corrected interpretation.** The recovery documents said that the thruster "cannot
brake", that lateral velocity "cannot be removed", and that these were limits of the
actuator set. That generalized a property of the prescribed task to the spacecraft. The
documents now separate four levels ([integrated_model.md](integrated_model.md),
Section 4): unilateral body-frame thrust; instantaneous translational underactuation;
authority under the prescribed, constant attitude reference; and maneuver-level
reachability through reorientation. All four controller families regulate to the fixed
reference and none generates attitude references, so the dependence on the opposing
force for braking, and the uncorrected lateral velocity, are limits of the task and of
these architectures. Reorientation-based braking was bounded by analysis (a thrust
reversal takes at least 360 s at the 0.5 deg/s limit; about 60 s at published slew
rates; nothing simulated) and is **not demonstrated**.

**Literature.** [literature_review.md](literature_review.md) was restructured around
the integrated spacecraft: the published spacecraft class (reaction wheels and one
unilateral body-fixed thruster), dynamics and wheel arrays, hardware, propulsion,
controller foundations, a parameter-provenance table, a claim-to-source table and a
list of references for the final report. Twenty-six references were added.
[references.bib](references.bib) now holds publication fields only; what was read of
each source is in [source_verification.md](source_verification.md).

**Findings of the provenance audit.**

- Confirmed from the manufacturer's datasheet: wheel torque 4 mN·m and momentum
  15 mN·m·s (BCT RWp015). The manufacturer pairs that wheel class with a 3U, not a 6U.
- Confirmed: the pyramid geometry (journal version of Navabi and Hosseini) and the
  reason for the 35.26° angle (Markley et al., 2010).
- Not supported: the 0.5 deg/s slew-rate limit (published rates for this size are 3 to
  10 deg/s); the inertia (uniform box of 0.1 × 0.2 × 0.3 m, while the 6U envelope is
  100.0 × 226.3 × 366.0 mm); a continuously throttled 100 mN thruster as hardware; every
  objective value.
- Unresolved: the target angles of the Navabi benchmark as used by the project do not
  appear in the journal version, and the conference paper could not be re-read.
- Several sources, including three of the four papers on underactuated translational
  control, could be read at abstract level only; claims attributed to them are limited
  accordingly.

**Still unsupported or undemonstrated**: listed in
[literature_review.md](literature_review.md), Section 9.2.
