# Controlled experiments (Phase 2B)

One declarative framework runs every robustness, sensitivity and computational study on
the four controllers and both design families. An experiment is a YAML file; there is no
experiment-specific simulation code.

- Specification, validation, expansion: [`cubesat_sim/experiments.py`](../cubesat_sim/experiments.py)
- Execution and dataset: [`cubesat_sim/runner.py`](../cubesat_sim/runner.py), on top of
  [`cubesat_sim/evaluation.py`](../cubesat_sim/evaluation.py) (the evaluator of the
  ensemble tuning)
- Statistics: [`cubesat_sim/stats.py`](../cubesat_sim/stats.py); definitions in
  [experiment_metrics.md](experiment_metrics.md)
- Figures: [`cubesat_sim/viz_experiments.py`](../cubesat_sim/viz_experiments.py)
- Templates for the Phase 3 studies: [`config/experiments/`](../config/experiments/)
- Reduced results of every template: `results/experiments/<name>_reduced/`

The controller designs are frozen. Nothing in this framework tunes, and no controller
receives the true plant, the disturbance or the noise.

## 1. Running an experiment

```bash
# expand and validate only: number of conditions and runs, nothing is written
python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --dry-run

# the small representative version (the `reduced` section of the file)
python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --reduced

# the full study, 12 worker processes
python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml --workers 12

# all reduced studies
python experiments/run_experiment.py config/experiments/*.yaml --reduced

# figures again from a finished dataset (no simulation), with SVG as well
python experiments/plot_experiment.py results/experiments/08_mass_uncertainty_reduced --formats pdf svg png
```

Running the same command again continues an interrupted experiment: finished runs are
read from `cache.jsonl` in the output folder, which is appended after every job.

From Python:

```python
from cubesat_sim.runner import run_experiment, load_dataset
from cubesat_sim import stats

result = run_experiment("config/experiments/08_mass_uncertainty.yaml", reduced=True)
data = load_dataset(result["output"])          # spec, rows, summary, conditions, provenance
table = stats.summarize(data["rows"], ["controller", "family", "x_mass"], ["iae_m_s"])
```

## 2. Specification

```yaml
name: 08_mass_uncertainty
description: free text
base: config/scenarios/nominal_matched.yaml     # every condition starts from this scenario
overrides:                                      # changes that apply to all conditions
  simulation.duration_s: 600.0
controllers: [pid, lqr, mpc, mppi]
families:                                       # frozen design families (control files)
  nominal: config/control/matched.yaml
  ensemble: config/control/ensemble_matched.yaml
factors:                                        # independent variables
  mass:
    path: true_plant.mass_kg
    relative: [0.8, 0.9, 1.0, 1.1, 1.2]
    label: True mass / nominal mass
design: {type: sweep}
replications: {n: 5, seed: 3108}                # environment noise realizations
controller_seeds: {mppi: [0, 1, 2]}             # seeds of stochastic controllers
analysis:
  windows: [[240.0, 300.0]]
  envelope: {mass: [0.9, 1.1]}                  # Phase 2A training range of the factor
summary:
  metrics: [iae_m_s, settling_time_s]
  group_by: [controller, family, condition, x_mass]
execution: {workers: 6, chunk: 8, batch: [pid, lqr], trajectories: baseline, latency: {updates: 100}}
plots:
  - {type: sensitivity, x: mass, y: iae_m_s}
output: results/experiments/08_mass_uncertainty
reduced:                                        # merged over the above with --reduced
  factors: {mass: {relative: [0.8, 1.0, 1.2]}}
```

Unknown keys, controllers, factors and metric names are errors.

### Paths

A factor or override addresses one entry of the scenario mapping (the scenario-file
format, see [architecture.md](architecture.md)) by a dotted path; list entries by index.

| Varied quantity | Path |
|---|---|
| true mass, thrust limit, effectiveness | `true_plant.mass_kg`, `true_plant.F_max_N`, `true_plant.effectiveness` |
| constant force | `disturbance.components.0.force_N` |
| sinusoid amplitude, frequency, phase | `disturbance.components.<i>.amplitude_N`, `.frequency_hz`, `.phase_rad` |
| pulse force, start, duration | `disturbance.components.<i>.force_N`, `.t_start_s`, `.duration_s` |
| noise levels | `measurement.position_std_m`, `measurement.position_std_percent`, `measurement.velocity_std_percent`, `measurement.correlation_time_s` |
| reference displacement | `reference.position_m` |
| initial state | `initial_state.position_m`, `initial_state.velocity_m_s` |
| duration, plant step | `simulation.duration_s`, `simulation.dt_s` |
| a controller setting | `controller.mpc.horizon_s`, `controller.*.update_interval_s` |

- `nominal_plant` cannot be addressed. The model the controllers are designed for is
  identical in every condition; plant uncertainty is expressed only through
  `true_plant`.
- A whole section can be replaced by an override (`measurement: {...}`,
  `disturbance.components: [...]`); a factor then varies entries of it. Below the
  top-level section a path must already exist, so a typing error is caught.
- A `controller.` path is an **intentionally varied design parameter**. It can only be
  a factor (not an override), so it always appears in the dataset: the column
  `varied_settings` of every run and `designs.json` record what was changed. All other
  settings stay as they are in the family's control file.

### Factors

| Key | Meaning |
|---|---|
| `values: [...]` | absolute levels |
| `relative: [...]` | multipliers of the base scenario's value at the path (or of each family's own setting, for a controller path). Baseline 1 |
| `range: [lo, hi]`, `scale: linear \| log` | interval for sampled designs; with `relative: true` an interval of multipliers |
| `levels: [{label, set: {path: value}}]` | named levels that set several paths (e.g. white or correlated noise) |
| `path: [a, b]` | several paths receive the same value |
| `inactive` | a level at which the factor switches its disturbance off (amplitude or pulse force 0), so that the other factors have no effect. A grid then holds one condition with this level, the other factors left at the base scenario, instead of repeating the same physical case |
| `baseline` | the level that leaves the base scenario unchanged; needed by `sweep`, by the `is_baseline` flag and by the change-relative-to-baseline columns |
| `label`, `unit` | for figures |

The dataset column of a factor is `x_<name>` and holds the level as written in the
specification (the multiplier for a relative factor).

### Designs

| `design.type` | Conditions |
|---|---|
| `grid` (default) | all combinations of the factors' levels |
| `sweep` | the baseline condition once, then one factor at a time with the others at baseline |
| `list` | `conditions: [{factor: level, ...}]`, explicit |
| `random`, `lhs`, `sobol` | `n` conditions sampled with `seed` (uniform, Latin hypercube, scrambled Sobol; the same generators as the Phase 2A ensembles); `anchor: true` adds the baseline first |
| `ensemble` | the recorded scenarios of an ensemble set (`file`, optionally the `first` n), with their recorded seeds |
| `cross` | `parts: [...]`: every combination of the conditions of several designs, each over its own `factors` (e.g. a Sobol sample of plant parameters crossed with a grid of noise levels) |

Expansion is deterministic: the same file gives the same conditions in the same order
with the same ids (`c0000`, …). Conditions that are identical (same scenario and same
controller changes) are kept once; the number dropped is logged and stored. Every
condition is built once as a scenario at expansion, so an invalid value is reported
before anything runs, with the condition that caused it.

### Random numbers

Three independent streams exist per run: measurement noise, disturbance, controller
(MPPI sampling). `fold_in(key(seed), stream)` separates them; changing one seed changes
that stream only.

- **Replications.** Replicate $r$ uses the measurement and disturbance seeds derived
  from `(replications.seed, r)`. They are the same for every condition, controller and
  family: all of them see the same noise realization (common random numbers), so
  differences between controllers, families and factor levels are paired.
  `vary_by_condition: true` derives the seeds from `(seed, r, condition)` instead, for
  Monte Carlo designs in which each sampled condition should have its own noise.
- **Controller seeds** are listed per controller and are separate from the environment
  seeds. A run exists for every (condition, replicate, controller seed).
- **Time-indexed noise.** A noise sample is a function of the stream's seed and of time
  only ([`cubesat_sim/noise.py`](../cubesat_sim/noise.py)), not of how often it was
  drawn. Controllers at different update rates receive the same measurement
  perturbation at common instants, and a stochastic force is the same sequence for any
  plant step that divides its sampling interval.
- **Ensemble designs** keep the seeds recorded in the set.

### Analysis

| Key | Effect |
|---|---|
| `windows: [[t0, t1], ...]` | window metrics `w<i>_...` |
| `harmonic: {component, periods, transient_s}` | harmonic fit of the error at the frequency of the sinusoid `disturbance.components[component]` of each condition (`h_...`) |
| `events: [{name, component, edge: start \| end}]` or `{name, t_s}` | recovery metrics after the onset or end of a disturbance component (`ev_<name>_...`). For an `end` event the operating point before the disturbance is taken from the 10 s before the component's onset |
| `envelope: {factor: [lo, hi]}` | column `in_distribution`: every listed factor lies inside its Phase 2A training range; shaded in sensitivity figures |

### Execution

| Key | Effect |
|---|---|
| `workers`, `chunk` | worker processes and runs per job |
| `batch: [pid, lqr]` | controllers simulated in vectorized batches (`jax.vmap`); the iterative controllers run one by one, which is faster on CPU and exactly reproducible |
| `trajectories` | `none`, `all`, `baseline`, or `{keep: conditions, conditions: [ids], replicates: n, stride: k}`: which runs keep their arrays. With `stride: k` every k-th plant sample is stored (instantaneous values); metrics are always computed at full rate |
| `latency: {updates: n}` | measure controller update latency for every design |

Compiled simulations are reused within a worker for runs of the same structure, so a
sweep compiles once per controller and worker.

## 3. Dataset

Everything is written to the output folder.

| File | Content |
|---|---|
| `runs.csv` | one row per run: `run_id`, `condition`, `replicate`, `controller`, `family`, `controller_seed`, factor levels `x_<factor>`, `is_baseline`, `in_distribution`, `varied_settings`, seeds, `status`, `failed`, the outcome class (`valid`, `objectives_met`, `outcome`), every metric of [experiment_metrics.md](experiment_metrics.md), `wall_s`, `cached`, `key`, `trajectory` |
| `summary.csv` | statistics per group (`summary.group_by`; default controller, family, condition) |
| `conditions.json` | every condition with its full scenario definition |
| `designs.json` | every controller design that was run: varied settings, complete settings, design record (gains, checks) |
| `spec.yaml` | the specification as executed |
| `provenance.json` | git commit (from `EXPORTED_COMMIT` when the tree is a copy without `.git`; `commit_source` says which), branch and dirty flag, SHA-256 of each family's control file and a hash of the complete settings of every design that ran, Python and package versions, platform, start and end time, counts (runs, simulated, cached, failed, duplicates), wall and worker time |
| `log.jsonl` | time-stamped events: start, progress, duplicate runs, failed runs, latency, end |
| `cache.jsonl` | the evaluator's cache; makes the experiment resumable |
| `latency.csv` | update latency per design (with `execution.latency`) |
| `trajectories/<run_id>.npz` | arrays of the retained runs (`results.ARRAYS`: time, true and measured state, command, applied thrust, external force, saturation flags), the controller's scalar per-update diagnostics (`diag/integral` for PID) and `stride` |
| `figures/` | the figures listed under `plots` |

`run_id` is `<condition>-r<replicate>-<controller>-<family>-s<controller seed>`. `key`
is the hash of the run's complete definition (controller, settings, scenario including
seeds, analysis); two rows with the same key are the same simulation.

Failure handling:

- A controller that cannot be built with the requested settings stops the experiment at
  validation, before any run.
- A run that raises an exception is recorded with `status: error: <type>: <message>`
  and the experiment continues. The record is cached; delete `cache.jsonl` (or the
  line) to try again.
- Non-finite runs and actuator-constraint violations are completed runs with
  `failed = True`.
- Failed runs stay in `runs.csv` and are counted in every summary.

## 4. Figures

`plots` entries are drawn by `viz_experiments.make_figures` from the dataset alone.

| `type` | Arguments | Shows |
|---|---|---|
| `sensitivity` | `x` factor, `y` metric, `band: quantile \| ci \| none` | mean curve per controller with a 5–95 % band or the 95 % interval of the mean; training envelope shaded |
| `success` | `x`, `rate` | fraction settled / bounded / recovered with Wilson intervals |
| `saturation` | `x` | fraction of the run at the upper limit and at zero thrust; fraction without braking or forward authority |
| `heatmap` | `x`, `y` factors, `z` metric | mean per cell; cells with only failed runs hatched |
| `success_map` | `x`, `y`, `rate` | success fraction per cell |
| `frequency_response` | `x` frequency factor, `group` amplitude factor | gain $G_d$ and phase against frequency, one curve per amplitude |
| `families` | `y` | mean per controller and family (bars) |
| `distribution` | `y` | box plots with the individual runs |
| `paired` | `y`, `a`, `b` | family `b` against family `a`, run by run |
| `tradeoff` | `x` (`latency_median_s`, `wall_s`), `y` | computational cost against performance, one point per design |
| `timeseries` | `condition`, `replicate`, `t_max` | error, thrust and external force of retained runs; intervals without braking authority shaded |

Common arguments: `where: {column: value}` (filter), `name` (file name), `log_x`,
`log_y`, `label`, `scale`. Families are separate panels and controllers keep their
colour, line style and marker, so no panel holds more than four curves. Figures are
written as PDF and PNG by default and as SVG on request, at IEEE column widths.

The notebook [`notebooks/explore_experiment.py`](../notebooks/explore_experiment.py)
(marimo, Plotly) loads a dataset for interactive inspection.

## 5. Templates for Phase 3

All templates use the nominal scenario (1 m step, −10 mN, 11 kg, 100 mN, 2 Hz updates)
as base and both design families. Each has a `reduced` section that was executed
(results in `results/experiments/<name>_reduced/`); the full versions were validated by
expansion only.

| # | File | Factors (full study) | Design | Conditions / runs |
|---|---|---|---|---|
| 1 | `01_family_comparison` | recorded held-out test set of Phase 2A | ensemble | 64 / 640 |
| 2 | `02_constant_force` | force −30 … 0 mN | sweep | 10 / 120 |
| 3 | `03_sinusoidal_disturbance` | amplitude 0 … 12 mN × frequency 0.002 … 0.5 Hz | grid | 48 / 480 |
| 4 | `04_pulse_recovery` | pulse force −50 … +50 mN × duration 2 … 30 s | grid | 24 / 240 |
| 5 | `05_position_noise` | position noise 0 … 5 % of 1 m, 10 replications | sweep | 8 / 640 |
| 6 | `06_velocity_noise` | velocity noise 0 … 12.5 % of 0.04 m/s, 10 replications | sweep | 7 / 560 |
| 7 | `07_joint_noise` | position × velocity noise × white / correlated, 5 replications | grid | 32 / 1280 |
| 8 | `08_mass_uncertainty` | true mass 0.7 … 1.3 of nominal | sweep | 9 / 108 |
| 9 | `09_thrust_uncertainty` | thrust limit 0.3 … 1.5, effectiveness 0.5 … 1.3 | sweep | 15 / 180 |
| 10 | `10_displacement_initial_condition` | displacement 0.1 … 8 m, initial velocity ±0.03 m/s | sweep | 11 / 132 |
| 11 | `11_combined_uncertainty` | seven factors sampled together beyond the training envelope | Sobol, 256 + anchor | 257 / 2570 |
| 12 | `12_long_duration` | recorded 6000 s regulation set | ensemble | 8 / 64 |
| 13 | `13_update_frequency` | update interval 0.1 … 2 s (all controllers) | sweep | 5 / 60 |
| 14 | `14_mpc_horizon_budget` | horizon 0.25 … 3 × tuned, iterations 2 … 100 | grid | 36 / 72 |
| 15 | `15_mppi_samples_budget` | samples 32 … 2048, iterations 0.25 … 2 × tuned, 5 seeds | grid | 28 / 280 |

All ranges are values in the files and can be changed there.

**In and out of distribution.** Templates whose factor was part of the Phase 2A
training ranges state that range under `analysis.envelope` (mass ±10 %, force −15 to
−5 mN, displacement 0.5 to 2 m, effectiveness 0.9 to 1.1, initial velocity ±0.01 m/s,
position noise up to 0.5 %, velocity noise up to 1.25 %). The column `in_distribution`
and the shaded band in the figures separate generalization inside that envelope from
robustness outside it. For the ensemble family, inside means "within the conditions it
was tuned for"; the nominal family was tuned at the single nominal point, so for it
every other level is outside its tuning condition. Sinusoidal and pulse disturbances,
thrust-limit changes, correlated noise and update-rate changes were never part of the
tuning of either family.

**Fixed and varied design parameters.**

- Studies 1–12: every controller setting is fixed at the family's value.
- Study 13 varies `update_interval_s` of all controllers. This requires a
  re-discretization and nothing else: PID uses the new interval in its difference
  equations, the LQR gain is recomputed from the same Bryson weights for the new
  zero-order-hold model, and the horizons of MPC and MPPI, fixed in seconds, span
  another number of steps. No gain or weight is searched again. The plant step stays
  0.05 s.
- Study 14 varies the MPC horizon and iteration budget; study 15 the MPPI sample count
  and iteration budget. Weights and all other settings are fixed.
- In all three, `designs.json` lists each design that was run with its design record.

## 6. Adding an experiment

1. Copy a template and change `name`, `overrides`, `factors` and `design`.
2. `--dry-run` to see the number of conditions and runs and to validate.
3. Add a `reduced` section and run it to check the dataset and figures.
4. Run the full study; add `--workers`.

A new disturbance or measurement model is a class in `disturbances.py` or
`measurements.py` plus its `type` in `from_config`; it is then addressable by paths
like any other. A new metric is added in `metrics.py` (with its unit in `UNITS`) and
appears in every dataset. A new figure type is a function in `viz_experiments.py` and
an entry in `draw`.

## 7. Limitations

- Datasets are CSV and JSON; Parquet is not written (no pandas or pyarrow dependency).
  `runner.read_csv` restores numbers and booleans.
- `wall_s` and latencies depend on the machine and its load; latencies are measured in
  the main process after the runs and are measured again when an experiment is resumed.
- The harmonic fit assumes a response at the forcing frequency; a response dominated by
  harmonics or by a slow transient is flagged by `h_fit_r2` and `h_amplitude_change`
  but not decomposed further.
- Stochastic forces are sampled once per plant step: a noise interval shorter than the
  plant step is sub-sampled. Temporally correlated noise needs a correlation time of at
  most 85 sampling intervals.
- Measurement instants are resolved to 1 ms for the noise index.
- Changing the noise models to time-indexed sequences changed the noise realizations
  relative to the Phase 2A code. Phase 2A numbers for noisy scenarios are reproduced
  exactly by the Phase 2A commit (`0d49b3f`) and only statistically by later code.
  Checked on the 64 held-out test scenarios for PID and LQR, both families (Phase 2A
  value → value with the new noise sequences): settled runs 61 → 61, 62 → 62, 61 → 61
  and 56 → 52 (ensemble LQR); median steady-state RMS error 2.55 → 2.58, 5.64 → 6.05,
  10.14 → 9.97 and 14.05 → 14.43 mm; median overshoot 19.3 → 19.1 %, 0.19 → 0.07 %,
  19.2 → 19.2 %, 0 → 0 %. The settled count of the ensemble LQR moves because its
  steady offset lies close to the 20 mm band, so a different noise realization decides
  several borderline runs. Counts of that kind are sensitive to the realization and
  should be read with their intervals.
- A cached error is not retried automatically.
- Of these 15 templates only the reduced versions have been executed. The Phase 3A
  studies were run in full from their own files in `config/experiments/phase3a/`, which
  supersede templates 2, 3, 4, 8, 9 and complement 12
  ([phase3a_methodology.md](phase3a_methodology.md)). The Phase 3B studies
  were run in full from `config/experiments/phase3b/`, which supersede templates 5 to 7,
  10 and 11 ([phase3b_methodology.md](phase3b_methodology.md)). The Phase 3C studies
  were run in full from `config/experiments/phase3c/`, which supersede the remaining
  templates (update rate, horizons, iteration and sample budgets;
  [phase3c_methodology.md](phase3c_methodology.md)). Timing in Phase 3C is measured by
  `experiments/phase3c_benchmark.py`, not by the per-dataset `latency.csv`.
