# Architecture

The repository contains one model: a 1D point mass with a one-directional thruster
([physical_model.md](physical_model.md)). The earlier attitude / reaction-wheel model
was removed; it is in the git history (commit `3242dbf` and before).

## Layout

```
cubesat_sim/
  thruster1d.py        plant: parameters, saturation, dynamics, RK4, exact ZOH model, analysis
  disturbances.py      external forces d(t, x, key); composable
  measurements.py      measurement models y = h(t, x, state, key)
  noise.py             time-indexed random sequences used by both
  controllers/
    base.py            Controller container, Reference, argument checks, random streams
    pid.py  lqr.py     classical controllers
    horizon.py         plan rollout and cost shared by MPC and MPPI
    mpc.py  mppi.py    receding-horizon controllers
    __init__.py        registry and build_controller()
  sim.py               multi-rate closed-loop simulation (jit-compiled scans)
  results.py           SimResult: arrays + metadata, save / load
  metrics.py           all performance metrics
  benchmarking.py      synthesis time, update latency, deadline compliance
  tuning.py            objectives (single scenario and ensemble), random-search primitives
  ensembles.py         scenario ensembles: seeded space-filling sampling, recorded definitions
  evaluation.py        cached, parallel evaluation of designs on scenario sets
  ensemble_tuning.py   staged search over ensembles
  experiments.py       declarative experiments: specification, validation, expansion
  runner.py            runs an experiment and writes its dataset
  stats.py             statistics of experiment datasets, outcome classes, nested aggregation
  analysis.py          closed-form and linear analysis (local modes, offsets, disturbance
                       response, maneuver references); used by no controller
  config.py            YAML scenarios and controller settings, validation
  viz.py               publication figures (matplotlib)
  viz_experiments.py   figures made from experiment datasets
  viz_interactive.py   Plotly figures for the notebooks
config/
  plant/               plant parameters
  scenarios/           one file per experiment condition
  control/             tuned controller settings: design families and rate configurations
  tuning/              objectives and search spaces
  ensembles/           ensemble specification and the recorded scenario sets
  evaluation/          which families and sets a comparison uses
  experiments/         experiment specifications (templates of the Phase 3 studies)
  experiments/phase3a/ the Phase 3A experiments as executed
experiments/           Phase 1: tune_controllers.py, nominal.py, investigate.py
                       Phase 2A: make_ensembles.py, tune_ensemble.py, evaluate_designs.py,
                       mppi_sampling_check.py
                       Phase 2B: run_experiment.py, plot_experiment.py
                       Phase 3A: phase3a_consistency.py, phase3a_audit.py,
                       phase3a_analysis.py
notebooks/             marimo notebooks (compare_controllers.py, view_run.py,
                       explore_experiment.py)
tests/                 pytest suite
docs/                  this documentation
results/               saved tuning records, nominal runs, figures, investigations
run_sim.py             run one controller on one scenario
```

## Data flow

```
scenario YAML ──load_scenario──► Scenario ──┬─ nominal plant, reference ─► build_controller ─► Controller
                                            │                                                    │
                                            ├─ true plant, disturbance, measurement, seeds       │
                                            ▼                                                    ▼
                                        simulate(scenario, controller) ──► SimResult ──► compute_metrics
                                                                              │              │
                                                                         save / load     tuning, tables, figures
```

## Nominal and true plant

`PlantParams(mass, F_max, effectiveness)` describes a plant. A scenario holds two:

- `nominal_plant` is what the controllers are built from. Only `mass` and `F_max` are
  passed on.
- `true_plant` is what is simulated. Its mass, thrust limit and thrust effectiveness
  $\eta$ may differ from the nominal values.

In the nominal scenario the two are equal. Plant uncertainty is expressed only through
`true_plant`: ensembles and experiments change its mass, thrust limit and effectiveness
(absolute values or multiples of the nominal ones) and can never address
`nominal_plant`. Tests change the true plant and check that the controller's design
record is unchanged.

## Controllers

```python
controller = build_controller(name, nominal_model, reference, controller_config, seed=seed)
u_cmd, next_state = controller(t, measured_state, state)
```

`build_controller` is the only construction path. It rejects unknown names and unknown
or invalid settings, and has no parameter through which a disturbance, a feedforward
force or the true plant could be supplied.

A `Controller` holds

| Field | Meaning |
|---|---|
| `update(spec, params, t, y, state) -> (u, state, diagnostics)` | pure, traceable JAX function |
| `spec` | static, hashable sizes (horizon steps, sample count, iteration budgets) |
| `params` | dictionary of arrays (gains, weights, nominal mass and limit, reference) |
| `init_state` | initial internal state (PID integral; MPC plan; MPPI plan and random key) |
| `interval_s` | update interval $T_c$ |
| `design` | JSON-serializable record of the synthesis (gains, checks, resolved settings) |
| `reset(seed)` | a copy with a fresh initial state for another seed |

The split between `spec` and `params` is what makes tuning fast: the compiled
simulation depends only on `update`, `spec` and array shapes, so candidates that differ
only in `params` reuse the same compiled code.

Controllers return an unrestricted force command. The plant alone applies the actuator
limits. Diagnostics are a dictionary of arrays with one entry per controller update
(e.g. MPC cost, gradient norm, iterations, status and plan).

## Simulation

`simulate(scenario, controller)` runs `sim.rollout`, two nested `jax.lax.scan` loops:

```
for each controller update k = 0 .. M-1:          (outer scan, every T_c = hold * dt)
    y = measurement(t, x)                          measurement stream
    u, controller_state, diag = update(...)        controller stream (inside its state)
    for each plant step i = 0 .. hold-1:           (inner scan, every dt)
        F_d = disturbance(t, x)                    disturbance stream
        F   = eta * clip(u, 0, F_max)
        x   = RK4 step of the true plant with F and F_d held over dt
```

- $T_c$ must be an integer multiple of `dt` and the duration an integer multiple of
  $T_c$; anything else is rejected. This holds for every controller, so a controller is
  never evaluated between its updates and never at the final time.
- State arrays have $N+1$ entries (including the initial and the final state); force
  arrays have $N$ entries (one per plant interval); controller arrays have $M$ entries
  (one per update). `SimResult` documents every array in `results.ARRAYS`.
- With piecewise-constant forces the RK4 step is exact for this plant, which the tests
  use to compare against closed-form solutions.
- The applied force is recomputed by the plant from the stored command; the result
  stores the command, the duty cycle, the applied force and the external force
  separately.

**Random streams.** `seeds: {controller, measurement, disturbance}` give three
independent keys, `fold_in(key(seed), stream_id)`. MPPI draws from the controller
stream; the simulator hands the root keys of the other two to the measurement and
disturbance models. Changing one seed leaves the other two sequences unchanged (tested).

**Timing.** `simulate` reports compile-plus-run time and, on request, the time of a
second, already compiled run. Per-update latencies are measured separately by
`benchmarking.benchmark_controller`, which calls the compiled update on states recorded
from a closed-loop run.

## Disturbances and measurements

A disturbance is a JAX pytree called as `d(t, x, key) -> force`, built from the
`disturbance.components` list of the scenario and acting on the true plant only:

| `type` | Force |
|---|---|
| `constant` | `force_N` |
| `step` | `force_N` for $t \ge$ `t_start_s` |
| `pulse` | `force_N` for `t_start_s` $\le t <$ `t_start_s + duration_s` |
| `piecewise` | sum of segments `{t_start_s, t_end_s, force_N}` |
| `sinusoid` | `amplitude_N` $\sin(2\pi\,$`frequency_hz`$\,t +$ `phase_rad`$)$ |
| `multisine` | sum of sinusoids (`amplitudes_N`, `frequencies_hz`, `phases_rad`) |
| `gaussian_noise` | independent $N(0,$ `std_N`$^2)$ samples, one per `interval_s`, held |
| `correlated_noise` | stationary Gauss–Markov force: `std_N`, `correlation_time_s`, sampled every `interval_s` |

Components add up; the primary periodic disturbance $F_{d0} + A\sin(2\pi f t + \varphi)$
is a constant plus a sinusoid. Periodic and stochastic components accept `t_start_s`
and `duration_s`, so they can act from the start or be introduced during regulation;
the phase always refers to the simulation time. Stochastic components need an explicit
sampling interval. The force history is stored in every result (`F_dist`), and the
metrics report the time during which it leaves no braking or no forward authority.

A measurement model maps the true state to the measured state,
$\hat p = p + b_p + \eta_p$, $\hat v = v + b_v + \eta_v$: `identity`, or
`gaussian_noise` with standard deviations, constant biases, a correlation coefficient
between the two channels and, optionally, a correlation time (`correlation_time_s`,
`interval_s`). Levels are absolute or a percentage of a fixed scale stated next to it
(`position_std_percent` with `position_scale_m`); see
[experiment_metrics.md](experiment_metrics.md). A model with its own dynamics (delay,
filter, quantization) is a new class with a carried state; `tests/test_sim.py` has an
example.

**Time-indexed noise** (`noise.py`). A stochastic model carries no state: the sample
used at time $t$ is drawn from a key derived from the stream's root key and the index
$\lfloor t/\Delta\rfloor$ of its sampling interval. Temporally correlated noise is a
normalized moving average of that white sequence (unit variance, autocorrelation
$\rho^{|k|}$ up to a truncation below $e^{-6}$). A realization therefore depends only
on the seed and on time:

- two controllers, two design families or two update rates on the same scenario
  receive the same measurement perturbation at the same instant (common random
  numbers; shared noise for multi-rate comparisons);
- a stochastic force is the same sequence for every plant step that divides its
  sampling interval.

## Scenarios

A scenario file fixes everything about one experiment condition:

```yaml
nominal_plant: config/plant/cubesat_6u.yaml
true_plant: {mass_kg: 12.1, F_max_N: 0.1, effectiveness: 0.9}     # file or inline
initial_state: {position_m: 0.0, velocity_m_s: 0.0}
reference: {position_m: 1.0, velocity_m_s: 0.0}
simulation: {dt_s: 0.05, duration_s: 300.0}
disturbance: {components: [{type: constant, force_N: -0.01}]}
measurement: {type: gaussian_noise, position_std_m: 0.001, velocity_std_m_s: 0.0001}
seeds: {controller: 0, measurement: 1, disturbance: 2}
controllers: config/control/matched.yaml       # tuned, fixed designs
metrics: {position_tolerance_m: 0.02, ...}
output: {dir: results/<name>}
```

Unknown keys and invalid values are errors. A robustness experiment is a new scenario
file (or a `dataclasses.replace` of a loaded `Scenario`) that changes the true plant,
disturbance, measurement or seeds and keeps the `controllers` file, so the tuned designs
are reused without retuning.

## Results, metrics, tuning

- `SimResult.save(dir)` writes `run.npz` (arrays and diagnostics) and `meta.json`
  (scenario, both plants, controller settings and design record, seeds, metric
  settings, timing). `load_result(dir)` restores it.
- `metrics.compute_metrics` is the only place metrics are computed; tuning, tables,
  figures and tests all call it. Definitions are in
  [nominal_results.md](nominal_results.md).
- `tuning.tune` evaluates candidates on a scenario with one objective for all
  controllers ([tuning_methodology.md](tuning_methodology.md)) and
  `experiments/tune_controllers.py` writes the selected settings to `config/control/`.

## Ensembles and batch evaluation (Phase 2A)

These components are independent of the tuner and are meant to be reused by later
experiments.

```
ensemble spec ──make_ensembles──► recorded sets (YAML: one row per scenario, with seeds)
                                        │ ensembles.scenario_definitions
                                        ▼
                         scenario definitions (plain mappings, scenario-file format)
                                        │
   Request(controller, settings, definitions, controller seed) ──► Evaluator.evaluate
                                        │        (cache, worker processes, optional batching)
                                        ▼
                         per-run metrics ──► tuning.scenario_objective, tuning.aggregate
                                        │
              ensemble_tuning.tune_ensemble (search)   experiments/evaluate_designs.py (comparison)
```

- **`ensembles.py`** samples operating points (Sobol or Latin hypercube, seeded) and
  turns each into an ordinary scenario mapping: true plant, constant force, reference,
  initial velocity, measurement noise and recorded environment seeds. The nominal plant
  is copied from the base scenario and never varied. `check_separate` verifies that sets
  share no seed, id, operating point or noise seed.
- **`evaluation.py`** runs designs on scenario definitions. A run is identified by plain
  data (controller name, settings, scenario definition, controller seed), which is also
  its cache key and what is sent to a worker process. Inside a worker the run uses the
  ordinary path: `scenario_from_dict`, `build_controller`, `simulate` (or
  `simulate_batch`), `result_metrics`. The evaluator returns metrics only; objectives are
  applied afterwards.
- **`sim.simulate_batch`** stacks runs of equal structure and simulates them with
  `jax.vmap` over the same `rollout` as `simulate`. Values may differ freely (plant,
  force, noise, reference, initial state, gains, seeds). Runs of different structure
  are grouped automatically.
- **Random numbers.** Environment seeds belong to the scenario and are recorded in the
  set; the controller seed belongs to the evaluation request. The same scenario
  therefore has the same noise for every controller, and MPPI sampling is varied
  independently of it.
- **`tuning.py`** holds the per-run objective with scenario-relative scales
  (`scenario_scales`, `scenario_objective`), the long-duration score
  (`regulation_terms`) and the mean–CVaR aggregate. **`ensemble_tuning.py`** is only the
  search logic on top of these ([ensemble_tuning.md](ensemble_tuning.md)).
- **Design families** are control files. Nothing in the simulator or the factory knows
  which family a design belongs to.

## Experiments (Phase 2B)

```
experiment YAML ──load_spec──► specification ──expand──► conditions (scenario definitions,
                                    │                      controller changes, flags)
                                    │ check_designs: every controller design is built once
                                    ▼
                    requests(spec, conditions) ──► evaluation.Request list + run table
                                    │
                                    ▼
                           Evaluator.evaluate  (the same cache, workers and batching
                                    │           as the ensemble tuning)
                                    ▼
          runs.csv, summary.csv, conditions.json, designs.json, provenance.json,
          log.jsonl, trajectories/      ──load_dataset──►  stats.py, viz_experiments.py,
                                                           notebooks/explore_experiment.py
```

- **`experiments.py`** turns a specification into conditions. A condition is a scenario
  definition (the base scenario with dotted-path changes) plus the controller settings
  it intentionally varies. Generators: grid, one-factor sweep, explicit list, random,
  Latin hypercube, Sobol, recorded ensemble sets, and crosses of these. It contains no
  simulation code.
- **`evaluation.py`** is shared with the ensemble tuning. For experiments it gained
  per-run analysis (harmonic fit, recovery after events), trajectory files, exception
  capture, and cache writes after every job. A run without analysis has the cache key
  it had in Phase 2A.
- **`runner.py`** writes the dataset and its provenance and is the only place that
  knows the file layout.
- **`stats.py`** and **`viz_experiments.py`** work on run rows and never simulate.

Phase 3A added, without changing any controller or the simulator: the outcome classes
(`stats.classify`), the two-level aggregation over controller seeds and environments
(`stats.aggregate_replications`, `risk_levels`, `cluster_bootstrap`), more recovery and
harmonic-window metrics, thinned trajectory files with the controllers' scalar
diagnostics, one-condition baselines in grids (`inactive`), and hashes of the control
files and designs in the provenance. `analysis.py` holds the linear analysis; it is
imported only by the analysis script and the tests. The methodology that fixes how these
are used is [phase3a_methodology.md](phase3a_methodology.md).

The complete schema, the dataset and the templates are described in
[experiments.md](experiments.md); metrics and statistics in
[experiment_metrics.md](experiment_metrics.md).

## Figures

`viz.py` contains only functions of results and metric tables; nothing in it is specific
to the nominal experiment. Time-series functions (`plot_response`, `plot_actuation`,
`plot_steady_state`), `plot_metrics`, `plot_computation`, and generic functions for the
later experiments (`plot_heatmap`, `plot_sensitivity`, `plot_tradeoff`,
`plot_distribution`). `viz.STYLE` fixes one colour, line style and marker per
controller for every figure; `viz.save` writes PDF, SVG and PNG at IEEE single- or
double-column width.

## What was kept from the earlier code

RK4 stepping, pure functional controllers with explicit state, jit-compiled scan
simulation, the shared horizon rollout, the Optax L-BFGS shooting MPC with bounded
parameterization and warm start, the annealed median-normalized MPPI, YAML
configuration with validation, and `.npz` + JSON result files. The MPC and MPPI
algorithms were ported, not rewritten; their plant, cost and state were replaced by the
1D versions.
