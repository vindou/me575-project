# Methodology of the corrected experiments (Recovery 3A, 3B, 3C)

This document fixes how the eight frozen controller designs of the integrated model are
compared. It was written before the experiments were run. It mirrors the methodology of
the translational-only study (`docs/phase3a_methodology.md`,
`docs/phase3b_methodology.md`, `docs/phase3c_methodology.md`) with a reduced,
representative set of experiments.

All verification in this project is numerical simulation. Nothing here is a hardware
test, and no result is a statement about flight readiness.

## 1. What is compared

- **Plant:** the integrated model of `docs/integrated_model.md`.
- **Designs:** PID, LQR (feedback-linearization attitude law), MPC and MPPI, each in two
  families: *nominal* (tuned on the nominal combined maneuver) and *ensemble* (tuned on
  a 16-scenario training ensemble). Eight designs, frozen in
  `config/integrated/control/` with hashes in `frozen.json`
  (`docs/integrated_tuning.md`). No experiment retunes anything.
- **Information:** every controller receives the measured state and the reference only.
  The external force and torque, the true plant parameters and the noise levels are
  never given to a controller.
- **Rate:** every controller updates at 2 Hz unless the update interval is the factor.

## 2. Rules

1. One factor is varied at a time around the nominal combined maneuver unless the
   experiment says otherwise. The other settings stay at the base scenario.
2. All designs see the same scenarios and the same noise realizations (common random
   numbers). Noise experiments use three realizations per condition.
3. MPPI is stochastic. It is run with two controller seeds per condition (three in its
   own sensitivity experiments). Tables give the median over seeds and realizations, and
   the outcome of a design in a condition is the **worst** outcome among its runs.
4. Every run is classified by nested outcomes (`cubesat_sim/stats.py` with the
   objectives of `cubesat_sim/integrated/objective.py`):
   invalid → valid but not bounded → bounded → settled → objectives met.
   "Settled" needs both the attitude band and the translation band
   (`docs/requirements.md`, R6 and R7). "Objectives met" also needs R4 and R8 to R13.
5. Unsuccessful outcomes are data. Runs that do not settle, break a soft limit or
   diverge stay in the tables, and a missing settling time is shown as missing, not as
   zero.
6. Conditions outside the tuning ranges are marked (gray band in the figures). Results
   there are extrapolation and are labelled so.
7. Timing is measured on one host, one process, one controller at a time. Timings are
   wall-clock measurements of that host. They are not real-time guarantees and are not
   compared with timings from any other host, including the translational-only study.

## 3. Experiments

Definitions: `config/integrated/experiments/`. Datasets: `results/integrated/phase3*/`.

### Recovery 3A: nominal behaviour, disturbances, plant variations

| Experiment | Varied | Levels | Duration |
|---|---|---|---|
| A0 nominal combined | – (20° slew and 1 m step) | 300 s and 600 s | |
| A0 nominal attitude | – (20° slew, position hold) | 300 s and 600 s | |
| A0 nominal translation | – (1 m step, aligned start) | 300 s and 600 s | |
| A0 off-axis | – (positioning axis 45° from the initial thrust direction) | 600 s and 1200 s | |
| A1 force | constant axial force | −40 to 0 mN (8 levels) | 400 s |
| A2 torque | constant body torque about [1, 1, 1] | 0 to 50 µN·m (7 levels) | 600 s |
| A3 force and torque | both | 3 × 3 grid | 400 s |
| A4 sinusoidal torque | frequency of a 5 µN·m torque | 0.003 to 0.3 Hz | 400 s |
| D plant | true mass, inertia scale, principal-axis rotation, thrust effectiveness, wheel effectiveness, thrust-line offset | one at a time, 31 conditions | 400 s |
| F long duration | constant torque 0, 2, 10 µN·m | 3 | 3000 s |

The second duration of the A0 cases separates a slow design from one that never settles.

The 0 mN level of A1 removes the only means of braking available at the fixed attitude
reference. The largest torques of A2 and F
fill the wheels within the run: with no momentum-unloading actuator in the model, loss
of attitude control at that point is the expected physical outcome, not a controller
defect. The thrust-line offset in D creates a torque proportional to the thrust that no
controller knows about.

### Recovery 3B: measurement noise, generalization, combined uncertainty

| Experiment | Varied | Levels |
|---|---|---|
| G sensor noise | attitude, rate, position, velocity noise, one at a time | 23 conditions × 3 realizations |
| H combined noise | all four together, 0 to 4 × the tuning maximum | 5 × 3 realizations |
| J generalization | initial attitude error (0 to 150°), displacement (0.1 to 4 m), initial rate, initial wheel momentum | 20 conditions, 600 s |
| L test ensemble | held-out ensemble: plant, loads, maneuver and noise together | 32 scenarios, 400 s |
| L2 regulation test | held-out long ensemble | 4 scenarios, 3000 s |

The test ensembles were generated with their own seeds before tuning and were never read
by a search.

### Recovery 3C: computation

| Experiment | Varied | Designs |
|---|---|---|
| Benchmark | – (latency of every design on one host; variants of horizon, iterations, samples) | all |
| O update interval | 0.1 to 5 s, nominal and noisy scenario | all |
| P MPC horizon | 5 to 60 s | MPC |
| Q MPC iterations | 1 to 50 per update | MPC |
| R MPPI samples | 32 to 1024 | MPPI |
| S MPPI rounds | 1 to 16 per update | MPPI |
| T MPPI horizon | 5 to 40 s | MPPI |

In O nothing is retuned: the integrals of the PID use the new interval, the axial LQR
gain is synthesized again from the same weights for the new hold interval, the attitude
gains of PID and LQR are unchanged, and the horizons of MPC and MPPI keep their length
in seconds.

## 4. What was reduced, and what was left out

Compared with the translational-only study this set has fewer levels per factor, fewer
noise realizations (3 instead of 5 or more), two MPPI seeds instead of five, and no
separate pulse, multi-rate or temperature experiments. Left out entirely: correlated
noise, sensor bias sweeps, wheel failures, thrust misalignment in angle, time-varying
references. These are listed as limitations in `docs/project_reference.md`.

## 5. Checks before results are used

`experiments/integrated_audit.py` verifies for every dataset: all planned runs present
and unique, no failed or non-finite run unaccounted for, actuator limits and unit
quaternion respected in every run, angular momentum conserved in the experiments without
external torque, the frozen design hashes unchanged and the control files identical to
the search reports. Its output is `results/integrated/audit.md`.

## 6. Corrections after this document was written

- **Audit.** An earlier version of Section 5 said the audit also compares the numbers in
  the documents with the datasets. It does not. The tables of `docs/recovery_results.md`
  are copied from the generated tables in `results/integrated/report/tables/`.

- **O update interval.** The planned largest level was 4 s. The frozen MPC designs have
  a 10 s horizon, and a horizon must be a whole number (at least 2) of update intervals,
  so 4 s cannot be run. The level was changed to 5 s before any run of this experiment.
- **Order of execution.** The PID, LQR and MPC runs of the experiments were started
  after those six designs were final and while the second MPPI search round was still
  running. The MPPI runs were added after the MPPI designs were frozen. The selection
  rule of every design is mechanical (`experiments/freeze_designs.py`) and was written
  before any experiment was run; no experiment result was used by any search.
