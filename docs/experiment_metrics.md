# Experiment metrics and statistics

This document defines every quantity an experiment dataset holds and how the
statistics of a group of runs are computed. The code is in
[`cubesat_sim/metrics.py`](../cubesat_sim/metrics.py) and
[`cubesat_sim/stats.py`](../cubesat_sim/stats.py); every definition below is checked
against synthetic data with a known answer in
[`tests/test_experiment_metrics.py`](../tests/test_experiment_metrics.py).

## 1. Conventions

- All metrics use the **true** state and the **applied** thrust. The measured state is
  used only by the controller.
- A run has plant step $\Delta t$, $N$ steps and duration $T = N\Delta t$. State samples
  $p_k, v_k$ exist at $t_k = k\Delta t$, $k = 0..N$. Forces are constant over a plant
  interval $[t_k, t_{k+1})$, $k = 0..N-1$.
- Tracking error $e_k = p_\text{ref} - p_k$; step $= p_\text{ref} - p_0$.
- The **steady window** is $t \ge T - T_w$ with $T_w$ = `steady_window_s` (60 s in the
  base scenario). The **settling band** is $|e| \le$ `position_tolerance_m` (20 mm) and
  $|v - v_\text{ref}| \le$ `velocity_tolerance_m_s` (2 mm/s). These are settings of the
  scenario, identical for all controllers, and do not scale with the displacement.
- $F_\text{cap} = \eta F_\text{max}$ is the largest thrust the true plant can apply.

## 2. Metrics of one run

### Tracking

| Column | Definition |
|---|---|
| `final_position_error_m` | $e_N$ |
| `mean_error_m`, `rms_error_m` | mean and RMS of $e_k$ over the whole run |
| `iae_m_s`, `ise_m2_s` | $\int_0^T \lvert e\rvert\,dt$, $\int_0^T e^2\,dt$ (trapezoid) |
| `peak_abs_error_m` | $\max_k \lvert e_k\rvert$ |
| `rise_time_s` | time between the first crossings of 10 % and 90 % of the step |
| `overshoot_m`, `overshoot_fraction` | $\max(0, \max_k \operatorname{sign}(\text{step})(p_k - p_\text{ref}))$, and divided by $\lvert\text{step}\rvert$ |
| `settling_time_s` | earliest $t_s$ after which the state stays in the settling band; defined only if the band is held for at least `settle_hold_s` (10 s) before the run ends |
| `settled` | whether `settling_time_s` is defined |
| `peak_speed_m_s` | $\max_k \lvert v_k\rvert$ |

### Steady state

| Column | Definition |
|---|---|
| `ss_mean_error_m` | steady-state bias: mean of $e$ over the steady window |
| `ss_rms_error_m` | $\sqrt{\operatorname{mean}(e^2)}$ over the steady window (bias and fluctuation together) |
| `ss_max_abs_error_m` | $\max \lvert e\rvert$ over the steady window |
| `ss_rms_velocity_m_s` | RMS of $v - v_\text{ref}$ over the steady window |
| `ss_drift_m_s` | residual drift: least-squares slope of $e$ over the steady window, $\sum (t_k - \bar t)\,e_k / \sum (t_k - \bar t)^2$ |
| `w<i>_mean_error_m`, `w<i>_rms_error_m`, `w<i>_max_abs_error_m`, `w<i>_rms_velocity_m_s` | the same quantities over the $i$-th window $[t_a, t_b]$ listed under `analysis.windows` (used to compare early and late accuracy in long runs) |

The fluctuation about the bias is $\sqrt{\texttt{ss\_rms\_error}^2 -
\texttt{ss\_mean\_error}^2}$.

### Actuation

| Column | Definition |
|---|---|
| `impulse_N_s` | $\sum_k F_k\,\Delta t$ (exact for piecewise-constant thrust). Thrust impulse, not propellant mass |
| `control_energy_N2_s` | $\sum_k F_k^2\,\Delta t$ |
| `control_variation_N` | $\sum_{k \ge 1} \lvert F_k - F_{k-1}\rvert$ |
| `thrust_mean_N`, `thrust_std_N`, `thrust_max_N` | statistics of the applied thrust over the intervals |
| `time_sat_upper_s`, `sat_upper_fraction` | time (and fraction of $T$) with command $u \ge F_\text{max}$ of the true plant |
| `time_sat_lower_s`, `sat_lower_fraction` | time (and fraction of $T$) with command $u \le 0$ |
| `constraints_ok` | $0 \le F_k \le F_\text{cap}$ in every interval |

### Bias, fluctuation and time in tolerance (Phase 3B)

Over the steady window (`ss_`) and over any analysis window (`w<i>_`):

| Column | Definition |
|---|---|
| `ss_mean_error_m`, `w0_mean_error_m` | mean of $e$: the tracking bias |
| `ss_std_error_m`, `w0_std_error_m` | standard deviation of $e$: the fluctuation about the bias |
| `ss_rms_error_m`, `w0_rms_error_m` | $\text{rms}^2 = \text{mean}^2 + \text{std}^2$ |
| `ss_in_band_fraction`, `w0_in_band_fraction` | fraction of the samples with $\lvert e\rvert$ and $\lvert v\rvert$ inside the settling tolerances |

The settling flag requires the band to be held without exception; the in-band fraction
says how much of the time it is held.

### Thrust sequence in a window (Phase 3B)

From the plant intervals that start in the window; sequence statistics use one value per
controller update.

| Column | Definition |
|---|---|
| `w0_thrust_mean_N`, `w0_thrust_std_N` | mean of the applied thrust and RMS fluctuation about it |
| `w0_command_std_N` | the same fluctuation of the unclipped command |
| `w0_thrust_variation_N_per_s` | $\sum_j \lvert F_j - F_{j-1}\rvert$ divided by the window length |
| `w0_control_energy_N2_s` | $\sum F^2 \Delta t$ |
| `w0_sat_lower_fraction`, `w0_sat_upper_fraction` | fraction of the time with the command $\le 0$, $\ge F_{\max}$ |
| `w0_thrust_lag1_autocorrelation` | $\sum x_j x_{j+1} / \sum x_j^2$, $x_j = F_j - \bar F$; $-1$ for a period-two alternation |
| `w0_thrust_nyquist_fraction` | share of the periodogram power of $x_j$ at or above 0.9 of the controller's Nyquist frequency; 0.1 for a white sequence |

An alternating or noisy thrust sequence is a description of the actuator activity, not
a stability statement.

### Braking onset (Phase 3B)

`peak_forward_speed_m_s` is the largest velocity towards the reference,
`time_at_peak_forward_speed_s` its time and `error_at_peak_forward_speed_m` the distance
left to the reference there. The net force changes sign at this instant.

### Loss of actuator authority

The thruster pushes in one direction only. The mass is decelerated by the external
force alone, and accelerated forward only if the thrust exceeds the opposing force.
For every plant interval the recorded external force $F_{d,k}$ is classified:

| Column | Definition |
|---|---|
| `time_no_braking_s` | $\Delta t \cdot \#\{k : F_{d,k} \ge 0\}$: nothing decelerates the mass |
| `time_no_forward_s` | $\Delta t \cdot \#\{k : F_{d,k} \le -F_\text{cap}\}$: full thrust cannot accelerate it forward |

Both are properties of the scenario, not of the controller, and are reported so that a
loss of tracking in those intervals is not misread as a controller defect.

### Validity and boundedness

| Column | Definition |
|---|---|
| `finite` | every state and force sample is finite |
| `status` | `ok`, `rejected: …` (the controller could not be built) or `error: …` (the run raised an exception) |
| `failed` | `status` is not `ok`, or not `finite`, or not `constraints_ok` |
| `bounded` | finite, $\max_k\lvert e_k\rvert \le$ `bound_error_m` (10 m) over the run and $\max\lvert e\rvert \le$ `bound_final_error_m` (0.1 m) over the steady window |

`bounded` is an **empirical flag for the simulated time only**. It says that the error
stayed below two fixed thresholds during this run. It is not a stability statement and
says nothing about longer horizons or other initial conditions.

### Disturbance events

For an event at time $t_e$ (the onset or the end of a pulse or step, or a time given
explicitly under `analysis.events`), with $\bar e_\text{pre}$ and $\bar v_\text{pre}$ the
mean error and velocity over the 10 s before the event (for the end of a pulse: the 10 s
before the pulse's onset, so that both events refer to the same operating point):

| Column | Definition |
|---|---|
| `ev_<name>_error_before_m` | $\bar e_\text{pre}$: the pre-disturbance tracking bias |
| `ev_<name>_peak_velocity_deviation_m_s` | $\max_{t_k \ge t_e} \lvert v_k - \bar v_\text{pre}\rvert$ |
| `ev_<name>_return_time_s`, `ev_<name>_returned` | as the recovery time, with the band centred on the pre-disturbance operating point: $\lvert e - \bar e_\text{pre}\rvert \le$ position tolerance |
| `ev_<name>_rms_error_after_m` | RMS of $e$ over $t \ge t_e$ |
| `ev_<name>_residual_offset_m` | (mean of $e$ over the steady window) $- \bar e_\text{pre}$ |
| `ev_<name>_time_sat_upper_after_s`, `..._time_sat_lower_after_s` | saturation time after the event |
| `ev_<name>_control_energy_after_N2_s`, `..._control_variation_after_N` | $\sum F^2 \Delta t$ and $\sum\lvert\Delta F\rvert$ of the applied thrust after the event |
| `ev_<name>_peak_deviation_m` | $\max_{t_k \ge t_e} \lvert e_k - \bar e_\text{pre}\rvert$ |
| `ev_<name>_peak_abs_error_after_m` | $\max_{t_k \ge t_e} \lvert e_k\rvert$ |
| `ev_<name>_recovery_time_s` | $t_r - t_e$, where $t_r$ is the first sample after the last sample outside the settling band; defined only if the band is then held for `settle_hold_s` until the end of the run; 0 if the band is never left |
| `ev_<name>_recovered` | whether the recovery time is defined |

Recovery to the commanded reference and return to the pre-disturbance operating point
are different quantities. A controller with a steady offset outside the settling band
never "recovers" although it returns exactly to where it was; one whose offset is inside
the band can recover without returning.

### Response to a sinusoidal disturbance

With the force $F_d(t) = F_{d0} + A_d \sin(2\pi f t + \varphi_d)$, the error is fitted
by linear least squares over a window $W$:

$$e(t) \approx b + a_s \sin(2\pi f t) + a_c \cos(2\pi f t), \qquad t \in W .$$

$$A_e = \sqrt{a_s^2 + a_c^2}, \qquad \varphi_e = \operatorname{atan2}(a_c, a_s)
\quad\Rightarrow\quad e(t) \approx b + A_e \sin(2\pi f t + \varphi_e).$$

| Column | Definition |
|---|---|
| `h_error_amplitude_m` | $A_e$ |
| `h_gain_m_per_N` | $G_d = A_e / A_d$. Empty when $A_d = 0$; the amplitude $A_e$ is still reported |
| `h_phase_lag_rad` | $\varphi_e - \varphi_d$ wrapped to $(-\pi, \pi]$: the phase of the error relative to the force. A negative value means the error lags the force |
| `h_error_bias_m` | $b$ |
| `h_fit_r2` | $1 - \operatorname{var}(\text{residual})/\operatorname{var}(e)$ over $W$ |
| `h_fit_residual_rms_m` | RMS of the residual (harmonics, noise, transient) |
| `h_amplitude_change` | $\lvert A_e^{(2)} - A_e^{(1)}\rvert / A_e$ between the two halves of $W$; large values mean the response is not yet periodic |
| `h_window_start_s`, `h_window_end_s`, `h_window_periods` | the window used |
| `h_error_rms_m` | RMS of $e$ over $W$ (bias and all harmonics) |
| `h_sat_upper_fraction`, `h_sat_lower_fraction` | fraction of $W$ with the command at or above the limit, at or below zero |
| `h_no_braking_fraction` | fraction of $W$ with $F_d \ge 0$ |

**Window.** $W$ ends at the end of the run and spans a whole number of periods:
`periods` of them if they fit after `transient_s`, otherwise as many whole periods as
fit. If not even one period fits, all results are empty. Over a whole number of periods
the constant, the fundamental and its harmonics are mutually orthogonal (up to the
sampling), so a bias or a second harmonic does not leak into $A_e$.

**Sign convention.** $e = p_\text{ref} - p$. A positive external force pushes the mass
forward and makes $e$ negative, so at low frequency the error is near $\pm 180°$ out of
phase with the force for a plant without feedback; the reported phase includes this
sign.

**Interpretation.** The closed loop is not linear: the thrust is one-sided and
saturates, MPC and MPPI are nonlinear feedback laws, and the available braking depends
on the force itself. $G_d$ therefore depends on the amplitude as well as on the
frequency, and the response contains harmonics. $G_d$ is an **empirical describing
quantity of the fundamental at one amplitude**; it must not be read as a transfer
function, and results at one amplitude do not predict another. `h_fit_r2` and
`h_fit_residual_rms_m` show how much of the error the fundamental explains.

### Computation

| Column or file | Definition |
|---|---|
| `wall_s` | wall time of the run's simulation in its worker (shared equally among the runs of a batch); depends on the machine and its load |
| `controller_evaluations` | number of controller updates |
| `latency.csv` | per design: latency of single compiled controller updates along the closed loop (median, mean, 95th and 99th percentile, maximum), the first call including compilation, the fraction of updates faster than the update interval, and the ratio of the latency to the interval. Measured one design at a time in the main process |

Latencies are measurements on the machine that ran the experiment. They are not
reproducible bit for bit and must be compared only within one dataset.

### Optimizer and timing metrics (Phase 3C)

Optimizer summary of a run (`metrics.optimizer_metrics`; empty for PID and LQR):

| Column | Definition |
|---|---|
| `opt_iterations_mean`, `_max`, `_first` | L-BFGS iterations executed per update, and in the first, cold-started update (MPC) |
| `opt_cost_mean`, `opt_cost_ss_mean` | plan cost after the update, over the run and over the steady window |
| `opt_cost_decrease_mean` | mean relative decrease of the plan cost from the warm start within one update |
| `opt_cost_increase_fraction` | share of updates whose final cost is above the warm-start cost |
| `opt_grad_norm_median`, `_ss_median` | largest gradient component at the last gradient evaluation (MPC) |
| `opt_nonfinite_fraction` | share of updates that fell back to the warm-start plan because the result was not finite (MPC) |
| `opt_ess_mean`, `_ss_mean`, `_min` | effective sample size $1/\sum w^2$ of the last sampling round (MPPI) |

Computed in the Phase 3C analysis from stored trajectories, not stored in `runs.csv`:
the **optimality gap** (plan cost − exact optimum) / exact optimum, with the exact
optimum from `mpc.reference_solution`; the **structural offset**
`analysis.receding_horizon_offset`, the steady error of a loop that applies the exact
optimum at every update; the **alternation** flag (lag-one autocorrelation of the command
below −0.5 with a command standard deviation above 10⁻⁵ N) and the post-hoc **sustained
oscillation** flag (command standard deviation over 450 to 600 s above 10⁻⁵ N and at
least half of that over 300 to 450 s).

Timing statistics of `experiments/phase3c_benchmark.py` (`cubesat_sim/benchmarking.py`):
synthesis, compile and cold-update time; warm latency per update (mean, median, standard
deviation, 95th and 99th percentile, maximum), overall and by loop phase; utilization
$U = t_\text{eval}/T_c$ (median, 95th, 99th percentile, maximum) and the share of updates
with $U > 1$; runtime of the whole compiled simulation. They are samples from one host
and one session, stored with the environment they were taken in; a percentile is a
description of the sample and not a bound.

### Change relative to the baseline

If the design has a baseline condition, every run gets, for each summary metric $m$,

$$m^\Delta = m - m_\text{base}, \qquad m^\text{ratio} = m / m_\text{base},$$

(columns `<metric>__delta`, `<metric>__ratio`), where the baseline run is the one of the
baseline condition with the same controller, family, replicate and controller seed.
Because that run has the same noise realization, the difference is a paired one. The
value is empty if either run failed or the metric is undefined.

## 3. Statistics of a group of runs

A group is a set of runs with the same values of the grouping columns (by default
controller, family and condition, so the group members are the replications and
controller seeds).

### Failures are counted, never dropped

Every summary row reports

- `n_runs`, `n_failed`, `failure_rate` $= n_\text{failed}/n_\text{runs}$;
- per metric `__n` (values that entered the statistic) and `__n_undefined` (runs that
  completed but have no value, e.g. the settling time of a run that did not settle).

Moments and quantiles of a metric are computed over the completed runs with a defined
value. They are therefore **conditional** statistics; a mean settling time over 3 of 10
runs must be read together with the settling rate. Rates use all runs in the
denominator.

### Estimators

For values $x_1..x_n$ of a metric in a group:

| Statistic | Definition |
|---|---|
| `mean`, `std` | sample mean $\bar x$; sample standard deviation $s$ with $n-1$ |
| `ci_low`, `ci_high` | Student-$t$ 95 % interval of the mean, $\bar x \pm t_{0.975,\,n-1}\, s/\sqrt n$ |
| `q05`, `q25`, `q50`, `q75`, `q95` | empirical quantiles (linear interpolation) |
| `min`, `max` | extremes; `max` is the worst case for a lower-is-better metric |
| `cvar` | tail risk: mean of the largest $\lceil 0.2\,n\rceil$ values (the same definition as the Phase 2A objective) |
| `<rate>__rate` | $k/n_\text{runs}$ for a boolean metric (`settled`, `bounded`), $k$ counting completed runs with the flag true; failed runs count as false |
| `<rate>__ci_low`, `__ci_high` | Wilson score 95 % interval of the rate |

`stats.bootstrap_interval` gives a seeded percentile-bootstrap interval for any other
statistic (e.g. a median).

### Paired comparisons

`stats.paired_differences(rows, metric, factor, a, b, pair_by)` forms
$d_i = m_i(b) - m_i(a)$ for the pairs of runs that agree in every column of `pair_by`
(for two families: condition, replicate, controller, controller seed) and reports the
number of complete pairs, the number of incomplete ones (a failed run or an undefined
value on either side, reported and not used), the statistics of $d$ above including the
$t$ interval of the mean difference, the fraction of pairs with $d < 0$, and the
two-sided sign-test $p$-value. Pairing is valid because both members see the same
scenario and the same noise realization (common random numbers).

### What the intervals mean

The intervals describe the variation over **the replications or sampled conditions of
the group and nothing else**:

- With deterministic controllers and noise-free scenarios, replications are identical;
  the experiment then uses one replication and reports no interval.
- For MPPI, the group contains several controller seeds, so the spread includes the
  controller's own sampling variation.
- In a Monte Carlo design over operating conditions (study 11) the group is the set of
  sampled conditions; the interval is for the mean over that sampling distribution,
  which is a choice of the experiment and not a property of a mission.
- The $t$ interval assumes roughly normal sample means. For small groups or skewed
  metrics (settling times, tail-dominated errors) the quantiles are the more reliable
  summary.
- No correction for multiple comparisons is applied. A table with many groups will
  contain some intervals that exclude the true value.

### Outcome classes

`stats.classify` assigns every run one of five nested classes (columns `valid`,
`objectives_met`, `outcome`): `invalid` (failed), `unbounded` (valid only), `bounded`,
`settled`, `objectives_met`. The last requires settling and a steady-state RMS error of
at most 10 mm, a steady-state RMS velocity of at most 1 mm/s and an overshoot of at most
5 % (`stats.OBJECTIVES`, the benchmark scales of the tuning objective). The definitions
and the review of the thresholds are in
[phase3a_methodology.md](phase3a_methodology.md), Section 2. A valid run is not a
successful one, and a bounded run is not a stable one.

### Nested aggregation

Runs can differ in three ways: the physical scenario, the environment's noise
realization and the controller's own random seed. They are not interchangeable.

- `stats.aggregate_replications(rows, metrics, unit)` averages each metric over the runs
  of a unit (default: controller, family, condition, replicate), i.e. over the
  controller seeds within one environmental realization,
  $\bar J_i = \frac{1}{R_i}\sum_r J_{i,r}$, and returns one row per unit with the
  number of seeds, the within-unit standard deviation and success *fractions*. These
  rows are the observations for statistics across environments, with equal weights.
- `stats.risk_levels(rows, metric, unit)` reports mean and CVaR at both levels: over
  individual runs (the risk of one execution) and over unit means (the risk of the
  expected performance across environments).
- `stats.cluster_bootstrap(rows, metric, cluster)` resamples whole clusters
  (environments), so that runs sharing an environment are not treated as independent.

## 4. Characteristic scales for noise levels

Noise levels given in percent refer to fixed scales stated next to them in the
configuration, never to the instantaneous state:

| Scale | Value | Origin |
|---|---|---|
| `position_scale_m` | 1 m | the nominal reference displacement |
| `velocity_scale_m_s` | 0.04 m/s | the peak speed of the minimum-time maneuver of the nominal scenario (0.0405 m/s), rounded |

So 0.5 % position noise is a 5 mm standard deviation and 1.25 % velocity noise is
0.5 mm/s; these are the upper ends of the Phase 2A training ranges.
