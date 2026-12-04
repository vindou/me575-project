# Nominal comparison: nominal_matched

Scenario: 1 m step from rest against a constant -10 mN force; perfect measurements. Settling band: +/-20 mm and +/-2 mm/s, held for at least 10 s. Steady-state window: last 60 s. `n/a`: not defined (for the settling time: the run did not settle).

| Metric | PID | LQR | MPC | MPPI |
|---|---|---|---|---|
| Settling time [s] | 48.30 | 46.95 | 47.20 | 47.15 |
| Overshoot [%] | 0.00 | 0.00 | 0.00 | 0.00 |
| SS RMS error [mm] | 0.480 | 10.380 | 10.165 | 16.738 |
| SS mean error [mm] | 0.480 | 10.380 | 10.165 | 16.738 |
| SS RMS velocity [mm/s] | 0.0004 | 0.0000 | 0.0000 | 0.0125 |
| Final error [mm] | 0.467 | 10.380 | 10.166 | 16.769 |
| Rise time [s] | 30.73 | 30.29 | 29.80 | 29.92 |
| Peak |error| [m] | 1.000 | 1.000 | 1.000 | 1.000 |
| Peak speed [mm/s] | 39.73 | 40.13 | 40.34 | 39.85 |
| IAE [m s] | 19.12 | 21.04 | 20.57 | 22.21 |
| ISE [m^2 s] | 11.98 | 11.95 | 11.88 | 11.94 |
| Impulse [N s] | 3.000 | 3.000 | 3.000 | 3.000 |
| Control energy [N^2 s] | 0.0727 | 0.0735 | 0.0739 | 0.0726 |
| Thrust variation [N] | 0.110 | 0.110 | 0.110 | 0.247 |
| Time at D=1 [s] | 4.50 | 4.50 | 3.00 | 0.00 |
| Time at D=0 [s] | 42.00 | 44.00 | 43.50 | 0.00 |
| Controller updates | 600 | 600 | 600 | 600 |
| Update interval [s] | 0.5 | 0.5 | 0.5 | 0.5 |
| Tuning objective J | 0.858 | 1.869 | 1.842 | 2.572 |
| Update latency, median [ms] | 0.0142 | 0.0090 | 0.9597 | 3.9781 |
| Update latency, 95th pct [ms] | 0.0222 | 0.0095 | 1.0893 | 4.1166 |
| Update latency, max [ms] | 0.0465 | 0.0278 | 1.2230 | 4.2654 |
| Worst latency / T_c [%] | 0.0093 | 0.0056 | 0.2446 | 0.8531 |
| Cold-start update [ms] | 0.034 | 0.026 | 1.039 | 20.186 |
| First call incl. JIT [s] | 0.024 | 0.016 | 0.572 | 0.359 |
| Synthesis time, median [ms] | 0.184 | 0.945 | 0.488 | 0.569 |
| Whole simulation, compiled [s] | 0.0008 | 0.0007 | 0.3546 | 2.3850 |

Timing host: macOS-26.6-arm64-arm-64bit-Mach-O, arm, CPU, float64. Latencies are per controller update, measured one compiled update at a time along the closed-loop trajectory (benchmarking.py).

## MPPI over 10 controller seeds

| Metric | mean | std | min | max |
|---|---|---|---|---|
| Settling time [s] | 47.15 | 0.03 | 47.10 | 47.20 |
| Overshoot [%] | 0.00 | 0.00 | 0.00 | 0.00 |
| SS RMS error [mm] | 16.804 | 0.040 | 16.750 | 16.897 |
| SS mean error [mm] | 16.804 | 0.040 | 16.750 | 16.897 |
| SS RMS velocity [mm/s] | 0.0148 | 0.0022 | 0.0106 | 0.0179 |
| Thrust variation [N] | 0.256 | 0.007 | 0.244 | 0.268 |

Settled in 10 of 10 runs.
