# Nominal comparison: nominal_multirate

Scenario: 1 m step from rest against a constant -10 mN force; perfect measurements. Settling band: +/-20 mm and +/-2 mm/s, held for at least 10 s. Steady-state window: last 60 s. `n/a`: not defined (for the settling time: the run did not settle).

| Metric | PID | LQR | MPC | MPPI |
|---|---|---|---|---|
| Settling time [s] | 47.10 | 47.05 | 58.15 | 47.15 |
| Overshoot [%] | 0.00 | 0.00 | 2.27 | 0.00 |
| SS RMS error [mm] | 1.287 | 2.153 | 19.538 | 16.738 |
| SS mean error [mm] | 1.287 | 2.153 | 19.538 | 16.738 |
| SS RMS velocity [mm/s] | 0.0007 | 0.0000 | 0.0001 | 0.0125 |
| Final error [mm] | 1.268 | 2.153 | 19.539 | 16.769 |
| Rise time [s] | 30.64 | 30.16 | 28.62 | 29.92 |
| Peak |error| [m] | 1.000 | 1.000 | 1.000 | 1.000 |
| Peak speed [mm/s] | 39.64 | 40.17 | 40.91 | 39.85 |
| IAE [m s] | 19.24 | 19.05 | 22.28 | 22.21 |
| ISE [m^2 s] | 11.97 | 11.90 | 11.77 | 11.94 |
| Impulse [N s] | 3.000 | 3.000 | 3.000 | 3.000 |
| Control energy [N^2 s] | 0.0727 | 0.0740 | 0.0761 | 0.0726 |
| Thrust variation [N] | 0.110 | 0.110 | 0.144 | 0.247 |
| Time at D=1 [s] | 4.60 | 4.85 | 5.00 | 0.00 |
| Time at D=0 [s] | 42.20 | 43.70 | 50.00 | 0.00 |
| Controller updates | 6000 | 6000 | 300 | 600 |
| Update interval [s] | 0.05 | 0.05 | 1 | 0.5 |
| Tuning objective J | 0.931 | 1.014 | 3.364 | 2.572 |
| Update latency, median [ms] | 0.0143 | 0.0090 | 1.4320 | 3.9947 |
| Update latency, 95th pct [ms] | 0.0152 | 0.0097 | 1.7552 | 4.1089 |
| Update latency, max [ms] | 0.0412 | 0.0272 | 1.8518 | 4.3552 |
| Worst latency / T_c [%] | 0.0824 | 0.0544 | 0.1852 | 0.8710 |
| Cold-start update [ms] | 0.036 | 0.023 | 1.699 | 19.599 |
| First call incl. JIT [s] | 0.023 | 0.016 | 0.527 | 0.349 |
| Synthesis time, median [ms] | 0.175 | 0.937 | 0.487 | 0.570 |
| Whole simulation, compiled [s] | 0.0004 | 0.0004 | 0.3375 | 2.3813 |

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
