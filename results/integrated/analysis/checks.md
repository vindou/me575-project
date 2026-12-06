# Explanatory checks (experiments/integrated_checks.py)

Short simulations with the frozen designs. Numerical results only.

## 1. PID axial loop on both sides of its linear sampled-data limit

Nominal combined maneuver, 400 s, last 60 s.

| family | update_interval_s | linear_axial_limit_s | beyond_axial_limit | thrust_min_mN | thrust_max_mN | fraction_thrust_off | position_peak_to_peak_mm | mean_error_mm | max_attitude_error_deg_last_60_s |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 0.5 | 1.795 | False | 10 | 10 | 0 | 0.09557 | 2.059 | 4.304e-08 |
| nominal | 1 | 1.795 | False | 10 | 10 | 0 | 0.1156 | 3.518 | 2.716e-08 |
| nominal | 2 | 1.795 | True | 0 | 22.09 | 0.3667 | 1.281 | 3.239 | 2.526e-08 |
| ensemble | 0.5 | 0.9196 | False | 9.965 | 9.99 | 0 | 5.317 | 7.864 | 8.037e-16 |
| ensemble | 1 | 0.9196 | True | 0 | 21.59 | 0.3167 | 5.162 | 6.678 | 1.44e-16 |
| ensemble | 2 | 0.9196 | True | 0 | 0 | 1 | 2.017e+04 | 6.337e+04 | 125.3 |

## 2. Push-back while the thruster waits for alignment

Prediction: F_d t^2 / (2 m) at the time of the first thrust.

| scenario | family | controller | first_thrust_s | predicted_position_at_first_thrust_m | simulated_position_at_first_thrust_m | simulated_lowest_position_m | simulated_highest_position_m |
|---|---|---|---|---|---|---|---|
| nominal_combined | nominal | pid | 45 | -0.9205 | -0.9205 | -1.023 | 0.9978 |
| nominal_combined | nominal | lqr | 47 | -1.004 | -1.004 | -1.116 | 1.008 |
| nominal_combined | ensemble | pid | 53 | -1.277 | -1.277 | -1.419 | 0.9793 |
| nominal_combined | ensemble | lqr | 38 | -0.6564 | -0.6564 | -0.7293 | 0.9793 |
| off_axis | nominal | pid | 100.5 | -4.591 | -4.591 | -5.101 | 8.488 |
| off_axis | nominal | lqr | 104.5 | -4.964 | -4.964 | -5.515 | 9.255 |
| off_axis | ensemble | pid | 126 | -7.216 | -7.216 | -8.018 | 6.937 |
| off_axis | ensemble | lqr | 88 | -3.52 | -3.52 | -3.911 | 2.991 |
