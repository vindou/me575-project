# MPPI sampling check (Phase 1 design, nominal scenario, seed 0)

Exact optimizer of the same cost: 9.96 mm steady-state error.

| variant | SS mean error [mm] | SS RMS velocity [mm/s] | settling [s] | overshoot [%] | thrust variation [N] | run time incl. compilation [s] |
|---|---|---|---|---|---|---|
| Phase 1 design | 16.74 | 0.012 | 47.2 | 0.0 | 0.247 | 3.2 |
| noise_knots = 8 | 14.95 | 0.028 | 47.2 | 0.0 | 0.595 | 3.9 |
| noise_knots = 16 | 18.99 | 0.151 | 60.6 | 3.7 | 1.998 | 4.0 |
| noise_knots = N (independent) | 51.48 | 0.276 | n/a | 2.8 | 4.044 | 6.2 |
| iterations = 16 | 14.30 | 0.010 | 47.0 | 0.0 | 0.266 | 8.9 |
| iterations = 32 | 12.50 | 0.006 | 47.5 | 0.8 | 0.262 | 17.1 |
| samples = 1024 | 16.55 | 0.010 | 47.2 | 0.0 | 0.204 | 5.7 |
| samples = 128 | 18.21 | 0.041 | 47.2 | 0.0 | 0.428 | 1.1 |
| final_sigma_fraction = 0.3 | 15.32 | 0.010 | 47.1 | 0.0 | 0.275 | 2.4 |
| final_sigma_fraction = 1 (no annealing) | 15.50 | 0.017 | 47.4 | 0.4 | 0.373 | 2.4 |
| temperature x 10 | 22.68 | 0.018 | n/a | 0.0 | 0.288 | 2.4 |
| temperature x 100 | 50.57 | 0.039 | n/a | 0.0 | 0.323 | 2.4 |
| noise_sigma = 0.3 | 17.57 | 0.020 | 47.3 | 0.2 | 0.472 | 2.5 |
| noise_knots = 16, iterations = 16 | 15.96 | 0.115 | 57.8 | 2.3 | 1.717 | 11.0 |
| noise_knots = N, iterations = 16 | 44.95 | 0.273 | n/a | 1.1 | 4.281 | 11.0 |
