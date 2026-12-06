# Reduced-order check (experiments/reduced_order_check.py)

The integrated closed loop with the axial gains of the translational-only study, started aligned and at rest, against the 1D model with the same gains. Numerical simulation.

| design | max abs position difference [m] | max abs thrust difference [N] | largest attitude error in the integrated run [arcsec] | settling time 1D / integrated / stored [s] | SS RMS error 1D / integrated / stored [mm] |
|---|---|---|---|---|---|
| PID (nominal) | 0.00e+00 | 3.47e-18 | 0.00e+00 | 48.3 / 48.3 / 48.3 | 0.4796 / 0.4796 / 0.4796 |
| LQR (nominal) | 0.00e+00 | 3.47e-18 | 0.00e+00 | 46.95 / 46.95 / 46.95 | 10.38 / 10.38 / 10.38 |
| PID (ensemble) | 0.00e+00 | 1.73e-18 | 0.00e+00 | 143.2 / 143.2 / – | 3.681 / 3.681 / – |
| LQR (ensemble) | 0.00e+00 | 1.21e-17 | 0.00e+00 | 177.3 / 177.3 / – | 15.49 / 15.49 / – |
