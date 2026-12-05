"""Attitude-only plant and controllers (historical model, restored).

A rigid CubeSat with four reaction wheels and no translation: state x = [q, w, h]. This
package is the code of commits 3242dbf and f90a6f6 (branch albert-dev: PD, Albert's
feedback-linearization LQR, attitude MPC and MPPI) with only import paths changed and
the stub of the early 1D thruster removed. It is kept as

- the reference model for the Navabi & Hosseini benchmark (tests/attitude/test_fl_lqr.py),
- the reference the integrated plant (cubesat_sim/integrated) must reduce to when the
  thrust produces no torque.

The primary model of the project is cubesat_sim/integrated.
"""
from .config import load_config  # noqa: E402
from .sim import run, simulate  # noqa: E402

__all__ = ["load_config", "run", "simulate"]
