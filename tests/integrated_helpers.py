"""Shared helpers for the tests of the integrated model."""
import copy

import jax.numpy as jnp

import cubesat_sim  # noqa: F401  (turns on float64)
from cubesat_sim.config import scenario_from_dict
from cubesat_sim.controllers.base import Controller

# Small, fast controller settings for tests (not the tuned designs).
CONTROLLERS = {
    "pid": {"update_interval_s": 0.5, "att_wn_rad_s": 0.2, "att_zeta": 1.0,
            "att_integral_rad_s": 0.02, "max_rate_deg_s": 0.5, "pole_rad_s": 0.03},
    "lqr": {"update_interval_s": 0.5, "att_Q": 0.1, "att_R": 100.0, "max_rate_deg_s": 0.5,
            "bryson": {"position_m": 0.05, "velocity_m_s": 0.002, "force_N": 0.1}},
    "mpc": {"update_interval_s": 0.5, "horizon_s": 10.0, "iterations": 8,
            "first_iterations": 30, "q_velocity": 0.05, "r_thrust": 1e-3},
    "mppi": {"update_interval_s": 0.5, "horizon_s": 10.0, "samples": 64, "iterations": 4,
             "first_iterations": 10, "noise_knots": 4, "sigma_wheel": 0.01,
             "q_velocity": 0.05, "r_thrust": 1e-3},
}

BASE = {
    "model": "cubesat",
    "name": "test",
    "nominal_plant": "config/integrated/plant/cubesat_6u.yaml",
    "initial_state": {},
    "reference": {"axis": [0.0, 0.0, 1.0], "position_m": 1.0},
    "simulation": {"dt_s": 0.05, "duration_s": 20.0},
    "disturbance": {"components": [{"type": "constant", "force_N": -0.01}]},
    "measurement": {"type": "identity"},
    "seeds": {"controller": 0, "measurement": 1, "disturbance": 2},
    "controllers": CONTROLLERS,
}


def raw(**sections):
    """A copy of BASE with top-level sections replaced (None removes a section)."""
    out = copy.deepcopy(BASE)
    for key, value in sections.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = value
    return out


def make(**sections):
    return scenario_from_dict(raw(**sections))


def nominal_plant():
    return make().nominal_plant


def constant_command(u_cmd, interval_s=0.05):
    """Requests the same five actuator commands at every update."""
    def update(spec, params, t, y, state):
        return params, state, {}
    return Controller("constant", update, (), jnp.asarray(u_cmd, dtype=float), (), interval_s,
                      {})
