"""Shared test helpers: a small scenario built in code and simple controllers."""
import copy

import jax.numpy as jnp
import numpy as np

import cubesat_sim  # noqa: F401  (turns on float64)
from cubesat_sim.config import scenario_from_dict
from cubesat_sim.controllers.base import Controller

# Small, fast controller settings for tests (not the tuned designs).
CONTROLLERS = {
    "pid": {"update_interval_s": 0.5, "pole_rad_s": 0.03},
    "lqr": {"update_interval_s": 0.5,
            "bryson": {"position_m": 0.05, "velocity_m_s": 0.002, "force_N": 0.1}},
    "mpc": {"update_interval_s": 0.5, "horizon_s": 10.0, "iterations": 8,
            "first_iterations": 30, "q_velocity": 0.05, "r_control": 1e-3},
    "mppi": {"update_interval_s": 0.5, "horizon_s": 10.0, "samples": 64, "iterations": 4,
             "first_iterations": 10, "q_velocity": 0.05, "r_control": 1e-3},
}

BASE = {
    "name": "test",
    "nominal_plant": {"mass_kg": 11.0, "F_max_N": 0.1},
    "initial_state": {"position_m": 0.0, "velocity_m_s": 0.0},
    "reference": {"position_m": 1.0, "velocity_m_s": 0.0},
    "simulation": {"dt_s": 0.05, "duration_s": 20.0},
    "disturbance": {"components": [{"type": "constant", "force_N": -0.01}]},
    "measurement": {"type": "identity"},
    "seeds": {"controller": 0, "measurement": 1, "disturbance": 2},
    "controllers": CONTROLLERS,
}


def raw_scenario(**sections):
    """A copy of BASE with top-level sections replaced (None removes a section)."""
    raw = copy.deepcopy(BASE)
    for key, value in sections.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def make_scenario(**sections):
    return scenario_from_dict(raw_scenario(**sections))


def constant_controller(force, interval_s=0.05):
    """Requests the same force at every update."""
    def update(spec, params, t, y, state):
        return params, state, {}
    return Controller("constant", update, (), jnp.asarray(float(force)), (), interval_s, {})


def function_controller(f, interval_s=0.05, name="function"):
    """u = f(t, y); the state counts the updates and the diagnostics record t and y."""
    def update(spec, params, t, y, count):
        return f(t, y), count + 1, {"t": jnp.asarray(t, dtype=float), "y": y, "count": count}
    return Controller(name, update, (), (), jnp.zeros((), dtype=jnp.int32), interval_s, {})


def interval_blocks(values, hold):
    """Interval values reshaped to (updates, hold)."""
    values = np.asarray(values)
    return values[: values.size // hold * hold].reshape(-1, hold)
