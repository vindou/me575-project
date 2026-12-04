"""1D translational plant: a point mass pushed by a one-directional, throttled thruster.

State x = [p (m), v (m/s)]. Equations of motion:

    p_dot = v
    m v_dot = F_applied + F_d
    D         = clip(u / F_max, 0, 1)          duty cycle; the thruster cannot pull
    F_applied = effectiveness * D * F_max      continuous averaged thrust (no PWM switching)

u is the requested force (N). The plant applies the limit itself, independently of the
controller. `effectiveness` (1 nominally) is a commanded-to-applied thrust gain: it scales
the delivered force without moving the saturation point of the command, whereas F_max
moves the saturation point. See docs/physical_model.md.

The same PlantParams class describes the true plant (given to the simulator) and the
nominal model (given to the controllers); they are separate objects.

All functions are pure JAX and work under jax.jit, jax.grad and jax.vmap. The functions
in the "analysis" section are closed-form results used by the documentation, the tests
and the tuning reference scales; no controller calls them.
"""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PlantParams:
    mass: jax.Array            # kg
    F_max: jax.Array           # N, thrust command at which the duty cycle reaches 1
    effectiveness: jax.Array   # -, applied thrust / commanded thrust inside the limits


def make_plant(mass_kg, F_max_N, effectiveness=1.0):
    """Checked PlantParams from Python numbers."""
    values = {"mass_kg": mass_kg, "F_max_N": F_max_N, "effectiveness": effectiveness}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if not value > 0.0:
            raise ValueError(f"{name} must be positive")
    return PlantParams(jnp.asarray(float(mass_kg)), jnp.asarray(float(F_max_N)),
                       jnp.asarray(float(effectiveness)))


def plant_to_dict(plant):
    return {"mass_kg": float(plant.mass), "F_max_N": float(plant.F_max),
            "effectiveness": float(plant.effectiveness)}


def duty_cycle(u_cmd, plant):
    """D = clip(u / F_max, 0, 1)."""
    return jnp.clip(u_cmd / plant.F_max, 0.0, 1.0)


def applied_force(u_cmd, plant):
    """F_applied = effectiveness * D * F_max."""
    return plant.effectiveness * duty_cycle(u_cmd, plant) * plant.F_max


def state_derivative(x, u_cmd, F_ext, plant):
    return jnp.stack([x[1], (applied_force(u_cmd, plant) + F_ext) / plant.mass])


def rk4_step(x, u_cmd, F_ext, dt, plant):
    """One fixed step with the command and the external force held constant.

    For constant forces the motion is a quadratic in time, which RK4 integrates exactly
    (to rounding). The general integrator is kept so that a state-dependent force added
    later to state_derivative is still integrated correctly.
    """
    k1 = state_derivative(x, u_cmd, F_ext, plant)
    k2 = state_derivative(x + 0.5 * dt * k1, u_cmd, F_ext, plant)
    k3 = state_derivative(x + 0.5 * dt * k2, u_cmd, F_ext, plant)
    k4 = state_derivative(x + dt * k3, u_cmd, F_ext, plant)
    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


# --- linear model (used by controller synthesis and prediction) -----------------------------

def continuous_matrices(mass):
    """x_dot = A x + B u for the unconstrained double integrator."""
    A = jnp.array([[0.0, 1.0], [0.0, 0.0]])
    B = jnp.stack([jnp.zeros_like(jnp.asarray(mass, dtype=float)), 1.0 / mass])[:, None]
    return A, B


def zoh_matrices(mass, T):
    """Exact zero-order-hold discretization: x[k+1] = Ad x[k] + Bd u[k] for hold time T."""
    Ad = jnp.array([[1.0, T], [0.0, 1.0]])
    Bd = jnp.stack([T**2 / (2.0 * mass), T / mass])[:, None]
    return Ad, Bd


def zoh_step(x, force, mass, T):
    """Exact motion of the point mass over T under a constant total force."""
    a = force / mass
    return jnp.stack([x[0] + T * x[1] + 0.5 * T**2 * a, x[1] + T * a])


# --- analysis: equilibrium and feasibility (plain floats) -----------------------------------

def equilibrium(plant, F_d):
    """Stationary hold against a constant external force F_d.

    Returns a dict: F_eq = -F_d (applied thrust at rest), the command u_eq that produces
    it, the duty cycle, `feasible` (0 <= F_eq <= effectiveness * F_max) and `interior`
    (strict inequalities: net acceleration is available in both directions).
    """
    F_cap = float(plant.effectiveness) * float(plant.F_max)
    F_eq = -float(F_d)
    return {"F_eq_N": F_eq, "u_eq_N": F_eq / float(plant.effectiveness),
            "duty_eq": F_eq / F_cap, "feasible": 0.0 <= F_eq <= F_cap,
            "interior": 0.0 < F_eq < F_cap}


def acceleration_authority(plant, F_d):
    """Net acceleration at full thrust (a_fwd) and at zero thrust (a_brake, as a positive
    deceleration when F_d < 0), and their ratio."""
    m = float(plant.mass)
    a_fwd = (float(plant.effectiveness) * float(plant.F_max) + float(F_d)) / m
    a_brake = -float(F_d) / m
    return {"a_forward_m_s2": a_fwd, "a_brake_m_s2": a_brake,
            "asymmetry": a_fwd / a_brake if a_brake > 0.0 else math.inf}


def stopping_distance(v, plant, F_d):
    """Distance travelled before stopping from speed v > 0 with zero thrust: v^2 / (2 a_brake).
    Infinite when F_d >= 0 (nothing brakes the mass)."""
    a_brake = acceleration_authority(plant, F_d)["a_brake_m_s2"]
    return v**2 / (2.0 * a_brake) if a_brake > 0.0 else math.inf


def minimum_time_maneuver(distance, plant, F_d, v0=0.0):
    """Time-optimal move over `distance` > 0 from velocity v0 to rest: full thrust, then
    coast.

    Returns the switch time, total time and peak speed. Requires an interior equilibrium
    and an initial velocity from which the mass can still stop within `distance`
    (v0^2 / (2 a_brake) <= distance); v0 may be negative (moving away).
    """
    a = acceleration_authority(plant, F_d)
    a_f, a_b = a["a_forward_m_s2"], a["a_brake_m_s2"]
    if not (a_f > 0.0 and a_b > 0.0):
        raise ValueError("a move that ends at rest needs -F_max < F_d < 0")
    if v0 > 0.0 and v0**2 / (2.0 * a_b) > distance:
        raise ValueError("the initial velocity is too large to stop within the distance")
    # (v_peak^2 - v0^2) / (2 a_f) + v_peak^2 / (2 a_b) = distance
    v_peak = math.sqrt((2.0 * distance + v0**2 / a_f) / (1.0 / a_f + 1.0 / a_b))
    t_switch = (v_peak - v0) / a_f
    return {"t_switch_s": t_switch, "t_total_s": t_switch + v_peak / a_b,
            "v_peak_m_s": v_peak}
