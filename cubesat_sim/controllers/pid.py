"""PID position controller with conditional-integration anti-windup.

    e = p_ref - p,   e_dot = v_ref - v        (velocity feedback, no differentiation)
    u = Kp e + Ki I + Kd e_dot
    I <- I + T_c e                            (forward Euler, at each controller update)

Gain synthesis (unsaturated loop on the nominal mass m): the characteristic polynomial is
m s^3 + Kd s^2 + Kp s + Ki. Placing all three poles at s = -p gives
Kp = 3 m p^2, Ki = m p^3, Kd = 3 m p. Manual Kp, Ki, Kd are accepted instead.

Anti-windup: the integral is not updated at an update where the command is outside the
nominal actuator range in the direction the error pushes it, i.e. u >= F_max with e > 0,
or u <= 0 with e < 0. The limits used are those of the nominal model.

The controller holds no disturbance information: the integral state starts at zero and
finds the thrust that balances a constant external force by itself.
"""
import jax.numpy as jnp

from . import base


def pid_gains(mass, Kp=None, Ki=None, Kd=None, *, pole_rad_s=None):
    """Resolve manual gains or the triple-pole design. Returns (Kp, Ki, Kd, mode)."""
    manual = (Kp, Ki, Kd)
    if any(g is not None for g in manual):
        if any(g is None for g in manual):
            raise ValueError("Provide all of Kp, Ki and Kd for manual tuning.")
        if pole_rad_s is not None:
            raise ValueError("Choose manual Kp/Ki/Kd or automatic pole_rad_s, not both.")
        gains = tuple(base.check_nonnegative(n, g) for n, g in zip(("Kp", "Ki", "Kd"), manual))
        return (*gains, "manual")
    if pole_rad_s is None:
        raise ValueError("Give pole_rad_s, or all of Kp, Ki and Kd.")
    p = base.check_positive("pole_rad_s", pole_rad_s)
    m = float(mass)
    return 3.0 * m * p**2, m * p**3, 3.0 * m * p, "pole_placement"


def characteristic_polynomial(mass, Kp, Ki, Kd):
    """Coefficients of m s^3 + Kd s^2 + Kp s + Ki (highest power first)."""
    return [float(mass), float(Kd), float(Kp), float(Ki)]


def routh_hurwitz_stable(mass, Kp, Ki, Kd):
    """Unsaturated continuous loop is asymptotically stable iff all coefficients are
    positive and Kd Kp > m Ki."""
    return bool(mass > 0 and Kd > 0 and Kp > 0 and Ki > 0 and Kd * Kp > mass * Ki)


def update(spec, params, t, y, integral):
    anti_windup, = spec
    e = params["x_ref"][0] - y[0]
    e_dot = params["x_ref"][1] - y[1]
    u = params["Kp"] * e + params["Ki"] * integral + params["Kd"] * e_dot
    step = integral + params["Tc"] * e
    if anti_windup:
        saturated = ((u >= params["F_max"]) & (e > 0.0)) | ((u <= 0.0) & (e < 0.0))
        step = jnp.where(saturated, integral, step)
    return u, step, {"integral": integral}


def build(nominal, reference, *, update_interval_s, Kp=None, Ki=None, Kd=None,
          pole_rad_s=None, anti_windup=True, seed=0):
    """Build the PID controller from the nominal model and the reference."""
    Tc = base.check_positive("update_interval_s", update_interval_s)
    anti_windup = base.check_bool("anti_windup", anti_windup)
    m = float(nominal.mass)
    Kp, Ki, Kd, mode = pid_gains(m, Kp, Ki, Kd, pole_rad_s=pole_rad_s)
    params = {"Kp": jnp.asarray(Kp), "Ki": jnp.asarray(Ki), "Kd": jnp.asarray(Kd),
              "Tc": jnp.asarray(Tc), "F_max": nominal.F_max, "x_ref": reference.array}
    design = {
        "law": "u = Kp e + Ki I + Kd e_dot; I += Tc e (conditional integration)",
        "mode": mode, "Kp_N_per_m": Kp, "Ki_N_per_m_s": Ki, "Kd_N_s_per_m": Kd,
        "pole_rad_s": float(pole_rad_s) if mode == "pole_placement" else None,
        "anti_windup": anti_windup, "update_interval_s": Tc,
        "characteristic_polynomial": characteristic_polynomial(m, Kp, Ki, Kd),
        "routh_hurwitz_stable": routh_hurwitz_stable(m, Kp, Ki, Kd),
    }
    return base.Controller("pid", update, (anti_windup,), params,
                           jnp.zeros((), dtype=float), Tc, design)
