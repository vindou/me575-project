"""PID family: quaternion-error attitude PID and axial position PID.

Attitude (body torque tau, wheel commands u_w):

    e_R  = 2 vec(conj(q) (x) q_ref), short way round            (common.attitude_error)
    e_s  = e_R limited to |e_s| <= L,   L = k_d w_max / k_p      (slew-rate limit, optional)
    tau  = J (k_p e_s + k_i I - k_d w)
    u_w  = pinv(A) tau                                           (minimum-norm allocation)
    I   <- I + T_c e_R     only while |e_R| <= L and no wheel command is at its limit

The gains are per unit inertia (rad/s^2 per rad, ...), multiplied by the nominal J. They
come from the local model J theta_ddot = tau, whose characteristic polynomial with this
law is s^3 + k_d s^2 + k_p s + k_i. With a natural frequency w_n, a damping ratio zeta
and an integral pole alpha it is (s^2 + 2 zeta w_n s + w_n^2)(s + alpha):

    k_d = 2 zeta w_n + alpha,   k_p = w_n^2 + 2 zeta w_n alpha,   k_i = w_n^2 alpha

alpha = 0 gives the PD law of the historical attitude controller (no integral state).
The integral acts on the rotation-error vector, which is defined on the rotation (not on
quaternion components) and is the same for q and -q. The gyroscopic term is not
cancelled. With the error limited to L the commanded rate settles at w_max: a large slew
proceeds at the rate limit instead of at a rate proportional to the error.

Translation along the positioning axis (p = a . r, v = a . v): the PID law of the 1D
model, u = Kp e + Ki I_p + Kd e_dot with conditional-integration anti-windup.

Coupling. The thruster is commanded only while the measured thrust axis is within
thrust_gate_deg of the positioning axis; otherwise the thrust command is zero and the
position integral is frozen. The controller holds no disturbance information.
"""
import jax.numpy as jnp

from ...controllers import base
from ...controllers import pid as pid1d
from ..plant import Q_, W_
from . import common


def attitude_gains(wn_rad_s, zeta, integral_rad_s=0.0):
    """(k_p, k_i, k_d) per unit inertia from the pole pattern of the module docstring."""
    wn = base.check_positive("att_wn_rad_s", wn_rad_s)
    zeta = base.check_positive("att_zeta", zeta)
    alpha = base.check_nonnegative("att_integral_rad_s", integral_rad_s)
    return wn**2 + 2.0 * zeta * wn * alpha, wn**2 * alpha, 2.0 * zeta * wn + alpha


def update(spec, params, t, y, state):
    anti_windup, = spec
    I_att, I_pos = state
    plant = params["plant"]
    e_R = common.attitude_error(y[Q_], params["q_ref"])
    limit = params["kd"] * params["w_max"] / params["kp"]
    e_s = common.limit_norm(e_R, limit)
    tau = plant.J @ (params["kp"] * e_s + params["ki"] * I_att - params["kd"] * y[W_])
    u_w = params["pinv"] @ tau
    wheel_limited = jnp.any(jnp.abs(u_w) >= plant.u_max)
    error_limited = jnp.sqrt(e_R @ e_R) > limit
    I_att_next = jnp.where(wheel_limited | error_limited, I_att, I_att + params["Tc"] * e_R)

    x = common.axial_state(y, params["axis"])
    e = params["x_ref"][0] - x[0]
    e_dot = params["x_ref"][1] - x[1]
    u = params["Kp"] * e + params["Ki"] * I_pos + params["Kd"] * e_dot
    aligned = common.alignment(y[Q_], params) >= params["cos_gate"]
    step = I_pos + params["Tc"] * e
    if anti_windup:
        saturated = ((u >= plant.F_max) & (e > 0.0)) | ((u <= 0.0) & (e < 0.0))
        step = jnp.where(saturated, I_pos, step)
    I_pos_next = jnp.where(aligned, step, I_pos)
    u_F = jnp.where(aligned, u, 0.0)
    diag = {"integral": I_pos, "att_integral_norm": jnp.sqrt(I_att @ I_att),
            "gated": ~aligned}
    return jnp.append(u_w, u_F), (I_att_next, I_pos_next), diag


def build(nominal, reference, *, update_interval_s, att_wn_rad_s, att_zeta=1.0,
          att_integral_rad_s=0.0, max_rate_deg_s=None, Kp=None, Ki=None, Kd=None,
          pole_rad_s=None, thrust_gate_deg=5.0, anti_windup=True, seed=0):
    """Build the PID-family controller from the nominal model and the reference."""
    Tc = base.check_positive("update_interval_s", update_interval_s)
    anti_windup = base.check_bool("anti_windup", anti_windup)
    kp, ki, kd = attitude_gains(att_wn_rad_s, att_zeta, att_integral_rad_s)
    w_max, rate = common.check_rate_limit(max_rate_deg_s)
    cos_gate, gate = common.check_gate(thrust_gate_deg)
    m = float(nominal.mass)
    Kp, Ki, Kd, mode = pid1d.pid_gains(m, Kp, Ki, Kd, pole_rad_s=pole_rad_s)
    params = common.model_params(nominal, reference, Tc)
    f = lambda v: jnp.asarray(v, dtype=float)
    params.update(kp=f(kp), ki=f(ki), kd=f(kd), w_max=f(w_max), Kp=f(Kp), Ki=f(Ki), Kd=f(Kd),
                  cos_gate=f(cos_gate))
    design = {
        "law": "tau = J (kp e_s + ki I - kd w), u_w = pinv(A) tau; "
               "u_F = Kp e + Ki I_p + Kd e_dot, gated by the thrust-axis error",
        "architecture": "attitude PID" if ki > 0.0 else "attitude PD",
        "update_interval_s": Tc,
        "attitude": {"wn_rad_s": float(att_wn_rad_s), "zeta": float(att_zeta),
                     "integral_rad_s": float(att_integral_rad_s), "kp_per_s2": kp,
                     "ki_per_s3": ki, "kd_per_s": kd, "max_rate_deg_s": rate,
                     "error_limit_rad": kd * w_max / kp,
                     "characteristic_polynomial": [1.0, kd, kp, ki]},
        "translation": {"mode": mode, "Kp_N_per_m": Kp, "Ki_N_per_m_s": Ki,
                        "Kd_N_s_per_m": Kd,
                        "pole_rad_s": float(pole_rad_s) if mode == "pole_placement" else None,
                        "anti_windup": anti_windup,
                        "routh_hurwitz_stable": pid1d.routh_hurwitz_stable(m, Kp, Ki, Kd)},
        "thrust_gate_deg": gate,
    }
    init = (jnp.zeros(3, dtype=float), jnp.zeros((), dtype=float))
    return base.Controller("pid", update, (anti_windup,), params, init, Tc, design)
