"""LQR family: feedback-linearization LQR for attitude and discrete LQR for translation.

Attitude: Navabi & Hosseini's quaternion input-output feedback linearization with an LQR
outer loop, as implemented by Albert in cubesat_sim/attitude/controller.py (fl_terms,
lqr_double_integrator), executed here once per controller update and held.

    q_v_ddot = D(x) + E(x) T_C,  E = 1/2 M J^-1,  M = q4 I + [q_v]x          (nominal model)
    v    = -K1 sat_L(q_v - q_v,ref) - K2 q_v_dot                             (LQR outer loop)
    T_C  = 2 J M^-1 (v - D)                                                  (cancellation)
    u_w  = pinv(A) T_C

K1, K2 are the LQR gains of the three-axis double integrator xi_dot = A xi + B v with
weights Q (6) and R (3) (continuous-time Riccati equation). This is NOT linear state
feedback on the quaternion state: the law cancels the nominal gyroscopic and kinematic
terms D and inverts E, both with the nominal J, A and the measured w and h. The
double-integrator behaviour holds only for an exact model, no actuator limit and a
continuous-time implementation; here the torque is held for T_c.

Adaptations for the integrated system (each leaves Albert's law unchanged where it was
defined):
- q and -q: the measured quaternion is replaced by its q4 >= 0 representative, as the
  original does for the target. The law is singular at q4 = 0 (a 180 deg rotation from
  the inertial frame) and is used only for attitudes with q4 > 0.
- sat_L (optional, max_rate_deg_s): the error q_v - q_v,ref is limited to the norm
  L = K2 (w_max / 2) / K1, so a large slew proceeds at about w_max (q_v_dot ~ w / 2).
  Without max_rate_deg_s the error is not limited.
- The error is the component difference of absolute quaternions, as in the paper, not
  the error quaternion of the PID family.

Translation along the positioning axis: the discrete LQR of the 1D model
(cubesat_sim/controllers/lqr.py: exact zero-order-hold model, DARE, Bryson weights),
u = -K ([p, v] - [p_ref, v_ref]); no integral state.

Coupling: the same pointing gate as the PID family (thrust commanded only within
thrust_gate_deg of the positioning axis).
"""
import jax.numpy as jnp
import numpy as np

from ...attitude.controller import fl_terms, lqr_double_integrator
from ...controllers import base
from ...controllers import lqr as lqr1d
from ..plant import H_, Q_, W_
from . import common


def update(spec, params, t, y, state):
    plant = params["plant"]
    q = y[Q_]
    q = jnp.where(q[3] < 0.0, -q, q)
    x_att = jnp.concatenate([q, y[W_], y[H_]])
    D, M, q_v_dot = fl_terms(x_att, plant.J, plant.A)
    e = common.limit_norm(q[:3] - params["q_ref"][:3], params["error_limit"])
    v = -params["K1"] @ e - params["K2"] @ q_v_dot
    tau = 2.0 * plant.J @ jnp.linalg.solve(M, v - D)
    u_w = params["pinv"] @ tau

    x = common.axial_state(y, params["axis"])
    u = -params["K"] @ (x - params["x_ref"])
    aligned = common.alignment(y[Q_], params) >= params["cos_gate"]
    u_F = jnp.where(aligned, u, 0.0)
    return jnp.append(u_w, u_F), state, {"gated": ~aligned}


def build(nominal, reference, *, update_interval_s, att_Q=None, att_R=100.0,
          att_q_error=None, att_q_rate=None, max_rate_deg_s=None, Q=None, R=None,
          bryson=None, thrust_gate_deg=5.0, seed=0):
    """Build the LQR-family controller.

    att_Q, att_R            : weights of the attitude double integrator (scalar or
                              diagonal; Q has 6 entries, R has 3), as in Albert's
                              fl_lqr_controller. Alternatively att_q_error and att_q_rate
                              give Q = diag(q_error x3, q_rate x3).
    Q, R or bryson          : weights of the axial LQR (cubesat_sim/controllers/lqr.py).
    """
    Tc = base.check_positive("update_interval_s", update_interval_s)
    if att_q_error is not None or att_q_rate is not None:
        if att_Q is not None or att_q_error is None or att_q_rate is None:
            raise ValueError("Give att_Q, or both att_q_error and att_q_rate.")
        att_Q = [float(att_q_error)] * 3 + [float(att_q_rate)] * 3
    if att_Q is None:
        raise ValueError("Give att_Q, or att_q_error and att_q_rate.")
    K1, K2, Q_att, R_att = lqr_double_integrator(att_Q, att_R)
    w_max, rate = common.check_rate_limit(max_rate_deg_s)
    k1, k2 = float(np.min(np.diag(K1))), float(np.min(np.diag(K2)))
    error_limit = k2 * (w_max / 2.0) / k1
    cos_gate, gate = common.check_gate(thrust_gate_deg)
    Q, R = lqr1d.weights(Q, R, bryson)
    s = lqr1d.synthesize(float(nominal.mass), Tc, Q, R)
    K = s["K"][0]
    eig = s["closed_loop_eigenvalues"]
    q_ref = np.asarray(reference.q_ref, dtype=float)
    if abs(q_ref[3]) < 1e-6:
        raise ValueError("the feedback linearization is singular for a reference attitude "
                         "180 deg from the inertial frame (q4 = 0)")
    params = common.model_params(nominal, reference, Tc)
    f = lambda v: jnp.asarray(v, dtype=float)
    params.update(K1=f(K1), K2=f(K2), error_limit=f(error_limit), K=f(K), cos_gate=f(cos_gate))
    wn = np.sqrt(np.diag(K1))
    design = {
        "law": "v = -K1 sat(q_v - q_v,ref) - K2 q_v_dot; T_C = 2 J M^-1 (v - D); "
               "u_w = pinv(A) T_C; u_F = -K (x_axial - x_ref), gated",
        "update_interval_s": Tc,
        "attitude": {"Q_diag": np.diag(Q_att).tolist(), "R_diag": np.diag(R_att).tolist(),
                     "K1": K1.tolist(), "K2": K2.tolist(), "wn_rad_s": wn.tolist(),
                     "zeta": (np.diag(K2) / (2.0 * wn)).tolist(),
                     "max_rate_deg_s": rate, "error_limit": error_limit},
        "translation": {"Q": Q.tolist(), "R": R, "bryson": bryson, "K": K.tolist(),
                        "K_position_N_per_m": float(K[0]),
                        "K_velocity_N_s_per_m": float(K[1]),
                        "closed_loop_eigenvalues": [[float(z.real), float(z.imag)]
                                                    for z in eig],
                        "spectral_radius": float(np.max(np.abs(eig))),
                        "riccati_residual": s["riccati_residual"],
                        "steady_state_offset_m_per_N": 1.0 / float(K[0])},
        "thrust_gate_deg": gate,
    }
    return base.Controller("lqr", update, (), params, (), Tc, design)
