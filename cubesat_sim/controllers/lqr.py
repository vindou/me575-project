"""Conventional discrete-time infinite-horizon LQR (no integral state, no feedforward).

Nominal model, exact zero-order hold at the controller update interval T_c:

    x[k+1] = Ad x[k] + Bd u[k],   Ad = [[1, T_c], [0, 1]],   Bd = [T_c^2 / (2 m), T_c / m]^T

Cost J = sum_k (e_k^T Q e_k + R u_k^2), e = x - x_ref. With P the stabilizing solution of

    P = Ad^T P Ad - Ad^T P Bd (R + Bd^T P Bd)^-1 Bd^T P Ad + Q

the gain is K = (R + Bd^T P Bd)^-1 Bd^T P Ad and the command is

    u_cmd = -K (y - x_ref)

K is computed once, at synthesis. The command is NOT limited here: the plant applies
D = clip(u_cmd / F_max, 0, 1), so the implemented closed loop is the saturated law
clip(-K e, 0, F_max), which equals the LQR law only while 0 <= -K e <= F_max.

Against an unknown constant force F_d the loop has no integrator. At rest the thrust
K_p (p_ref - p) must equal -F_d, so the position stops short by

    p_ref - p_ss = -F_d / K_p        (valid when 0 < -F_d < F_max)

where K_p = K[0]. The design metadata reports 1 / K_p (m per N) but not the offset
itself: the controller is not given F_d.

Fixed gain. build(..., K=[K_p, K_v]) skips the synthesis and applies the given gain at
the given update interval. This is a scheduling diagnostic (Phase 3C): it shows what a
gain synthesized for one interval does when it is executed at another. The design
metadata then reports the eigenvalues of Ad - Bd K for the nominal model at the actual
interval, which may lie outside the unit circle; nothing is rejected.
"""
import numpy as np
import jax.numpy as jnp
import scipy.linalg

from . import base
from ..thruster1d import zoh_matrices


def weights(Q=None, R=None, bryson=None):
    """Resolve Q (2x2) and R (scalar) from explicit values or Bryson's rule.

    bryson = {position_m, velocity_m_s, force_N}: Q = diag(1/position^2, 1/velocity^2),
    R = 1/force^2, i.e. each term is 1 when its variable equals the given scale.
    """
    if bryson is not None:
        if Q is not None or R is not None:
            raise ValueError("Give Q and R, or bryson, not both.")
        if not isinstance(bryson, dict) or set(bryson) != {"position_m", "velocity_m_s",
                                                         "force_N"}:
            raise ValueError("bryson needs exactly position_m, velocity_m_s and force_N.")
        scale = {k: base.check_positive(f"bryson.{k}", v) for k, v in bryson.items()}
        Q = np.diag([scale["position_m"] ** -2, scale["velocity_m_s"] ** -2])
        R = scale["force_N"] ** -2
    if Q is None or R is None:
        raise ValueError("Give Q and R, or bryson.")
    try:
        Q = np.array(Q, dtype=float)
        R = float(np.array(R, dtype=float).reshape(()))
    except (TypeError, ValueError):
        raise ValueError("Q must be a 2x2 matrix and R a scalar.") from None
    if Q.shape == (2,):
        Q = np.diag(Q)
    if Q.shape != (2, 2) or not np.all(np.isfinite(Q)) or not np.allclose(Q, Q.T):
        raise ValueError("Q must be a finite symmetric 2x2 matrix (or its diagonal).")
    if np.min(np.linalg.eigvalsh(Q)) < 0.0:
        raise ValueError("Q must be positive semidefinite.")
    if not (np.isfinite(R) and R > 0.0):
        raise ValueError("R must be finite and positive.")
    return Q, R


def controllability_matrix(Ad, Bd):
    return np.hstack([Bd, Ad @ Bd])


def detectable(Ad, Q):
    """(Q^(1/2), Ad) detectable: PBH test at every eigenvalue of Ad on or outside the
    unit circle. Together with stabilizability this guarantees a unique stabilizing
    Riccati solution."""
    w, V = np.linalg.eigh(Q)
    C = (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T
    n = Ad.shape[0]
    return all(np.linalg.matrix_rank(np.vstack([Ad - lam * np.eye(n), C]), tol=1e-12) == n
               for lam in np.linalg.eigvals(Ad) if abs(lam) >= 1.0 - 1e-12)


def riccati_residual(P, Ad, Bd, Q, R):
    """Max-norm residual of the discrete algebraic Riccati equation, relative to |P|."""
    S = R + Bd.T @ P @ Bd
    rhs = Ad.T @ P @ Ad - Ad.T @ P @ Bd @ np.linalg.solve(S, Bd.T @ P @ Ad) + Q
    return float(np.max(np.abs(P - rhs)) / np.max(np.abs(P)))


def synthesize(mass, Tc, Q, R):
    """Solve the DARE for the nominal model. Returns a dict with Ad, Bd, P, K and checks."""
    Ad, Bd = (np.asarray(M) for M in zoh_matrices(float(mass), float(Tc)))
    rank = int(np.linalg.matrix_rank(controllability_matrix(Ad, Bd)))
    if rank < 2:
        raise ValueError("The nominal model is not controllable.")
    if not detectable(Ad, Q):
        raise ValueError("(Q^(1/2), Ad) is not detectable: Q must weight the position.")
    R_mat = np.array([[R]])
    P = scipy.linalg.solve_discrete_are(Ad, Bd, Q, R_mat)
    K = np.linalg.solve(R_mat + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    eig = np.linalg.eigvals(Ad - Bd @ K)
    residual = riccati_residual(P, Ad, Bd, Q, R_mat)
    if not (np.all(np.isfinite(K)) and np.max(np.abs(eig)) < 1.0 and residual < 1e-8):
        raise ValueError("The Riccati solution failed its checks "
                         f"(residual {residual:.2e}, spectral radius {np.max(np.abs(eig)):.6f}).")
    return {"Ad": Ad, "Bd": Bd, "P": P, "K": K, "closed_loop_eigenvalues": eig,
            "riccati_residual": residual, "controllability_rank": rank}


def update(spec, params, t, y, state):
    u = -params["K"] @ (y - params["x_ref"])
    return u, state, {}


def fixed_gain(nominal, reference, Tc, K):
    """State feedback with a given gain (no synthesis); see the module docstring."""
    try:
        K = np.array(K, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError("K must be two numbers [K_position, K_velocity].") from None
    if K.shape != (2,) or not np.all(np.isfinite(K)):
        raise ValueError("K must be two finite numbers [K_position, K_velocity].")
    Ad, Bd = (np.asarray(M) for M in zoh_matrices(float(nominal.mass), float(Tc)))
    eig = np.linalg.eigvals(Ad - Bd @ K[None, :])
    design = {
        "law": "u_cmd = -K (y - x_ref), K given (not synthesized for this interval); "
               "the plant applies clip(u_cmd, 0, F_max)",
        "mode": "fixed_gain", "update_interval_s": Tc, "K": K.tolist(),
        "K_position_N_per_m": float(K[0]), "K_velocity_N_s_per_m": float(K[1]),
        "Ad": Ad.tolist(), "Bd": Bd[:, 0].tolist(),
        "closed_loop_eigenvalues": [[float(z.real), float(z.imag)] for z in eig],
        "spectral_radius": float(np.max(np.abs(eig))),
        "steady_state_offset_m_per_N": 1.0 / float(K[0]) if K[0] != 0 else None,
    }
    params = {"K": jnp.asarray(K), "x_ref": reference.array}
    return base.Controller("lqr", update, (), params, (), Tc, design)


def build(nominal, reference, *, update_interval_s, Q=None, R=None, bryson=None, K=None,
          seed=0):
    """Build the LQR controller from the nominal model and the reference."""
    Tc = base.check_positive("update_interval_s", update_interval_s)
    if K is not None:
        if Q is not None or R is not None or bryson is not None:
            raise ValueError("Give K (fixed gain), or weights (Q and R, or bryson), not both.")
        return fixed_gain(nominal, reference, Tc, K)
    Q, R = weights(Q, R, bryson)
    s = synthesize(float(nominal.mass), Tc, Q, R)
    K = s["K"][0]
    eig = s["closed_loop_eigenvalues"]
    design = {
        "law": "u_cmd = -K (y - x_ref); the plant applies clip(u_cmd, 0, F_max)",
        "update_interval_s": Tc, "Q": Q.tolist(), "R": R, "bryson": bryson,
        "Ad": s["Ad"].tolist(), "Bd": s["Bd"][:, 0].tolist(), "P": s["P"].tolist(),
        "K": K.tolist(), "K_position_N_per_m": float(K[0]),
        "K_velocity_N_s_per_m": float(K[1]),
        "closed_loop_eigenvalues": [[float(z.real), float(z.imag)] for z in eig],
        "spectral_radius": float(np.max(np.abs(eig))),
        "riccati_residual": s["riccati_residual"],
        "controllability_rank": s["controllability_rank"],
        "steady_state_offset_m_per_N": 1.0 / float(K[0]),
    }
    params = {"K": jnp.asarray(K), "x_ref": reference.array}
    return base.Controller("lqr", update, (), params, (), Tc, design)
