"""Pieces shared by the integrated controllers: errors, allocation, the thrust gate."""
import math

import jax.numpy as jnp
import numpy as np

from ... import quaternion as quat
from ...controllers import base
from ..plant import H_, Q_, R_, V_, W_, allocation

DEG = math.pi / 180.0


def model_params(nominal, reference, Tc):
    """Traced parameters every integrated controller holds: the nominal model, the
    reference and the minimum-norm wheel allocation."""
    alloc = allocation(nominal.A)
    f = lambda v: jnp.asarray(v, dtype=float)
    return {"plant": nominal, "axis": f(reference.axis), "x_ref": reference.array,
            "q_ref": f(reference.q_ref), "pinv": f(alloc["pinv"]),
            "projector": f(alloc["projector"]), "Tc": f(Tc)}


def attitude_error(q, q_ref):
    """Rotation-error vector e_R (rad for small errors) from the current attitude to the
    reference, in the body frame: e_R = 2 vec(conj(q) (x) q_ref) with the sign chosen so
    that the scalar part is nonnegative (q and -q are the same attitude; this takes the
    short way round)."""
    q_err = quat.quarternion_product(quat.conjugate(q), q_ref)
    q_err = jnp.where(q_err[3] < 0.0, -q_err, q_err)
    return 2.0 * q_err[:3]


def axial_state(y, axis):
    """[p, v] along the positioning axis."""
    return jnp.stack([axis @ y[R_], axis @ y[V_]])


def alignment(q, params):
    """cos of the angle between the thrust axis R(q) b_T and the positioning axis."""
    return params["axis"] @ (quat.rotation_matrix(q) @ params["plant"].thrust_axis)


def limit_norm(e, bound):
    """e scaled down to norm `bound` if longer (bound may be infinite)."""
    norm = jnp.sqrt(e @ e + 1e-300)
    return e * jnp.minimum(1.0, bound / norm)


def check_gate(thrust_gate_deg):
    """cos of the gate angle; None disables the gate (thrust at any attitude)."""
    if thrust_gate_deg is None:
        return -2.0, None
    gate = base.check_positive("thrust_gate_deg", thrust_gate_deg)
    if gate > 180.0:
        raise ValueError("thrust_gate_deg must be at most 180.")
    return math.cos(gate * DEG), gate


def check_rate_limit(max_rate_deg_s):
    if max_rate_deg_s is None:
        return math.inf, None
    rate = base.check_positive("max_rate_deg_s", max_rate_deg_s)
    return rate * DEG, rate
