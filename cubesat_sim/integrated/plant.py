"""Integrated plant: a rigid 6U CubeSat with four reaction wheels and one body-fixed,
one-directional thruster.

State (17 stored numbers, 16 degrees of freedom because |q| = 1):

    x = [ r (3) | v (3) | q (4) | w (3) | h (4) ]
    r  position of the centre of mass, inertial frame, m
    v  velocity, inertial frame, m/s
    q  orientation, body-to-inertial, [x, y, z, w] (scalar last): v_I = R(q) v_B
    w  angular velocity of the body relative to the inertial frame, body frame, rad/s
    h  angular momentum of each wheel about its spin axis relative to the body, N m s

Command u_cmd = [u_w (4), u_F]: requested wheel torques on the body (N m) and thrust (N).

Equations of motion (J is the inertia of the whole spacecraft with the wheels locked, A
the 3x4 matrix of wheel spin axes, so the total angular momentum in the body frame is
H_B = J w + A h and no rotor inertia is counted twice):

    r_dot = v
    m v_dot = R(q) b_T F + F_d
    q_dot = 1/2 q (x) [w, 0]
    J w_dot = -w x (J w + A h) + A u + r_T x (b_T F) + tau_ext
    h_dot = -u

Actuators (the plant applies its own limits, independently of the controller):

    F = eta_T * F_max * clip(u_F / F_max, 0, 1)            one-directional, averaged thrust
    u = eta_w * limit(clip(u_w, -u_max, u_max), h)         per wheel
    limit: a wheel at |h_i| >= h_max accepts no torque that would increase |h_i|

F_d is an external force in the inertial frame and tau_ext an external torque in the body
frame. b_T is the thrust direction and r_T the thrust application point in the body frame
(r_T = 0 in the baseline: the thrust line passes through the centre of mass and the
thruster produces no torque).

The same SpacecraftParams class describes the true plant (given to the simulator) and
the nominal model (given to the controllers); they are separate objects. eta_T, eta_w
are properties of the true plant (1 in the nominal model).

All functions are pure JAX. The "analysis" section holds closed-form helpers used by the
documentation and the tests; no controller calls them.
"""
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import quaternion as quat

R_, V_, Q_, W_, H_ = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 17)
NX, NU = 17, 5


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SpacecraftParams:
    mass: jax.Array                 # kg
    J: jax.Array                    # (3, 3) kg m^2, body frame, wheels locked
    J_inv: jax.Array                # (3, 3) inverse of J (computed once by make_plant)
    A: jax.Array                    # (3, 4) wheel spin axes in the body frame (columns)
    u_max: jax.Array                # N m, torque limit of each wheel
    h_max: jax.Array                # N m s, momentum capacity of each wheel
    rotor_inertia: jax.Array        # kg m^2 (wheel speed = h / rotor_inertia; logs only)
    F_max: jax.Array                # N, thrust command at which the duty cycle reaches 1
    thrust_axis: jax.Array          # (3,) unit vector b_T, body frame
    thrust_offset: jax.Array        # (3,) m, r_T, body frame
    thrust_effectiveness: jax.Array  # -, applied / commanded thrust inside the limits
    wheel_effectiveness: jax.Array   # (4,) -, applied / commanded wheel torque


def wheel_axes(beta_deg, azimuth_deg):
    """Distribution matrix (Navabi & Hosseini eq. 13): column i is the spin axis of wheel
    i, [cos b cos az_i, cos b sin az_i, sin b], b measured from the body xy plane."""
    b = np.radians(float(beta_deg))
    az = np.radians(np.asarray(azimuth_deg, dtype=float))
    return np.vstack([np.cos(b) * np.cos(az), np.cos(b) * np.sin(az),
                      np.sin(b) * np.ones_like(az)])


def make_plant(mass_kg, inertia_kg_m2, A, u_max_Nm, h_max_Nms, rotor_inertia_kg_m2, F_max_N,
               thrust_axis=(0.0, 0.0, 1.0), thrust_offset_m=(0.0, 0.0, 0.0),
               thrust_effectiveness=1.0, wheel_effectiveness=1.0):
    """Checked SpacecraftParams from Python numbers and arrays."""
    scalars = {"mass_kg": mass_kg, "u_max_Nm": u_max_Nm, "h_max_Nms": h_max_Nms,
               "rotor_inertia_kg_m2": rotor_inertia_kg_m2, "F_max_N": F_max_N,
               "thrust_effectiveness": thrust_effectiveness}
    for name, value in scalars.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be finite and positive")
    J = np.array(inertia_kg_m2, dtype=float)
    if J.shape != (3, 3) or not np.all(np.isfinite(J)) or not np.allclose(J, J.T, atol=1e-12):
        raise ValueError("inertia_kg_m2 must be a finite symmetric 3x3 matrix")
    moments = np.linalg.eigvalsh(J)
    if np.any(moments <= 0.0):
        raise ValueError("inertia_kg_m2 must be positive definite")
    if moments[2] > moments[0] + moments[1] + 1e-12:
        raise ValueError("inertia_kg_m2 violates the triangle inequality of a rigid body")
    A = np.array(A, dtype=float)
    if A.shape != (3, 4) or not np.all(np.isfinite(A)):
        raise ValueError("the wheel axis matrix must be 3x4")
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("the wheel axes do not give torque on all three body axes")
    b = np.array(thrust_axis, dtype=float)
    if b.shape != (3,) or not np.all(np.isfinite(b)) or np.linalg.norm(b) < 1e-9:
        raise ValueError("thrust_axis must be a nonzero 3-vector")
    r_T = np.array(thrust_offset_m, dtype=float)
    if r_T.shape != (3,) or not np.all(np.isfinite(r_T)):
        raise ValueError("thrust_offset_m must be a finite 3-vector")
    eta_w = np.broadcast_to(np.asarray(wheel_effectiveness, dtype=float), (4,)).copy()
    if not (np.all(np.isfinite(eta_w)) and np.all(eta_w >= 0.0)):
        raise ValueError("wheel_effectiveness must be finite and nonnegative")
    f = lambda value: jnp.asarray(value, dtype=float)
    return SpacecraftParams(f(mass_kg), f(J), f(np.linalg.inv(J)), f(A), f(u_max_Nm), f(h_max_Nms),
                            f(rotor_inertia_kg_m2), f(F_max_N), f(b / np.linalg.norm(b)),
                            f(r_T), f(thrust_effectiveness), f(eta_w))


def plant_to_dict(plant):
    return {"mass_kg": float(plant.mass), "inertia_kg_m2": np.asarray(plant.J).tolist(),
            "wheel_axes": np.asarray(plant.A).tolist(), "u_max_Nm": float(plant.u_max),
            "h_max_Nms": float(plant.h_max), "rotor_inertia_kg_m2": float(plant.rotor_inertia),
            "F_max_N": float(plant.F_max), "thrust_axis": np.asarray(plant.thrust_axis).tolist(),
            "thrust_offset_m": np.asarray(plant.thrust_offset).tolist(),
            "thrust_effectiveness": float(plant.thrust_effectiveness),
            "wheel_effectiveness": np.asarray(plant.wheel_effectiveness).tolist()}


def make_state(r=(0.0, 0.0, 0.0), v=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0),
               w=(0.0, 0.0, 0.0), h=(0.0, 0.0, 0.0, 0.0)):
    q = jnp.asarray(q, dtype=float)
    return jnp.concatenate([jnp.asarray(r, dtype=float), jnp.asarray(v, dtype=float),
                            q / jnp.linalg.norm(q), jnp.asarray(w, dtype=float),
                            jnp.asarray(h, dtype=float)])


# --- actuators ----------------------------------------------------------------------------

def duty_cycle(u_F, plant):
    """D = clip(u_F / F_max, 0, 1)."""
    return jnp.clip(u_F / plant.F_max, 0.0, 1.0)


def applied_thrust(u_F, plant):
    """F = eta_T * D * F_max."""
    return plant.thrust_effectiveness * duty_cycle(u_F, plant) * plant.F_max


def limited_wheel_torque(u_w, h, plant):
    """Wheel torque after the torque limit and the momentum limit, before eta_w."""
    u = jnp.clip(u_w, -plant.u_max, plant.u_max)
    # h_dot = -u: a wheel at its capacity accepts no torque that increases |h|.
    blocked = (jnp.abs(h) >= plant.h_max) & (u * h < 0.0)
    return jnp.where(blocked, 0.0, u)


def applied_wheel_torque(u_w, h, plant):
    return plant.wheel_effectiveness * limited_wheel_torque(u_w, h, plant)


def thrust_direction(q, plant):
    """Thrust direction in the inertial frame, R(q) b_T."""
    return quat.rotation_matrix(q) @ plant.thrust_axis


# --- dynamics -----------------------------------------------------------------------------

def state_derivative(x, u_cmd, F_ext, tau_ext, plant):
    """x_dot for a 5-element command, an inertial force and a body torque."""
    v, q, w, h = x[V_], x[Q_], x[W_], x[H_]
    F = applied_thrust(u_cmd[4], plant)
    u = applied_wheel_torque(u_cmd[:4], h, plant)
    force_body = plant.thrust_axis * F
    v_dot = (quat.rotation_matrix(q) @ force_body + F_ext) / plant.mass
    torque = (-jnp.cross(w, plant.J @ w + plant.A @ h) + plant.A @ u
              + jnp.cross(plant.thrust_offset, force_body) + tau_ext)
    w_dot = plant.J_inv @ torque
    return jnp.concatenate([v, v_dot, quat.kinematics(q, w), w_dot, -u])


def rk4_step_with_torque(x, u_cmd, F_ext, tau_ext, dt, plant):
    """One fixed step with the command and the external loads held constant.

    Returns (x_next, u_applied): u_applied is the RK4-weighted mean of the applied wheel
    torque over the step, so h_next = h - dt * u_applied exactly. It differs from the
    limited command only in a step where a wheel reaches its momentum limit. The
    quaternion is renormalized after the step; no other state is modified, so no
    momentum is added or removed outside the equations of motion. A wheel can pass its
    capacity by at most u_max * dt within the step in which it reaches it.
    """
    f = lambda s: state_derivative(s, u_cmd, F_ext, tau_ext, plant)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    slope = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    x_next = x + dt * slope
    return x_next.at[Q_].set(quat.normalize(x_next[Q_])), -slope[H_]


def rk4_step(x, u_cmd, F_ext, tau_ext, dt, plant):
    return rk4_step_with_torque(x, u_cmd, F_ext, tau_ext, dt, plant)[0]


def angular_momentum_inertial(x, plant):
    """Total angular momentum about the centre of mass, inertial frame: R (J w + A h)."""
    return quat.rotation_matrix(x[Q_]) @ (plant.J @ x[W_] + plant.A @ x[H_])


def linear_momentum(x, plant):
    return plant.mass * x[V_]


# --- references ---------------------------------------------------------------------------

def aligned_attitude(axis, thrust_axis, roll_deg=0.0):
    """Unit quaternion (scalar last, q4 >= 0) that rotates the body thrust axis b_T onto
    the inertial axis a by the shortest rotation, followed by a roll about a.

    The shortest rotation is undefined when a = -b_T; a fixed perpendicular axis is then
    used. Returns a numpy array.
    """
    a = np.asarray(axis, dtype=float)
    b = np.asarray(thrust_axis, dtype=float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = float(np.clip(a @ b, -1.0, 1.0))
    n = np.cross(b, a)
    if np.linalg.norm(n) < 1e-12:
        if c > 0.0:
            q = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            perp = np.cross(b, [1.0, 0.0, 0.0])
            if np.linalg.norm(perp) < 1e-6:
                perp = np.cross(b, [0.0, 1.0, 0.0])
            q = np.append(perp / np.linalg.norm(perp), 0.0)
    else:
        angle = math.acos(c)
        q = np.append(n / np.linalg.norm(n) * math.sin(angle / 2.0), math.cos(angle / 2.0))
    if roll_deg:
        half = math.radians(roll_deg) / 2.0
        roll = np.append(a * math.sin(half), math.cos(half))
        q = np.asarray(quat.quarternion_product(jnp.asarray(roll), jnp.asarray(q)))
    q = q / np.linalg.norm(q)
    return -q if q[3] < 0.0 else q


def axis_angle_quaternion(axis, angle_deg):
    axis = np.asarray(axis, dtype=float)
    half = math.radians(float(angle_deg)) / 2.0
    q = np.append(axis / np.linalg.norm(axis) * math.sin(half), math.cos(half))
    return q / np.linalg.norm(q)


# --- analysis: allocation, authority, local models (numpy, plain floats) -------------------

def allocation(A):
    """Minimum-norm allocation and the null space of the wheel array.

    Returns a dict: pinv (4x3, u = pinv tau gives A u = tau with the smallest |u|), rank,
    null (unit 4-vector with A null = 0), projector (4x4 onto the range of A^T).
    """
    A = np.asarray(A, dtype=float)
    pinv = np.linalg.pinv(A)
    _, s, Vt = np.linalg.svd(A)
    null = Vt[-1] / np.linalg.norm(Vt[-1])
    null = null * (1.0 if null[0] >= 0.0 else -1.0)      # sign convention: first entry positive
    return {"pinv": pinv, "rank": int(np.sum(s > 1e-12 * s[0])), "null": null,
            "projector": pinv @ A, "singular_values": s}


def torque_authority(plant):
    """Largest body torque (N m) the wheels can produce along each body axis and along the
    worst direction, with every wheel inside +/- u_max.

    Along a direction d the largest torque t d with |pinv-free| allocation is the linear
    program max t s.t. A u = t d, |u_i| <= u_max; for this pyramid the minimum-norm
    allocation already saturates all four wheels together along the body axes.
    """
    from scipy.optimize import linprog
    A, u_max = np.asarray(plant.A, dtype=float), float(plant.u_max)

    def along(d):
        # variables [u (4), t]; maximize t
        res = linprog(c=[0, 0, 0, 0, -1.0], A_eq=np.hstack([A, -np.asarray(d)[:, None]]),
                      b_eq=np.zeros(3), bounds=[(-u_max, u_max)] * 4 + [(0, None)])
        return float(res.x[4])

    axes = {name: along(d) for name, d in zip("xyz", np.eye(3))}
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(2000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    worst = min(along(d) for d in directions[:400])
    J = np.asarray(plant.J, dtype=float)
    return {"torque_Nm": axes, "worst_direction_torque_Nm": worst,
            "angular_acceleration_rad_s2": {k: axes[k] / J[i, i]
                                            for i, k in enumerate("xyz")}}


def momentum_capacity(plant):
    """Largest body-frame angular momentum (N m s) the wheels can absorb along each body
    axis from h = 0 (same linear program as torque_authority with h_max)."""
    from scipy.optimize import linprog
    A, h_max = np.asarray(plant.A, dtype=float), float(plant.h_max)
    out = {}
    for name, d in zip("xyz", np.eye(3)):
        res = linprog(c=[0, 0, 0, 0, -1.0], A_eq=np.hstack([A, -d[:, None]]), b_eq=np.zeros(3),
                      bounds=[(-h_max, h_max)] * 4 + [(0, None)])
        out[name] = float(res.x[4])
    return out


def saturation_time(plant, torque_body_Nm, h0=None):
    """Time (s) until the first wheel reaches h_max when the attitude is held fixed against
    a constant external body torque tau: the wheels must absorb it, A u = -tau, so with
    the minimum-norm allocation h(t) = h0 + pinv(A) tau t. Infinite for zero torque."""
    rate = allocation(plant.A)["pinv"] @ np.asarray(torque_body_Nm, dtype=float)
    h0 = np.zeros(4) if h0 is None else np.asarray(h0, dtype=float)
    h_max = float(plant.h_max)
    times = [((h_max * np.sign(r) - h) / r) for r, h in zip(rate, h0) if abs(r) > 0.0]
    return float(min(times)) if times else math.inf


def useful_thrust(q, q_ref, plant):
    """(axial fraction, lateral fraction) of the thrust for attitude q when q_ref aligns
    the thrust axis with the positioning axis: cos and sin of the thrust-axis error."""
    a = np.asarray(thrust_direction(jnp.asarray(q_ref), plant))
    d = np.asarray(thrust_direction(jnp.asarray(q), plant))
    c = float(np.clip(a @ d, -1.0, 1.0))
    return c, math.sqrt(max(0.0, 1.0 - c * c))


def attitude_linearization(plant, h0=None):
    """Local attitude model about a fixed attitude at rest, state [theta (3), w (3)] with
    theta the small body-frame rotation error and input the body torque tau = A u:

        theta_dot = w,    J w_dot = -w x (A h0) + tau      (first order in w)

    Returns (A_c, B_c) as numpy arrays (6x6, 6x3). h0 is the wheel momentum at the
    operating point; it couples the axes gyroscopically.
    """
    J = np.asarray(plant.J, dtype=float)
    hb = np.asarray(plant.A, dtype=float) @ (np.zeros(4) if h0 is None else np.asarray(h0))
    skew = np.array([[0, -hb[2], hb[1]], [hb[2], 0, -hb[0]], [-hb[1], hb[0], 0]])
    # -w x hb = hb x w = skew(hb) w
    A_c = np.block([[np.zeros((3, 3)), np.eye(3)],
                    [np.zeros((3, 3)), np.linalg.solve(J, skew)]])
    B_c = np.vstack([np.zeros((3, 3)), np.linalg.inv(J)])
    return A_c, B_c
