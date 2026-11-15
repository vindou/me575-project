import jax.numpy as jnp
import numpy as np
import scipy.linalg

from . import quaternion as quat
from .mpc import mpc_controller
from .mppi import mppi_controller
from .thruster_control import THRUSTER_CONTROLLERS


def attitude_error(q_current, q_target):
    """Return conjugate(q_current) ⊗ q_target for unit quaternions."""
    q_current_conjugate = quat.conjugate(q_current)
    return quat.quarternion_product(q_current_conjugate, q_target)


def pd_gains(J, Kp=None, Kd=None, *, wn_rad_s=None, zeta=None):
    """Resolve manual gains or inertia-scaled small-angle PD gains.

    Automatic mode uses scalar wn and zeta: Kp = wn**2 * J,
    Kd = 2*zeta*wn * J. This is a local, unsaturated design; it does not
    cancel gyroscopic coupling or enforce a body-rate limit.
    """
    if Kp is not None or Kd is not None:
        if Kp is None or Kd is None:
            raise ValueError("Provide both Kp and Kd for manual tuning.")
        if wn_rad_s is not None or zeta is not None:
            raise ValueError("Choose manual Kp/Kd or automatic wn_rad_s/zeta, not both.")
        Kp, Kd = jnp.asarray(Kp), jnp.asarray(Kd)
    else:
        wn = 0.2 if wn_rad_s is None else float(wn_rad_s)
        damping = 1.0 if zeta is None else float(zeta)
        if not bool(jnp.isfinite(wn)) or wn <= 0:
            raise ValueError("wn_rad_s must be finite and positive.")
        if not bool(jnp.isfinite(damping)) or damping <= 0:
            raise ValueError("zeta must be finite and positive.")
        Kp = wn**2 * jnp.asarray(J)
        Kd = 2.0 * damping * wn * jnp.asarray(J)
    if Kp.shape != (3, 3) or Kd.shape != (3, 3):
        raise ValueError("Kp and Kd must both be 3x3 matrices.")
    if not bool(jnp.all(jnp.isfinite(Kp))) or not bool(jnp.all(jnp.isfinite(Kd))):
        raise ValueError("Kp and Kd must contain only finite values.")
    return Kp, Kd


def pd_controller(cfg, q_target, Kp=None, Kd=None, *, wn_rad_s=None, zeta=None):
    """Build a fixed-target PD controller using automatic or manual gains.

    The returned command(t, x) maps the current state to four wheel torques.
    State layout: x = [q (4), omega (3), h (4)], with body rates in rad/s.
    """
    # Prepare the fixed target and gains once before the simulation.
    q_target = jnp.asarray(q_target)
    q_target = q_target / jnp.linalg.norm(q_target)

    gain_mode = "automatic" if Kp is None and Kd is None else "manual"
    Kp, Kd = pd_gains(cfg.body.J, Kp, Kd, wn_rad_s=wn_rad_s, zeta=zeta)

    A = cfg.wheels.A
    # For this full-row-rank geometry, pinv(A) = A.T @ inv(A @ A.T).
    allocation = jnp.linalg.pinv(A)

    # The simulator calls this function at the start of each time step.
    def command(t, x):
        # Read the current attitude and body angular velocity from the state.
        q = x[0:4]
        omega = x[4:7]

        # Compute the rotation from the current attitude to the target.
        q_error = attitude_error(q, q_target)
        # Select the equivalent quaternion with a nonnegative scalar part.
        q_error = jnp.where(q_error[3] < 0.0, -q_error, q_error)
        # Near the target, this approximates the rotation-error vector in radians.
        e_R = 2.0 * q_error[:3]

        # Positive proportional feedback follows the current-to-target error.
        # Rate damping assumes a fixed target with zero desired angular velocity.
        tau_cmd = Kp @ e_R - Kd @ omega

        # Allocate body torque to four wheels; the plant applies actuator limits.
        u_cmd = allocation @ tau_cmd

        return u_cmd

    # Save the actual matrices so runs remain reproducible after plant changes.
    command.design_info = {"mode": gain_mode, "Kp": Kp.tolist(), "Kd": Kd.tolist()}
    return command


def _diag_weights(value, n, name, *, allow_zero):
    """Accept a scalar or n diagonal entries and return an n x n diagonal matrix."""
    d = np.full(n, float(value)) if np.ndim(value) == 0 else np.asarray(value, dtype=float)
    if d.shape != (n,):
        raise ValueError(f"{name} must be a scalar or a list of {n} values.")
    if not np.all(np.isfinite(d)) or np.any(d < 0) or (not allow_zero and np.any(d == 0)):
        sign = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} entries must be finite and {sign}.")
    return np.diag(d)


def lqr_double_integrator(Q=0.1, R=100.0):
    """LQR gains for the three-axis double integrator xi_dot = A xi + B v.

    xi = [q_v - q_v,d, q_v_dot] (6 states) and v = q_v_ddot (3 inputs), the linear system
    left after feedback linearization (Navabi & Hosseini eqs. 36-37). Q is 6x6 and R is
    3x3, each given as a scalar or its diagonal. Returns (K1, K2, Q, R) with
    v = -K1 e - K2 e_dot (eq. 38). The paper's Q = 0.1 I, R = 100 I gives
    K1 = 0.0316 I and K2 = 0.2535 I (eqs. 47-50).
    """
    Q = _diag_weights(Q, 6, "Q", allow_zero=True)
    R = _diag_weights(R, 3, "R", allow_zero=False)
    # A zero attitude weight leaves the error unobservable in the cost (no stabilizing P).
    if np.any(np.diag(Q)[:3] == 0):
        raise ValueError("The first three Q entries (attitude error) must be positive.")
    A_lin = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), np.zeros((3, 3))]])
    B_lin = np.vstack([np.zeros((3, 3)), np.eye(3)])
    P = scipy.linalg.solve_continuous_are(A_lin, B_lin, Q, R)
    K = np.linalg.solve(R, B_lin.T @ P)
    return K[:, :3], K[:, 3:], Q, R


def fl_terms(x, J, A):
    """Feedback-linearization terms of q_v_ddot = D(x) + E(x) T_C.

    From q_v_dot = 0.5 M w with M = q4 I + [q_v]x, one more derivative gives
    D = 0.5 M_dot w + 0.5 M J^-1 (-w x (J w + A h)) and E = 0.5 M J^-1. This is the
    general form of the paper's eqs. (26)-(31); the paper writes E element by element
    for a diagonal J. Returns (D, M, q_v_dot); E is applied as 0.5 M J^-1.
    """
    q, w, h = x[0:4], x[4:7], x[7:]
    q_dot = quat.kinematics(q, w)
    q_v, q4 = q[:3], q[3]
    q_v_dot, q4_dot = q_dot[:3], q_dot[3]
    M = q4 * jnp.eye(3) + quat.skew(q_v)
    M_dot = q4_dot * jnp.eye(3) + quat.skew(q_v_dot)
    # Body angular acceleration with zero control torque (eq. 11 with T_C = 0).
    w_dot_free = jnp.linalg.solve(J, -jnp.cross(w, J @ w + A @ h))
    D = 0.5 * M_dot @ w + 0.5 * M @ w_dot_free
    return D, M, q_v_dot


def fl_lqr_controller(cfg, q_target, Q=0.1, R=100.0):
    """Quaternion input-output feedback linearization with LQR (Navabi & Hosseini).

    Each step: v = -K1 (q_v - q_v,d) - K2 q_v_dot (eq. 38), then the body torque
    T_C = E^-1 (v - D) = 2 J M^-1 (v - D) (eq. 34), which makes q_v_ddot = v exactly when
    the model is exact and no actuator limit is active. T_C is allocated to the wheels with
    the minimum-norm solution pinv(A) T_C, the same as the paper's eq. (21).

    The error is the component difference of the absolute quaternions, as in the paper,
    not the error quaternion that pd uses. E is singular when q4 = 0 (a 180 deg rotation
    from the inertial frame), so the law is valid only while the attitude stays in q4 > 0.
    """
    q_target = jnp.asarray(q_target)
    q_target = q_target / jnp.linalg.norm(q_target)
    # q and -q are the same attitude; use the one in the q4 >= 0 hemisphere.
    q_target = jnp.where(q_target[3] < 0.0, -q_target, q_target)
    q_v_target = q_target[:3]

    K1_np, K2_np, Q_np, R_np = lqr_double_integrator(Q, R)
    K1, K2 = jnp.asarray(K1_np), jnp.asarray(K2_np)
    J, A = cfg.body.J, cfg.wheels.A
    allocation = jnp.linalg.pinv(A)

    def command(t, x):
        D, M, q_v_dot = fl_terms(x, J, A)
        # Outer loop: LQR on the linearized double integrator.
        v = -K1 @ (x[0:3] - q_v_target) - K2 @ q_v_dot
        # Inner loop: cancel D and invert E = 0.5 M J^-1 without forming an inverse.
        tau_cmd = 2.0 * J @ jnp.linalg.solve(M, v - D)
        return allocation @ tau_cmd

    # For diagonal Q and R each axis is s^2 + K2 s + K1 = 0.
    wn = np.sqrt(np.diag(K1_np))
    command.design_info = {
        "Q_diag": np.diag(Q_np).tolist(), "R_diag": np.diag(R_np).tolist(),
        "K1": K1_np.tolist(), "K2": K2_np.tolist(),
        "wn_rad_s": wn.tolist(), "zeta": (np.diag(K2_np) / (2.0 * wn)).tolist(),
    }
    return command


# Add each controller factory here: factory(cfg, q_target, **parameters).
# Every factory must return command(t, x) with four wheel torque commands.
CONTROLLERS = {
    "pd": pd_controller,
    "fl_lqr": fl_lqr_controller,
    "mpc": mpc_controller,
    "mppi": mppi_controller,
}


# Controllers offered for each plant model (the `model:` key of the plant config).
CONTROLLERS_BY_MODEL = {
    "attitude": CONTROLLERS,
    "thruster_1d": THRUSTER_CONTROLLERS,
}
