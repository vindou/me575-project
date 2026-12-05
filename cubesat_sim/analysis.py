"""Closed-form and linear analysis used to explain the experiments (Phase 3A).

Nothing here is used by a controller or by the simulator. Every function describes the
UNSATURATED loop around an interior equilibrium (0 < applied thrust < limit) unless it
says otherwise; the implemented loops saturate, so these results are local. They predict
small-signal behaviour and say nothing about large maneuvers.

Model. Error e = p_ref - p, velocity v (v_ref = 0), true mass m, thrust effectiveness
eta, controller period T (zero-order hold), external force F_d:

    e[k+1] = e[k] - T v[k] - T^2 / (2 m) (eta u[k] + F_d)
    v[k+1] = v[k] + T / m (eta u[k] + F_d)

PID (controllers/pid.py):   u = Kp e + Ki I - Kd v,   I[k+1] = I[k] + T e[k]
LQR (controllers/lqr.py):   u = K_p e - K_v v

Derivations: docs/phase3a_analysis.md. Checked against simulations in
tests/test_analysis.py.
"""
import math

import numpy as np


# --- continuous-time PID loop ---------------------------------------------------------------

def pid_poles_continuous(mass, Kp, Ki, Kd, effectiveness=1.0):
    """Roots of m s^3 + eta (Kd s^2 + Kp s + Ki)."""
    return np.roots([mass, effectiveness * Kd, effectiveness * Kp, effectiveness * Ki])


def pid_critical_mass(Kp, Ki, Kd, effectiveness=1.0):
    """Routh-Hurwitz: the continuous unsaturated loop is asymptotically stable iff
    m < eta Kd Kp / Ki. Returns that mass."""
    return effectiveness * Kd * Kp / Ki


# --- discrete-time loops at the controller period ------------------------------------------

def _plant_columns(mass, T, effectiveness):
    """Effect of a force held over T on (e, v): (input column for u, column for F_d)."""
    force = np.array([-T**2 / (2.0 * mass), T / mass])
    return effectiveness * force, force


def pid_closed_loop(mass, Kp, Ki, Kd, T, effectiveness=1.0):
    """(A, E) of z[k+1] = A z[k] + E F_d for z = (e, v, I)."""
    b, g = _plant_columns(mass, T, effectiveness)
    A = np.array([[1.0, -T, 0.0], [0.0, 1.0, 0.0], [T, 0.0, 1.0]])
    A[:2, :] += np.outer(b, [Kp, -Kd, Ki])
    return A, np.array([g[0], g[1], 0.0])


def lqr_closed_loop(mass, K, T, effectiveness=1.0):
    """(A, E) of z[k+1] = A z[k] + E F_d for z = (e, v), K = (K_p, K_v) the fixed gain."""
    b, g = _plant_columns(mass, T, effectiveness)
    A = np.array([[1.0, -T], [0.0, 1.0]]) + np.outer(b, [K[0], -K[1]])
    return A, g


def modes(A, T):
    """Eigenvalues of a discrete loop with its spectral radius, the time constant of the
    slowest mode -T / ln(rho) (infinite if rho >= 1) and whether it is Schur stable."""
    eig = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(eig)))
    return {"eigenvalues": eig, "spectral_radius": rho, "stable": rho < 1.0,
            "slowest_time_constant_s": -T / math.log(rho) if 0.0 < rho < 1.0 else math.inf,
            "time_constants_s": np.sort([-T / math.log(abs(z)) if 0.0 < abs(z) < 1.0
                                         else math.inf for z in eig])}


def flip_mass(loop, mass_low, mass_high):
    """Largest mass in [mass_low, mass_high] at which the discrete loop A = loop(mass) has
    a real eigenvalue at -1 (the sampled loop becomes unstable below it through an
    alternating mode, fast eigenvalue ~ 1 - eta K_v T / m). None if the most negative
    eigenvalue stays above -1 at mass_low. Assumes it is above -1 at mass_high."""
    def fast(mass):
        return float(np.min(np.real(np.linalg.eigvals(loop(mass)))))
    if fast(mass_low) > -1.0:
        return None
    a, b = mass_low, mass_high
    for _ in range(60):
        mid = 0.5 * (a + b)
        a, b = (mid, b) if fast(mid) < -1.0 else (a, mid)
    return b


def lqr_offset(K_position, F_d, effectiveness=1.0):
    """Steady error of the LQR loop against a constant force: eta K_p e = -F_d."""
    return -F_d / (effectiveness * K_position)


def pid_integral_equilibrium(Ki, F_d, effectiveness=1.0):
    """Integral state at which the PID holds a constant force with zero error."""
    return -F_d / (effectiveness * Ki)


# --- response to a sinusoidal force ---------------------------------------------------------

def disturbance_response(A, mass, T, frequency_hz, dt=None):
    """Error response of a discrete loop (A from pid_closed_loop or lqr_closed_loop) to
    the force sin(2 pi f t), as the complex phasor X with e(t) ~ Im(X exp(j 2 pi f t)):
    |X| is the gain in m/N and arg X the phase of the error relative to the force
    (the convention of metrics.harmonic_response).

    The force is held over plant steps of dt (as the simulator does; dt must divide T;
    default one step per period), and the controller's command over T. The returned
    phasor is that of the fundamental of the error sampled every dt.
    """
    n = 1 if dt is None else int(round(T / dt))
    dt = T / n
    w = 2.0 * math.pi * frequency_hz
    size = A.shape[0]
    # exact motion of (e, v) over one plant step under a constant force f: x+ = S x + g f
    S = np.array([[1.0, -dt], [0.0, 1.0]])
    g = np.array([-dt**2 / (2.0 * mass), dt / mass])
    # forcing column of the period: sum_i S^(n-1-i) g exp(j w i dt), in (e, v)
    gamma = np.zeros(2, dtype=complex)
    partial = []                                  # effect of the force up to sub-step i
    for i in range(n):
        partial.append(gamma.copy())
        gamma = S @ gamma + g * np.exp(1j * w * i * dt)
    E = np.zeros(size, dtype=complex)
    E[:2] = gamma
    X = np.linalg.solve(np.exp(1j * w * T) * np.eye(size) - A, E)
    if n == 1:
        return X[0]
    # between controller updates the command is held: the same closed-loop column acts
    # for i sub-steps. Recover it from A: A = F + b k, with F the open-loop map.
    F = np.eye(size)
    F[0, 1] = -T
    if size == 3:
        F[2, 0] = T
    bk = A - F                                    # rows 0, 1: (force column over T) x gain
    gain_row = bk[1, :] * mass / T                # eta k  (v row is  T / m  times it)
    fundamental = 0.0
    for i in range(n):
        ti = i * dt
        col = np.array([-ti**2 / (2.0 * mass), ti / mass])
        open_loop = np.array([X[0] - ti * X[1], X[1]])
        xi = open_loop + col * (gain_row @ X) + partial[i]
        fundamental += xi[0] * np.exp(-1j * w * ti)
    return fundamental / n


def pid_response_continuous(mass, Kp, Ki, Kd, frequency_hz, effectiveness=1.0):
    """E(s) / F_d(s) = -s / (m s^3 + eta (Kd s^2 + Kp s + Ki)) at s = j 2 pi f."""
    s = 2j * math.pi * frequency_hz
    return -s / (mass * s**3 + effectiveness * (Kd * s**2 + Kp * s + Ki))


def lqr_response_continuous(mass, K, frequency_hz, effectiveness=1.0):
    """E(s) / F_d(s) = -1 / (m s^2 + eta (K_v s + K_p)) at s = j 2 pi f."""
    s = 2j * math.pi * frequency_hz
    return -1.0 / (mass * s**2 + effectiveness * (K[1] * s + K[0]))


# --- maneuver references --------------------------------------------------------------------

def bang_coast(distance, mass, F_cap, F_d, t):
    """Position and velocity of the time-optimal rest-to-rest move over `distance`:
    full thrust F_cap until the switch, then no thrust (the external force brakes).
    Requires -F_cap < F_d < 0. Returns (p, v, t_switch, t_total) for the times t."""
    a_f, a_b = (F_cap + F_d) / mass, -F_d / mass
    if not (a_f > 0.0 and a_b > 0.0):
        raise ValueError("bang_coast needs -F_cap < F_d < 0")
    v_peak = math.sqrt(2.0 * distance / (1.0 / a_f + 1.0 / a_b))
    t_s, t_total = v_peak / a_f, v_peak / a_f + v_peak / a_b
    t = np.asarray(t, dtype=float)
    p = np.where(t <= t_s, 0.5 * a_f * t**2,
                 np.where(t <= t_total,
                          0.5 * a_f * t_s**2 + v_peak * (t - t_s) - 0.5 * a_b * (t - t_s) ** 2,
                          distance))
    v = np.where(t <= t_s, a_f * t, np.where(t <= t_total, v_peak - a_b * (t - t_s), 0.0))
    return p, v, t_s, t_total


def coast_overshoot(error, velocity, mass, F_d):
    """Overshoot that is already unavoidable at a state with error e = p_ref - p > 0 and
    forward velocity v > 0: with zero thrust the mass travels v^2 m / (2 |F_d|) before it
    stops, so it passes the reference by max(0, d_stop - e). Infinite if F_d >= 0."""
    if F_d >= 0.0:
        return math.inf if velocity > 0.0 else 0.0
    return max(0.0, mass * velocity**2 / (2.0 * abs(F_d)) - error)


def pulse_velocity_change(force, duration, mass):
    """Momentum balance: an uncompensated force pulse changes the velocity by F t / m."""
    return force * duration / mass
