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


# --- measurement noise (Phase 3B) -----------------------------------------------------------
#
# The controller sees p_hat = p + n_p and v_hat = v + n_v, so e_hat = e - n_p and
#
#     u[k] = k z[k] + g n[k],      z[k+1] = A z[k] + B n[k],      n = (n_p, n_v)
#
# with A the noise-free closed loop above. n[k] is white with covariance
# S = diag(sigma_p^2, sigma_v^2) and independent of z[k].

def pid_noise_model(mass, Kp, Ki, Kd, T, effectiveness=1.0):
    """(A, B, k, g) of the PID loop driven by measurement noise, z = (e, v, I). The noisy
    error also enters the integral state: I[k+1] = I[k] + T (e[k] - n_p[k])."""
    A, _ = pid_closed_loop(mass, Kp, Ki, Kd, T, effectiveness)
    b, _ = _plant_columns(mass, T, effectiveness)
    k, g = np.array([Kp, -Kd, Ki]), np.array([-Kp, -Kd])
    B = np.zeros((3, 2))
    B[:2, :] = np.outer(b, g)
    B[2, 0] = -T
    return A, B, k, g


def lqr_noise_model(mass, K, T, effectiveness=1.0):
    """(A, B, k, g) of the fixed-gain loop u = K_p e_hat - K_v v_hat, z = (e, v)."""
    A, _ = lqr_closed_loop(mass, K, T, effectiveness)
    b, _ = _plant_columns(mass, T, effectiveness)
    k, g = np.array([K[0], -K[1]]), np.array([-K[0], -K[1]])
    return A, np.outer(b, g), k, g


def direct_command_std(Kp, Kv, sigma_p, sigma_v):
    """Standard deviation of the noise term of the command alone,
    sqrt(Kp^2 sigma_p^2 + Kv^2 sigma_v^2): the direct amplification, before the loop
    responds."""
    return math.hypot(Kp * sigma_p, Kv * sigma_v)


def noise_response(model, sigma_p, sigma_v, mass, T, dt=None, effectiveness=1.0):
    """Stationary second moments of an unsaturated, Schur-stable loop driven by white
    measurement noise. model = (A, B, k, g) from pid_noise_model or lqr_noise_model.

    P solves the discrete Lyapunov equation P = A P A' + B S B'. Returned:

      std_error_m, std_velocity_m_s   of the true state at the update instants
      std_error_sampled_m, std_velocity_sampled_m_s   RMS over the plant samples of a
                         controller period (step dt, default T), as metrics.py measures
      std_command_N      sqrt(k P k' + g S g')
      direct_std_N       sqrt(g S g'), the direct term alone
      lag1_autocorrelation   Cov(u[k+1], u[k]) / Var(u) = (k A P k' + k B S g') / Var(u)
      variation_N_per_s  E|u[k+1] - u[k]| / T = sqrt(2 / pi) sqrt(2 (Var u - Cov)) / T
                         (Gaussian)
      P                  the state covariance

    Raises ValueError if the loop is not Schur stable."""
    from scipy.linalg import solve_discrete_lyapunov
    A, B, k, g = model
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1.0:
        raise ValueError("the loop is not Schur stable; no stationary covariance")
    S = np.diag([sigma_p**2, sigma_v**2])
    P = solve_discrete_lyapunov(A, B @ S @ B.T)
    var_u = float(k @ P @ k + g @ S @ g)
    cov_u = float(k @ A @ P @ k + k @ B @ S @ g)
    n = 1 if dt is None else int(round(T / dt))
    var_e, var_v = 0.0, 0.0
    for i in range(n):
        tau = i * T / n
        ce, cv = -effectiveness * tau**2 / (2.0 * mass), effectiveness * tau / mass
        row_e, row_v = np.zeros(A.shape[0]), np.zeros(A.shape[0])
        row_e[:2], row_v[1] = [1.0, -tau], 1.0
        row_e, row_v = row_e + ce * k, row_v + cv * k
        var_e += float(row_e @ P @ row_e + ce**2 * (g @ S @ g)) / n
        var_v += float(row_v @ P @ row_v + cv**2 * (g @ S @ g)) / n
    return {"std_error_m": math.sqrt(P[0, 0]), "std_velocity_m_s": math.sqrt(P[1, 1]),
            "std_error_sampled_m": math.sqrt(var_e), "std_velocity_sampled_m_s": math.sqrt(var_v),
            "std_command_N": math.sqrt(var_u), "direct_std_N": math.sqrt(float(g @ S @ g)),
            "lag1_autocorrelation": cov_u / var_u if var_u > 0.0 else math.nan,
            "variation_N_per_s": math.sqrt(2.0 / math.pi)
            * math.sqrt(max(0.0, 2.0 * (var_u - cov_u))) / T,
            "P": P}


def clipped_gaussian_mean(mean, std, low=0.0):
    """E[max(low, X)] for X ~ N(mean, std^2): the mean thrust when a Gaussian command is
    clipped from below. It exceeds `mean`, so a loop without integral action must lower
    its mean command, i.e. shift its mean error, to keep the mean thrust in balance."""
    if std <= 0.0:
        return max(low, mean)
    from scipy.stats import norm
    a = (mean - low) / std
    return low + (mean - low) * norm.cdf(a) + std * norm.pdf(a)


# --- braking distance -----------------------------------------------------------------------

def stopping_distance(velocity, mass, F_d):
    """Distance travelled before stopping with zero thrust from a forward velocity:
    m v^2 / (2 |F_d|) (infinite if the force does not oppose the motion)."""
    if velocity <= 0.0:
        return 0.0
    return math.inf if F_d >= 0.0 else mass * velocity**2 / (2.0 * abs(F_d))


def braking_ratio(peak_velocity, mass, F_d, distance):
    """beta = m v_peak^2 / (2 |F_d| distance): the stopping distance from the peak
    velocity as a fraction of the commanded displacement."""
    return stopping_distance(peak_velocity, mass, F_d) / distance


def minimum_overshoot(distance, initial_velocity, mass, F_d):
    """Overshoot no controller can avoid when the mass starts `distance` short of the
    reference with a forward velocity: max(0, m v0^2 / (2 |F_d|) - distance)."""
    return max(0.0, stopping_distance(initial_velocity, mass, F_d) - distance)


# --- Phase 3C: update interval, sampled-data stability, optimization quality ---------------

def fast_eigenvalue_approx(Kv, T, mass, effectiveness=1.0):
    """First-order estimate of the fast eigenvalue of a sampled position loop with
    velocity gain K_v held over T: lambda ~ 1 - eta K_v T / m."""
    return 1.0 - effectiveness * Kv * T / mass


def fast_eigenvalue(A):
    """The most negative real part among the eigenvalues of a discrete loop matrix."""
    return float(np.min(np.real(np.linalg.eigvals(A))))


def pd_stability_limits(mass, Kp, Kv, effectiveness=1.0):
    """Exact Schur-stability limits of the sampled loop u = K_p e - K_v v on a point mass
    with a zero-order hold (no integral state). With a = eta K_p / m and c = eta K_v / m
    the characteristic polynomial of z = (e, v) is

        lambda^2 - (2 - c T - a T^2 / 2) lambda + (1 - c T + a T^2 / 2),

    and the Jury conditions give  p(1) = a T^2 > 0,  p(-1) = 4 - 2 c T > 0  and
    det < 1, i.e.  T < 2 m / (eta K_v)  (an eigenvalue leaves through -1: alternation) and
    T < 2 K_v / K_p  (a complex pair leaves the unit circle). Returns the two limits."""
    return {"flip_interval_s": 2.0 * mass / (effectiveness * Kv),
            "oscillatory_interval_s": 2.0 * Kv / Kp}


def flip_interval(loop, T_low, T_high):
    """Smallest update interval in [T_low, T_high] at which the discrete loop A = loop(T)
    has a real eigenvalue at -1. None if the most negative eigenvalue stays above -1 at
    T_high. Assumes it is above -1 at T_low and crosses once."""
    def fast(T):
        return fast_eigenvalue(loop(T))
    if fast(T_high) > -1.0:
        return None
    a, b = T_low, T_high
    for _ in range(60):
        mid = 0.5 * (a + b)
        a, b = (a, mid) if fast(mid) < -1.0 else (mid, b)
    return b


def lqr_gain(mass, T, Q, R):
    """(K_p, K_v) of the discrete LQR synthesized for the zero-order-hold model at T."""
    from .controllers import lqr
    K = lqr.synthesize(mass, T, np.asarray(Q, dtype=float), float(R))["K"][0]
    return float(K[0]), float(K[1])


def receding_horizon_offset(controller, F_d, tolerance=1e-7):
    """Static error at which the exact optimum of a receding-horizon controller's own
    problem commands the thrust that balances a constant force F_d < 0.

    The controller (MPC or MPPI design: same prediction model and cost) is at rest at
    error e with the holding duty as its previous command; the first move of the exact
    box-constrained optimum (mpc.reference_solution) is u_0(e). The equilibrium is the e
    with u_0(e) = -F_d, found by bisection. This is the offset a perfectly optimized
    controller with this cost and horizon would hold: the structural part of the offset.
    Returns NaN if no error in [0, 1 m] balances the force."""
    from .controllers import mpc
    F_max = float(controller.params["F_max"])
    p_ref = float(controller.params["x_ref"][0])
    hold = -F_d / F_max

    def first(e):
        plan, _ = mpc.reference_solution(controller, [p_ref - e, 0.0], d_prev=hold)
        return float(plan[0]) - hold

    lo, hi = 0.0, 1.0
    if first(lo) > 0.0 or first(hi) < 0.0:
        return math.nan
    while hi - lo > tolerance:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if first(mid) > 0.0 else (mid, hi)
    return 0.5 * (lo + hi)


def scaling_exponent(x, y):
    """Least-squares slope of log y against log x: the exponent b of y ~ x^b."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2:
        return math.nan
    return float(np.polyfit(np.log(x[keep]), np.log(y[keep]), 1)[0])


def nondominated(points):
    """Indices of the points (cost, loss) that no other point beats in both coordinates
    (lower is better; a point with a non-finite coordinate is never returned)."""
    pts = np.asarray(points, dtype=float)
    keep = []
    for i, (c, l) in enumerate(pts):
        if not (np.isfinite(c) and np.isfinite(l)):
            continue
        beaten = np.any((pts[:, 0] <= c) & (pts[:, 1] <= l)
                        & ((pts[:, 0] < c) | (pts[:, 1] < l)))
        if not beaten:
            keep.append(i)
    return keep
