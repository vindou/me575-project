# Phase 3B: analytical results used to explain the experiments

Code: `cubesat_sim/analysis.py` (section "measurement noise" and "braking distance").
Everything here describes the **unsaturated** sampled-data loop around the rest
equilibrium unless it says otherwise. The implemented loops clip the thrust at zero and
at $F_{\max}$, so the results are local: they are compared with simulations where the
thrust stays inside its limits, and the departures outside that regime are explained in
[phase3b_results.md](phase3b_results.md). Nothing here is a stability guarantee for the
saturated loop. Notation and the noise-free loop matrices are those of
[phase3a_analysis.md](phase3a_analysis.md), Section 5.

## 1. Loop driven by measurement noise

Error $e = p_\text{ref} - p$, velocity $v$, mass $m$, effectiveness $\eta$, controller
period $T$. Over one period with the command $u_k$ held,

$$e_{k+1} = e_k - T v_k - \frac{T^2}{2m}(\eta u_k + F_d), \qquad
v_{k+1} = v_k + \frac{T}{m}(\eta u_k + F_d).$$

The controller sees $\hat p = p + \eta_p$, $\hat v = v + \eta_v$, so
$\hat e = e - \eta_p$. For the fixed-gain law (LQR, and MPC or MPPI through their local
gains) and for the PID,

$$u_k = K_p \hat e_k - K_v \hat v_k \;(+ K_i I_k), \qquad I_{k+1} = I_k + T \hat e_k .$$

With $z = (e, v)$ or $(e, v, I)$, deviations from the equilibrium obey

$$z_{k+1} = A z_k + B \eta_k, \qquad u_k = k z_k + g \eta_k, \qquad
g = (-K_p,\ -K_v),$$

where $A$ is the noise-free closed loop, $k = (K_p, -K_v)$ or $(K_p, -K_d, K_i)$,
$B = b\,g$ on the plant rows with $b = \eta\,(-T^2/2m,\ T/m)^\top$, and the integral
row of $B$ is $(-T,\ 0)$: the PID integrates the *measured* error.

## 2. Stationary covariance

For white noise with $\Sigma_\eta = \operatorname{diag}(\sigma_p^2, \sigma_v^2)$ and a
Schur-stable $A$, the state covariance is the solution of the discrete Lyapunov equation

$$P = A P A^\top + B \Sigma_\eta B^\top .$$

$z_k$ depends on $\eta_0 \dots \eta_{k-1}$ only, so it is independent of $\eta_k$ and

$$\operatorname{Var}(u) = k P k^\top + g \Sigma_\eta g^\top, \qquad
\operatorname{Cov}(u_{k+1}, u_k) = k A P k^\top + k B \Sigma_\eta g^\top .$$

The second term of the variance is the **direct** amplification
$K_p^2 \sigma_p^2 + K_v^2 \sigma_v^2$; the first is what the loop adds by reacting to the
motion its own noisy commands caused. For the four PID and LQR designs the loop term
raises $\sigma_u$ by 19 to 43 % over the direct value.

Thrust variation. For a Gaussian command,
$\mathbb E\lvert u_{k+1} - u_k\rvert = \sqrt{2/\pi}\,\sqrt{2(\operatorname{Var}u - \operatorname{Cov}(u_{k+1},u_k))}$,
and the variation rate is this divided by $T$. The lag-one autocorrelation
$\operatorname{Cov}/\operatorname{Var}$ is negative (−0.29 to −0.50): a noise sample that
raises the command also accelerates the mass, and the next command takes part of it back.

Between updates. The metrics sample the true state every plant step. At a time $\tau$
after an update, $\delta e = \delta e_k - \tau\,\delta v_k - \eta\tau^2/(2m)\,\delta u_k$;
its variance follows from $P$ and $\Sigma_\eta$, and `noise_response` averages it over
the plant samples of a period (`std_error_sampled_m`). For these designs it differs from
the value at the update instants by less than 0.1 %.

Because the system is linear, standard deviations scale with the noise level and the
two channels add in variance.

Checks: Monte Carlo of the linear recursion (tests); the simulator at low noise
(test, and Diagnostic N2: all ratios 0.99 to 1.01).

## 3. Why position noise is attenuated and velocity noise is not

For the fixed-gain loop the position noise enters the command with the gain $K_p$
(0.37 to 0.96 N/m), the velocity noise with $K_v$ (12.8 to 22.1 N s/m). One millimetre
of position noise gives 0.4 to 1.0 mN directly; 0.1 mm/s of velocity noise gives 1.3 to
2.2 mN. In units of the characteristic scales (1 m and 0.04 m/s), 1 % of velocity noise
moves the command as much as 0.9 to 1.4 % of position noise.

The loop is slow compared with the update rate (dominant time constants 22 to 33 s
against $T$ = 0.5 s), so the plant averages the white command noise: the true error
fluctuates by only 0.09 to 0.11 mm per millimetre of position noise.

A lower position gain reduces the direct term but also the restoring force, so the
error fluctuation caused by *velocity* noise is larger for the ensemble designs (0.29
against 0.24 mm per 0.1 mm/s).

## 4. Clipping at zero thrust and the bias it causes

The equilibrium thrust is $-F_d$ = 10 mN. Once $\sigma_u$ is comparable with it, the
command is regularly negative and is clipped to zero. For a Gaussian command with mean
$\mu$ the mean applied thrust is

$$\mathbb E[\max(0, u)] = \mu\,\Phi(\mu/\sigma_u) + \sigma_u\,\varphi(\mu/\sigma_u) > \mu .$$

In a stationary state the mean applied thrust must equal $-F_d/\eta$. A law without
integral action has $\mu = K_p\,\bar e$, so its mean error must fall from the noise-free
offset $-F_d/(\eta K_p)$ to the value that solves

$$\mathbb E[\max(0, K_p \bar e + \sigma_u \xi)] = -F_d/\eta,$$

and becomes negative (the mass sits beyond the reference) when $\sigma_u$ exceeds
$\sqrt{2\pi}\,\lvert F_d\rvert/\eta \approx 25$ mN. `clipped_gaussian_mean` evaluates the
expectation; the analysis script solves for $\bar e$ using the unsaturated $\sigma_u$.
This is an approximation: clipping also changes the loop that produces $\sigma_u$.

An ideal integral state would absorb this shift in the mean command at the rate of the
PID's slow mode (1250 to 1424 s). The PID under test does not: its anti-windup rule
skips the integral update whenever the command is outside the thrust limits, so under
clipping it integrates the measured error only at the updates with a positive command.
Those updates are a biased sample (a positive command goes with a positive measured
error), the integral state settles where the mean of that sample is zero, and the mean
of the true error is then negative. The bias of the PID under strong noise is therefore
permanent. This was written after the runs; the text recorded before them expected a
transient. A diagnostic run confirms it (results document, Section 12).

Zero-mean noise therefore produces a steady bias through the one-sided actuator. It is
not a property of the noise.

## 5. Braking distance

With zero thrust the force $F_d < 0$ decelerates a mass moving at $v > 0$ by
$\lvert F_d\rvert/m$; it stops after

$$d_\text{stop} = \frac{m v^2}{2\lvert F_d\rvert}.$$

- **Committed overshoot.** At the instant of peak forward speed the net force changes
  sign. If the distance left to the reference there is $d_\text{left}$, the overshoot
  is at least $d_\text{stop}(v_\text{peak}) - d_\text{left}$, with equality if the
  thrust is zero from then until the mass stops.
- **Dimensionless ratio.** $\beta = m v_\text{peak}^2 / (2\lvert F_d\rvert \Delta p)$.
  The minimum-time maneuver has $\beta = (\eta F_{\max} + F_d)/(\eta F_{\max})$, 0.9 at
  the nominal point, for every displacement. $\beta > 1$ means the mass cannot stop
  within the whole displacement, so overshoot is certain; $\beta < 1$ does not exclude
  it, because the peak speed is reached after part of the distance is used.
- **When a linear law brakes too late.** $u = K_p e - K_v v$ reaches zero thrust at
  $e = (K_v/K_p)\,v$: the braking distance the law allows grows linearly with speed,
  the distance needed grows with its square. They are equal at

  $$v^\ast = \frac{2\lvert F_d\rvert K_v}{m K_p}.$$

  Above $v^\ast$ the law overshoots. At −10 mN: 40.8 mm/s (nominal PID, with $K_d$ for
  $K_v$), 41.0 mm/s (nominal LQR), 62.8 mm/s (ensemble PID), 61.0 mm/s (ensemble LQR).
  The nominal designs reach 40 mm/s in the 1 m step they were tuned on, so they sit at
  the limit by construction.
- **Initial velocity.** Starting $\Delta p$ short of the reference at $v_0 > 0$, no
  controller can avoid an overshoot of $\max(0,\ m v_0^2/(2\lvert F_d\rvert) - \Delta p)$.
