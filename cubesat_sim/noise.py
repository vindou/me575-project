"""Time-indexed random sequences shared by the disturbance and measurement models.

A stochastic model is a pure function of (stream key, time): the sample used at time t is
drawn from a key derived from the stream's root key and an integer time index. No state
is carried, so

- a realization depends only on the seed and on time, not on the plant step, on the
  controller update rate, or on which controller is running. Two simulations that query
  the same stream at the same time get the same sample (common random numbers; shared
  measurement noise for controllers at different rates);
- every model states its sampling interval explicitly.

white(key, n)                independent standard normal samples, one per index n.
correlated(key, n, rho, taps) a stationary Gauss-Markov (discrete Ornstein-Uhlenbeck)
                             sequence with unit variance and autocorrelation rho^|k|,
                             evaluated without state as a normalized moving average of
                             the white sequence over the last `taps` indices:

                                 x_n = sum_j rho^j w_{n-j} / sqrt(sum_j rho^(2j)),  j < taps

                             The truncation leaves the variance exactly 1 and changes the
                             autocorrelation by at most rho^taps (taps_for keeps this
                             below exp(-6)).
"""
import math

import jax
import jax.numpy as jnp

TIME_QUANTUM_S = 1e-3      # measurement instants are resolved to 1 ms
_OFFSET = 1 << 20          # keeps n - lag nonnegative for fold_in
MAX_TAPS = 512


def time_index(t, interval_s):
    """Index of the sampling interval that contains time t: floor(t / interval)."""
    return jnp.floor(t / interval_s + 1e-6).astype(jnp.int32)


def white(key, n, shape=(), dtype=float):
    return jax.random.normal(jax.random.fold_in(key, n + _OFFSET), shape, dtype=dtype)


def taps_for(correlation_time_s, interval_s):
    """Number of moving-average terms for a correlation time, so that the neglected tail
    is below exp(-6). Raises if the ratio is too large to evaluate cheaply."""
    if not (correlation_time_s > 0.0 and interval_s > 0.0):
        raise ValueError("correlation_time_s and interval_s must be positive")
    taps = max(1, math.ceil(6.0 * correlation_time_s / interval_s))
    if taps > MAX_TAPS:
        raise ValueError(
            f"correlation_time_s / interval_s = {correlation_time_s / interval_s:.3g} is too "
            f"large (limit {MAX_TAPS / 6.0:.0f}); use a longer sampling interval")
    return taps


def correlated(key, n, rho, taps, shape=(), dtype=float):
    lags = jnp.arange(taps)
    samples = jax.vmap(lambda lag: white(key, n - lag, shape, dtype))(lags)
    weights = rho ** lags.astype(dtype)
    weights = weights / jnp.sqrt(jnp.sum(weights**2))
    return jnp.tensordot(weights, samples, axes=1)
