"""The common controller interface and parameter checks.

A Controller is a fixed design: a pure update function plus the data it needs.

    u_cmd, next_state = controller(t, measured_state, controller_state)

    controller.init_state    fresh internal state (a JAX pytree); the same value every time
    controller.reset(seed)   fresh internal state, optionally for another random seed
    controller.interval_s    update interval T_c; the simulator holds u_cmd in between
    controller.design        serializable synthesis metadata (gains, matrices, settings)

Internally the update is split so that compiled simulations can be shared and batched:

    u_cmd, next_state, diag = update(spec, params, t, y, state)

    spec    hashable settings that fix array shapes and loop lengths (static under jit)
    params  pytree of numbers (gains, weights, nominal model, reference); traced, so
            changing values does not recompile and jax.vmap can batch over them
    diag    small fixed-shape dict of per-update diagnostics (may be empty)

A controller receives only the measured state, the time and its own state. It is built
from the nominal model and the reference; it never sees the true plant, the disturbance
or the measurement noise.
"""
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import jax.numpy as jnp


@dataclass(frozen=True)
class Controller:
    name: str
    update: Callable            # update(spec, params, t, y, state) -> (u_cmd, state, diag)
    spec: Any                   # hashable
    params: Any                 # pytree of arrays
    init_state: Any             # pytree of arrays
    interval_s: float
    design: dict = field(compare=False)
    make_state: Callable = field(default=None, compare=False)   # make_state(seed) -> state
    seed: int = 0

    def __call__(self, t, y, state):
        u_cmd, state, _ = self.update(self.spec, self.params, t, y, state)
        return u_cmd, state

    def reset(self, seed=None):
        """A fresh internal state. Deterministic controllers ignore the seed."""
        if seed is None or self.make_state is None:
            return self.init_state
        return self.make_state(check_seed(seed))


@dataclass(frozen=True)
class Reference:
    position: float
    velocity: float = 0.0

    def __post_init__(self):
        for name in ("position", "velocity"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"reference {name} must be a finite number")

    @property
    def array(self):
        return jnp.array([float(self.position), float(self.velocity)])


def check_positive(name, value):
    value = _number(name, value)
    if not value > 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def check_nonnegative(name, value):
    value = _number(name, value)
    if not value >= 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def check_count(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, float)) or int(seed) != seed \
            or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    return int(seed)


def check_bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false.")
    return value


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def hold_steps(interval_s, dt):
    """Plant steps per controller update, n = T_c / dt; T_c must be a whole multiple of dt."""
    Tc = check_positive("update_interval_s", interval_s)
    n = int(round(Tc / dt))
    if n < 1 or abs(Tc / dt - n) > 1e-9 * max(1.0, Tc / dt):
        raise ValueError(f"update_interval_s ({Tc} s) must be a whole multiple of the "
                         f"plant step ({dt} s).")
    return n


# Independent random streams: the same integer seed gives unrelated keys per stream.
STREAMS = {"controller": 1, "measurement": 2, "disturbance": 3}


def stream_key(seed, stream):
    import jax
    return jax.random.fold_in(jax.random.key(check_seed(seed)), STREAMS[stream])
