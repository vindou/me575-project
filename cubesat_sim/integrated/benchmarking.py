"""Controller update latency of the integrated model, measured along a closed-loop
trajectory. Same definitions as cubesat_sim/benchmarking.py (first call with JIT
compilation, cold update, warm updates one compiled call at a time, clock stopped after
block_until_ready). Times are wall-clock times of one host: not comparable across hosts
and not real-time guarantees.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..benchmarking import _timed, latency_stats
from ..controllers.base import hold_steps
from . import plant as pl
from . import sensors as sens
from .sim import stream_keys


def benchmark_controller(scenario, controller, n_updates=200):
    """Latency of `controller` over the first n_updates updates of `scenario`.

    Returns first_call_s, cold_update_s, compile_s, warm (latency_stats of updates
    1 .. n_updates - 1), latencies_s and a trace (time, attitude error, axial error).
    """
    hold = hold_steps(controller.interval_s, scenario.dt)
    dt, plant = scenario.dt, scenario.true_plant
    disturbance = scenario.disturbance
    measurement = scenario.measurement or sens.identity()
    key_m, key_d = stream_keys(scenario.seeds)
    spec, params = controller.spec, controller.params
    update = jax.jit(lambda params, t, y, state: controller.update(spec, params, t, y, state))

    @jax.jit
    def measure(j, x, mstate):
        return measurement(j * hold * dt, x, mstate, key_m)

    @jax.jit
    def advance(j, x, u_cmd):
        def step(x, k):
            F_d, tau_d = disturbance(k * dt, x, key_d)
            return pl.rk4_step(x, u_cmd, F_d, tau_d, dt, plant), None
        return jax.lax.scan(step, x, j * hold + jnp.arange(hold))[0]

    x = jnp.asarray(scenario.x0, dtype=float)
    mstate, cstate = measurement.init_state, controller.init_state
    y, _ = measure(0, x, mstate)
    _, first_call_s = _timed(update, params, 0.0, y, cstate)
    _, cold_update_s = _timed(update, params, 0.0, y, cstate)
    a = np.asarray(scenario.reference.axis, dtype=float)
    latencies, trace = [], {"t": [], "e": [], "q4": []}
    for j in range(n_updates):
        y, mstate = measure(j, x, mstate)
        (u_cmd, cstate, _), elapsed = _timed(update, params, j * hold * dt, y, cstate)
        if j > 0:
            latencies.append(elapsed)
        trace["t"].append(j * hold * dt)
        trace["e"].append(float(scenario.reference.position - a @ np.asarray(x[pl.R_])))
        trace["q4"].append(float(x[pl.Q_][3]))
        x = advance(j, x, jnp.asarray(u_cmd, dtype=x.dtype))
    return {"controller": controller.name, "first_call_s": first_call_s,
            "cold_update_s": cold_update_s,
            "compile_s": max(first_call_s - cold_update_s, 0.0),
            "warm": latency_stats(latencies, controller.interval_s),
            "latencies_s": latencies, "trace": trace}
