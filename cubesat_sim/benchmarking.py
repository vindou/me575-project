"""Timing utilities. All timings are wall-clock on the host that runs them.

Quantities kept apart:
  synthesis time      building the controller (gain or Riccati solution, checks)   time_synthesis
  first call          one controller update including JIT compilation              benchmark_controller
  cold update         the first update of a run (cold start), already compiled     benchmark_controller
  update latency      each later update, already compiled, along a closed-loop
                      trajectory on the true plant                                 benchmark_controller
  simulation runtime  the whole compiled closed-loop simulation                    sim.simulate (meta["timing"])

Update latency is measured by stepping the loop from Python, one compiled controller
update at a time, and waiting for the result (jax.block_until_ready) before stopping the
clock. The runtime of a fully compiled simulation divided by its number of steps is not
an update latency: it mixes plant steps, logging and XLA loop overhead, and it hides the
spread between updates.

Deadline compliance compares each latency with the controller's update interval T_c: a
controller meets real time on this host if every update finishes within T_c. This says
nothing about flight processors.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import disturbances as dist
from . import measurements as meas
from . import thruster1d as plant_model
from .controllers import hold_steps
from .sim import stream_keys


def _timed(fn, *args):
    start = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    return out, time.perf_counter() - start


def time_synthesis(build, repeats=5):
    """Median and all wall times (s) of build() -> Controller."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        controller = build()
        jax.block_until_ready((controller.params, controller.init_state))
        times.append(time.perf_counter() - start)
    return {"median_s": float(np.median(times)), "times_s": times}


def latency_stats(latencies_s, interval_s):
    lat = np.asarray(latencies_s, dtype=float)
    return {
        "updates": int(lat.size),
        "median_s": float(np.median(lat)), "mean_s": float(np.mean(lat)),
        "p95_s": float(np.percentile(lat, 95)), "p99_s": float(np.percentile(lat, 99)),
        "max_s": float(np.max(lat)),
        "achievable_rate_hz": float(1.0 / np.median(lat)),
        "update_interval_s": float(interval_s),
        "deadline_met_fraction": float(np.mean(lat <= interval_s)),
        "worst_case_load": float(np.max(lat) / interval_s),
        "median_load": float(np.median(lat) / interval_s),
    }


def benchmark_controller(scenario, controller, n_updates=200):
    """Measure controller update latency along the closed-loop trajectory of a scenario.

    Returns a dict:
      first_call_s        first update, including JIT compilation of the update
      cold_update_s       first update of a run, compiled (cold-start iteration budget)
      warm                latency_stats of updates 1 .. n_updates - 1
      latencies_s         the individual warm latencies
    The closed loop uses the same plant, disturbance, measurement model and random
    streams as sim.rollout, so the controller sees the states it would see in a run.
    """
    hold = hold_steps(controller.interval_s, scenario.dt)
    dt, plant = scenario.dt, scenario.true_plant
    disturbance = dist.as_disturbance(scenario.disturbance)
    measurement = scenario.measurement or meas.identity()
    key_m, key_d = stream_keys(scenario.seeds)
    spec, params = controller.spec, controller.params

    # A fresh function object, so the first call below always compiles.
    update = jax.jit(lambda params, t, y, state: controller.update(spec, params, t, y, state))

    @jax.jit
    def measure(j, x, mstate):
        return measurement(j * hold * dt, x, mstate, jax.random.fold_in(key_m, j))

    @jax.jit
    def advance(j, x, u_cmd):
        def step(x, k):
            F_d = disturbance(k * dt, x, jax.random.fold_in(key_d, k))
            return plant_model.rk4_step(x, u_cmd, F_d, dt, plant), None
        return jax.lax.scan(step, x, j * hold + jnp.arange(hold))[0]

    x = jnp.asarray(scenario.x0, dtype=float)
    mstate, cstate = measurement.init_state, controller.init_state
    y, _ = measure(0, x, mstate)
    _, first_call_s = _timed(update, params, 0.0, y, cstate)
    _, cold_update_s = _timed(update, params, 0.0, y, cstate)

    latencies = []
    for j in range(n_updates):
        y, mstate = measure(j, x, mstate)
        (u_cmd, cstate, _), elapsed = _timed(update, params, j * hold * dt, y, cstate)
        if j > 0:
            latencies.append(elapsed)
        x = advance(j, x, jnp.asarray(u_cmd, dtype=x.dtype))
    return {"controller": controller.name, "first_call_s": first_call_s,
            "cold_update_s": cold_update_s,
            "warm": latency_stats(latencies, controller.interval_s),
            "latencies_s": latencies}
