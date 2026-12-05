"""Multi-rate closed-loop simulation of the true plant with a controller.

Schedule. The plant advances with step dt. The controller runs every `hold` plant steps
(T_c = hold * dt) and its command is held in between (zero-order hold). This one
mechanism serves every controller; controllers do not implement their own hold. At
controller update j (plant step k = j * hold, time t = k * dt):

    y, mstate  = measurement(t, x_true, mstate, key_m)        measured state
    u, cstate  = controller(t, y, cstate)                     only place the controller runs
    for each of the next `hold` plant steps:
        F_d    = disturbance(t_k, x_true, key_d)              held for the step
        x_true = plant step with command u and force F_d

The loop is two nested jax.lax.scan calls without conditionals, so the controller is
evaluated exactly ceil(steps / hold) times and never for logging. key_m and key_d are the
root keys of separate random streams. The stochastic models index their samples by time
(noise.py), so the noise at a given instant does not depend on the plant step, on the
update rate or on the controller; a controller that samples carries its own key.

rollout() is the pure function: use it inside jax.jit / jax.vmap / jax.grad (for example
to batch over seeds, plant parameters or disturbance amplitudes). simulate() runs one
scenario with one controller, compiled, and returns a SimResult.

Array conventions (N = steps, M = number of controller updates):
  state samples, length N + 1, at t[k] = k dt:   t, p, v, p_ref, v_ref
  interval values, length N, constant over [t[k], t[k+1]):
      u_cmd, F_applied, duty, F_dist, p_meas, v_meas (latest measurement),
      sat_upper, sat_lower, update (True where the controller ran at t[k])
  per controller update, length M:               t_update and the diagnostics
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import disturbances as dist
from . import measurements as meas
from . import thruster1d as plant_model
from .controllers import hold_steps, stream_key
from .results import SimResult


def rollout(plant, x0, cparams, cstate0, disturbance, measurement, keys, *, update, spec,
            dt, steps, hold):
    """Simulate `steps` plant steps. Pure JAX.

    plant, x0, cparams, cstate0, disturbance, measurement, keys : pytrees (traced).
    update, spec : the controller's update function and static settings (see
                   controllers/base.py).
    dt, steps, hold : Python numbers (they set the loop lengths).
    keys : (measurement key, disturbance key).

    Returns a dict of arrays following the module conventions, with "diag" holding the
    controller's per-update diagnostics.
    """
    key_m, key_d = keys
    n_updates = -(-steps // hold)
    dtype = x0.dtype

    def plant_step(x, k, u_cmd):
        F_d = jnp.asarray(disturbance(k * dt, x, key_d), dtype=dtype)
        x_next = plant_model.rk4_step(x, u_cmd, F_d, dt, plant)
        return x_next, (x, F_d)

    def update_step(carry, j):
        x, cstate, mstate = carry
        k0 = j * hold
        y, mstate = measurement(k0 * dt, x, mstate, key_m)
        u_cmd, cstate, diag = update(spec, cparams, k0 * dt, y, cstate)
        u_cmd = jnp.asarray(u_cmd, dtype=dtype)
        x, (X, F_d) = jax.lax.scan(lambda x, k: plant_step(x, k, u_cmd), x, k0 + jnp.arange(hold))
        return (x, cstate, mstate), (X, F_d, y, u_cmd, diag)

    carry0 = (x0, cstate0, measurement.init_state)
    (x_end, _, _), (X, F_d, Y, U, diag) = jax.lax.scan(update_step, carry0,
                                                         jnp.arange(n_updates))
    X = jnp.concatenate([X.reshape(-1, 2), x_end[None]])[:steps + 1]
    per_step = lambda a: jnp.repeat(a, hold, axis=0)[:steps]
    u_cmd = per_step(U)
    Y = per_step(Y)
    return {
        "t": jnp.arange(steps + 1) * dt, "p": X[:, 0], "v": X[:, 1],
        "u_cmd": u_cmd, "F_applied": plant_model.applied_force(u_cmd, plant),
        "duty": plant_model.duty_cycle(u_cmd, plant), "F_dist": F_d.reshape(-1)[:steps],
        "p_meas": Y[:, 0], "v_meas": Y[:, 1],
        "sat_upper": u_cmd >= plant.F_max, "sat_lower": u_cmd <= 0.0,
        "update": (jnp.arange(steps) % hold) == 0,
        "t_update": jnp.arange(n_updates) * hold * dt, "diag": diag,
    }


_rollout_jit = jax.jit(rollout, static_argnames=("update", "spec", "dt", "steps", "hold"))


def stream_keys(seeds):
    """(measurement key, disturbance key) from a scenario's seeds mapping."""
    return (stream_key(seeds.get("measurement", 0), "measurement"),
            stream_key(seeds.get("disturbance", 0), "disturbance"))


def _arguments(scenario, controller, controller_state=None):
    """(traced arguments, static arguments) of rollout for one scenario and controller."""
    hold = hold_steps(controller.interval_s, scenario.dt)
    cstate = controller.init_state if controller_state is None else controller_state
    args = (scenario.true_plant, jnp.asarray(scenario.x0, dtype=float), controller.params,
            cstate, dist.as_disturbance(scenario.disturbance),
            scenario.measurement or meas.identity(), stream_keys(scenario.seeds))
    static = dict(update=controller.update, spec=controller.spec, dt=scenario.dt,
                  steps=scenario.steps, hold=hold)
    return args, static


def _result(scenario, controller, out, timing):
    """SimResult from the output of rollout (arrays already on the host)."""
    diag = {f"diag/{k}": np.asarray(v) for k, v in out["diag"].items()}
    arrays = {k: np.asarray(v) for k, v in out.items() if k != "diag"}
    ref = scenario.reference
    arrays["p_ref"] = np.full_like(arrays["t"], ref.position)
    arrays["v_ref"] = np.full_like(arrays["t"], ref.velocity)
    arrays.update(diag)
    meta = {
        "scenario": scenario.name,
        "controller": {"name": controller.name, "update_interval_s": controller.interval_s,
                       "hold_steps": hold_steps(controller.interval_s, scenario.dt),
                       "evaluations": int(arrays["t_update"].size), "seed": controller.seed,
                       "design": controller.design},
        "nominal_plant": plant_model.plant_to_dict(scenario.nominal_plant),
        "true_plant": plant_model.plant_to_dict(scenario.true_plant),
        "initial_state": {"position_m": float(scenario.x0[0]),
                          "velocity_m_s": float(scenario.x0[1])},
        "reference": {"position_m": ref.position, "velocity_m_s": ref.velocity},
        "simulation": {"dt_s": scenario.dt, "duration_s": scenario.duration_s,
                       "steps": scenario.steps},
        "disturbance": scenario.raw.get("disturbance"),
        "measurement": scenario.raw.get("measurement"),
        "seeds": dict(scenario.seeds),
        "metrics_settings": dict(scenario.metrics),
        "timing": timing,
    }
    return SimResult(arrays, meta)


def simulate(scenario, controller, *, controller_state=None, time_warm_run=False):
    """Run one scenario with one controller and return a SimResult.

    scenario         : config.Scenario; only its TRUE plant, initial state, timing,
                       disturbance, measurement model and seeds are used here.
    controller       : controllers.Controller, already built from the nominal model.
    controller_state : initial internal state; default controller.init_state.
    time_warm_run    : run a second time to measure the run time without compilation.

    Timing (result.meta["timing"]) covers the whole compiled simulation. It is not a
    controller latency; see benchmarking.py for that.
    """
    if getattr(scenario, "model", "thruster_1d") == "cubesat":
        from .integrated.sim import simulate as simulate_cubesat
        return simulate_cubesat(scenario, controller, controller_state=controller_state,
                                time_warm_run=time_warm_run)
    args, static = _arguments(scenario, controller, controller_state)

    def timed():
        start = time.perf_counter()
        out = jax.block_until_ready(_rollout_jit(*args, **static))
        return out, time.perf_counter() - start

    cache_before = _rollout_jit._cache_size()
    out, first_s = timed()
    compiled = _rollout_jit._cache_size() > cache_before
    warm_s = timed()[1] if time_warm_run else (None if compiled else first_s)
    timing = {"first_call_s": first_s, "first_call_included_compilation": compiled,
              "warm_run_s": warm_s,
              "note": "wall time of the whole compiled simulation, not a controller "
                      "update latency"}
    return _result(scenario, controller, out, timing)


@jax.jit(static_argnames=("update", "spec", "dt", "steps", "hold"))
def _rollout_batch_jit(*args, update, spec, dt, steps, hold):
    return jax.vmap(lambda *a: rollout(*a, update=update, spec=spec, dt=dt, steps=steps,
                                       hold=hold))(*args)


def _structure(args, static):
    """What must be equal for two runs to share one batched, compiled simulation."""
    leaves, treedef = jax.tree_util.tree_flatten(args)
    return (static["update"], static["spec"], static["dt"], static["steps"], static["hold"],
            treedef, tuple((jnp.shape(x), jnp.result_type(x)) for x in leaves))


def simulate_batch(scenarios, controllers, *, batch_size=None):
    """Run scenarios[i] with controllers[i] for every i; returns the SimResults in order.

    Runs that share the structure of their inputs (controller type and static settings,
    update interval, step, duration, kinds of disturbance and measurement model) are
    stacked and simulated together with jax.vmap; values (plant parameters, forces, noise
    levels, references, initial states, gains, seeds) may differ freely. Runs of
    different structure are simulated in separate groups. Each run gives the same result
    as simulate() up to floating-point rounding of the batched arithmetic.

    batch_size : if given, every compiled call simulates exactly this many runs (the last
                 chunk of a group is filled by repeating its final run), so that one
                 compilation serves ensembles of any size.
    """
    if len(scenarios) != len(controllers):
        raise ValueError("simulate_batch needs one controller per scenario")
    if scenarios and getattr(scenarios[0], "model", "thruster_1d") == "cubesat":
        from .integrated.sim import simulate_batch as batch_cubesat
        return batch_cubesat(scenarios, controllers, batch_size=batch_size)
    prepared = [_arguments(s, c) for s, c in zip(scenarios, controllers)]
    groups = {}
    for i, (args, static) in enumerate(prepared):
        groups.setdefault(_structure(args, static), []).append(i)
    results = [None] * len(scenarios)
    for members in groups.values():
        static = prepared[members[0]][1]
        size = batch_size or len(members)
        for start in range(0, len(members), size):
            chunk = members[start:start + size]
            padded = chunk + [chunk[-1]] * (size - len(chunk))
            stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x),
                                             *[prepared[i][0] for i in padded])
            begin = time.perf_counter()
            out = jax.device_get(_rollout_batch_jit(*stacked, **static))
            elapsed = time.perf_counter() - begin
            timing = {"batch_s": elapsed, "batch_runs": len(padded),
                      "note": "wall time of one batched call (may include compilation), "
                              "shared by its runs"}
            for row, i in enumerate(chunk):
                one = jax.tree_util.tree_map(lambda x: x[row], out)
                results[i] = _result(scenarios[i], controllers[i], one, timing)
    return results
