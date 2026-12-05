"""Multi-rate closed-loop simulation of the integrated plant.

Same schedule as the 1D simulator (cubesat_sim/sim.py): the plant advances with step dt,
the controller runs every `hold` plant steps and its 5-element command is held in
between. At controller update j (plant step k = j hold, time t = k dt):

    y, mstate = sensors(t, x_true, mstate, key_m)
    u_cmd, cstate, diag = controller(t, y, cstate)            u_cmd = [u_w (4), u_F]
    for each of the next `hold` plant steps:
        F_d, tau_d = wrench(t_k, x_true, key_d)               held for the step
        x_true = plant step

Array conventions (N = steps, M = controller updates). The translational arrays keep the
names of the 1D model, for the axial coordinate p = a . r, so that the translational
metrics and plots are computed by the same code:

  state samples (N + 1): t, r (N+1,3), vel (N+1,3), q (N+1,4), w (N+1,3), h (N+1,4),
      p, v (axial position and velocity), p_ref, v_ref,
      att_err_rad (rotation angle between q and q_ref), thrust_err_rad (angle between the
      thrust axis and the positioning axis), lat (N+1,2) lateral position and
      lat_speed (lateral speed) in the plane normal to a,
      H_inertial (N+1,3) total angular momentum
  interval values (N): u_cmd (thrust command), F_applied, duty, F_dist (axial external
      force), F_ext (N,3), tau_ext (N,3), u_wheel_cmd (N,4), u_wheel (N,4, applied, mean
      over the step), sat_upper, sat_lower (thrust), wheel_sat (N,4), update
  per controller update (M): t_update, y_update (M,17) and the diagnostics
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .. import quaternion as quat
from ..controllers.base import hold_steps, stream_key
from ..results import SimResult
from . import plant as pl
from . import sensors as sens


def rollout(plant, x0, cparams, cstate0, disturbance, measurement, keys, *, update, spec,
            dt, steps, hold):
    """Simulate `steps` plant steps. Pure JAX; see the module docstring for the outputs."""
    key_m, key_d = keys
    n_updates = -(-steps // hold)
    dtype = x0.dtype

    def plant_step(x, k, u_cmd):
        F_d, tau_d = disturbance(k * dt, x, key_d)
        x_next, u_w = pl.rk4_step_with_torque(x, u_cmd, F_d, tau_d, dt, plant)
        return x_next, (x, F_d, tau_d, u_w)

    def update_step(carry, j):
        x, cstate, mstate = carry
        k0 = j * hold
        y, mstate = measurement(k0 * dt, x, mstate, key_m)
        u_cmd, cstate, diag = update(spec, cparams, k0 * dt, y, cstate)
        u_cmd = jnp.asarray(u_cmd, dtype=dtype)
        x, out = jax.lax.scan(lambda x, k: plant_step(x, k, u_cmd), x, k0 + jnp.arange(hold))
        return (x, cstate, mstate), (*out, y, u_cmd, diag)

    carry0 = (x0, cstate0, measurement.init_state)
    (x_end, _, _), (X, F_d, tau_d, U_w, Y, U, diag) = jax.lax.scan(
        update_step, carry0, jnp.arange(n_updates))
    X = jnp.concatenate([X.reshape(-1, pl.NX), x_end[None]])[:steps + 1]
    per_step = lambda a: jnp.repeat(a, hold, axis=0)[:steps]
    U = per_step(U)
    flat = lambda a: a.reshape((-1,) + a.shape[2:])[:steps]
    return {"t": jnp.arange(steps + 1) * dt, "x": X, "u_cmd_all": U,
            "F_ext": flat(F_d), "tau_ext": flat(tau_d), "u_wheel": flat(U_w),
            "update": (jnp.arange(steps) % hold) == 0,
            "t_update": jnp.arange(n_updates) * hold * dt, "y_update": Y, "diag": diag}


_rollout_jit = jax.jit(rollout, static_argnames=("update", "spec", "dt", "steps", "hold"))


def stream_keys(seeds):
    return (stream_key(seeds.get("measurement", 0), "measurement"),
            stream_key(seeds.get("disturbance", 0), "disturbance"))


def arguments(scenario, controller, controller_state=None):
    hold = hold_steps(controller.interval_s, scenario.dt)
    cstate = controller.init_state if controller_state is None else controller_state
    args = (scenario.true_plant, jnp.asarray(scenario.x0, dtype=float), controller.params,
            cstate, scenario.disturbance, scenario.measurement or sens.identity(),
            stream_keys(scenario.seeds))
    static = dict(update=controller.update, spec=controller.spec, dt=scenario.dt,
                  steps=scenario.steps, hold=hold)
    return args, static


def derived_arrays(out, scenario):
    """The arrays of a result (module docstring) from the output of rollout."""
    plant, ref = scenario.true_plant, scenario.reference
    X = np.asarray(out["x"], dtype=float)
    a = np.asarray(ref.axis, dtype=float)
    q_ref = np.asarray(ref.q_ref, dtype=float)
    b = np.asarray(plant.thrust_axis, dtype=float)
    r, vel, q, w, h = X[:, pl.R_], X[:, pl.V_], X[:, pl.Q_], X[:, pl.W_], X[:, pl.H_]
    u_all = np.asarray(out["u_cmd_all"], dtype=float)
    u_F = u_all[:, 4]
    F_max, eta = float(plant.F_max), float(plant.thrust_effectiveness)
    duty = np.clip(u_F / F_max, 0.0, 1.0)

    # rotation angle between q and q_ref (sign-invariant, accurate near zero)
    s = q @ q_ref
    vec = q_ref[3] * q[:, :3] - q[:, 3:4] * q_ref[:3] - np.cross(q_ref[:3], q[:, :3])
    att_err = 2.0 * np.arctan2(np.linalg.norm(vec, axis=1), np.abs(s))
    # thrust direction R(q) b
    qv, qs = q[:, :3], q[:, 3:4]
    d = b + 2.0 * np.cross(qv, np.cross(qv, b) + qs * b)
    cross = np.linalg.norm(np.cross(d, a), axis=1)
    thrust_err = np.arctan2(cross, d @ a)
    # lateral plane basis
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    lat = np.stack([(r - r[0]) @ e1, (r - r[0]) @ e2], axis=1)
    lat_vel = vel - np.outer(vel @ a, a)
    J, A = np.asarray(plant.J, dtype=float), np.asarray(plant.A, dtype=float)
    H_body = w @ J.T + h @ A.T
    H_inertial = H_body + 2.0 * np.cross(qv, np.cross(qv, H_body) + qs * H_body)
    F_ext = np.asarray(out["F_ext"], dtype=float)
    u_wheel_cmd = u_all[:, :4]
    arrays = {
        "t": np.asarray(out["t"], dtype=float), "r": r, "vel": vel, "q": q, "w": w, "h": h,
        "p": r @ a, "v": vel @ a,
        "att_err_rad": att_err, "thrust_err_rad": thrust_err, "lat": lat,
        "lat_speed": np.linalg.norm(lat_vel, axis=1), "H_inertial": H_inertial,
        "u_cmd": u_F, "F_applied": eta * duty * F_max, "duty": duty, "F_dist": F_ext @ a,
        "F_ext": F_ext, "tau_ext": np.asarray(out["tau_ext"], dtype=float),
        "u_wheel_cmd": u_wheel_cmd, "u_wheel": np.asarray(out["u_wheel"], dtype=float),
        "sat_upper": u_F >= F_max, "sat_lower": u_F <= 0.0,
        "wheel_sat": np.abs(u_wheel_cmd) >= float(plant.u_max),
        "update": np.asarray(out["update"]), "t_update": np.asarray(out["t_update"], dtype=float),
        "y_update": np.asarray(out["y_update"], dtype=float),
    }
    arrays["p_ref"] = np.full_like(arrays["t"], ref.position)
    arrays["v_ref"] = np.full_like(arrays["t"], ref.velocity)
    arrays.update({f"diag/{k}": np.asarray(v) for k, v in out["diag"].items()})
    return arrays


def result(scenario, controller, out, timing):
    arrays = derived_arrays(out, scenario)
    ref = scenario.reference
    meta = {
        "model": "cubesat",
        "scenario": scenario.name,
        "controller": {"name": controller.name, "update_interval_s": controller.interval_s,
                       "hold_steps": hold_steps(controller.interval_s, scenario.dt),
                       "evaluations": int(arrays["t_update"].size), "seed": controller.seed,
                       "design": controller.design},
        "nominal_plant": pl.plant_to_dict(scenario.nominal_plant),
        "true_plant": pl.plant_to_dict(scenario.true_plant),
        "initial_state": list(scenario.x0),
        "reference": {"axis": list(ref.axis), "position_m": ref.position,
                      "velocity_m_s": ref.velocity, "q_ref": list(ref.q_ref)},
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
    """Run one cubesat scenario with one controller and return a SimResult."""
    args, static = arguments(scenario, controller, controller_state)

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
    return result(scenario, controller, jax.device_get(out), timing)


@jax.jit(static_argnames=("update", "spec", "dt", "steps", "hold"))
def _rollout_batch_jit(*args, update, spec, dt, steps, hold):
    return jax.vmap(lambda *a: rollout(*a, update=update, spec=spec, dt=dt, steps=steps,
                                       hold=hold))(*args)


def _structure(args, static):
    leaves, treedef = jax.tree_util.tree_flatten(args)
    return (static["update"], static["spec"], static["dt"], static["steps"], static["hold"],
            treedef, tuple((jnp.shape(x), jnp.result_type(x)) for x in leaves))


def simulate_batch(scenarios, controllers, *, batch_size=None):
    """Run scenarios[i] with controllers[i]; runs of the same structure are simulated
    together with jax.vmap (see cubesat_sim.sim.simulate_batch)."""
    if len(scenarios) != len(controllers):
        raise ValueError("simulate_batch needs one controller per scenario")
    prepared = [arguments(s, c) for s, c in zip(scenarios, controllers)]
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
                results[i] = result(scenarios[i], controllers[i], one, timing)
    return results
