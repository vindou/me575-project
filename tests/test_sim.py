"""Simulation infrastructure: multi-rate schedule, measurement and disturbance interfaces,
plant separation, random streams, results, configuration."""
import dataclasses
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from cubesat_sim import load_result, load_scenario, make_plant, result_metrics, simulate
from cubesat_sim import disturbances as dist
from cubesat_sim import measurements as meas
from cubesat_sim.config import scenario_from_dict
from cubesat_sim.controllers import hold_steps, stream_key
from cubesat_sim.results import ARRAYS
from cubesat_sim.sim import _rollout_jit
from helpers import (constant_controller, function_controller, interval_blocks, make_scenario,
                     raw_scenario)


# --- multi-rate schedule ----------------------------------------------------------------------

@pytest.mark.parametrize("interval, hold", [(0.05, 1), (0.25, 5), (1.0, 20)])
def test_controller_runs_only_at_update_instants_and_command_is_held(scenario, interval, hold):
    c = function_controller(lambda t, y: 0.01 + 0.002 * t, interval_s=interval)
    r = simulate(scenario, c)
    n_updates = 400 // hold
    assert r["t_update"].shape == (n_updates,)
    np.testing.assert_allclose(r["t_update"], np.arange(n_updates) * interval)
    np.testing.assert_allclose(r.diagnostics["t"], r["t_update"])
    np.testing.assert_array_equal(r.diagnostics["count"], np.arange(n_updates))   # state advanced once per update
    assert r.meta["controller"]["evaluations"] == n_updates == int(r["update"].sum())
    np.testing.assert_array_equal(np.flatnonzero(r["update"]), np.arange(0, 400, hold))
    blocks = interval_blocks(r["u_cmd"], hold)
    np.testing.assert_array_equal(blocks, np.repeat(blocks[:, :1], hold, axis=1))  # zero-order hold
    np.testing.assert_allclose(blocks[:, 0], 0.01 + 0.002 * r["t_update"])


def test_array_lengths_and_no_terminal_controller_update(scenario):
    r = simulate(scenario, function_controller(lambda t, y: 0.02, interval_s=0.5))
    N = scenario.steps
    for name in ("t", "p", "v", "p_ref", "v_ref"):
        assert r[name].shape == (N + 1,)
    for name in ("u_cmd", "F_applied", "duty", "F_dist", "p_meas", "v_meas", "sat_upper",
                 "sat_lower", "update"):
        assert r[name].shape == (N,)
    assert set(ARRAYS) <= set(r.arrays)
    assert r["t"][-1] == pytest.approx(scenario.duration_s)
    # the last update is at T - T_c: nothing is evaluated at the terminal state
    assert r["t_update"][-1] == pytest.approx(scenario.duration_s - 0.5)


def test_duration_not_a_multiple_of_the_update_interval():
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 1.3})
    r = simulate(sc, function_controller(lambda t, y: 0.05, interval_s=0.5))
    assert r["p"].shape == (27,) and r["u_cmd"].shape == (26,)
    assert r["t_update"].tolist() == [0.0, 0.5, 1.0]


def test_update_interval_must_be_a_multiple_of_the_plant_step(scenario):
    assert hold_steps(0.5, 0.05) == 10
    for bad in (0.07, 0.025):
        with pytest.raises(ValueError, match="whole multiple"):
            simulate(scenario, constant_controller(0.0, interval_s=bad))
    with pytest.raises(ValueError, match="whole multiple"):
        make_scenario(controllers={"pid": {"update_interval_s": 0.07, "pole_rad_s": 0.03}}
                      ).controller("pid")


def test_controller_state_is_not_shared_between_runs(scenario):
    c = scenario.controller("pid")
    a, b = simulate(scenario, c), simulate(scenario, c)
    np.testing.assert_array_equal(a["u_cmd"], b["u_cmd"])
    assert float(c.init_state) == 0.0


def test_same_structure_does_not_recompile(scenario):
    simulate(scenario, scenario.controller("pid"))
    before = _rollout_jit._cache_size()
    other = make_scenario(disturbance={"components": [{"type": "constant", "force_N": -0.02}]},
                          nominal_plant={"mass_kg": 9.0, "F_max_N": 0.1})
    simulate(other, other.controller("pid", pole_rad_s=0.04))       # new values, same structure
    assert _rollout_jit._cache_size() == before


# --- measurement interface --------------------------------------------------------------------

def test_identity_measurement_returns_true_state(scenario):
    r = simulate(scenario, scenario.controller("pid"))
    k = np.flatnonzero(r["update"])
    np.testing.assert_array_equal(r["p_meas"][k], r["p"][k])
    np.testing.assert_array_equal(r["v_meas"][k], r["v"][k])
    y, state = meas.identity()(0.0, jnp.array([0.3, 0.1]), (), jax.random.key(0))
    np.testing.assert_array_equal(y, [0.3, 0.1])


def test_controller_gets_perturbed_measurement_while_plant_keeps_true_state():
    """A constant position bias: the controller sees p + bias, the plant state is unbiased,
    and a proportional law responds to the biased value."""
    bias = 0.03
    sc = make_scenario(measurement={"type": "gaussian_noise", "position_bias_m": bias})
    gain = 0.05
    r = simulate(sc, function_controller(lambda t, y: gain * (1.0 - y[0]), interval_s=0.5))
    k = np.flatnonzero(r["update"])
    np.testing.assert_allclose(r["p_meas"][k], r["p"][k] + bias, rtol=0, atol=1e-15)
    np.testing.assert_allclose(r.diagnostics["y"][:, 0], r["p"][k] + bias, atol=1e-15)
    np.testing.assert_allclose(r["u_cmd"][k], gain * (1.0 - r["p"][k] - bias), atol=1e-15)
    # the true state follows the applied force exactly (it never jumps to the measurement)
    dv = np.diff(r["v"])
    np.testing.assert_allclose(dv, (r["F_applied"] + r["F_dist"]) * sc.dt / 11.0, atol=1e-15)
    # metrics use the true state
    m = result_metrics(r)
    assert m["final_position_error_m"] == pytest.approx(1.0 - r["p"][-1])
    assert m["peak_abs_error_m"] == pytest.approx(np.max(np.abs(1.0 - r["p"])))


def test_gaussian_measurement_noise_statistics_and_seeds():
    section = {"type": "gaussian_noise", "position_std_m": 0.01, "velocity_std_m_s": 0.002}
    sc = make_scenario(measurement=section, simulation={"dt_s": 0.05, "duration_s": 200.0})
    r = simulate(sc, constant_controller(0.01))
    k = np.flatnonzero(r["update"])
    ep, ev = r["p_meas"][k] - r["p"][k], r["v_meas"][k] - r["v"][k]
    n = k.size                                           # 4000 samples
    assert abs(ep.mean()) < 5 * 0.01 / np.sqrt(n) and abs(ev.mean()) < 5 * 0.002 / np.sqrt(n)
    assert ep.std() == pytest.approx(0.01, rel=0.08) and ev.std() == pytest.approx(0.002, rel=0.08)
    assert abs(np.corrcoef(ep, ev)[0, 1]) < 0.08
    again = simulate(sc, constant_controller(0.01))
    np.testing.assert_array_equal(again["p_meas"], r["p_meas"])
    other = dataclasses.replace(sc, seeds={**sc.seeds, "measurement": 7})
    assert not np.array_equal(simulate(other, constant_controller(0.01))["p_meas"], r["p_meas"])


def test_measurement_model_with_carried_state():
    """The interface carries a model state: a first-order low-pass of the true position."""
    @jax.tree_util.register_dataclass
    @dataclass(frozen=True)
    class LowPass:
        alpha: jax.Array

        @property
        def init_state(self):
            return jnp.zeros(2)

        def __call__(self, t, x, state, key):
            state = state + self.alpha * (x - state)
            return state, state

    sc = dataclasses.replace(make_scenario(), measurement=LowPass(jnp.asarray(0.5)))
    r = simulate(sc, constant_controller(0.1, interval_s=0.5))
    k = np.flatnonzero(r["update"])
    expected, state = [], np.zeros(2)
    for i in k:
        state = state + 0.5 * (np.array([r["p"][i], r["v"][i]]) - state)
        expected.append(state.copy())
    np.testing.assert_allclose(np.c_[r["p_meas"][k], r["v_meas"][k]], expected, atol=1e-15)


# --- disturbance interface --------------------------------------------------------------------

def test_piecewise_disturbance_windows_and_impulse():
    segments = [{"t_start_s": 10.0, "t_end_s": 20.0, "force_N": -0.05},
                {"t_start_s": 15.0, "t_end_s": 30.0, "force_N": 0.02}]
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 40.0},
                       disturbance={"components": [{"type": "constant", "force_N": -0.01},
                                                   {"type": "piecewise", "segments": segments}]})
    r = simulate(sc, constant_controller(0.0))
    t = r["t"][:-1]
    expected = -0.01 - 0.05 * ((10.0 <= t) & (t < 20.0)) + 0.02 * ((15.0 <= t) & (t < 30.0))
    np.testing.assert_allclose(r["F_dist"], expected, rtol=0, atol=1e-15)
    # with zero thrust, the velocity change is the impulse of the profile
    assert r["v"][-1] - r["v"][0] == pytest.approx(np.sum(r["F_dist"]) * sc.dt / 11.0, rel=1e-12)


def test_sinusoid_pulse_and_function_disturbances():
    t = jnp.asarray(3.0)
    x = jnp.zeros(2)
    key = jax.random.key(0)
    s = dist.sinusoid(0.004, 0.05, 0.3)
    assert float(s(t, x, key)) == pytest.approx(0.004 * np.sin(2 * np.pi * 0.05 * 3.0 + 0.3))
    p = dist.pulse(2.0, 1.5, -0.03)
    assert float(p(t, x, key)) == -0.03 and float(p(jnp.asarray(3.5), x, key)) == 0.0
    f = dist.as_disturbance(lambda t, x: -0.2 * x[1])              # state-dependent force
    assert float(f(t, jnp.array([0.0, 0.5]), key)) == pytest.approx(-0.1)
    total = dist.Sum((s, p, dist.constant(-0.01)))
    assert float(total(t, x, key)) == pytest.approx(float(s(t, x, key)) - 0.03 - 0.01)
    assert float(dist.as_disturbance(None)(t, x, key)) == 0.0
    sc = dataclasses.replace(make_scenario(), disturbance=s)
    r = simulate(sc, constant_controller(0.0))
    np.testing.assert_allclose(r["F_dist"], 0.004 * np.sin(2 * np.pi * 0.05 * r["t"][:-1] + 0.3),
                               atol=1e-15)


def test_disturbance_acts_only_on_the_plant(scenario):
    """The same controller object gives the same commands for the same measurements; a
    controller built from the scenario carries no disturbance value."""
    c = scenario.controller("pid")
    leaves = [float(v) for v in jax.tree_util.tree_leaves(c.params) if np.ndim(v) == 0]
    assert not any(abs(abs(v) - 0.01) < 1e-12 for v in leaves)
    stronger = make_scenario(disturbance={"components": [{"type": "constant", "force_N": -0.03}]})
    c2 = stronger.controller("pid")
    for a, b in zip(jax.tree_util.tree_leaves(c.params), jax.tree_util.tree_leaves(c2.params)):
        np.testing.assert_array_equal(a, b)


def test_stochastic_disturbance_statistics_and_stream_independence():
    comp = {"components": [{"type": "gaussian_noise", "std_N": 0.003, "interval_s": 0.05}]}
    sc = make_scenario(disturbance=comp, simulation={"dt_s": 0.05, "duration_s": 200.0},
                       measurement={"type": "gaussian_noise", "position_std_m": 0.01})
    r = simulate(sc, constant_controller(0.0))
    F = r["F_dist"]
    assert abs(F.mean()) < 5 * 0.003 / np.sqrt(F.size) and F.std() == pytest.approx(0.003, rel=0.06)
    assert abs(np.corrcoef(F[:-1], F[1:])[0, 1]) < 0.08              # white from step to step
    # changing the measurement seed leaves the disturbance realization unchanged, and
    # the reverse; equal integer seeds still give different streams
    other = simulate(dataclasses.replace(sc, seeds={**sc.seeds, "measurement": 99}),
                     constant_controller(0.0))
    np.testing.assert_array_equal(other["F_dist"], F)
    assert not np.array_equal(other["p_meas"] - other["p"][:-1], r["p_meas"] - r["p"][:-1])
    same = dataclasses.replace(sc, seeds={"controller": 5, "measurement": 5, "disturbance": 5})
    rs = simulate(same, constant_controller(0.0))
    k = np.flatnonzero(rs["update"])
    assert abs(np.corrcoef(rs["F_dist"][k], (rs["p_meas"] - rs["p"][:-1])[k])[0, 1]) < 0.08
    keys = [jax.random.key_data(stream_key(5, s)).tolist()
            for s in ("controller", "measurement", "disturbance")]
    assert len({tuple(k) for k in keys}) == 3


def test_mppi_sampling_is_independent_of_other_streams(scenario):
    """Changing the measurement and disturbance seeds does not change MPPI's draws when
    the measurements themselves are unchanged (deterministic models)."""
    c = scenario.controller("mppi")
    a = simulate(scenario, c)
    b = simulate(dataclasses.replace(scenario, seeds={"controller": 0, "measurement": 50,
                                                      "disturbance": 60}), c)
    np.testing.assert_array_equal(a["u_cmd"], b["u_cmd"])


# --- nominal versus true plant ----------------------------------------------------------------

def test_true_plant_is_separate_from_the_nominal_model():
    sc = make_scenario(true_plant={"mass_kg": 15.0, "F_max_N": 0.06, "effectiveness": 0.9})
    assert float(sc.nominal_plant.mass) == 11.0 and float(sc.true_plant.mass) == 15.0
    c = sc.controller("lqr")
    same_design = make_scenario().controller("lqr")
    assert c.design["K"] == same_design.design["K"]                # not redesigned
    r = simulate(sc, constant_controller(1.0))
    a = (0.9 * 0.06 - 0.01) / 15.0                                 # true plant parameters
    np.testing.assert_allclose(r["v"], a * r["t"], rtol=1e-12, atol=1e-15)
    assert np.all(r["duty"] == 1.0) and np.all(r["F_applied"] == pytest.approx(0.054))
    assert r.meta["nominal_plant"]["mass_kg"] == 11.0 and r.meta["true_plant"]["mass_kg"] == 15.0
    # programmatic variant
    heavier = dataclasses.replace(sc, true_plant=make_plant(20.0, 0.1))
    assert float(heavier.nominal_plant.mass) == 11.0
    # saturation flags follow the true limit
    r = simulate(sc, constant_controller(0.08))
    assert np.all(r["sat_upper"]) and not np.any(r["sat_lower"])


def test_default_true_plant_is_the_nominal_plant():
    sc = make_scenario()
    assert sc.true_plant == sc.nominal_plant or float(sc.true_plant.mass) == 11.0
    with pytest.raises(ValueError, match="effectiveness must be 1"):
        make_scenario(nominal_plant={"mass_kg": 11.0, "F_max_N": 0.1, "effectiveness": 0.9})


# --- results ----------------------------------------------------------------------------------

def test_result_round_trip(scenario, tmp_path):
    r = simulate(scenario, scenario.controller("mpc"))
    r.save(tmp_path / "run")
    back = load_result(tmp_path / "run")
    assert set(back.arrays) == set(r.arrays)
    for name, value in r.arrays.items():
        np.testing.assert_array_equal(back[name], value)
        assert back[name].dtype == value.dtype
    assert back.meta["controller"]["design"]["horizon_steps"] == 20
    assert back.meta["seeds"] == scenario.seeds
    assert back.meta["simulation"]["steps"] == 400
    assert back.meta["timing"]["first_call_s"] > 0.0
    assert result_metrics(back) == pytest.approx(result_metrics(r), nan_ok=True)
    assert set(back.diagnostics) == {"cost", "cost_initial", "grad_norm", "iterations", "status",
                                     "plan"}
    r.save(tmp_path / "light", diagnostics=False)
    assert not load_result(tmp_path / "light").diagnostics


# --- configuration ----------------------------------------------------------------------------

def test_config_files_load():
    for name in ("nominal_matched", "nominal_multirate", "disturbance_pulse"):
        sc = load_scenario(f"config/scenarios/{name}.yaml")
        assert sc.name == name and sc.steps == 6000 and sc.dt == 0.05
        assert sc.x0 == (0.0, 0.0) and sc.reference.position == 1.0
        assert float(sc.nominal_plant.mass) == 11.0 and float(sc.nominal_plant.F_max) == 0.1
        assert set(sc.controllers) == {"pid", "lqr", "mpc", "mppi"}
        for controller in sc.controllers:
            sc.controller(controller)
    matched = load_scenario("config/scenarios/nominal_matched.yaml")
    assert {c["update_interval_s"] for c in matched.controllers.values()} == {0.5}
    assert isinstance(matched.disturbance, dist.Constant)          # no pulse in the nominal case
    assert float(matched.disturbance.force) == -0.01
    multirate = load_scenario("config/scenarios/nominal_multirate.yaml").controllers
    assert multirate["mpc"]["update_interval_s"] > multirate["mppi"]["update_interval_s"] \
        > multirate["pid"]["update_interval_s"] == multirate["lqr"]["update_interval_s"]


def change(path, value):
    def apply(raw):
        *parents, leaf = path.split(".")
        node = raw
        for key in parents:
            node = node[int(key) if key.isdigit() else key]
        if value is KeyError:
            node.pop(leaf)
        else:
            node[leaf] = value
    return apply


@pytest.mark.parametrize("edit, message", [
    (change("nominal_plant.mass_kg", 0.0), "mass_kg must be positive"),
    (change("nominal_plant.mass_kg", float("nan")), "mass_kg must be finite"),
    (change("nominal_plant.F_max_N", -0.1), "F_max_N must be positive"),
    (change("nominal_plant.mass_kg", KeyError), "mass_kg is missing"),
    (change("nominal_plant.thrust", 1.0), "unknown keys: thrust"),
    (change("simulation.dt_s", 0.0), "must be positive"),
    (change("simulation.duration_s", 20.01), "whole multiple"),
    (change("initial_state.position_m", "far"), "must be a number"),
    (change("reference.velocity_m_s", float("inf")), "must be finite"),
    (change("reference", KeyError), "reference is missing"),
    (change("disturbance.components.0.type", "wind"), "type must be"),
    (change("disturbance.components.0.force_N", "big"), "finite number"),
    (change("disturbance", [1, 2]), "must be a mapping"),
    (change("measurement.type", "radar"), "identity or gaussian_noise"),
    (change("measurement", {"type": "gaussian_noise", "position_std_m": -1.0}), "nonnegative"),
    (change("seeds.controller", -1), "nonnegative integer"),
    (change("seeds.plant", 3), "unknown keys: plant"),
    (change("controllers", "missing.yaml"), "not found"),
    (change("extra", 1), "unknown keys: extra"),
])
def test_scenario_validation(edit, message):
    raw = raw_scenario()
    edit(raw)
    with pytest.raises(ValueError, match=message):
        scenario_from_dict(raw)


def test_piecewise_segment_validation():
    for segment, message in (({"t_start_s": 5.0, "t_end_s": 5.0, "force_N": 1.0}, "t_start_s < t_end_s"),
                             ({"t_start_s": 5.0, "t_end_s": 6.0}, "needs force_N")):
        with pytest.raises(ValueError, match=message):
            make_scenario(disturbance={"components": [{"type": "piecewise", "segments": [segment]}]})


def test_optional_sections_have_defaults():
    sc = make_scenario(disturbance=None, measurement=None, seeds=None)
    assert float(sc.disturbance.force) == 0.0 and isinstance(sc.measurement, meas.Identity)
    assert sc.seeds == {"controller": 0, "measurement": 0, "disturbance": 0}
    assert sc.metrics["position_tolerance_m"] == 0.02


def test_unknown_controller_and_settings(scenario):
    with pytest.raises(ValueError, match="no settings for controller"):
        scenario.controller("bang_bang")
    with pytest.raises(ValueError, match="pid:.*unexpected keyword"):
        scenario.controller("pid", gain=3.0)
    with pytest.raises(ValueError, match="update_interval_s is missing"):
        make_scenario(controllers={"pid": {"pole_rad_s": 0.03}}).controller("pid")
