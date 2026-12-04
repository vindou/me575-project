"""Scenario ensembles: sampling, reproducibility, separation, and the scenarios they build."""
import copy

import numpy as np
import pytest
import yaml

from cubesat_sim import ensembles, simulate
from cubesat_sim.config import ROOT, load_scenario
from cubesat_sim.controllers import build_controller
from cubesat_sim.thruster1d import make_plant, minimum_time_maneuver, zoh_step

BASE = "config/scenarios/nominal_matched.yaml"
RANGES = {"mass_kg": [9.9, 12.1], "force_N": [-0.015, -0.005], "step_m": [0.5, 2.0],
          "effectiveness": [0.9, 1.1], "initial_velocity_m_s": [-0.01, 0.01],
          "position_noise_std_m": [0.0, 0.005], "velocity_noise_std_m_s": [0.0, 0.0005]}


def make(name="set", n=16, seed=7, **kwargs):
    return ensembles.sample_ensemble(name, BASE, RANGES, n, seed, **kwargs)


def test_sampling_is_reproducible_and_seeded():
    a, b, c = make(), make(), make(seed=8)
    assert a == b
    assert a["scenarios"] != c["scenarios"]
    assert [r["id"] for r in a["scenarios"]] == [f"set-{i:03d}" for i in range(1, 17)]


def test_values_lie_in_the_ranges():
    for method in ensembles.METHODS:
        rows = make(n=32, method=method)["scenarios"]
        assert len(rows) == 32
        for variable, (low, high) in RANGES.items():
            values = np.array([r[variable] for r in rows])
            assert np.all(values >= low) and np.all(values <= high)


@pytest.mark.parametrize("method, bins", [("sobol", 16), ("lhs", 32)])
def test_sampling_is_space_filling_in_every_variable(method, bins):
    """32 points: every one of `bins` equal intervals of every variable holds a point
    (a Latin hypercube fills all 32; scrambled Sobol points are checked on 16)."""
    rows = make(n=32, method=method)["scenarios"]
    for variable, (low, high) in RANGES.items():
        u = (np.array([r[variable] for r in rows]) - low) / (high - low)
        counts = np.histogram(u, bins=bins, range=(0.0, 1.0))[0]
        assert np.all(counts >= 1), (method, variable, counts)


def test_anchor_is_the_base_scenario_without_noise():
    ensemble = make(n=8, anchor=True)
    anchor, base = ensemble["scenarios"][0], load_scenario(BASE)
    assert anchor["anchor"] and anchor["id"] == "set-anchor" and len(ensemble["scenarios"]) == 8
    assert not any(r["anchor"] for r in ensemble["scenarios"][1:])
    assert (anchor["mass_kg"], anchor["force_N"], anchor["step_m"], anchor["effectiveness"]) \
        == (11.0, -0.01, 1.0, 1.0)
    scenario = ensembles.scenarios_of(ensemble)[0]
    result = simulate(dataclass_with_controllers(scenario, base), base.controller("pid"))
    reference = simulate(base, base.controller("pid"))
    # zero noise is the identity model up to rounding
    np.testing.assert_allclose(result["p"], reference["p"], rtol=0, atol=1e-12)


def dataclass_with_controllers(scenario, base):
    import dataclasses
    return dataclasses.replace(scenario, controllers=base.controllers)


def test_scenarios_vary_the_true_plant_and_never_the_nominal_model():
    ensemble = make(n=8)
    base = load_scenario(BASE)
    scenarios = ensembles.scenarios_of(ensemble)
    gains = []
    for row, scenario in zip(ensemble["scenarios"], scenarios):
        assert float(scenario.nominal_plant.mass) == 11.0
        assert float(scenario.nominal_plant.effectiveness) == 1.0
        assert float(scenario.true_plant.mass) == row["mass_kg"]
        assert float(scenario.true_plant.effectiveness) == row["effectiveness"]
        assert float(scenario.true_plant.F_max) == float(base.nominal_plant.F_max)
        assert scenario.reference.position == pytest.approx(row["step_m"])
        assert scenario.x0 == (0.0, row["initial_velocity_m_s"])
        assert scenario.seeds["measurement"] == row["measurement_seed"]
        assert scenario.duration_s == base.duration_s
        controller = build_controller("lqr", scenario.nominal_plant, scenario.reference,
                                      base.controllers["lqr"])
        gains.append(np.asarray(controller.design["K"]))
    for K in gains[1:]:
        np.testing.assert_array_equal(K, gains[0])      # the design ignores the true plant


def test_duration_and_metric_overrides():
    ensemble = make(n=2, duration_s=600.0, metrics={"steady_window_s": 120.0})
    scenario = ensembles.scenarios_of(ensemble)[0]
    assert scenario.duration_s == 600.0 and scenario.metrics["steady_window_s"] == 120.0
    assert scenario.metrics["position_tolerance_m"] == 0.02


def test_environment_noise_is_paired_across_controllers():
    """The measurement noise of a scenario is the same sequence for every controller, and
    differs between scenarios."""
    ensemble = make(n=2, duration_s=20.0)
    base = load_scenario(BASE)
    noise = {}
    for i, scenario in enumerate(ensembles.scenarios_of(ensemble)):
        for name in ("pid", "lqr"):
            controller = build_controller(name, scenario.nominal_plant, scenario.reference,
                                          base.controllers[name])
            r = simulate(scenario, controller)
            noise[i, name] = (r["p_meas"] - r["p"][:-1])[::10]     # at the update instants
    np.testing.assert_allclose(noise[0, "pid"], noise[0, "lqr"], atol=1e-15)
    assert np.std(noise[0, "pid"]) > 0.0
    assert not np.allclose(noise[0, "pid"], noise[1, "pid"])


def test_save_and_load_round_trip(tmp_path):
    ensemble = make(n=4, anchor=True)
    ensembles.save_ensemble(ensemble, tmp_path / "set.yaml")
    assert ensembles.load_ensemble(tmp_path / "set.yaml") == ensemble
    broken = {k: v for k, v in ensemble.items() if k != "seed"}
    (tmp_path / "broken.yaml").write_text(yaml.safe_dump(broken))
    with pytest.raises(ValueError, match="seed is missing"):
        ensembles.load_ensemble(tmp_path / "broken.yaml")


def test_separation_check():
    train, validation = make("train", seed=1, anchor=True), make("validation", seed=2)
    ensembles.check_separate(train, validation)
    with pytest.raises(ValueError, match="share a seed"):
        ensembles.check_separate(train, make("other", seed=1))
    clash = copy.deepcopy(validation)
    clash["scenarios"][3] = {**train["scenarios"][5], "id": "validation-004"}
    with pytest.raises(ValueError, match="share"):
        ensembles.check_separate(train, clash)
    renamed = copy.deepcopy(validation)
    renamed["scenarios"][0]["id"] = train["scenarios"][1]["id"]
    with pytest.raises(ValueError, match="scenario id"):
        ensembles.check_separate(train, renamed)


def test_recorded_phase2a_ensembles_are_reproducible_and_separate():
    spec = yaml.safe_load((ROOT / "config/ensembles/phase2a.yaml").read_text())
    loaded = {}
    for name, split in spec["splits"].items():
        loaded[name] = ensembles.load_ensemble(ROOT / spec["output"] / f"{name}.yaml")
        again = ensembles.sample_ensemble(
            name, spec["base"], spec["ranges"], split["n"], split["seed"],
            method=spec["method"], anchor=split.get("anchor", False),
            duration_s=split.get("duration_s"), metrics=split.get("metrics"))
        assert again == loaded[name], name
    assert {"train", "validation", "test"} <= set(loaded)
    ensembles.check_separate(*loaded.values())
    points = [tuple(r[v] for v in ensembles.VARIABLES) for e in loaded.values()
              for r in e["scenarios"] if not r["anchor"]]
    assert len(points) == len(set(points))


@pytest.mark.parametrize("change, message", [
    ({"force_N": [-0.01, 0.0]}, "force_N must be negative"),
    ({"mass_kg": [12.0, 10.0]}, "low <= high"),
    ({"step_m": [0.0, 1.0]}, "step_m must be positive"),
    ({"position_noise_std_m": [-0.001, 0.0]}, "nonnegative"),
    ({"mass_kg": "heavy"}, r"must be \[low, high\]"),
])
def test_invalid_ranges_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        ensembles.sample_ensemble("bad", BASE, {**RANGES, **change}, 4, 0)
    with pytest.raises(ValueError, match="needs exactly"):
        ensembles.check_ranges({"mass_kg": [10, 12]})
    with pytest.raises(ValueError, match="method"):
        ensembles.unit_samples(4, 2, 0, method="grid")


@pytest.mark.parametrize("v0", [0.0, 0.01, -0.01])
def test_minimum_time_with_initial_velocity(v0):
    """Full thrust for t_switch, then coasting, ends at rest exactly at the distance."""
    plant, F_d, distance = make_plant(10.5, 0.1, 0.95), -0.008, 0.8
    plan = minimum_time_maneuver(distance, plant, F_d, v0=v0)
    thrust = float(plant.effectiveness) * float(plant.F_max)
    x = zoh_step(np.array([0.0, v0]), thrust + F_d, plant.mass, plan["t_switch_s"])
    assert float(x[1]) == pytest.approx(plan["v_peak_m_s"])
    x = zoh_step(x, F_d, plant.mass, plan["t_total_s"] - plan["t_switch_s"])
    assert float(x[0]) == pytest.approx(distance) and abs(float(x[1])) < 1e-12
    if v0 == 0.0:
        assert plan["t_total_s"] == pytest.approx(
            minimum_time_maneuver(distance, plant, F_d)["t_total_s"])
    with pytest.raises(ValueError, match="too large to stop"):
        minimum_time_maneuver(0.01, plant, F_d, v0=0.05)
