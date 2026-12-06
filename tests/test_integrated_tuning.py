"""Tests of the tuning objective, the scenario ensembles, the classification objectives,
the timing benchmark and the figures of the integrated model."""
import copy
import math

import numpy as np
import pytest
import yaml

import cubesat_sim  # noqa: F401
from cubesat_sim import ensembles, stats, tuning
from cubesat_sim.config import ROOT, load_scenario, scenario_from_dict
from cubesat_sim.integrated import ensembles as cubesat_ensembles
from cubesat_sim.integrated import objective as ob
from cubesat_sim.metrics import result_metrics
from cubesat_sim.sim import simulate

from integrated_helpers import make, raw

BASE = "config/integrated/scenarios/nominal_combined.yaml"
OBJECTIVE = yaml.safe_load((ROOT / "config/integrated/tuning/objective.yaml").read_text())
RANGES = yaml.safe_load((ROOT / "config/integrated/ensembles/recovery.yaml").read_text())["ranges"]


@pytest.fixture(scope="module")
def nominal_run():
    scenario = make(simulation={"dt_s": 0.05, "duration_s": 300.0},
                    initial_state={"attitude_error": {"axis": [1, 1, -1], "angle_deg": 20.0}})
    return scenario, result_metrics(simulate(scenario, scenario.controller("lqr")))


def test_objective_file_is_valid_and_dispatched():
    assert tuning.check_ensemble_objective(copy.deepcopy(OBJECTIVE))["model"] == "cubesat"
    bad = copy.deepcopy(OBJECTIVE)
    del bad["weights"]["lateral"]
    with pytest.raises(ValueError, match="weights"):
        tuning.check_ensemble_objective(bad)
    bad = copy.deepcopy(OBJECTIVE)
    bad["normalization"]["ss_rms_att_error_arcsec"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        tuning.check_ensemble_objective(bad)


def test_characteristic_time_is_slew_time_plus_minimum_time():
    scenario = load_scenario(BASE)
    times = ob.characteristic_times(scenario)
    assert times["initial_attitude_error_deg"] == pytest.approx(20.0)
    assert times["slew_time_s"] == pytest.approx(20.0 / 0.5)
    # without an attitude error the time is the 1D minimum time from rest
    aligned = load_scenario("config/integrated/scenarios/nominal_translation.yaml")
    from cubesat_sim import thruster1d
    plant1d = thruster1d.make_plant(11.0, 0.1, 1.0)
    t_star = thruster1d.minimum_time_maneuver(1.0, plant1d, -0.01)["t_total_s"]
    assert ob.characteristic_times(aligned)["characteristic_time_s"] == pytest.approx(t_star)
    assert times["characteristic_time_s"] > 40.0 + t_star      # pushed back during the slew


def test_objective_terms_and_unsettled_penalty(nominal_run):
    scenario, metrics = nominal_run
    feasible, status, terms = tuning.scenario_objective(metrics, scenario, OBJECTIVE)
    assert feasible and set(terms) == set(ob.TERMS)
    assert all(math.isfinite(v) and v >= 0.0 for v in terms.values())
    scales = ob.scenario_scales(scenario, OBJECTIVE)
    assert terms["att_steady"] == pytest.approx(metrics["ss_rms_att_error_arcsec"] / 30.0)
    assert terms["lateral"] == pytest.approx(metrics["final_lateral_speed_m_s"] / 0.001)
    if metrics["settled"]:
        assert status == "ok"
        assert terms["settling"] == pytest.approx(metrics["settling_time_s"]
                                                  / scales["settling_time_s"])
    # a run in which only one subsystem settles pays the full penalty
    half = {**metrics, "settled": False}
    assert tuning.scenario_objective(half, scenario, OBJECTIVE)[2]["settling"] == 5.0


def test_infeasible_runs_have_no_objective(nominal_run):
    scenario, metrics = nominal_run
    for change, status in (({"finite": False}, "non-finite"),
                           ({"constraints_ok": False}, "actuator limits violated"),
                           ({"peak_abs_error_m": 11.0}, "diverged")):
        feasible, got, terms = tuning.scenario_objective({**metrics, **change}, scenario,
                                                         OBJECTIVE)
        assert (feasible, got, terms) == (False, status, {})


def test_regulation_terms_use_attitude_and_translation(nominal_run):
    scenario, metrics = nominal_run
    feasible, _, terms = tuning.regulation_terms(metrics, OBJECTIVE, scenario)
    assert feasible and {"steady", "att_steady", "att_rate", "momentum", "settling"} <= set(terms)


def test_ensemble_is_reproducible_and_every_scenario_builds():
    a = ensembles.sample_ensemble("t", BASE, RANGES, 6, 11, anchor=True)
    b = ensembles.sample_ensemble("t", BASE, RANGES, 6, 11, anchor=True)
    assert a == b and a["model"] == "cubesat" and len(a["scenarios"]) == 6
    assert a["scenarios"][0]["anchor"] and a["scenarios"][0]["attitude_error_deg"] == 20.0
    for row, definition in zip(a["scenarios"], ensembles.scenario_definitions(a)):
        scenario = scenario_from_dict(definition)
        assert scenario.model == "cubesat"
        for name in cubesat_ensembles.VARIABLES:
            low, high = RANGES[name]
            if not row["anchor"]:
                assert low <= row[name] <= high
        assert float(scenario.true_plant.mass) == pytest.approx(row["mass_kg"])
        assert np.linalg.norm(scenario.reference.axis) == pytest.approx(1.0)
        h0 = np.asarray(scenario.x0)[13:17]
        assert np.abs(h0).max() == pytest.approx(row["wheel_momentum_frac"] * 0.015)
        # the nominal plant never varies
        assert float(scenario.nominal_plant.mass) == 11.0
    c = ensembles.sample_ensemble("t", BASE, RANGES, 6, 12, anchor=True)
    assert c["scenarios"][1] != a["scenarios"][1]


def test_ensemble_ranges_are_checked():
    bad = copy.deepcopy(RANGES)
    bad["force_N"] = [-0.01, 0.0]
    with pytest.raises(ValueError, match="force_N"):
        ensembles.sample_ensemble("t", BASE, bad, 2, 1)
    bad = copy.deepcopy(RANGES)
    del bad["torque_Nm"]
    with pytest.raises(ValueError, match="ranges"):
        ensembles.sample_ensemble("t", BASE, bad, 2, 1)


def test_recorded_ensembles_load_and_are_separate():
    loaded = [ensembles.load_ensemble(f"config/integrated/ensembles/recovery/{name}.yaml")
              for name in ("train", "validation", "regulation", "test", "regulation_test")]
    ensembles.check_separate(*loaded)
    assert [len(e["scenarios"]) for e in loaded] == [16, 16, 4, 32, 4]


def test_classification_uses_the_integrated_objectives():
    row = {"status": "ok", "finite": True, "constraints_ok": True, "bounded": True,
           "settled": True, "ss_rms_error_m": 0.005, "ss_rms_velocity_m_s": 0.0005,
           "overshoot_fraction": 0.0, "ss_rms_att_error_arcsec": 10.0,
           "ss_rms_rate_deg_s": 0.001, "rate_limit_excess_deg_s": 0.0,
           "final_lateral_speed_m_s": 0.0005}
    assert stats.classify(row, ob.OBJECTIVES)["outcome"] == "objectives_met"
    for key, value in (("ss_rms_att_error_arcsec", 31.0), ("final_lateral_speed_m_s", 0.002),
                       ("rate_limit_excess_deg_s", 0.1)):
        assert stats.classify({**row, key: value}, ob.OBJECTIVES)["outcome"] == "settled"
    # the 1D objectives alone would not have noticed
    assert stats.classify({**row, "final_lateral_speed_m_s": 0.002})["outcome"] == "objectives_met"


def test_latency_benchmark_runs_the_closed_loop():
    from cubesat_sim.integrated.benchmarking import benchmark_controller
    scenario = make()
    out = benchmark_controller(scenario, scenario.controller("pid"), n_updates=12)
    assert out["warm"]["updates"] == 11 and out["warm"]["median_s"] > 0.0
    assert out["first_call_s"] >= out["cold_update_s"] > 0.0
    assert len(out["trace"]["t"]) == 12 and out["trace"]["t"][1] == pytest.approx(0.5)


def test_figures_and_animation_build():
    import matplotlib
    matplotlib.use("Agg")
    from cubesat_sim.integrated import viz as iviz
    scenario = make(simulation={"dt_s": 0.05, "duration_s": 10.0})
    result = simulate(scenario, scenario.controller("pid"))
    fig = iviz.maneuver_figure([{"controller": "pid", "family": "nominal",
                                 "arrays": result.arrays}],
                               {"attitude_tolerance_arcsec": 60.0, "position_tolerance_m": 0.02,
                                "wheel_momentum_warning_frac": 0.8}, {"h_max": 0.015})
    assert len(fig.axes) == 5
    animation = iviz.animation(result.arrays, scenario.true_plant,
                               q_ref=np.asarray(scenario.reference.q_ref))
    assert len(animation.frames) > 1


def test_experiment_scenarios_load():
    for name in ("nominal_combined", "nominal_attitude", "nominal_translation", "off_axis"):
        scenario = load_scenario(f"config/integrated/scenarios/{name}.yaml")
        b = np.asarray(scenario.nominal_plant.thrust_axis)
        from scipy.spatial.transform import Rotation
        R = Rotation.from_quat(np.asarray(scenario.reference.q_ref)).as_matrix()
        np.testing.assert_allclose(R @ b, np.asarray(scenario.reference.axis), atol=1e-12)
