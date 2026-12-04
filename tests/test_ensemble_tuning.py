"""Ensemble objective, cached parallel evaluation, batched simulation and the staged search."""
import copy
import json
import math

import numpy as np
import pytest
import yaml

from cubesat_sim import ensembles, simulate, tuning
from cubesat_sim.config import ROOT, load_controllers, scenario_from_dict
from cubesat_sim.controllers import build_controller
from cubesat_sim.ensemble_tuning import check_search, score_runs, tune_ensemble
from cubesat_sim.evaluation import Evaluator, Request, run_job, run_key
from cubesat_sim.metrics import result_metrics, window_metrics
from cubesat_sim.sim import simulate_batch
from helpers import CONTROLLERS
from test_ensembles import BASE, RANGES

OBJECTIVE = yaml.safe_load((ROOT / "config/tuning/ensemble_objective.yaml").read_text())
SMALL_MPPI = {"update_interval_s": 0.5, "horizon_s": 5.0, "samples": 16, "iterations": 2,
              "first_iterations": 4, "q_velocity": 0.05, "r_control": 1e-3}


def small_sets(duration=60.0):
    make = lambda name, n, seed, **kw: ensembles.scenario_definitions(  # noqa: E731
        ensembles.sample_ensemble(name, BASE, RANGES, n, seed, duration_s=duration, **kw))
    return {"train": make("train", 8, 11, anchor=True), "validation": make("validation", 4, 12),
            "regulation": ensembles.scenario_definitions(ensembles.sample_ensemble(
                "regulation", BASE, RANGES, 2, 13, duration_s=600.0,
                metrics={"steady_window_s": 100.0}))}


PID_SEARCH = {
    "batch": True,
    "fixed": {"update_interval_s": 0.5, "anti_windup": True},
    "candidates": [{"pole_rad_s": 0.05}],
    "space": {"Kp": {"low": 0.1, "high": 3.0, "scale": "log"},
              "Ki": {"low": 1e-4, "high": 0.05, "scale": "log"},
              "Kd": {"low": 2.0, "high": 40.0, "scale": "log"}},
    "stages": {"broad": {"samples": 10, "scenarios": 2}, "screen": [{"keep": 6, "scenarios": 4}],
               "full": {"keep": 4}, "refine": {"samples": 6, "shrink": 0.3, "scenarios": 4,
                                               "keep": 3},
               "finalists": 2},
}


# --- objective ------------------------------------------------------------------------------

def test_cvar_and_aggregate_by_hand():
    values = [3.0, 1.0, 10.0, 2.0, 9.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert tuning.cvar(values, 0.2) == pytest.approx(9.5)          # mean of the worst two
    assert tuning.cvar(values, 0.25) == pytest.approx(9.0)         # ceil(2.5) = 3 values
    assert tuning.cvar(values, 1.0) == pytest.approx(5.5)
    assert tuning.cvar([4.0], 0.2) == 4.0                          # at least one value
    out = tuning.aggregate(values, {"lambda": 0.3, "tail_fraction": 0.2})
    assert out["objective"] == pytest.approx(0.7 * 5.5 + 0.3 * 9.5)
    assert (out["mean"], out["cvar"], out["worst"], out["n"]) == (5.5, 9.5, 10.0, 10)
    assert tuning.aggregate(values, {"lambda": 0.0, "tail_fraction": 0.2})["objective"] == 5.5
    with pytest.raises(ValueError):
        tuning.cvar([], 0.2)


def test_scenario_scales_follow_the_scenario():
    ensemble = ensembles.sample_ensemble("s", BASE, RANGES, 4, 3, anchor=True)
    anchor, other = ensembles.scenarios_of(ensemble)[:2]
    scales = tuning.scenario_scales(anchor, OBJECTIVE)
    assert scales["minimum_time_s"] == pytest.approx(49.44, abs=0.01)
    assert scales["iae_m_s"] == pytest.approx(1.2 * 49.44, abs=0.02)        # Phase 1: 60
    assert scales["settling_time_s"] == pytest.approx(2.5 * 49.44, abs=0.03)  # Phase 1: 120
    assert scales["control_energy_N2_s"] == pytest.approx(0.3)             # Phase 1: 0.3
    assert scales["control_variation_N"] == pytest.approx(1.0)             # Phase 1: 1
    assert (scales["ss_rms_error_m"], scales["ss_rms_velocity_m_s"]) == (0.010, 0.001)
    row = ensemble["scenarios"][1]
    s2 = tuning.scenario_scales(other, OBJECTIVE)
    assert s2["iae_m_s"] == pytest.approx(row["step_m"] * 1.2 * s2["minimum_time_s"])
    assert s2["control_energy_N2_s"] == pytest.approx(0.1 * abs(row["force_N"]) * 300.0)
    long = ensembles.scenarios_of(ensembles.sample_ensemble("l", BASE, RANGES, 2, 3, anchor=True,
                                                            duration_s=3000.0))[0]
    s3 = tuning.scenario_scales(long, OBJECTIVE)
    assert s3["control_energy_N2_s"] == pytest.approx(3.0)
    assert s3["control_variation_N"] == pytest.approx(10.0)
    assert s3["settling_time_s"] == scales["settling_time_s"]             # not the duration


def test_anchor_objective_matches_a_hand_calculation():
    scenario = ensembles.scenarios_of(ensembles.sample_ensemble("s", BASE, RANGES, 1, 3,
                                                                anchor=True))[0]
    metrics = {"finite": True, "constraints_ok": True, "peak_abs_error_m": 1.0,
               "settled": True, "settling_time_s": 61.8, "overshoot_fraction": 0.025,
               "iae_m_s": 29.664, "ss_rms_error_m": 0.005, "ss_rms_velocity_m_s": 0.0005,
               "control_energy_N2_s": 0.15, "control_variation_N": 0.5}
    feasible, status, terms = tuning.scenario_objective(metrics, scenario, OBJECTIVE)
    assert feasible and status == "ok"
    expected = {"tracking": 0.5, "steady": 0.5, "velocity": 0.5, "overshoot": 0.5,
                "settling": 0.5, "actuation": 0.25}
    for term, value in expected.items():
        assert terms[term] == pytest.approx(value, abs=2e-3), term
    unsettled = {**metrics, "settled": False, "settling_time_s": math.nan}
    feasible, status, terms = tuning.scenario_objective(unsettled, scenario, OBJECTIVE)
    assert feasible and status == "not settled" and terms["settling"] == 5.0


def test_regulation_terms():
    good = {"finite": True, "constraints_ok": True, "peak_abs_error_m": 1.0, "settled": True,
            "ss_rms_error_m": 0.02, "ss_rms_velocity_m_s": 0.0005}
    assert tuning.regulation_terms(good, OBJECTIVE) == (
        True, "ok", {"steady": 2.0, "velocity": 0.5, "settling": 0.0})
    lost = tuning.regulation_terms({**good, "settled": False}, OBJECTIVE)
    assert lost[1] == "not settled" and lost[2]["settling"] == 5.0
    assert tuning.regulation_terms({**good, "finite": False}, OBJECTIVE)[0] is False
    assert tuning.regulation_terms({**good, "peak_abs_error_m": 11.0}, OBJECTIVE)[1] == "diverged"


def test_failures_make_a_candidate_infeasible_and_unsettled_runs_are_penalized():
    scenarios = ensembles.scenarios_of(ensembles.sample_ensemble("s", BASE, RANGES, 3, 3,
                                                                 anchor=True))
    ok = {"finite": True, "constraints_ok": True, "peak_abs_error_m": 1.0, "settled": True,
          "settling_time_s": 60.0, "overshoot_fraction": 0.0, "iae_m_s": 30.0,
          "ss_rms_error_m": 0.005, "ss_rms_velocity_m_s": 0.0, "control_energy_N2_s": 0.1,
          "control_variation_N": 0.2}
    record = lambda metrics, status="ok", name="x": {  # noqa: E731
        "scenario": name, "seed": 0, "status": status, "metrics": metrics}
    scored = score_runs([[record(ok)] * 3], scenarios, OBJECTIVE)
    assert scored["feasible"] and scored["settled"] == 3 and scored["n"] == 3

    unsettled = {**ok, "settled": False, "settling_time_s": None}
    with_unsettled = score_runs([[record(ok), record(unsettled), record(ok)]], scenarios,
                                OBJECTIVE)
    assert with_unsettled["feasible"] and with_unsettled["settled"] == 2
    assert with_unsettled["statuses"] == {"ok": 2, "not settled": 1}
    assert with_unsettled["objective"] > scored["objective"]          # penalized, not dropped
    assert with_unsettled["runs"][1]["objective"] > 5.0

    for bad, status in (({**ok, "finite": False}, "non-finite"),
                        ({**ok, "constraints_ok": False}, "actuator limits violated"),
                        ({**ok, "peak_abs_error_m": 50.0}, "diverged")):
        failed = score_runs([[record(ok), record(bad), record(ok)]], scenarios, OBJECTIVE)
        assert not failed["feasible"] and failed["objective"] is None
        assert failed["runs"][1] == {"scenario": "x", "seed": 0, "objective": None,
                                     "status": status}
    rejected = score_runs([[record({}, "rejected: Kp must be positive")] * 3], scenarios,
                          OBJECTIVE)
    assert not rejected["feasible"] and rejected["statuses"] == {"rejected": 3}


def test_objective_and_search_validation():
    tuning.check_ensemble_objective(OBJECTIVE)
    for change, message in (
            ({"risk": {"lambda": 1.5, "tail_fraction": 0.2}}, "lambda"),
            ({"risk": {"lambda": 0.3, "tail_fraction": 0.0}}, "tail_fraction"),
            ({"risk": {"lambda": 0.3}}, "risk needs"),
            ({"normalization": {"iae_time_factor": 1.2}}, "normalization needs"),
            ({"unsettled_penalty": 0.0}, "unsettled_penalty"),
            ({"extra": 1}, "unknown keys")):
        with pytest.raises(ValueError, match=message):
            tuning.check_ensemble_objective({**copy.deepcopy(OBJECTIVE), **change})
    check_search(PID_SEARCH)
    with pytest.raises(ValueError, match="stages needs"):
        check_search({**PID_SEARCH, "stages": {"broad": {"samples": 1, "scenarios": 1}}})
    with pytest.raises(ValueError, match="unknown keys"):
        check_search({**PID_SEARCH, "holdout_seeds": [1]})


def test_window_metrics():
    t = np.linspace(0.0, 10.0, 101)
    arrays = {"t": t, "p": 1.0 - 0.1 * (t > 5.0), "p_ref": np.ones_like(t),
              "v": np.zeros_like(t), "v_ref": np.zeros_like(t)}
    early, late = window_metrics(arrays, 0.0, 5.0), window_metrics(arrays, 6.0, 10.0)
    assert early["rms_error_m"] == 0.0 and early["max_abs_error_m"] == 0.0
    assert late["mean_error_m"] == pytest.approx(0.1) and late["rms_error_m"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="no samples"):
        window_metrics(arrays, 20.0, 30.0)


# --- batched simulation and the evaluator ---------------------------------------------------

@pytest.mark.parametrize("name", ["pid", "lqr", "mppi"])
def test_batched_simulation_matches_single_runs(name):
    settings = SMALL_MPPI if name == "mppi" else CONTROLLERS[name]
    scenarios = ensembles.scenarios_of(ensembles.sample_ensemble("b", BASE, RANGES, 5, 4,
                                                                 anchor=True, duration_s=30.0))
    controllers = [build_controller(name, s.nominal_plant, s.reference, settings, seed=3 + i)
                   for i, s in enumerate(scenarios)]
    single = [simulate(s, c) for s, c in zip(scenarios, controllers)]
    for batch_size in (None, 4):                 # 4: two chunks, the second one padded
        batched = simulate_batch(scenarios, controllers, batch_size=batch_size)
        assert len(batched) == 5
        for a, b in zip(single, batched):
            assert b.meta["scenario"] == a.meta["scenario"]
            for key in ("p", "v", "u_cmd", "F_applied", "p_meas", "F_dist"):
                np.testing.assert_allclose(b[key], a[key], rtol=0, atol=1e-11, err_msg=key)
            assert result_metrics(b)["constraints_ok"]


def test_batched_simulation_groups_different_structures():
    short = ensembles.scenarios_of(ensembles.sample_ensemble("a", BASE, RANGES, 2, 5,
                                                             duration_s=10.0))
    long = ensembles.scenarios_of(ensembles.sample_ensemble("b", BASE, RANGES, 2, 6,
                                                            duration_s=20.0))
    scenarios = [short[0], long[0], short[1], long[1]]
    names = ["pid", "pid", "lqr", "pid"]
    controllers = [build_controller(n, s.nominal_plant, s.reference, CONTROLLERS[n])
                   for n, s in zip(names, scenarios)]
    results = simulate_batch(scenarios, controllers)
    assert [r["p"].size for r in results] == [201, 401, 201, 401]
    assert [r.meta["controller"]["name"] for r in results] == names
    for s, c, r in zip(scenarios, controllers, results):
        np.testing.assert_allclose(r["p"], simulate(s, c)["p"], rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match="one controller per scenario"):
        simulate_batch(scenarios, controllers[:2])


def test_run_job_goes_through_the_ordinary_path():
    definitions = small_sets(30.0)["train"][:3]
    records = run_job(("pid", CONTROLLERS["pid"], definitions, 0, True, ((0.0, 10.0),)))
    for definition, record in zip(definitions, records):
        scenario = scenario_from_dict(definition)
        controller = build_controller("pid", scenario.nominal_plant, scenario.reference,
                                      CONTROLLERS["pid"])
        expected = result_metrics(simulate(scenario, controller))
        assert record["status"] == "ok"
        assert record["metrics"]["iae_m_s"] == pytest.approx(expected["iae_m_s"], rel=1e-9)
        assert record["metrics"]["windows"][0]["t_end_s"] == 10.0
    rejected = run_job(("pid", {"update_interval_s": 0.5, "Kp": -1.0, "Ki": 0.0, "Kd": 1.0},
                        definitions, 0, True, ()))
    assert all(r["status"].startswith("rejected") and r["metrics"] == {} for r in rejected)
    unbatched = run_job(("pid", CONTROLLERS["pid"], definitions, 0, False, ()))
    assert unbatched[1]["metrics"]["iae_m_s"] == pytest.approx(records[1]["metrics"]["iae_m_s"],
                                                               rel=1e-9)


def test_evaluator_cache_and_resumption(tmp_path):
    definitions = small_sets(30.0)["train"]
    cache = tmp_path / "runs.jsonl"
    request = Request("pid", CONTROLLERS["pid"], tuple(definitions[:4]))
    first = Evaluator(cache)
    records = first.evaluate([request])[0]
    assert first.simulated_runs == 4 and not any(r["cached"] for r in records)
    assert len(cache.read_text().splitlines()) == 4
    again = first.evaluate([request])[0]
    assert first.simulated_runs == 4 and all(r["cached"] for r in again)

    # a new evaluator (a restarted job) reads the cache; only new runs are simulated
    with cache.open("a") as handle:
        handle.write('{"key": "cut off by an interrupt')
    second = Evaluator(cache)
    more = second.evaluate([Request("pid", CONTROLLERS["pid"], tuple(definitions[:6]))])[0]
    assert second.simulated_runs == 2
    assert [r["cached"] for r in more] == [True] * 4 + [False] * 2
    assert [r["metrics"] for r in more[:4]] == [r["metrics"] for r in records]
    assert [r["scenario"] for r in more] == [d["name"] for d in definitions[:6]]
    # the cut-off line cost nothing: all six complete records are on their own lines
    assert sum(line.endswith("}") for line in cache.read_text().splitlines()) == 6
    assert Evaluator(cache).evaluate([Request("pid", CONTROLLERS["pid"],
                                              tuple(definitions[:6]))])[0][5]["cached"]

    # an archived (gzip) part of the cache is read as well
    import gzip
    archived = tmp_path / "archived" / "runs.jsonl"
    archived.parent.mkdir()
    with gzip.open(archived.with_name("runs.jsonl.gz"), "wt") as handle:
        complete = [line for line in cache.read_text().splitlines() if line.endswith("}")]
        handle.write("\n".join(complete[:6]) + "\n")
    third = Evaluator(archived)
    third.evaluate([Request("pid", CONTROLLERS["pid"], tuple(definitions[:7]))])
    assert third.simulated_runs == 1 and len(archived.read_text().splitlines()) == 1

    # anything that changes the run changes the key
    key = run_key("pid", CONTROLLERS["pid"], definitions[0], 0)
    assert key == run_key("pid", copy.deepcopy(CONTROLLERS["pid"]), definitions[0], 0)
    changed = [run_key("lqr", CONTROLLERS["pid"], definitions[0], 0),
               run_key("pid", {**CONTROLLERS["pid"], "pole_rad_s": 0.031}, definitions[0], 0),
               run_key("pid", CONTROLLERS["pid"], definitions[1], 0),
               run_key("pid", CONTROLLERS["pid"], definitions[0], 1),
               run_key("pid", CONTROLLERS["pid"], definitions[0], 0, ((0.0, 1.0),))]
    assert len({key, *changed}) == 6


@pytest.mark.slow
def test_parallel_evaluation_matches_serial(tmp_path):
    definitions = small_sets(30.0)["train"]
    requests = [Request("pid", CONTROLLERS["pid"], tuple(definitions)),
                Request("mppi", SMALL_MPPI, tuple(definitions[:4]), seed=5, batch=False)]
    serial = Evaluator(workers=1, chunk=4).evaluate(requests)
    with Evaluator(workers=2, chunk=4) as pool:
        parallel = pool.evaluate(requests)
    for a, b in zip(serial, parallel):
        for x, y in zip(a, b):
            assert x["scenario"] == y["scenario"] and x["seed"] == y["seed"]
            for metric in ("iae_m_s", "final_position_error_m", "control_variation_N"):
                assert y["metrics"][metric] == pytest.approx(x["metrics"][metric], rel=1e-9)


# --- staged search --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pid_report(tmp_path_factory):
    cache = tmp_path_factory.mktemp("tuning") / "pid_runs.jsonl"
    sets = small_sets()
    evaluator = Evaluator(cache)
    report = tune_ensemble("pid", PID_SEARCH, OBJECTIVE, sets, evaluator, rng_seed=1)
    return report, sets, cache, evaluator.simulated_runs


def test_search_stages_and_records(pid_report):
    report, sets, _, _ = pid_report
    candidates = report["candidates"]
    assert report["candidates_total"] == len(candidates) == 1 + 10 + 6
    assert [c["origin"] for c in candidates] == ["explicit"] + ["broad"] * 10 + ["refine"] * 6
    assert report["full_level"] == "train8" and report["ensemble_sizes"]["train"] == 8
    names = [d["name"] for d in sets["train"]]
    for c in candidates:
        assert set(c["settings"]) >= {"update_interval_s", "anti_windup"}
        for level, result in c["levels"].items():
            if level.startswith("train"):
                # every candidate scored at a level saw the same scenarios, in order
                count = int(level[5:])
                assert [r["scenario"] for r in result["runs"]] == names[:count]
            if result["feasible"]:
                values = [r["objective"] for r in result["runs"]]
                assert result["objective"] == pytest.approx(
                    tuning.aggregate(values, OBJECTIVE["risk"])["objective"])
    # broad candidates start on 2 scenarios, refinement candidates on 4
    assert all("train2" in c["levels"] for c in candidates[:11])
    assert all("train4" in c["levels"] and "train2" not in c["levels"] for c in candidates[11:])
    # successive halving: fewer candidates reach the larger subsets
    reached = lambda level: sum(level in c["levels"] for c in candidates)  # noqa: E731
    assert reached("train2") == 11 and reached("train8") < reached("train4") <= 6 + 1 + 6
    assert "train8" in candidates[0]["levels"]          # the pinned explicit candidate
    assert report["expenditure"]["simulated_runs"] > 0
    assert [h["level"] for h in report["history"]][:3] == ["train2", "train4", "train8"]


def test_selection_uses_validation_and_regulation_only(pid_report):
    report, sets, _, _ = pid_report
    by_id = {c["id"]: c for c in report["candidates"]}
    finalists = [by_id[i] for i in report["finalists"]]
    assert finalists and all(c.get("finalist") for c in finalists)
    scores = {}
    for c in finalists:
        validation, regulation = c["levels"]["validation"], c["levels"]["regulation"]
        assert [r["scenario"] for r in validation["runs"]] == [d["name"] for d in sets["validation"]]
        assert [r["scenario"] for r in regulation["runs"]] == [d["name"] for d in sets["regulation"]]
        if validation["feasible"] and regulation["feasible"]:
            scores[c["id"]] = validation["objective"] + 1.0 * regulation["objective"]
            assert c["selection_objective"] == pytest.approx(scores[c["id"]])
    selected = report["selected"]
    assert selected["id"] == min(scores, key=scores.get)
    assert selected["settings"] == by_id[selected["id"]]["settings"]
    assert selected["validation"]["n"] == 4 and selected["regulation"]["n"] == 2
    # no candidate outside the finalists was ever run on the selection sets
    for c in report["candidates"]:
        if c["id"] not in report["finalists"]:
            assert "validation" not in c["levels"] and "regulation" not in c["levels"]
    # the selected settings load through the ordinary factory
    scenario = scenario_from_dict(sets["train"][0])
    build_controller("pid", scenario.nominal_plant, scenario.reference, selected["settings"])


def test_search_is_reproducible_and_resumes_from_its_cache(pid_report, tmp_path):
    report, sets, cache, runs = pid_report
    strip = lambda r: {k: v for k, v in r.items() if k not in ("expenditure", "history")}  # noqa: E731

    # a second search with the finished cache simulates nothing and gives the same report
    resumed = Evaluator(cache)
    again = tune_ensemble("pid", PID_SEARCH, OBJECTIVE, sets, resumed, rng_seed=1)
    assert resumed.simulated_runs == 0 and strip(again) == strip(report)

    # an interrupted search continues from its cache
    partial = tmp_path / "partial.jsonl"
    calls = []

    def interrupt(text):
        calls.append(text)
        if len(calls) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        tune_ensemble("pid", PID_SEARCH, OBJECTIVE, sets, Evaluator(partial), rng_seed=1,
                      progress=interrupt)
    done = len(partial.read_text().splitlines())
    assert 0 < done < runs
    rest = Evaluator(partial)
    finished = tune_ensemble("pid", PID_SEARCH, OBJECTIVE, sets, rest, rng_seed=1)
    assert rest.simulated_runs == runs - done
    assert strip(finished) == strip(report)

    # another search seed gives another search
    other = tune_ensemble("pid", PID_SEARCH, OBJECTIVE, sets, Evaluator(), rng_seed=2)
    assert other["candidates"][1]["settings"] != report["candidates"][1]["settings"]


def test_tuner_never_receives_test_scenarios():
    sets = small_sets()
    with pytest.raises(ValueError, match="exactly: train, validation, regulation"):
        tune_ensemble("pid", PID_SEARCH, OBJECTIVE, {**sets, "test": sets["validation"]},
                      Evaluator())
    config = yaml.safe_load((ROOT / "config/tuning/ensemble_matched.yaml").read_text())
    assert set(config["ensembles"]) == {"train", "validation", "regulation"}
    assert not any("test" in path for path in config["ensembles"].values())
    evaluation = yaml.safe_load((ROOT / "config/evaluation/phase2a.yaml").read_text())
    used_for_tuning = set(config["ensembles"].values())
    for name in ("test", "regulation_test"):
        assert evaluation["sets"][name]["ensemble"] not in used_for_tuning


@pytest.mark.slow
def test_stochastic_controller_uses_separate_seed_sets(tmp_path):
    search = {
        "batch": False, "fixed": SMALL_MPPI, "candidates": [{"temperature": 0.05}],
        "space": {"noise_sigma": {"low": 0.05, "high": 0.4, "scale": "log"}},
        "stages": {"broad": {"samples": 2, "scenarios": 2}, "full": {"keep": 2}, "finalists": 2},
        "seeds": {"search": [0], "finalist": [0, 1], "validation": [1000, 1001]},
    }
    sets = small_sets(30.0)
    sets = {"train": sets["train"][:4], "validation": sets["validation"][:2],
            "regulation": ensembles.scenario_definitions(ensembles.sample_ensemble(
                "regulation", BASE, RANGES, 1, 13, duration_s=60.0))}
    report = tune_ensemble("mppi", search, OBJECTIVE, sets, Evaluator(tmp_path / "c.jsonl"))
    assert report["train_level"] == "train4_finalist"
    for i in report["finalists"]:
        levels = report["candidates"][i]["levels"]
        assert {r["seed"] for r in levels["train4"]["runs"]} == {0}
        assert {r["seed"] for r in levels["train4_finalist"]["runs"]} == {0, 1}
        assert {r["seed"] for r in levels["validation"]["runs"]} == {1000, 1001}
        assert levels["validation"]["n"] == 4            # 2 scenarios x 2 seeds
        assert {r["seed"] for r in levels["regulation"]["runs"]} == {1000}


# --- configuration and design families ------------------------------------------------------

def test_phase2a_configuration_files_are_valid():
    config = yaml.safe_load((ROOT / "config/tuning/ensemble_matched.yaml").read_text())
    assert set(config["search"]) == {"pid", "lqr", "mpc", "mppi"}
    for name, search in config["search"].items():
        check_search(search)
        assert search["fixed"]["update_interval_s"] == 0.5            # matched 2 Hz
        assert search["stages"]["broad"]["scenarios"] % config["chunk"] == 0
    objective = yaml.safe_load((ROOT / config["objective"]).read_text())
    tuning.check_ensemble_objective(objective)
    phase1 = yaml.safe_load((ROOT / "config/tuning/objective.yaml").read_text())
    assert objective["weights"] == phase1["weights"]                  # same for all, as Phase 1
    assert objective["risk"] == {"lambda": 0.3, "tail_fraction": 0.2}


def test_design_families_are_separate_and_load_through_the_factory():
    nominal = load_controllers("config/control/matched.yaml")
    ensemble = load_controllers("config/control/ensemble_matched.yaml")
    # the Phase 1 family is preserved
    assert nominal["pid"]["Kp"] == 0.8186577308798654
    assert nominal["lqr"]["bryson"]["position_m"] == 0.015571051754980502
    assert nominal["mpc"]["horizon_s"] == 20.0 and nominal["mppi"]["samples"] == 512
    scenario = scenario_from_dict(small_sets(30.0)["train"][1])
    for family in (nominal, ensemble):
        assert set(family) == {"pid", "lqr", "mpc", "mppi"}
        for name, settings in family.items():
            assert settings["update_interval_s"] == 0.5
            controller = build_controller(name, scenario.nominal_plant, scenario.reference,
                                          settings)
            assert controller.name == name and controller.interval_s == 0.5
    assert ensemble["pid"] != nominal["pid"]
    for forbidden in ("force", "disturbance", "feedforward", "true_", "noise_std"):
        text = json.dumps({k: v for k, v in ensemble.items()})
        assert forbidden not in text.replace("force_N", "").replace("noise_sigma", "") \
            .replace("noise_knots", "")
