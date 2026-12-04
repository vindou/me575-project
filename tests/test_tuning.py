"""Tuning objective and search."""
import json
import math

import numpy as np
import pytest
import yaml

from cubesat_sim import tuning
from cubesat_sim.config import ROOT
from helpers import make_scenario

OBJECTIVE = yaml.safe_load((ROOT / "config/tuning/objective.yaml").read_text())


def metrics(**changes):
    base = {"finite": True, "constraints_ok": True, "peak_abs_error_m": 1.0, "settled": True,
            "settling_time_s": 60.0, "iae_m_s": 30.0, "ss_rms_error_m": 0.005,
            "ss_rms_velocity_m_s": 0.0005, "overshoot_fraction": 0.025,
            "control_energy_N2_s": 0.06, "control_variation_N": 0.4}
    return {**base, **changes}


def test_objective_terms_are_normalized_and_weighted():
    tuning.check_objective(OBJECTIVE)
    feasible, status, terms = tuning.objective_terms(metrics(), OBJECTIVE)
    assert feasible and status == "ok"
    assert terms == pytest.approx({"tracking": 0.5, "steady": 0.5, "velocity": 0.5,
                                   "overshoot": 0.5, "settling": 0.5,
                                   "actuation": 0.5 * 0.5 * (0.06 / 0.3 + 0.4 / 1.0)})
    # a run exactly at the benchmark objectives scores 1 in each performance term
    at_objective = metrics(settling_time_s=120.0, ss_rms_error_m=0.010,
                           ss_rms_velocity_m_s=0.001, overshoot_fraction=0.05, iae_m_s=60.0)
    _, _, terms = tuning.objective_terms(at_objective, OBJECTIVE)
    assert [terms[k] for k in ("tracking", "steady", "velocity", "overshoot", "settling")] == \
        pytest.approx([1.0] * 5)


def test_failures_are_infeasible_and_unsettled_is_penalized():
    for change, status in ((dict(finite=False), "non-finite"),
                           (dict(constraints_ok=False), "actuator limits violated"),
                           (dict(peak_abs_error_m=50.0), "diverged")):
        feasible, got, terms = tuning.objective_terms(metrics(**change), OBJECTIVE)
        assert not feasible and got == status and terms == {}
    feasible, status, terms = tuning.objective_terms(
        metrics(settled=False, settling_time_s=math.nan), OBJECTIVE)
    assert feasible and status == "not settled" and terms["settling"] == 5.0
    # the penalty exceeds the settling term of any settled run of the nominal duration
    assert OBJECTIVE["unsettled_penalty"] > 300.0 / OBJECTIVE["scales"]["settling_time_s"]


def test_objective_validation():
    for edit, message in ((lambda o: o["weights"].pop("steady"), "weights needs exactly"),
                          (lambda o: o["scales"].update(iae_m_s=0.0), "finite and positive"),
                          (lambda o: o.update(unsettled_penalty=-1), "finite and positive"),
                          (lambda o: o.update(bonus=1), "unknown keys")):
        objective = json.loads(json.dumps(OBJECTIVE))
        edit(objective)
        with pytest.raises(ValueError, match=message):
            tuning.check_objective(objective)


def test_sampling_and_shrinking():
    rng = np.random.default_rng(0)
    log = {"low": 1e-3, "high": 10.0, "scale": "log"}
    values = np.array([tuning._sample(rng, log) for _ in range(2000)])
    assert values.min() >= 1e-3 and values.max() <= 10.0
    assert np.median(values) == pytest.approx(0.1, rel=0.3)             # log-uniform
    assert all(isinstance(tuning._sample(rng, {"low": 2, "high": 9, "type": "int"}), int)
               for _ in range(20))
    assert {tuning._sample(rng, {"choices": [5, None, "a"]}) for _ in range(60)} == {5, None, "a"}
    stepped = [tuning._sample(rng, {"low": 5.0, "high": 20.0, "step": 2.5}) for _ in range(50)]
    assert all(abs(v / 2.5 - round(v / 2.5)) < 1e-12 and 5.0 <= v <= 20.0 for v in stepped)
    narrow = tuning._shrink(log, 1.0, 0.25)
    assert narrow["low"] == pytest.approx(10 ** -0.5) and narrow["high"] == pytest.approx(10 ** 0.5)
    assert tuning._shrink(log, 9.0, 0.25)["high"] == 10.0                # clipped to the range
    assert tuning._shrink({"low": 0.0, "high": 8.0}, 2.0, 0.5) == {"low": 0.0, "high": 4.0}
    assert tuning._shrink({"choices": [1, 2, 3]}, 2, 0.3) == {"choices": [2]}
    assert tuning.nested({"a.b": 1, "a.c": 2, "d": 3}) == {"a": {"b": 1, "c": 2}, "d": 3}


def test_search_is_reproducible_and_records_everything():
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 150.0})
    search = {"fixed": {"update_interval_s": 0.5, "bryson.force_N": 0.1},
              "space": {"bryson.position_m": {"low": 0.01, "high": 0.3, "scale": "log"},
                        "bryson.velocity_m_s": {"low": 3e-4, "high": 0.02, "scale": "log"}},
              "candidates": [{"bryson.position_m": 0.05, "bryson.velocity_m_s": 0.002}],
              "stages": [{"samples": 12}, {"samples": 8, "shrink": 0.3}]}
    a = tuning.tune(sc, "lqr", search, OBJECTIVE, rng_seed=3)
    b = tuning.tune(sc, "lqr", search, OBJECTIVE, rng_seed=3)
    assert json.dumps(a) == json.dumps(b)                               # also JSON-serializable
    other = tuning.tune(sc, "lqr", search, OBJECTIVE, rng_seed=4)
    assert a["candidates"][1]["settings"] != other["candidates"][1]["settings"]
    assert a["evaluations"] == 21 and len(a["candidates"]) == 21 and a["simulations"] == 21
    assert [c["stage"] for c in a["candidates"]] == [0] + [1] * 12 + [2] * 8
    first = a["candidates"][0]
    assert first["settings"] == {"update_interval_s": 0.5, "bryson": {
        "force_N": 0.1, "position_m": 0.05, "velocity_m_s": 0.002}}
    for c in a["candidates"]:
        assert {"id", "stage", "settings", "feasible", "status", "objective", "terms",
                "metrics"} <= set(c)
        if c["feasible"]:
            assert c["objective"] == pytest.approx(sum(c["terms"].values()))
    feasible = [c["objective"] for c in a["candidates"] if c["feasible"]]
    assert a["selected"]["objective"] == min(feasible)
    assert a["selected"]["settings"] == a["candidates"][a["selected"]["id"]]["settings"]
    # stage 2 samples inside the shrunk range around the best of stage 1
    best1 = min((c for c in a["candidates"][:13] if c["feasible"] and c["sampled"]),
                key=lambda c: c["objective"])
    for c in a["candidates"][13:]:
        ratio = c["sampled"]["bryson.position_m"] / best1["sampled"]["bryson.position_m"]
        assert abs(math.log(ratio)) <= 0.5 * 0.3 * math.log(30.0) + 1e-9
    # the selected design holds no disturbance value
    assert "disturbance" not in json.dumps(a["selected"]["settings"])


def test_rejected_and_stochastic_candidates():
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 30.0})
    bad = tuning.evaluate(sc, "mpc", {"update_interval_s": 0.5, "horizon_s": 10.2}, OBJECTIVE)
    assert not bad["feasible"] and bad["status"].startswith("rejected") and bad["objective"] is None
    settings = {"update_interval_s": 0.5, "horizon_s": 5.0, "samples": 32, "iterations": 2,
                "first_iterations": 4}
    multi = tuning.evaluate(sc, "mppi", settings, OBJECTIVE, seeds=[0, 1, 2])
    assert multi["feasible"] and len(multi["seed_objectives"]) == 3
    assert multi["objective"] == pytest.approx(np.mean(multi["seed_objectives"]))
    assert multi["objective_std"] > 0.0
    report = tuning.tune(sc, "mppi", {"fixed": settings, "stages": [{"samples": 1}],
                                      "seeds": [0, 1], "holdout_seeds": [10, 11, 12]}, OBJECTIVE)
    assert report["simulations"] == 2 and report["holdout"]["seeds"] == [10, 11, 12]
    assert len(report["holdout"]["runs"]) == 3 and report["holdout"]["feasible"] == 3
    with pytest.raises(ValueError, match="unknown keys"):
        tuning.tune(sc, "pid", {"budget": 3}, OBJECTIVE)
    with pytest.raises(ValueError, match="log range needs low > 0"):
        tuning.check_search({"space": {"Kp": {"low": 0.0, "high": 1.0, "scale": "log"}}})


def test_tuning_files_are_valid():
    for name in ("matched", "multirate"):
        config = yaml.safe_load((ROOT / f"config/tuning/{name}.yaml").read_text())
        assert config["objective"] == "config/tuning/objective.yaml"
        for controller, search in config["search"].items():
            tuning.check_search(search)
            assert "update_interval_s" in search["fixed"]
            assert "force" not in json.dumps(search).replace("bryson.force_N", "")
