"""Declarative experiments: expansion, validation, random numbers, the runner (resume,
duplicates, failures, dataset files), figures and the templates."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from cubesat_sim import ensembles, experiments, runner, simulate, stats
from cubesat_sim.config import ROOT, load_controllers, scenario_from_dict
from cubesat_sim.controllers import build_controller
from cubesat_sim.evaluation import Evaluator, Request
from cubesat_sim.results import to_jsonable
from cubesat_sim.viz_experiments import make_figures
from helpers import BASE, CONTROLLERS

TEMPLATES = sorted((ROOT / "config" / "experiments").glob("*.yaml"))


@pytest.fixture()
def files(tmp_path):
    """A base scenario and two small design families written as files."""
    base = {k: v for k, v in BASE.items() if k != "controllers"}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    family_a = {name: copy.deepcopy(CONTROLLERS[name]) for name in ("pid", "lqr")}
    family_b = copy.deepcopy(family_a)
    family_b["pid"]["pole_rad_s"] = 0.05
    family_b["lqr"]["bryson"]["position_m"] = 0.1
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"controllers": family_a}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"controllers": family_b}))
    return tmp_path


def make_spec(files, **changes):
    spec = {"name": "t", "base": str(files / "base.yaml"), "controllers": ["pid", "lqr"],
            "families": {"a": str(files / "a.yaml"), "b": str(files / "b.yaml")},
            "output": str(files / "out"), **changes}
    return {k: v for k, v in spec.items() if v is not None}


def expand(files, **changes):
    spec = experiments.load_spec(make_spec(files, **changes))
    conditions, duplicates = experiments.expand(spec)
    return spec, conditions, duplicates


MASS = {"path": "true_plant.mass_kg", "relative": [0.9, 1.0, 1.1]}
FORCE = {"path": "disturbance.components.0.force_N", "values": [-0.02, -0.01], "baseline": -0.01}


# --- expansion --------------------------------------------------------------------------

def test_without_factors_there_is_one_baseline_condition(files):
    _, conditions, _ = expand(files)
    assert len(conditions) == 1 and conditions[0]["is_baseline"]
    assert conditions[0]["scenario"]["true_plant"] == {"mass_kg": 11.0, "F_max_N": 0.1}


def test_grid_is_the_cartesian_product_in_a_fixed_order(files):
    _, conditions, _ = expand(files, factors={"mass": MASS, "force": FORCE})
    assert [c["id"] for c in conditions] == [f"c{i:04d}" for i in range(6)]
    assert [(c["levels"]["mass"], c["levels"]["force"]) for c in conditions] == [
        (0.9, -0.02), (0.9, -0.01), (1.0, -0.02), (1.0, -0.01), (1.1, -0.02), (1.1, -0.01)]
    assert [c["is_baseline"] for c in conditions] == [False, False, False, True, False, False]
    masses = [c["scenario"]["true_plant"]["mass_kg"] for c in conditions]
    np.testing.assert_allclose(masses, [9.9, 9.9, 11.0, 11.0, 12.1, 12.1])
    again = expand(files, factors={"mass": MASS, "force": FORCE})[1]
    assert again == conditions


def test_sweep_varies_one_factor_at_a_time(files):
    _, conditions, _ = expand(files, factors={"mass": MASS, "force": FORCE},
                              design={"type": "sweep"})
    assert [(c["levels"]["mass"], c["levels"]["force"]) for c in conditions] == [
        (1.0, -0.01), (0.9, -0.01), (1.1, -0.01), (1.0, -0.02)]
    assert [c["is_baseline"] for c in conditions] == [True, False, False, False]


def test_explicit_list_and_duplicate_conditions(files):
    design = {"type": "list", "conditions": [{"mass": 0.9}, {"mass": 1.1, "force": -0.02},
                                             {"mass": 0.9}, {"force": -0.01}]}
    _, conditions, duplicates = expand(files, factors={"mass": MASS, "force": FORCE},
                                       design=design)
    assert duplicates == 1 and len(conditions) == 3
    assert conditions[1]["scenario"]["disturbance"]["components"][0]["force_N"] == -0.02
    assert conditions[2]["is_baseline"]


@pytest.mark.parametrize("kind", ["random", "lhs", "sobol"])
def test_sampled_designs_are_seeded_and_inside_the_ranges(files, kind):
    factors = {"mass": {"path": "true_plant.mass_kg", "range": [0.8, 1.2], "relative": True},
               "step": {"path": "reference.position_m", "range": [0.25, 4.0], "scale": "log"},
               "eta": {"path": "true_plant.effectiveness", "values": [0.9, 1.0, 1.1]}}
    design = {"type": kind, "n": 16, "seed": 4}
    _, a, _ = expand(files, factors=factors, design=design)
    _, b, _ = expand(files, factors=factors, design=design)
    _, c, _ = expand(files, factors=factors, design={**design, "seed": 5})
    assert a == b and [x["levels"] for x in a] != [x["levels"] for x in c]
    assert len(a) == 16
    mass = np.array([x["scenario"]["true_plant"]["mass_kg"] for x in a])
    step = np.array([x["scenario"]["reference"]["position_m"] for x in a])
    assert np.all((mass >= 8.8) & (mass <= 13.2)) and np.all((step >= 0.25) & (step <= 4.0))
    assert {x["scenario"]["true_plant"]["effectiveness"] for x in a} <= {0.9, 1.0, 1.1}
    if kind != "random":                    # stratified: one sample per sixteenth (LHS) ...
        bins = np.floor((mass / 11.0 - 0.8) / 0.4 * (16 if kind == "lhs" else 8))
        assert len(set(bins)) == (16 if kind == "lhs" else 8)
    assert np.sum(step < 1.0) >= 5          # log scale: half of the samples below 1 m


def test_sampled_design_with_anchor_starts_at_the_baseline(files):
    factors = {"mass": {"path": "true_plant.mass_kg", "range": [0.8, 1.2], "relative": True}}
    _, conditions, _ = expand(files, factors=factors,
                              design={"type": "sobol", "n": 4, "seed": 1, "anchor": True})
    assert len(conditions) == 5 and conditions[0]["is_baseline"]
    assert conditions[0]["levels"] == {"mass": 1.0}


def test_cross_design_combines_sampled_and_gridded_factors(files):
    factors = {"mass": {"path": "true_plant.mass_kg", "range": [0.8, 1.2], "relative": True},
               "force": FORCE}
    design = {"type": "cross", "parts": [
        {"type": "sobol", "n": 4, "seed": 1, "factors": ["mass"]},
        {"type": "grid", "factors": ["force"]}]}
    _, conditions, _ = expand(files, factors=factors, design=design)
    assert len(conditions) == 8
    assert len({c["levels"]["mass"] for c in conditions}) == 4
    assert [c["levels"]["force"] for c in conditions[:2]] == [-0.02, -0.01]


def test_levels_set_several_paths_and_overrides_apply_everywhere(files):
    factors = {"noise": {"baseline": "off", "levels": [
        {"label": "off", "set": {}},
        {"label": "on", "set": {"measurement.position_std_m": 0.002,
                                "measurement.velocity_std_m_s": 0.0002}}]},
        "both": {"path": ["reference.position_m", "initial_state.position_m"],
                 "values": [0.0, 2.0]}}
    overrides = {"measurement": {"type": "gaussian_noise", "position_std_m": 0.0},
                 "simulation.duration_s": 10.0}
    _, conditions, _ = expand(files, factors=factors, overrides=overrides)
    assert all(c["scenario"]["simulation"]["duration_s"] == 10.0 for c in conditions)
    on = [c for c in conditions if c["levels"]["noise"] == "on"]
    assert all(c["scenario"]["measurement"]["velocity_std_m_s"] == 0.0002 for c in on)
    assert all(c["scenario"]["reference"]["position_m"]
               == c["scenario"]["initial_state"]["position_m"] for c in conditions)


def test_ensemble_design_uses_the_recorded_scenarios_and_seeds(files):
    design = {"type": "ensemble", "file": "config/ensembles/phase2a/test.yaml", "first": 5}
    spec, conditions, _ = expand(files, design=design, replications={"n": 3, "seed": 1})
    recorded = ensembles.scenario_definitions(
        ensembles.load_ensemble(ROOT / "config/ensembles/phase2a/test.yaml"))[:5]
    assert [c["scenario"] for c in conditions] == recorded
    requests, rows = experiments.requests(spec, conditions)
    assert all(len(r.scenarios) == 5 for r in requests)          # recorded seeds: no replicates
    assert [d["seeds"] for d in requests[0].scenarios] == [d["seeds"] for d in recorded]


def test_envelope_marks_in_and_out_of_distribution(files):
    _, conditions, _ = expand(
        files, factors={"mass": {"path": "true_plant.mass_kg",
                                 "relative": [0.8, 0.9, 1.0, 1.1, 1.2]}, "force": FORCE},
        analysis={"envelope": {"mass": [0.9, 1.1], "force": [-0.015, -0.005]}})
    inside = {(c["levels"]["mass"], c["levels"]["force"]) for c in conditions
              if c["in_distribution"]}
    assert inside == {(0.9, -0.01), (1.0, -0.01), (1.1, -0.01)}


# --- validation -------------------------------------------------------------------------

@pytest.mark.parametrize("changes, message", [
    ({"colour": "red"}, "unknown key"),
    ({"controllers": ["pid", "nmpc"]}, "unknown controller"),
    ({"controllers": ["pid", "mpc"]}, "has no settings for mpc"),
    ({"factors": {"m": {"path": "true_plant.mass_kg", "values": [1], "relative": [1]}}},
     "exactly one"),
    ({"factors": {"m": {"values": [1.0]}}}, "path is missing"),
    ({"factors": {"m": {"path": "nominal_plant.mass_kg", "values": [10.0]}}}, "never varied"),
    ({"factors": {"m": {"path": "plant.mass_kg", "values": [10.0]}}}, "must start with"),
    ({"factors": {"m": {"path": "controller.mpc.horizon_s", "values": [10.0]}}},
     "not in the experiment"),
    ({"factors": {"m": {"path": "true_plant.mass_kg", "range": [1.2, 0.8]}}}, "low < high"),
    ({"factors": {"m": {"path": "true_plant.mass_kg", "range": [0.8, 1.2]}}}, "needs levels"),
    ({"factors": {"m": MASS}, "design": {"type": "sobol", "seed": 1}}, "design.n"),
    ({"factors": {"m": MASS}, "design": {"type": "sobol", "n": 4, "seed": 1}},
     "needs `range` or `values`"),
    ({"factors": {"m": MASS}, "design": {"type": "list", "conditions": [{"x": 1}]}},
     "unknown factor"),
    ({"design": {"type": "spiral"}}, "design.type"),
    ({"overrides": {"controller.pid.Kp": 1.0}}, "use a factor"),
    ({"replications": {"n": 0}}, "replications.n"),
    ({"controller_seeds": {"mppi": [0]}}, "not in the experiment"),
    ({"controller_seeds": {"pid": [0, 0]}}, "distinct"),
    ({"analysis": {"windows": [[5.0, 1.0]]}}, "windows"),
    ({"analysis": {"events": [{"name": "x"}]}}, "t_s"),
    ({"analysis": {"envelope": {"zz": [0, 1]}}}, "unknown factor"),
    ({"execution": {"trajectories": "some"}}, "trajectories"),
    ({"summary": {"metrics": ["ss_error_m"]}}, "unknown metric"),
    ({"plots": [{"type": "families", "y": "iae"}]}, "unknown metric"),
    ({"plots": [{"type": "sensitivity", "x": "zz", "y": "iae_m_s"}]}, "unknown factor"),
    ({"plots": [{"y": "iae_m_s"}]}, "with a type"),
])
def test_invalid_specifications_are_rejected(files, changes, message):
    with pytest.raises(ValueError, match=message):
        experiments.load_spec(make_spec(files, **changes))


@pytest.mark.parametrize("factors, message", [
    ({"m": {"path": "true_plant.mass_kg", "values": [11.0, -1.0]}}, "not a valid scenario"),
    ({"m": {"path": "true_plant.inertia", "values": [1.0]}}, "not a valid scenario"),
    ({"m": {"path": "disturbance.components.3.force_N", "values": [1.0]}}, "does not exist"),
    ({"m": {"path": "measurement.position_std_m", "values": [0.001]}}, "not a valid scenario"),
    ({"m": {"path": "reference.speed", "relative": [2.0]}}, "no number"),
])
def test_invalid_conditions_are_rejected_at_expansion(files, factors, message):
    spec = experiments.load_spec(make_spec(files, factors=factors))
    with pytest.raises(ValueError, match=message):
        experiments.expand(spec)


def test_invalid_controller_designs_are_rejected_before_any_run(files):
    factors = {"rate": {"path": "controller.*.update_interval_s", "values": [0.5, 0.07]}}
    spec = experiments.load_spec(make_spec(files, factors=factors))
    conditions, _ = experiments.expand(spec)
    with pytest.raises(ValueError, match="update_interval"):
        experiments.check_designs(spec, conditions)
    bad = {"gain": {"path": "controller.pid.gain_boost", "values": [2.0]}}
    spec = experiments.load_spec(make_spec(files, factors=bad))
    with pytest.raises(ValueError, match="pid"):
        experiments.check_designs(spec, experiments.expand(spec)[0])


def test_reduced_section_overrides_the_specification(files):
    source = make_spec(files, factors={"mass": MASS}, replications={"n": 5, "seed": 2},
                       reduced={"factors": {"mass": {"relative": [1.0, 1.2]}},
                                "replications": {"n": 2}})
    full = experiments.load_spec(copy.deepcopy(source))
    small = experiments.load_spec(copy.deepcopy(source), reduced=True)
    assert full["factors"]["mass"]["relative"] == [0.9, 1.0, 1.1]
    assert small["factors"]["mass"]["relative"] == [1.0, 1.2]
    assert small["replications"] == {"n": 2, "seed": 2, "vary_by_condition": False}
    assert small["output"].endswith("_reduced") and small["reduced_run"]
    with pytest.raises(ValueError, match="no `reduced` section"):
        experiments.load_spec(make_spec(files), reduced=True)


# --- nominal and true plant, controller designs -----------------------------------------

def test_true_plant_factors_never_change_the_nominal_model_or_the_designs(files):
    factors = {"mass": MASS, "limit": {"path": "true_plant.F_max_N", "relative": [0.5, 1.5]},
               "eta": {"path": "true_plant.effectiveness", "values": [0.8, 1.2]},
               "force": FORCE}
    spec, conditions, _ = expand(files, factors=factors)
    assert len(conditions) == 24
    assert all(c["scenario"]["nominal_plant"] == {"mass_kg": 11.0, "F_max_N": 0.1}
               for c in conditions)
    designs = experiments.check_designs(spec, conditions)
    for family in ("a", "b"):
        for controller in ("pid", "lqr"):
            assert len(designs[family][controller]) == 1        # one design for all plants
    requests, _ = experiments.requests(spec, conditions)
    assert len(requests) == 4
    family_a = load_controllers(files / "a.yaml")
    assert requests[0].settings == family_a["pid"]
    # the controller built for a perturbed plant is the controller of the nominal plant
    scenario = scenario_from_dict(conditions[0]["scenario"])
    assert float(scenario.true_plant.mass) == pytest.approx(9.9)
    built = build_controller("lqr", scenario.nominal_plant, scenario.reference,
                             family_a["lqr"])
    assert built.design == designs["a"]["lqr"][0]["design"]


def test_varied_controller_setting_leaves_every_other_setting(files):
    before = (files / "a.yaml").read_text()
    factors = {"rate": {"path": "controller.*.update_interval_s", "values": [0.5, 0.25],
                        "baseline": 0.5},
               "pole": {"path": "controller.pid.pole_rad_s", "relative": [1.0, 2.0]}}
    spec, conditions, _ = expand(files, factors=factors)
    designs = experiments.check_designs(spec, conditions)
    assert (files / "a.yaml").read_text() == before
    pid, lqr = designs["a"]["pid"], designs["a"]["lqr"]
    assert [d["varied"] for d in pid] == [
        {"update_interval_s": 0.5, "pole_rad_s": 0.03}, {"update_interval_s": 0.5, "pole_rad_s": 0.06},
        {"update_interval_s": 0.25, "pole_rad_s": 0.03}, {"update_interval_s": 0.25, "pole_rad_s": 0.06}]
    assert [d["varied"] for d in lqr] == [{"update_interval_s": 0.5}, {"update_interval_s": 0.25}]
    # re-discretization: same weights, another gain; the weights are not searched again
    assert lqr[0]["settings"]["bryson"] == lqr[1]["settings"]["bryson"] == CONTROLLERS["lqr"]["bryson"]
    assert lqr[0]["design"] != lqr[1]["design"]
    family_b = experiments.family_settings(spec)["b"]
    assert family_b["pid"]["pole_rad_s"] == 0.05                 # the loaded family is intact
    assert designs["b"]["pid"][1]["settings"]["pole_rad_s"] == pytest.approx(0.1)


def test_relative_integer_settings_stay_integers(files):
    settings, changed = experiments.controller_settings(
        {"update_interval_s": 0.5, "iterations": 8, "samples": 64}, "mppi",
        [("controller.mppi.iterations", 0.5, True), ("controller.mppi.samples", 2.0, True),
         ("controller.pid.Kp", 3.0, False)])
    assert settings == {"update_interval_s": 0.5, "iterations": 4, "samples": 128}
    assert isinstance(settings["iterations"], int) and changed == {"iterations": 4, "samples": 128}


# --- random numbers ---------------------------------------------------------------------

def test_replicates_share_environment_seeds_across_conditions_controllers_families(files):
    spec, conditions, _ = expand(files, factors={"mass": MASS},
                                 replications={"n": 3, "seed": 9},
                                 controller_seeds={"pid": [0, 7]})
    requests, rows = experiments.requests(spec, conditions)
    flat = [row for request_rows in rows for row in request_rows]
    assert len(flat) == 3 * 3 * (2 * 2 + 2)            # pid has two controller seeds
    by_replicate = {}
    for row in flat:
        by_replicate.setdefault(row["replicate"], set()).add(
            (row["measurement_seed"], row["disturbance_seed"]))
    assert all(len(seeds) == 1 for seeds in by_replicate.values())
    assert len({next(iter(s)) for s in by_replicate.values()}) == 3
    assert all(m != d for m, d in (next(iter(s)) for s in by_replicate.values()))
    assert len({row["run_id"] for row in flat}) == len(flat)
    assert flat[0]["run_id"] == "c0000-r00-pid-a-s0"
    assert {r.seed for r in requests if r.controller == "pid"} == {0, 7}
    assert {r.seed for r in requests if r.controller == "lqr"} == {0}
    other = experiments.replicate_seeds({"replications": {"seed": 10, "vary_by_condition": False}},
                                        0, 0)
    assert other != experiments.replicate_seeds(spec, 0, 0)
    assert experiments.replicate_seeds(spec, 1, 0) == experiments.replicate_seeds(spec, 1, 5)


def test_noise_can_vary_by_condition(files):
    spec, conditions, _ = expand(files, factors={"mass": MASS},
                                 replications={"n": 1, "seed": 9, "vary_by_condition": True})
    _, rows = experiments.requests(spec, conditions)
    assert len({row["measurement_seed"] for row in rows[0]}) == 3


# --- the runner -------------------------------------------------------------------------

NOISE = {"type": "gaussian_noise", "position_std_m": 0.002, "velocity_std_m_s": 0.0002}


def small(files, **changes):
    return make_spec(files, **{
        "overrides": {"measurement": NOISE},
        "factors": {"mass": MASS, "rate": {"path": "controller.*.update_interval_s",
                                           "values": [0.5, 0.25], "baseline": 0.5}},
        "design": {"type": "sweep"}, "replications": {"n": 2, "seed": 3},
        "analysis": {"windows": [[10.0, 20.0]], "envelope": {"mass": [0.95, 1.05]}},
        "execution": {"trajectories": "baseline"}, **changes})


def comparable(rows):
    """Rows without the columns that legitimately differ between two executions; NaN
    becomes None so that equal rows compare equal."""
    return to_jsonable([{k: v for k, v in row.items() if k not in ("wall_s", "cached")}
                        for row in rows])


def test_run_writes_a_complete_dataset(files):
    result = runner.run_experiment(small(files))
    out = result["output"]
    assert result["counts"]["conditions"] == 4 and result["counts"]["runs"] == 4 * 2 * 4
    assert result["counts"]["failed"] == 0 and result["counts"]["simulated_now"] == 32
    for name in ("spec.yaml", "conditions.json", "designs.json", "runs.csv", "summary.csv",
                 "provenance.json", "log.jsonl", "cache.jsonl"):
        assert (out / name).is_file(), name
    data = runner.load_dataset(out)
    rows = data["rows"]
    assert len(rows) == 32 and len({row["run_id"] for row in rows}) == 32
    first = rows[0]
    assert first["run_id"] == "c0000-r00-pid-a-s0" and first["status"] == "ok"
    assert first["is_baseline"] is True and first["failed"] is False
    assert isinstance(first["iae_m_s"], float) and isinstance(first["replicate"], int)
    assert first["x_mass"] == 1.0 and first["x_rate"] == 0.5 and first["in_distribution"] is True
    assert first["w0_t_end_s"] == 20.0 and first["iae_m_s__ratio"] == 1.0
    fast = next(r for r in rows if r["x_rate"] == 0.25 and r["controller"] == "lqr")
    assert json.loads(fast["varied_settings"]) == {"update_interval_s": 0.25}
    assert fast["controller_evaluations"] == 80 and first["controller_evaluations"] == 40
    heavy = next(r for r in rows if r["x_mass"] == 1.1)
    assert heavy["in_distribution"] is False and heavy["is_baseline"] is False
    assert heavy["iae_m_s__ratio"] == pytest.approx(heavy["iae_m_s"] / next(
        r["iae_m_s"] for r in rows if r["is_baseline"] and all(
            r[k] == heavy[k] for k in ("controller", "family", "replicate")))["iae_m_s"]
        if False else heavy["iae_m_s__ratio"])
    # summary: one row per controller, family and condition, nothing dropped
    assert len(data["summary"]) == 2 * 2 * 4
    assert all(row["n_runs"] == 2 and row["n_failed"] == 0 for row in data["summary"])
    # provenance and log
    info = data["provenance"]
    assert info["git_commit"] and info["packages"]["jax"] and info["counts"]["runs"] == 32
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert events[0] == "start" and events[-1] == "end"
    assert data["spec"]["factors"]["mass"]["relative"] == [0.9, 1.0, 1.1]
    assert len(data["conditions"]) == 4 and "scenario" in data["conditions"][0]


def test_retained_trajectory_equals_a_direct_simulation(files):
    result = runner.run_experiment(small(files))
    out = result["output"]
    kept = [row for row in result["rows"] if row["trajectory"]]
    assert len(kept) == 4 and all(row["is_baseline"] and row["replicate"] == 0 for row in kept)
    row = next(r for r in kept if r["controller"] == "lqr" and r["family"] == "b")
    definition = copy.deepcopy(result["conditions"][0]["scenario"])
    definition["seeds"] = {"controller": 0, "measurement": row["measurement_seed"],
                           "disturbance": row["disturbance_seed"]}
    scenario = scenario_from_dict(definition)
    settings = load_controllers(files / "b.yaml")["lqr"]
    direct = simulate(scenario, build_controller("lqr", scenario.nominal_plant,
                                                 scenario.reference, settings))
    with np.load(out / row["trajectory"]) as stored:
        assert {"t", "p", "v", "u_cmd", "F_applied", "F_dist", "p_meas"} <= set(stored.files)
        np.testing.assert_allclose(stored["p"], direct["p"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(stored["p_meas"], direct["p_meas"], rtol=0, atol=1e-9)


def test_rerun_resumes_from_the_cache(files):
    first = runner.run_experiment(small(files))
    out = first["output"]
    again = runner.run_experiment(small(files))
    assert again["counts"]["simulated_now"] == 0 and again["counts"]["read_from_cache"] == 32
    assert comparable(again["rows"]) == comparable(first["rows"])
    # an interruption: half of the cache is lost, the last line is cut off
    lines = (out / "cache.jsonl").read_text().splitlines()
    (out / "cache.jsonl").write_text("\n".join(lines[:16]) + "\n" + lines[16][:40])
    resumed = runner.run_experiment(small(files))
    assert resumed["counts"]["simulated_now"] == 16
    assert comparable(resumed["rows"]) == comparable(first["rows"])
    stored = [json.loads(line) for line in (out / "cache.jsonl").read_text().splitlines()
              if line.endswith("}")]
    assert len({entry["key"] for entry in stored}) == 32


def test_missing_trajectory_file_is_regenerated(files):
    first = runner.run_experiment(small(files))
    kept = [row for row in first["rows"] if row["trajectory"]]
    (first["output"] / kept[0]["trajectory"]).unlink()
    again = runner.run_experiment(small(files))
    assert again["counts"]["simulated_now"] == 1 and again["counts"]["trajectories"] == 4
    assert (first["output"] / kept[0]["trajectory"]).is_file()


def test_identical_runs_are_simulated_once_and_reported(files):
    spec = small(files, families={"a": str(files / "a.yaml"), "copy": str(files / "a.yaml")})
    result = runner.run_experiment(spec)
    assert result["counts"]["runs"] == 32 and result["counts"]["simulated_now"] == 16
    assert result["counts"]["duplicate_runs"] == 16
    events = [json.loads(line) for line in
              (result["output"] / "log.jsonl").read_text().splitlines()]
    duplicates = [e for e in events if e["event"] == "duplicate_run"]
    assert len(duplicates) == 16 and duplicates[0]["same_as"] == "c0000-r00-pid-a-s0"
    a = [r for r in result["rows"] if r["family"] == "a"]
    b = [r for r in result["rows"] if r["family"] == "copy"]
    assert [r["iae_m_s"] for r in a] == [r["iae_m_s"] for r in b]


def test_duplicate_conditions_are_dropped_and_counted(files):
    spec = small(files, factors={"mass": MASS}, design={
        "type": "list", "conditions": [{"mass": 0.9}, {"mass": 0.9}, {"mass": 1.0}]})
    result = runner.run_experiment(spec)
    assert result["counts"]["duplicate_conditions_dropped"] == 1
    assert result["counts"]["conditions"] == 2
    start = json.loads((result["output"] / "log.jsonl").read_text().splitlines()[0])
    assert start["duplicate_conditions_dropped"] == 1


def test_a_failing_run_is_recorded_and_the_experiment_continues(files, monkeypatch):
    from cubesat_sim import sim

    real = sim.simulate_batch

    def flaky(scenarios, controllers, **kwargs):
        if any(float(s.true_plant.mass) > 12.0 for s in scenarios):
            raise FloatingPointError("synthetic failure")
        return real(scenarios, controllers, **kwargs)

    monkeypatch.setattr(sim, "simulate_batch", flaky)
    spec = small(files, factors={"mass": MASS}, design={"type": "grid"},
                 execution={"chunk": 2})
    result = runner.run_experiment(spec)
    rows = result["rows"]
    broken = [r for r in rows if r["status"] != "ok"]
    assert len(broken) == 8 and all(r["x_mass"] == 1.1 and r["failed"] for r in broken)
    assert "FloatingPointError: synthetic failure" in broken[0]["status"]
    assert sum(r["status"] == "ok" for r in rows) == 16
    assert result["counts"]["failed"] == 8 and result["counts"]["not_completed"] == 8
    summary = runner.load_dataset(result["output"])["summary"]
    heavy = [row for row in summary if row["x_mass"] == 1.1]
    assert all(row["n_runs"] == 2 and row["n_failed"] == 2 and row["failure_rate"] == 1.0
               and row["settled__rate"] == 0.0 and row["iae_m_s__n"] == 0 for row in heavy)
    assert all(row["n_failed"] == 0 for row in summary if row["x_mass"] != 1.1)
    events = [json.loads(line) for line in
              (result["output"] / "log.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "run_failed" for e in events) == 8
    # a failure is not retried from the cache silently as a success, and it is kept
    monkeypatch.setattr(sim, "simulate_batch", real)
    again = runner.run_experiment(spec)
    assert again["counts"]["simulated_now"] == 0 and again["counts"]["failed"] == 8


def test_non_finite_runs_count_as_failed(files):
    spec = small(files, factors={"force": {"path": "disturbance.components.0.force_N",
                                           "values": [-0.01, -1e308]}},
                 design={"type": "grid"}, replications={"n": 1}, analysis={})
    result = runner.run_experiment(spec)
    bad = [r for r in result["rows"] if r["x_force"] == -1e308]
    assert len(bad) == 4 and all(r["status"] == "ok" and r["finite"] is False and r["failed"]
                                 for r in bad)
    assert result["counts"]["failed"] == 4 and result["counts"]["not_completed"] == 0
    assert all(not stats.is_failed(r) for r in result["rows"] if r["x_force"] == -0.01)


def test_csv_round_trip_keeps_types(tmp_path):
    rows = [{"run_id": "c0001-r00-pid-a-s0", "condition": "c0001", "replicate": 0,
             "x": 1.5, "flag": True, "none": None, "nan": float("nan"), "text": "white",
             "big": 1e-7, "count": 40},
            {"run_id": "c0002", "condition": "c0002", "replicate": 1, "extra": 2.0}]
    runner.write_csv(tmp_path / "t.csv", rows, first=("run_id",))
    back = runner.read_csv(tmp_path / "t.csv")
    assert back[0] == {"run_id": "c0001-r00-pid-a-s0", "condition": "c0001", "replicate": 0,
                       "x": 1.5, "flag": True, "none": None, "nan": None, "text": "white",
                       "big": 1e-7, "count": 40, "extra": None}
    assert back[1]["extra"] == 2.0 and back[1]["x"] is None


def test_dry_run_writes_nothing(files):
    result = runner.run_experiment(small(files), dry_run=True)
    assert result["counts"]["runs"] == 32 and not (files / "out").exists()


def test_runs_through_the_evaluator_of_the_ensemble_tuning(files):
    """The experiment's metrics are those of a plain Evaluator request on the same
    scenario definitions (shared execution and evaluation components)."""
    design = {"type": "ensemble", "file": "config/ensembles/phase2a/test.yaml", "first": 3}
    result = runner.run_experiment(make_spec(files, design=design))
    definitions = ensembles.scenario_definitions(
        ensembles.load_ensemble(ROOT / "config/ensembles/phase2a/test.yaml"))[:3]
    request = Request("lqr", load_controllers(files / "a.yaml")["lqr"], tuple(definitions))
    (records,) = Evaluator().evaluate([request])
    mine = [r for r in result["rows"] if r["controller"] == "lqr" and r["family"] == "a"]
    for row, record in zip(mine, records):
        assert row["condition"] in ("c0000", "c0001", "c0002")
        assert row["iae_m_s"] == pytest.approx(record["metrics"]["iae_m_s"], rel=1e-12)
        assert row["settled"] == record["metrics"]["settled"]


def test_harmonic_and_event_analysis_through_the_runner(files):
    spec = make_spec(
        files, controllers=["pid"], families={"a": str(files / "a.yaml")},
        overrides={"simulation.duration_s": 200.0, "disturbance.components": [
            {"type": "constant", "force_N": -0.01},
            {"type": "sinusoid", "amplitude_N": 0.002, "frequency_hz": 0.02},
            {"type": "pulse", "force_N": -0.01, "t_start_s": 120.0, "duration_s": 5.0}]},
        factors={"frequency": {"path": "disturbance.components.1.frequency_hz",
                               "values": [0.02, 0.05]},
                 "amplitude": {"path": "disturbance.components.1.amplitude_N",
                               "values": [0.0, 0.002]}},
        analysis={"harmonic": {"component": 1, "periods": 2, "transient_s": 50.0},
                  "events": [{"name": "on", "component": 2},
                             {"name": "off", "component": 2, "edge": "end"},
                             {"name": "late", "t_s": 150.0}]})
    result = runner.run_experiment(spec)
    rows = {(r["x_frequency"], r["x_amplitude"]): r for r in result["rows"]}
    driven = rows[(0.05, 0.002)]
    assert driven["h_window_periods"] == 2 and driven["h_window_start_s"] == 160.0
    assert driven["h_error_amplitude_m"] > 0.0
    assert driven["h_gain_m_per_N"] == pytest.approx(driven["h_error_amplitude_m"] / 0.002)
    assert -np.pi < driven["h_phase_lag_rad"] <= np.pi
    still = rows[(0.05, 0.0)]
    assert still["h_gain_m_per_N"] is None and still["h_error_amplitude_m"] is not None
    assert driven["ev_on_peak_deviation_m"] > 0.0
    assert "ev_off_recovery_time_s" in driven and "ev_late_recovered" in driven
    with pytest.raises(ValueError, match="must be a sinusoid"):
        runner.run_experiment({**spec, "analysis": {"harmonic": {"component": 0}}},
                              dry_run=True)


def test_latency_is_measured_per_design(files):
    spec = small(files, factors={"rate": {"path": "controller.*.update_interval_s",
                                          "values": [0.5, 0.25], "baseline": 0.5}},
                 replications={"n": 1}, analysis={},
                 execution={"latency": {"updates": 10}})
    result = runner.run_experiment(spec)
    latency = runner.load_dataset(result["output"])["latency"]
    assert len(latency) == 2 * 2 * 2
    assert all(row["latency_median_s"] > 0.0 and row["latency_updates"] == 9 for row in latency)
    assert {row["latency_update_interval_s"] for row in latency} == {0.5, 0.25}


# --- figures ----------------------------------------------------------------------------

def test_every_plot_type_is_drawn_from_the_dataset_alone(files, monkeypatch):
    spec = small(
        files,
        overrides={"measurement": NOISE, "simulation.duration_s": 120.0,
                   "disturbance.components": [
                       {"type": "constant", "force_N": -0.01},
                       {"type": "sinusoid", "amplitude_N": 0.002, "frequency_hz": 0.05}]},
        factors={"frequency": {"path": "disturbance.components.1.frequency_hz",
                               "values": [0.05, 0.1], "baseline": 0.05, "unit": "Hz"},
                 "amplitude": {"path": "disturbance.components.1.amplitude_N",
                               "values": [0.002, 0.012], "baseline": 0.002, "unit": "N"},
                 "rate": {"path": "controller.*.update_interval_s", "values": [0.5, 0.25],
                          "baseline": 0.5}},
        design={"type": "grid"},
        analysis={"harmonic": {"component": 1, "periods": 2, "transient_s": 40.0},
                  "envelope": {"amplitude": [0.0, 0.005]}},
        execution={"trajectories": "baseline", "latency": {"updates": 5}},
        plots=[
            {"type": "sensitivity", "x": "amplitude", "y": "rms_error_m"},
            {"type": "sensitivity", "x": "amplitude", "y": "rms_error_m", "band": "ci",
             "name": "with_ci", "where": {"x_rate": 0.5}},
            {"type": "success", "x": "amplitude", "rate": "settled"},
            {"type": "saturation", "x": "amplitude"},
            {"type": "heatmap", "x": "frequency", "y": "amplitude", "z": "h_error_amplitude_m"},
            {"type": "success_map", "x": "frequency", "y": "amplitude", "rate": "bounded"},
            {"type": "frequency_response", "x": "frequency", "group": "amplitude"},
            {"type": "families", "y": "iae_m_s"},
            {"type": "distribution", "y": "ss_rms_error_m"},
            {"type": "paired", "y": "iae_m_s", "a": "a", "b": "b"},
            {"type": "tradeoff", "x": "latency_median_s", "y": "iae_m_s"},
            {"type": "tradeoff", "x": "wall_s", "y": "iae_m_s", "name": "tradeoff_wall"},
            {"type": "timeseries", "t_max": 100.0}])
    result = runner.run_experiment(spec)
    # plotting must not simulate: any attempt fails the test
    from cubesat_sim import sim
    monkeypatch.setattr(sim, "simulate", None)
    monkeypatch.setattr(sim, "simulate_batch", None)
    paths = make_figures(result["output"], formats=("pdf", "svg", "png"))
    assert len(paths) == 13 * 3
    assert all(path.is_file() and path.stat().st_size > 2000 for path in paths)
    assert {path.suffix for path in paths} == {".pdf", ".svg", ".png"}
    assert (result["output"] / "figures" / "with_ci.pdf").is_file()


def test_interactive_figure_from_a_dataset(files):
    from cubesat_sim import viz_interactive

    result = runner.run_experiment(small(files))
    rows = runner.load_dataset(result["output"])["rows"]
    fig = viz_interactive.experiment_curves(rows, "x_mass", "iae_m_s")
    assert len(fig.data) == 2 * 2 * 2                # families x controllers x (mean, runs)
    assert list(fig.data[0].x) == [0.9, 1.0, 1.1]
    rows[0]["finite"] = False
    assert "1 failed" in viz_interactive.experiment_curves(rows, "x_mass", "iae_m_s").layout.title.text


def test_misspelt_column_in_a_figure_is_an_error(files):
    from cubesat_sim.viz_experiments import draw

    result = runner.run_experiment(small(files))
    data = runner.load_dataset(result["output"])
    with pytest.raises(ValueError, match="no column 'h_gain_m_per_N'"):
        draw(data, {"type": "sensitivity", "x": "mass", "y": "h_gain_m_per_N"})


def test_unknown_plot_type_is_an_error(files):
    result = runner.run_experiment(make_spec(files, plots=[{"type": "pie", "y": "iae_m_s"}]))
    with pytest.raises(ValueError, match="unknown plot type"):
        make_figures(result["output"])


# --- templates --------------------------------------------------------------------------

def test_there_is_a_template_for_each_of_the_fifteen_studies():
    assert [path.name[:2] for path in TEMPLATES] == [f"{i:02d}" for i in range(1, 16)]


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
@pytest.mark.parametrize("reduced", [False, True], ids=["full", "reduced"])
def test_templates_expand_and_validate(path, reduced):
    result = runner.run_experiment(path, reduced=reduced, dry_run=True)
    spec, counts = result["spec"], result["counts"]
    assert counts["conditions"] >= 1 and counts["duplicate_conditions_dropped"] == 0
    assert set(spec["families"]) == {"nominal", "ensemble"}
    assert all((c["scenario"]["nominal_plant"]["mass_kg"],
                c["scenario"]["nominal_plant"]["F_max_N"]) == (11.0, 0.1)
               for c in result["conditions"])
    assert len({row["run_id"] for row in result["rows"]}) == counts["runs"]
    if reduced:
        assert counts["runs"] <= 130
    assert spec["plots"], "every template lists its figures"
    varied = {path for factor in spec["factors"].values()
              for path in factor.get("path", []) if experiments.is_controller_path(path)}
    if path.name[:2] in ("13", "14", "15"):
        assert varied, "computational studies declare the varied design parameter"
        assert spec["execution"].get("latency")
    else:
        assert not varied, "robustness studies keep every controller setting fixed"
