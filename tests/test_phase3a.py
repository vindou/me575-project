"""Phase 3A additions: recovery metrics, harmonic window statistics, outcome classes,
nested aggregation, linear analysis against simulation, experiment templates."""
import glob
import math

import numpy as np
import pytest

from cubesat_sim import analysis, metrics, stats
from cubesat_sim.config import ROOT, load_controllers, load_scenario, scenario_from_dict
from cubesat_sim.controllers import build_controller
from cubesat_sim.runner import run_experiment
from cubesat_sim.sim import simulate

SETTINGS = {"position_tolerance_m": 0.02, "velocity_tolerance_m_s": 0.002,
            "settle_hold_s": 10.0, "steady_window_s": 20.0}


def arrays(t, e, v=None, F=None):
    n = t.size - 1
    v = np.gradient(-e, t) if v is None else v
    F = np.full(n, 0.01) if F is None else F
    return {"t": t, "p": 1.0 - e, "v": v, "p_ref": np.ones_like(t), "v_ref": np.zeros_like(t),
            "F_applied": F, "sat_upper": F >= 0.1, "sat_lower": F <= 0.0,
            "F_dist": np.full(n, -0.01)}


# --- recovery ---------------------------------------------------------------------------

def test_recovery_distinguishes_reference_and_operating_point():
    t = np.arange(0.0, 200.0 + 1e-9, 0.1)
    # steady offset 30 mm (outside the 20 mm band); a bump of 50 mm between 100 and 120 s
    e = 0.03 + 0.05 * ((t >= 100.0) & (t < 120.0))
    out = metrics.recovery_metrics(arrays(t, e, v=np.zeros_like(t)), 100.0, SETTINGS)
    assert out["error_before_m"] == pytest.approx(0.03)
    assert out["peak_deviation_m"] == pytest.approx(0.05)
    assert out["peak_abs_error_after_m"] == pytest.approx(0.08)
    assert not out["recovered"] and math.isnan(out["recovery_time_s"])    # never in the band
    assert out["returned"] and out["return_time_s"] == pytest.approx(20.0)
    assert out["residual_offset_m"] == pytest.approx(0.0, abs=1e-12)


def test_recovery_end_event_uses_the_window_before_the_onset():
    t = np.arange(0.0, 200.0 + 1e-9, 0.1)
    e = 0.005 + 0.05 * ((t >= 100.0) & (t < 130.0))
    a = arrays(t, e, v=np.zeros_like(t))
    wrong = metrics.recovery_metrics(a, 130.0, SETTINGS)                 # default window
    right = metrics.recovery_metrics(a, 130.0, SETTINGS, 90.0, 100.0)
    assert wrong["error_before_m"] == pytest.approx(0.055)
    assert right["error_before_m"] == pytest.approx(0.005)
    assert right["returned"] and right["return_time_s"] == pytest.approx(0.0)
    assert right["recovered"] and right["recovery_time_s"] == pytest.approx(0.0)


def test_recovery_velocity_saturation_and_effort_after_the_event():
    t = np.arange(0.0, 100.0 + 1e-9, 0.5)
    v = np.where((t >= 50.0) & (t < 60.0), 0.004, 0.0)
    F = np.full(t.size - 1, 0.01)
    F[100:110] = 0.0                    # 5 s at zero thrust after the event
    F[110:112] = 0.1                    # 1 s at the limit
    out = metrics.recovery_metrics(arrays(t, np.zeros_like(t), v=v, F=F), 50.0, SETTINGS)
    assert out["peak_velocity_deviation_m_s"] == pytest.approx(0.004)
    assert out["time_sat_lower_after_s"] == pytest.approx(5.0)
    assert out["time_sat_upper_after_s"] == pytest.approx(1.0)
    assert out["control_energy_after_N2_s"] == pytest.approx((88 * 0.01**2 + 2 * 0.1**2) * 0.5)
    assert out["control_variation_after_N"] == pytest.approx(0.1 + 0.09)   # changes after the event only
    assert out["recovery_time_s"] == pytest.approx(10.0)       # velocity band left for 10 s
    assert out["rms_error_after_m"] == 0.0


def test_recovery_not_reached_is_undefined_not_zero():
    t = np.arange(0.0, 100.0 + 1e-9, 0.1)
    e = np.where(t >= 50.0, 0.5, 0.0)
    out = metrics.recovery_metrics(arrays(t, e, v=np.zeros_like(t)), 50.0, SETTINGS)
    assert not out["recovered"] and not out["returned"]
    assert math.isnan(out["recovery_time_s"]) and math.isnan(out["return_time_s"])
    assert out["residual_offset_m"] == pytest.approx(0.5)


# --- harmonic window statistics ---------------------------------------------------------

def test_harmonic_window_statistics():
    t = np.arange(0.0, 400.0 + 1e-9, 0.05)
    f, A = 0.02, 0.004
    e = 0.01 + A * np.sin(2 * np.pi * f * t + 0.3) + 0.5 * np.exp(-t / 10.0)
    a = arrays(t, e)
    a["sat_lower"] = (np.arange(t.size - 1) % 4) == 0                    # a quarter of the time
    a["F_dist"] = -0.01 + 0.02 * np.sin(2 * np.pi * f * t[:-1])
    out = metrics.harmonic_response(a, f, 0.02, 0.0, periods=5, t_min=100.0)
    assert out["window_start_s"] == pytest.approx(150.0) and out["window_periods"] == 5
    assert out["error_amplitude_m"] == pytest.approx(A, rel=1e-3)
    assert out["error_bias_m"] == pytest.approx(0.01, abs=1e-5)
    assert out["error_rms_m"] == pytest.approx(math.sqrt(0.01**2 + A**2 / 2), rel=1e-3)
    assert out["sat_lower_fraction"] == pytest.approx(0.25)
    assert out["sat_upper_fraction"] == 0.0
    # -10 + 20 sin >= 0 for sin >= 0.5: one third of each period
    assert out["no_braking_fraction"] == pytest.approx(1 / 3, abs=2e-3)


def test_harmonic_window_never_starts_before_the_transient_allowance():
    t = np.arange(0.0, 1000.0 + 1e-9, 0.05)
    out = metrics.harmonic_response(arrays(t, 0.001 * np.sin(2 * np.pi * 0.004 * t)), 0.004,
                                    0.001, periods=5, t_min=400.0)
    assert out["window_periods"] == 2 and out["window_start_s"] == pytest.approx(500.0)
    none = metrics.harmonic_response(arrays(t, np.zeros_like(t)), 0.001, 0.001, t_min=400.0)
    assert math.isnan(none["error_amplitude_m"])        # less than one period: no result


# --- outcome classes --------------------------------------------------------------------

def row(**kw):
    base = {"status": "ok", "finite": True, "constraints_ok": True, "bounded": True,
            "settled": True, "ss_rms_error_m": 0.002, "ss_rms_velocity_m_s": 1e-4,
            "overshoot_fraction": 0.01}
    return {**base, **kw}


@pytest.mark.parametrize("changes, outcome", [
    ({}, "objectives_met"),
    ({"overshoot_fraction": 0.2}, "settled"),
    ({"ss_rms_error_m": 0.015}, "settled"),
    ({"settled": False}, "bounded"),
    ({"settled": False, "bounded": False}, "unbounded"),
    ({"bounded": False}, "unbounded"),                  # levels are nested
    ({"finite": False}, "invalid"),
    ({"status": "error: x"}, "invalid"),
    ({"constraints_ok": False}, "invalid"),
    ({"ss_rms_velocity_m_s": None}, "settled"),         # an undefined metric is not met
])
def test_classify(changes, outcome):
    result = stats.classify(row(**changes))
    assert result["outcome"] == outcome
    assert result["valid"] == (outcome != "invalid")
    assert result["objectives_met"] == (outcome == "objectives_met")


# --- nested aggregation -----------------------------------------------------------------

def nested_rows():
    rows = []
    for scenario, base in enumerate([1.0, 2.0, 10.0]):
        rows.append({**row(), "controller": "pid", "condition": scenario, "replicate": 0,
                     "controller_seed": 0, "J": base})
        for seed, extra in enumerate([-0.5, 0.0, 0.5, 4.0]):
            rows.append({**row(settled=seed < 3), "controller": "mppi", "condition": scenario,
                         "replicate": 0, "controller_seed": seed, "J": base + extra})
    return rows


def test_aggregate_replications_averages_within_environment_first():
    units = stats.aggregate_replications(nested_rows(), ["J"],
                                         unit=("controller", "condition", "replicate"))
    assert len(units) == 6
    mppi = [u for u in units if u["controller"] == "mppi"]
    assert [u["J"] for u in mppi] == pytest.approx([2.0, 3.0, 11.0])
    assert all(u["n_seeds"] == 4 and u["settled"] == 0.75 for u in mppi)
    assert mppi[0]["J__seed_std"] == pytest.approx(np.std([-0.5, 0, 0.5, 4.0], ddof=1))
    pid = [u for u in units if u["controller"] == "pid"]
    assert all(u["n_seeds"] == 1 and math.isnan(u["J__seed_std"]) for u in pid)
    # the mean over environments weights each environment once, and equals the run mean
    # here only because every environment has the same number of seeds
    table = stats.summarize(units, ["controller"], ["J"])
    by = {r["controller"]: r for r in table}
    assert by["mppi"]["n_runs"] == 3 and by["mppi"]["J__mean"] == pytest.approx(16 / 3)
    assert by["mppi"]["settled__rate"] == pytest.approx(0.75)


def test_aggregate_replications_unequal_seeds_and_failures():
    rows = [
        {**row(), "condition": 0, "replicate": 0, "J": 1.0},
        {**row(), "condition": 1, "replicate": 0, "J": 3.0},
        {**row(), "condition": 1, "replicate": 0, "J": 5.0},
        {**row(finite=False), "condition": 1, "replicate": 0, "J": 100.0},
        {**row(settled=False), "condition": 1, "replicate": 0, "J": None},
    ]
    units = stats.aggregate_replications(rows, ["J"], unit=("condition", "replicate"))
    assert [u["J"] for u in units] == pytest.approx([1.0, 4.0])
    assert units[1]["n_seeds"] == 4 and units[1]["n_failed"] == 1
    assert units[1]["J__n_seeds"] == 2                     # failed and undefined left out
    assert units[1]["settled"] == pytest.approx(2 / 4)     # of all four runs
    # equal weight per environment: 2.5, not the run-level mean 3.0
    assert np.mean([u["J"] for u in units]) == pytest.approx(2.5)


def test_risk_levels_separates_run_tail_from_scenario_tail():
    rows = [r for r in nested_rows() if r["controller"] == "mppi"]
    out = stats.risk_levels(rows, "J", unit=("condition", "replicate"))
    assert out["run"]["n"] == 12 and out["scenario"]["n"] == 3
    assert out["run"]["cvar"] == pytest.approx(np.mean([14.0, 10.5, 10.0]))   # worst 3 runs
    assert out["scenario"]["cvar"] == pytest.approx(11.0)                     # worst scenario
    assert out["run"]["mean"] == pytest.approx(out["scenario"]["mean"])
    assert out["scenario"]["risk"] == pytest.approx(0.7 * 16 / 3 + 0.3 * 11.0)


def test_cluster_bootstrap_is_wider_than_treating_runs_as_independent():
    rng = np.random.default_rng(0)
    rows = [{"condition": c, "replicate": 0, "J": effect + 0.01 * rng.normal()}
            for c, effect in enumerate(rng.normal(size=12)) for _ in range(8)]
    estimate, lo, hi = stats.cluster_bootstrap(rows, "J")
    naive = stats.bootstrap_interval([r["J"] for r in rows], np.mean)
    assert lo < estimate < hi
    assert hi - lo > 2.0 * (naive[1] - naive[0])
    assert stats.cluster_bootstrap(rows[:8], "J")[1:] != (lo, hi)      # one cluster: no interval
    assert math.isnan(stats.cluster_bootstrap(rows[:8], "J")[1])


# --- linear analysis against the simulator ----------------------------------------------

@pytest.fixture(scope="module")
def nominal():
    return load_scenario(ROOT / "config/scenarios/nominal_matched.yaml")


def regulation_scenario(nominal, components, duration, mass=None, effectiveness=None):
    d = {**nominal.raw, "name": "analysis", "simulation": {"dt_s": 0.05, "duration_s": duration},
         "initial_state": {"position_m": 1.0, "velocity_m_s": 0.0},
         "disturbance": {"components": components}}
    plant = {"mass_kg": mass or 11.0, "F_max_N": 0.1, "effectiveness": effectiveness or 1.0}
    d["true_plant"] = plant
    return scenario_from_dict(d)


@pytest.mark.parametrize("family", ["matched", "ensemble_matched"])
def test_lqr_offset_matches_simulation(nominal, family):
    settings = load_controllers(ROOT / f"config/control/{family}.yaml")["lqr"]
    for force, eta in ((-0.01, 1.0), (-0.02, 1.0), (-0.005, 0.8)):
        scenario = regulation_scenario(nominal, [{"type": "constant", "force_N": force}],
                                       1500.0, effectiveness=eta)
        controller = build_controller("lqr", scenario.nominal_plant, scenario.reference, settings)
        result = simulate(scenario, controller)
        predicted = analysis.lqr_offset(controller.design["K"][0], force, eta)
        assert 1.0 - result["p"][-1] == pytest.approx(predicted, rel=1e-6)


@pytest.mark.parametrize("name, frequency", [("pid", 0.02), ("pid", 0.2), ("lqr", 0.02),
                                             ("lqr", 0.2)])
def test_disturbance_response_matches_small_signal_simulation(nominal, name, frequency):
    settings = load_controllers(ROOT / "config/control/matched.yaml")[name]
    amplitude = 0.001
    scenario = regulation_scenario(nominal, [
        {"type": "constant", "force_N": -0.01},
        {"type": "sinusoid", "amplitude_N": amplitude, "frequency_hz": frequency}], 9000.0)
    controller = build_controller(name, scenario.nominal_plant, scenario.reference, settings)
    result = simulate(scenario, controller)
    assert not np.any(result["sat_lower"][-2000:]) and not np.any(result["sat_upper"][-2000:])
    fit = metrics.harmonic_response(result.arrays, frequency, amplitude, periods=10,
                                    t_min=8000.0)
    if name == "pid":
        A, _ = analysis.pid_closed_loop(11.0, settings["Kp"], settings["Ki"], settings["Kd"], 0.5)
    else:
        A, _ = analysis.lqr_closed_loop(11.0, controller.design["K"], 0.5)
    X = analysis.disturbance_response(A, 11.0, 0.5, frequency, dt=0.05)
    assert fit["gain_m_per_N"] == pytest.approx(abs(X), rel=2e-3)
    assert fit["phase_lag_rad"] == pytest.approx(np.angle(X), abs=5e-3)


def test_pid_modes_and_routh(nominal):
    pid = load_controllers(ROOT / "config/control/matched.yaml")["pid"]
    A, _ = analysis.pid_closed_loop(11.0, pid["Kp"], pid["Ki"], pid["Kd"], 0.5)
    m = analysis.modes(A, 0.5)
    continuous = analysis.pid_poles_continuous(11.0, pid["Kp"], pid["Ki"], pid["Kd"])
    assert m["stable"]
    # the slowest discrete mode is the slow continuous pole (T << its time constant)
    assert m["slowest_time_constant_s"] == pytest.approx(-1.0 / max(continuous.real), rel=1e-3)
    # Routh-Hurwitz boundary: at the critical mass a pole pair is on the imaginary axis
    critical = analysis.pid_critical_mass(pid["Kp"], pid["Ki"], pid["Kd"])
    assert max(analysis.pid_poles_continuous(0.99 * critical, pid["Kp"], pid["Ki"],
                                             pid["Kd"]).real) < 0.0
    assert max(analysis.pid_poles_continuous(1.01 * critical, pid["Kp"], pid["Ki"],
                                             pid["Kd"]).real) > 0.0


def test_pid_slow_mode_matches_simulated_decay(nominal):
    """After a small change of the force the PID error decays with the slowest mode."""
    pid = load_controllers(ROOT / "config/control/matched.yaml")["pid"]
    scenario = regulation_scenario(nominal, [{"type": "constant", "force_N": -0.012}], 6000.0)
    controller = build_controller("pid", scenario.nominal_plant, scenario.reference, pid)
    result = simulate(scenario, controller)
    e, t = 1.0 - result["p"], result["t"]
    a, b = np.searchsorted(t, 1500.0), np.searchsorted(t, 4000.0)
    slope = np.polyfit(t[a:b], np.log(np.abs(e[a:b])), 1)[0]
    A, _ = analysis.pid_closed_loop(11.0, pid["Kp"], pid["Ki"], pid["Kd"], 0.5)
    assert -1.0 / slope == pytest.approx(analysis.modes(A, 0.5)["slowest_time_constant_s"],
                                         rel=0.01)


def test_lqr_true_mass_changes_the_closed_loop(nominal):
    settings = load_controllers(ROOT / "config/control/matched.yaml")["lqr"]
    controller = build_controller("lqr", nominal.nominal_plant, nominal.reference, settings)
    K = controller.design["K"]
    design = np.sort(np.abs([complex(*z) for z in controller.design["closed_loop_eigenvalues"]]))
    same = np.sort(np.abs(analysis.modes(analysis.lqr_closed_loop(11.0, K, 0.5)[0], 0.5)
                          ["eigenvalues"]))
    assert same == pytest.approx(design, rel=1e-9)
    assert all(analysis.modes(analysis.lqr_closed_loop(11.0 * s, K, 0.5)[0], 0.5)["stable"]
               for s in (0.5, 0.7, 1.3, 2.0))


@pytest.mark.parametrize("family", ["matched", "ensemble_matched"])
def test_low_mass_alternation_starts_at_the_predicted_mass(nominal, family):
    """The frozen LQR gain on a lighter plant: the thrust alternates at every update
    below the mass at which the fast eigenvalue passes -1, and not above it."""
    settings = load_controllers(ROOT / f"config/control/{family}.yaml")["lqr"]
    controller = build_controller("lqr", nominal.nominal_plant, nominal.reference, settings)
    K = controller.design["K"]
    limit = analysis.flip_mass(lambda m: analysis.lqr_closed_loop(m, K, 0.5)[0], 1.0, 11.0)
    assert 0.45 * 11.0 < limit < 0.55 * 11.0
    assert limit == pytest.approx(K[1] * 0.5 / 2.0, rel=0.05)        # 1 - K_v T / m = -1
    step = {}
    for ratio in (0.45, 0.55):
        scenario = regulation_scenario(nominal, [{"type": "constant", "force_N": -0.01}],
                                       400.0, mass=11.0 * ratio)
        result = simulate(scenario, controller)
        thrust = np.asarray(result["F_applied"])[-1000::10]         # one sample per update
        step[ratio] = float(np.mean(np.abs(np.diff(thrust))))
    assert step[0.45] > 0.005            # alternates by more than 5 mN
    assert step[0.55] < 1e-6


def test_bang_coast_and_momentum():
    t = np.linspace(0.0, 80.0, 801)
    p, v, t_switch, t_total = analysis.bang_coast(1.0, 11.0, 0.1, -0.01, t)
    assert p[-1] == pytest.approx(1.0) and v[-1] == 0.0
    assert t_total == pytest.approx(49.4, abs=0.1)              # the nominal minimum time
    assert np.max(v) == pytest.approx(0.0405, abs=1e-3)
    assert np.all(np.diff(p) >= -1e-12)
    assert analysis.coast_overshoot(0.5, 0.04, 11.0, -0.01) == pytest.approx(0.38)
    assert analysis.coast_overshoot(0.5, 0.04, 11.0, 0.0) == math.inf
    assert analysis.pulse_velocity_change(0.02, 30.0, 11.0) == pytest.approx(0.6 / 11.0)


# --- templates and framework ------------------------------------------------------------

@pytest.mark.parametrize("path", sorted(glob.glob(str(ROOT / "config/experiments/phase3a/*.yaml"))))
def test_phase3a_templates_are_valid(path):
    result = run_experiment(path, dry_run=True)
    ids = {c["id"] for c in result["conditions"]}
    keep = result["spec"]["execution"]["trajectories"]
    assert set(keep.get("conditions") or []) <= ids
    assert result["counts"]["duplicate_conditions_dropped"] == 0
    assert len({r["run_id"] for r in result["rows"]}) == result["counts"]["runs"]
    assert sum(c["is_baseline"] for c in result["conditions"]) <= 1


def test_inactive_level_gives_one_baseline_condition():
    result = run_experiment(ROOT / "config/experiments/phase3a/B_sinusoid_regulation.yaml",
                            dry_run=True)
    off = [c for c in result["conditions"] if c["levels"]["amplitude"] == 0.0]
    assert len(off) == 1 and off[0]["is_baseline"] and off[0]["levels"]["frequency"] is None
    assert len(result["conditions"]) == 5 * 8 + 1


def test_pulse_end_event_refers_to_the_time_before_the_onset(tmp_path):
    import yaml
    spec = yaml.safe_load(open(ROOT / "config/experiments/phase3a/C_pulse_recovery.yaml"))
    spec.update(controllers=["lqr"], controller_seeds={}, output=str(tmp_path),
                execution={"trajectories": {"keep": "all", "stride": 8}}, plots=[])
    spec["factors"]["pulse_force"]["values"] = [0.0, -0.02]
    spec["factors"]["pulse_duration"]["values"] = [30.0]
    result = run_experiment(spec)
    rows = {(r["family"], r["x_pulse_force"]): r for r in result["rows"]}
    hit = rows[("nominal", -0.02)]
    # the LQR offset before the pulse is the analytical 10.4 mm, for both events
    assert hit["ev_onset_error_before_m"] == pytest.approx(0.01038, abs=1e-4)
    assert hit["ev_end_error_before_m"] == pytest.approx(hit["ev_onset_error_before_m"])
    assert hit["ev_end_returned"] and hit["ev_end_residual_offset_m"] == pytest.approx(0, abs=1e-5)
    assert hit["outcome"] in stats.OUTCOMES and hit["valid"]
    files = sorted(tmp_path.glob("trajectories/*.npz"))
    assert len(files) == 4
    with np.load(files[0]) as data:
        assert int(data["stride"]) == 8 and data["t"].size == 5001 and data["p"].size == 5001
