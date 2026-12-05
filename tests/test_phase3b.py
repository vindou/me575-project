"""Phase 3B additions: bias and variance of the tracking error, time inside the tolerance
band, thrust-sequence diagnostics, braking-onset metrics, the sampled-data noise
covariance against Monte Carlo and against the simulator, common random numbers across
the noise experiments, the combined-uncertainty scenario sets, braking distances."""
import glob
import math

import numpy as np
import pytest
import yaml

from cubesat_sim import analysis, ensembles, experiments, metrics, stats
from cubesat_sim.config import ROOT, load_controllers, load_scenario, scenario_from_dict
from cubesat_sim.controllers import build_controller
from cubesat_sim.runner import run_experiment
from cubesat_sim.sim import simulate

SETTINGS = {"position_tolerance_m": 0.02, "velocity_tolerance_m_s": 0.002,
            "settle_hold_s": 10.0, "steady_window_s": 20.0}
M, T, DT = 11.0, 0.5, 0.05


def arrays(t, e, v=None, F=None, hold=1):
    n = t.size - 1
    v = np.zeros_like(t) if v is None else v
    F = np.full(n, 0.01) if F is None else F
    return {"t": t, "p": 1.0 - e, "v": v, "p_ref": np.ones_like(t), "v_ref": np.zeros_like(t),
            "F_applied": F, "u_cmd": F, "sat_upper": F >= 0.1, "sat_lower": F <= 0.0,
            "F_dist": np.full(n, -0.01), "update": np.arange(n) % hold == 0}


# --- bias, variance, time in band -------------------------------------------------------

def test_bias_variance_decomposition():
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 100.0 + 1e-9, 0.05)
    e = 0.012 + 0.004 * rng.standard_normal(t.size)
    a = arrays(t, e)
    whole = metrics.compute_metrics(a, SETTINGS)
    window = metrics.window_metrics(a, 40.0, 100.0, SETTINGS)
    for mean, std, rms in ((whole["ss_mean_error_m"], whole["ss_std_error_m"],
                            whole["ss_rms_error_m"]),
                           (window["mean_error_m"], window["std_error_m"],
                            window["rms_error_m"])):
        assert rms**2 == pytest.approx(mean**2 + std**2, rel=1e-12)
        assert mean == pytest.approx(0.012, abs=5e-4) and std == pytest.approx(0.004, rel=0.1)
    # a constant offset has no fluctuation; a zero-mean signal has no bias
    flat = metrics.window_metrics(arrays(t, np.full(t.size, 0.015)), 0.0, 100.0, SETTINGS)
    assert flat["std_error_m"] == pytest.approx(0.0, abs=1e-15)
    assert flat["rms_error_m"] == pytest.approx(0.015)


def test_fraction_of_time_within_tolerance():
    t = np.arange(0.0, 100.0 + 1e-9, 0.1)
    e = np.where(t < 80.0, 0.0, 0.03)                    # outside the band in the last 20 s
    v = np.where((t >= 20.0) & (t < 30.0), 0.005, 0.0)   # too fast for 10 s
    a = arrays(t, e, v)
    out = metrics.window_metrics(a, 0.0, 100.0, SETTINGS)
    assert out["in_band_fraction"] == pytest.approx(0.7, abs=2e-3)
    assert metrics.window_metrics(a, 40.0, 70.0, SETTINGS)["in_band_fraction"] == 1.0
    whole = metrics.compute_metrics(a, {**SETTINGS, "steady_window_s": 40.0})
    assert whole["ss_in_band_fraction"] == pytest.approx(0.5, abs=5e-3)
    assert not whole["settled"]                           # the strict criterion fails


# --- thrust sequence --------------------------------------------------------------------

def test_thrust_variation_uses_the_update_sequence():
    t = np.arange(0.0, 60.0 + 1e-9, DT)
    updates = np.arange(120)                               # 2 Hz for 60 s
    sequence = 0.01 + 0.002 * (updates % 2)                # alternates by 2 mN
    F = np.repeat(sequence, 10)
    out = metrics.window_metrics(arrays(t, np.zeros(t.size), F=F, hold=10), 0.0, 60.0,
                                 SETTINGS)
    assert out["thrust_variation_N_per_s"] == pytest.approx(119 * 0.002 / 60.0)
    assert out["thrust_std_N"] == pytest.approx(0.001)
    assert out["thrust_mean_N"] == pytest.approx(0.011)
    assert out["control_energy_N2_s"] == pytest.approx(np.sum(F**2) * DT)
    assert out["sat_lower_fraction"] == 0.0
    # a window in the middle counts only its own updates
    part = metrics.window_metrics(arrays(t, np.zeros(t.size), F=F, hold=10), 20.0, 40.0,
                                  SETTINGS)
    assert part["thrust_variation_N_per_s"] == pytest.approx(39 * 0.002 / 20.0)


def test_actuator_oscillation_diagnostics():
    rng = np.random.default_rng(1)
    alternating = metrics.thrust_sequence_metrics(0.01 + 0.005 * (-1.0) ** np.arange(600))
    assert alternating["thrust_lag1_autocorrelation"] == pytest.approx(-1.0, abs=5e-3)
    assert alternating["thrust_nyquist_fraction"] == pytest.approx(1.0, abs=1e-9)
    white = metrics.thrust_sequence_metrics(0.01 + 0.002 * rng.standard_normal(20000))
    assert abs(white["thrust_lag1_autocorrelation"]) < 0.03
    assert white["thrust_nyquist_fraction"] == pytest.approx(0.1, abs=0.01)
    slow = metrics.thrust_sequence_metrics(0.01 + 0.002 * np.sin(0.05 * np.arange(600)))
    assert slow["thrust_lag1_autocorrelation"] > 0.95
    assert slow["thrust_nyquist_fraction"] < 1e-3
    constant = metrics.thrust_sequence_metrics(np.full(600, 0.01))
    assert math.isnan(constant["thrust_lag1_autocorrelation"])
    assert math.isnan(constant["thrust_nyquist_fraction"]) and constant["variation_N"] == 0.0


# --- braking ----------------------------------------------------------------------------

def test_braking_distance_functions():
    assert analysis.stopping_distance(0.04, 11.0, -0.01) == pytest.approx(0.88)
    assert analysis.stopping_distance(-0.04, 11.0, -0.01) == 0.0
    assert analysis.stopping_distance(0.04, 11.0, 0.0) == math.inf
    assert analysis.braking_ratio(0.04, 11.0, -0.01, 1.0) == pytest.approx(0.88)
    assert analysis.braking_ratio(0.04, 11.0, -0.005, 2.0) == pytest.approx(0.88)
    assert analysis.minimum_overshoot(1.0, 0.04, 11.0, -0.01) == 0.0
    assert analysis.minimum_overshoot(0.5, 0.04, 11.0, -0.01) == pytest.approx(0.38)
    assert analysis.minimum_overshoot(0.25, 0.03, 11.0, -0.01) == pytest.approx(0.245)


def test_braking_onset_metric_on_the_minimum_time_maneuver():
    """On the bang-coast maneuver the peak speed is reached at the switch and the distance
    left there equals the stopping distance: the mass stops exactly at the reference."""
    t = np.arange(0.0, 120.0 + 1e-9, 0.01)
    p, v, t_switch, _ = analysis.bang_coast(1.0, M, 0.1, -0.01, t)
    a = {"t": t, "p": p, "v": v, "p_ref": np.ones_like(t), "v_ref": np.zeros_like(t),
         "F_applied": np.where(t[:-1] < t_switch, 0.1, 0.0), "u_cmd": np.zeros(t.size - 1),
         "sat_upper": np.zeros(t.size - 1, bool), "sat_lower": np.zeros(t.size - 1, bool),
         "update": np.ones(t.size - 1, bool)}
    out = metrics.compute_metrics(a, SETTINGS)
    assert out["time_at_peak_forward_speed_s"] == pytest.approx(t_switch, abs=0.01)
    left = out["error_at_peak_forward_speed_m"]
    stop = analysis.stopping_distance(out["peak_forward_speed_m_s"], M, -0.01)
    assert left == pytest.approx(stop, rel=2e-3)
    assert analysis.braking_ratio(out["peak_forward_speed_m_s"], M, -0.01, 1.0) < 1.0


# --- measurement-noise covariance --------------------------------------------------------

def _monte_carlo(model, sigma, n=300000, seed=0):
    A, B, k, g = model
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 2)) * np.asarray(sigma)
    z, e, u = np.zeros(A.shape[0]), np.empty(n), np.empty(n)
    for i in range(n):
        e[i], u[i] = z[0], k @ z + g @ noise[i]
        z = A @ z + B @ noise[i]
    return e[1000:], u[1000:]


@pytest.mark.parametrize("sigma", [(1e-3, 0.0), (0.0, 1e-4), (2e-3, 3e-4)])
def test_lqr_noise_covariance_matches_monte_carlo(sigma):
    model = analysis.lqr_noise_model(M, (0.963, 21.75), T)
    predicted = analysis.noise_response(model, *sigma, M, T)
    e, u = _monte_carlo(model, sigma)
    assert np.std(e) == pytest.approx(predicted["std_error_m"], rel=0.03)
    assert np.std(u) == pytest.approx(predicted["std_command_N"], rel=0.02)
    assert np.corrcoef(u[1:], u[:-1])[0, 1] == pytest.approx(
        predicted["lag1_autocorrelation"], abs=0.01)
    assert np.mean(np.abs(np.diff(u))) / T == pytest.approx(predicted["variation_N_per_s"],
                                                            rel=0.02)
    assert predicted["direct_std_N"] == pytest.approx(
        analysis.direct_command_std(0.963, 21.75, *sigma))
    assert predicted["std_command_N"] > predicted["direct_std_N"]   # the loop adds to it


def test_pid_noise_covariance_satisfies_lyapunov_and_monte_carlo():
    # a PID with a fast integral mode, so that a short Monte Carlo resolves every mode
    gains = (0.8, 0.02, 18.0)
    model = analysis.pid_noise_model(M, *gains, T)
    A, B, k, g = model
    out = analysis.noise_response(model, 1e-3, 2e-4, M, T)
    S = np.diag([1e-6, 4e-8])
    assert np.allclose(out["P"], A @ out["P"] @ A.T + B @ S @ B.T, rtol=1e-9, atol=1e-18)
    e, u = _monte_carlo(model, (1e-3, 2e-4), n=400000)
    assert np.std(e) == pytest.approx(out["std_error_m"], rel=0.05)
    assert np.std(u) == pytest.approx(out["std_command_N"], rel=0.02)
    # the noisy error also drives the integral state
    assert B[2, 0] == -T and B[2, 1] == 0.0


def test_noise_response_needs_a_stable_loop_and_scales_linearly():
    model = analysis.lqr_noise_model(M, (0.963, 21.75), T)
    one = analysis.noise_response(model, 1e-3, 1e-4, M, T, dt=DT)
    two = analysis.noise_response(model, 2e-3, 2e-4, M, T, dt=DT)
    for key in ("std_error_m", "std_error_sampled_m", "std_command_N", "variation_N_per_s"):
        assert two[key] == pytest.approx(2.0 * one[key])
    assert two["lag1_autocorrelation"] == pytest.approx(one["lag1_autocorrelation"])
    # independent channels add in variance
    p = analysis.noise_response(model, 1e-3, 0.0, M, T)["std_command_N"]
    v = analysis.noise_response(model, 0.0, 1e-4, M, T)["std_command_N"]
    assert one["std_command_N"] == pytest.approx(math.hypot(p, v))
    with pytest.raises(ValueError, match="Schur"):
        analysis.noise_response(analysis.lqr_noise_model(0.4 * M, (0.963, 21.75), T),
                                1e-3, 0.0, 0.4 * M, T)


def test_clipped_gaussian_mean():
    rng = np.random.default_rng(2)
    x = 0.01 + 0.015 * rng.standard_normal(2_000_000)
    assert analysis.clipped_gaussian_mean(0.01, 0.015) == pytest.approx(
        np.mean(np.maximum(x, 0.0)), rel=2e-3)
    assert analysis.clipped_gaussian_mean(0.01, 0.0) == 0.01
    assert analysis.clipped_gaussian_mean(0.01, 0.001) == pytest.approx(0.01, rel=1e-6)
    assert analysis.clipped_gaussian_mean(0.01, 0.02) > 0.01     # clipping raises the mean


def _noisy_definition(position_std, velocity_std, duration=1500.0, seed=11):
    scenario = load_scenario(ROOT / "config/scenarios/nominal_matched.yaml")
    definition = {k: v for k, v in scenario.raw.items()
                  if k not in ("controllers", "output", "description")}
    definition = yaml.safe_load(yaml.safe_dump(definition))
    definition["simulation"]["duration_s"] = duration
    definition["measurement"] = {"type": "gaussian_noise", "position_std_m": position_std,
                                 "velocity_std_m_s": velocity_std}
    definition["seeds"] = {"controller": 0, "measurement": seed, "disturbance": 2}
    return definition


@pytest.mark.slow
@pytest.mark.parametrize("family", ["nominal", "ensemble"])
def test_lqr_noise_covariance_matches_the_simulator(family):
    """Low noise, thrust inside its limits: the simulated loop follows the prediction."""
    files = {"nominal": "config/control/matched.yaml",
             "ensemble": "config/control/ensemble_matched.yaml"}
    scenario = scenario_from_dict(_noisy_definition(1e-3, 1e-4, duration=6000.0))
    controller = build_controller("lqr", scenario.nominal_plant, scenario.reference,
                                  load_controllers(ROOT / files[family])["lqr"])
    result = simulate(scenario, controller)
    measured = metrics.window_metrics(result.arrays, 1000.0, 6000.0, scenario.metrics)
    model = analysis.lqr_noise_model(M, tuple(controller.design["K"]), T)
    predicted = analysis.noise_response(model, 1e-3, 1e-4, M, T, dt=DT)
    assert measured["sat_lower_fraction"] < 0.005
    assert measured["std_error_m"] == pytest.approx(predicted["std_error_sampled_m"], rel=0.15)
    assert measured["command_std_N"] == pytest.approx(predicted["std_command_N"], rel=0.05)
    assert measured["thrust_variation_N_per_s"] == pytest.approx(
        predicted["variation_N_per_s"], rel=0.05)
    assert measured["thrust_lag1_autocorrelation"] == pytest.approx(
        predicted["lag1_autocorrelation"], abs=0.05)


# --- common random numbers --------------------------------------------------------------

def _spec(name):
    return experiments.load_spec(ROOT / f"config/experiments/phase3b/{name}.yaml")


def test_noise_experiments_share_their_realizations():
    """G, H and I use one replication seed: replicate r has the same measurement seed in
    every condition, controller and family of the three experiments, so the single-channel
    runs of G and H are the edges of the joint grid of I."""
    seeds = {}
    for name in ("G_position_noise", "H_velocity_noise", "I_joint_noise"):
        spec = _spec(name)
        conditions, _ = experiments.expand(spec)
        _, runs = experiments.requests(spec, conditions)
        per_replicate = {}
        for rows in runs:
            for row in rows:
                per_replicate.setdefault(row["replicate"], set()).add(row["measurement_seed"])
        assert all(len(values) == 1 for values in per_replicate.values())
        seeds[name] = {r: next(iter(v)) for r, v in per_replicate.items()}
        assert len(set(seeds[name].values())) == 20            # 20 distinct realizations
    assert seeds["G_position_noise"] == seeds["H_velocity_noise"] == seeds["I_joint_noise"]


def test_joint_grid_edges_are_runs_of_the_single_channel_experiments():
    g, h, i = _spec("G_position_noise"), _spec("H_velocity_noise"), _spec("I_joint_noise")
    assert set(i["factors"]["position_noise"]["values"]) <= set(
        g["factors"]["position_noise"]["values"])
    assert set(i["factors"]["velocity_noise"]["values"]) <= set(
        h["factors"]["velocity_noise"]["values"])
    assert 0 in i["controller_seeds"]["mppi"] and 0 in g["controller_seeds"]["mppi"] \
        and 0 in h["controller_seeds"]["mppi"]
    base_g, base_h, base_i = (experiments.base_definition(s) for s in (g, h, i))
    for definition in (base_g, base_h, base_i):
        definition.pop("name")
    assert base_g == base_h == base_i
    assert g["analysis"]["windows"] == h["analysis"]["windows"] == i["analysis"]["windows"]


def test_noise_levels_scale_one_realization():
    """The same seed at two noise levels gives the same sequence, scaled; the position
    and velocity channels are different sequences."""
    scenario_a = scenario_from_dict(_noisy_definition(1e-3, 1e-4, duration=30.0))
    scenario_b = scenario_from_dict(_noisy_definition(4e-3, 3e-4, duration=30.0))
    settings = load_controllers(ROOT / "config/control/matched.yaml")
    runs = []
    for scenario in (scenario_a, scenario_b):
        controller = build_controller("lqr", scenario.nominal_plant, scenario.reference,
                                      settings["lqr"])
        runs.append(simulate(scenario, controller).arrays)
    (a, b) = runs
    first = np.asarray(a["update"], bool)
    # the first measurement is taken of the same true state in both runs
    np_a, np_b = a["p_meas"][0] - a["p"][0], b["p_meas"][0] - b["p"][0]
    nv_a, nv_b = a["v_meas"][0] - a["v"][0], b["v_meas"][0] - b["v"][0]
    assert np_b == pytest.approx(4.0 * np_a, rel=1e-9)
    assert nv_b == pytest.approx(3.0 * nv_a, rel=1e-9)
    noise_p = (a["p_meas"] - a["p"][:-1])[first]
    noise_v = (a["v_meas"] - a["v"][:-1])[first]
    assert np.std(noise_p) == pytest.approx(1e-3, rel=0.3)
    assert abs(np.corrcoef(noise_p, noise_v)[0, 1]) < 0.4


# --- combined-uncertainty scenario sets -------------------------------------------------

def test_phase3b_ensembles_are_reproducible_and_inside_their_ranges():
    spec = yaml.safe_load((ROOT / "config/ensembles/phase3b.yaml").read_text())
    for name, split in spec["splits"].items():
        stored = ensembles.load_ensemble(ROOT / spec["output"] / f"{name}.yaml")
        again = ensembles.sample_ensemble(name, spec["base"], split["ranges"], split["n"],
                                          split["seed"], method=spec["method"],
                                          duration_s=split.get("duration_s"))
        assert again["scenarios"] == stored["scenarios"]
        assert len(stored["scenarios"]) == split["n"]
        for row in stored["scenarios"]:
            for variable, (low, high) in split["ranges"].items():
                assert low <= row[variable] <= high
        assert len({row["measurement_seed"] for row in stored["scenarios"]}) == split["n"]


def test_phase3b_ensembles_are_separate_from_phase2a():
    files = sorted(glob.glob(str(ROOT / "config/ensembles/phase2a/*.yaml"))) \
        + sorted(glob.glob(str(ROOT / "config/ensembles/phase3b/*.yaml")))
    sets = [ensembles.load_ensemble(path) for path in files]
    assert len(sets) == 7
    ensembles.check_separate(*sets)                       # raises on any shared element
    with pytest.raises(ValueError, match="share"):
        ensembles.check_separate(*sets, sets[-1])


def test_expanded_set_reaches_beyond_the_training_ranges():
    spec = yaml.safe_load((ROOT / "config/ensembles/phase3b.yaml").read_text())
    inner, outer = spec["splits"]["envelope"]["ranges"], spec["splits"]["expanded"]["ranges"]
    assert inner == yaml.safe_load(
        (ROOT / "config/ensembles/phase2a.yaml").read_text())["ranges"]
    for variable in ensembles.VARIABLES:
        assert outer[variable][0] <= inner[variable][0]
        assert outer[variable][1] >= inner[variable][1]
    rows = ensembles.load_ensemble(ROOT / "config/ensembles/phase3b/expanded.yaml")["scenarios"]
    outside = [sum(not inner[v][0] <= row[v] <= inner[v][1] for v in ensembles.VARIABLES)
               for row in rows]
    assert max(outside) >= 5 and sum(n == 0 for n in outside) < len(rows) // 10


# --- aggregation ------------------------------------------------------------------------

def test_scenarios_are_the_units_of_the_paired_family_comparison():
    """Two controller seeds per scenario count once; the paired difference is taken
    between families on the same scenario."""
    rows = []
    for scenario in range(6):
        for family, level in (("nominal", 10.0), ("ensemble", 8.0 if scenario < 4 else 13.0)):
            for seed, jitter in ((0, -0.5), (1, 0.5)):
                rows.append({"controller": "mppi", "family": family,
                             "condition": f"c{scenario}", "replicate": 0,
                             "controller_seed": seed, "status": "ok", "finite": True,
                             "constraints_ok": True, "bounded": True, "settled": True,
                             "J": level + scenario + jitter})
    units = stats.aggregate_replications(rows, ["J"])
    assert len(units) == 12 and all(u["n_seeds"] == 2 for u in units)
    (paired,) = stats.paired_differences(units, "J", "family", "nominal", "ensemble",
                                         pair_by=("controller", "condition", "replicate"),
                                         by=("controller",))
    assert paired["n_pairs"] == 6
    assert paired["fraction_b_lower"] == pytest.approx(4 / 6)
    assert paired["mean"] == pytest.approx((4 * -2.0 + 2 * 3.0) / 6)


# --- templates --------------------------------------------------------------------------

def test_phase3b_templates_expand():
    expected = {"G_position_noise": 1600, "H_velocity_noise": 1800, "I_joint_noise": 4000,
                "N1_low_mass_noise": 640, "N2_noise_long": 240, "J_displacement": 108,
                "J2_displacement_force": 288, "K_initial_velocity": 180,
                "L_combined_envelope": 1280, "M_combined_expanded": 2560}
    files = sorted(glob.glob(str(ROOT / "config/experiments/phase3b/*.yaml")))
    assert len(files) == len(expected)
    for path in files:
        out = run_experiment(path, dry_run=True)
        assert out["counts"]["runs"] == expected[out["spec"]["name"]]
        assert out["counts"]["duplicate_conditions_dropped"] == 0
        assert set(out["spec"]["families"].values()) == {
            "config/control/matched.yaml", "config/control/ensemble_matched.yaml"}
