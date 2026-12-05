"""Phase 3C: update interval, sampled-data stability, optimizer settings, timing
statistics, failure-aware aggregation and the experiment templates."""
import glob
import json
import math

import numpy as np
import pytest
import yaml

from cubesat_sim import analysis, benchmarking, metrics, stats
from cubesat_sim.config import ROOT, load_controllers, scenario_from_dict
from cubesat_sim.controllers import build_controller, mpc, mppi
from cubesat_sim.runner import run_experiment
from cubesat_sim.sim import simulate

from helpers import raw_scenario

M = 11.0
FAMILY_FILES = {"nominal": "config/control/matched.yaml",
                "ensemble": "config/control/ensemble_matched.yaml"}
FIXED_FILES = {"nominal": "config/control/phase3c/lqr_fixed_gain_nominal.yaml",
               "ensemble": "config/control/phase3c/lqr_fixed_gain_ensemble.yaml"}


def scenario(**sections):
    return scenario_from_dict(raw_scenario(**sections))


def build(name, settings, sc=None):
    sc = sc or scenario()
    return build_controller(name, sc.nominal_plant, sc.reference, settings)


def frozen(family, name, **changes):
    return dict(load_controllers(ROOT / FAMILY_FILES[family])[name], **changes)


# --- update interval ---------------------------------------------------------------------

@pytest.mark.parametrize("interval", [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
def test_update_interval_is_applied_by_every_controller(interval):
    for name in ("pid", "lqr", "mpc"):
        controller = build(name, frozen("nominal", name, update_interval_s=interval))
        assert controller.interval_s == pytest.approx(interval)
    # The physical horizon is kept; the number of steps follows from the interval.
    controller = build("mpc", frozen("nominal", "mpc", update_interval_s=interval))
    assert controller.design["horizon_steps"] == round(20.0 / interval)


def test_update_interval_must_be_a_multiple_of_the_plant_step():
    sc = scenario()
    controller = build("pid", frozen("nominal", "pid", update_interval_s=0.12), sc)
    with pytest.raises(ValueError):
        simulate(sc, controller)


def test_simulated_update_count_follows_the_interval():
    sc = scenario()
    for interval in (0.1, 0.5, 2.0):
        result = simulate(sc, build("lqr", frozen("nominal", "lqr", update_interval_s=interval), sc))
        assert int(np.sum(result.arrays["update"])) == round(20.0 / interval)
        held = np.asarray(result.arrays["u_cmd"]).reshape(-1, round(interval / 0.05))
        assert np.all(held == held[:, :1])                  # zero-order hold between updates


def test_pid_gains_do_not_depend_on_the_update_interval():
    gains = [build("pid", frozen("nominal", "pid", update_interval_s=T)).design
             for T in (0.1, 0.5, 2.0)]
    for key in ("Kp_N_per_m", "Ki_N_per_m_s", "Kd_N_s_per_m"):
        assert gains[0][key] == gains[1][key] == gains[2][key]


# --- LQR: frequency-adjusted synthesis and the fixed-gain diagnostic -----------------------

def test_lqr_gain_is_synthesized_for_each_interval():
    settings = frozen("nominal", "lqr")
    previous = None
    for T in (0.1, 0.5, 1.0, 2.0, 4.0):
        design = build("lqr", dict(settings, update_interval_s=T)).design
        assert design["spectral_radius"] < 1.0                # optimal for its own model
        A = analysis.lqr_closed_loop(M, design["K"], T)[0]
        assert np.max(np.abs(np.linalg.eigvals(A))) == pytest.approx(design["spectral_radius"])
        if previous is not None:
            assert design["K"][1] < previous                  # slower updates, lower gains
        previous = design["K"][1]


@pytest.mark.parametrize("family", ["nominal", "ensemble"])
def test_fixed_gain_files_hold_the_frozen_gain(family):
    reference = build("lqr", frozen(family, "lqr")).design
    fixed = load_controllers(ROOT / FIXED_FILES[family])["lqr"]
    assert fixed["update_interval_s"] == 0.5
    assert fixed["K"] == pytest.approx(reference["K"], rel=1e-9)
    controller = build("lqr", fixed)
    assert controller.design["mode"] == "fixed_gain"
    assert controller.design["spectral_radius"] == pytest.approx(reference["spectral_radius"])


def test_fixed_gain_reports_an_unstable_loop_instead_of_rejecting_it():
    K = build("lqr", frozen("nominal", "lqr")).design["K"]
    slow = build("lqr", {"update_interval_s": 2.0, "K": K})
    assert slow.design["spectral_radius"] > 1.0
    assert slow.design["K"] == pytest.approx(K)
    eig = [complex(*z) for z in slow.design["closed_loop_eigenvalues"]]
    assert min(z.real for z in eig) == pytest.approx(
        analysis.fast_eigenvalue(analysis.lqr_closed_loop(M, K, 2.0)[0]))


def test_fixed_gain_and_weights_are_exclusive_and_checked():
    settings = frozen("nominal", "lqr")
    with pytest.raises(ValueError):
        build("lqr", dict(settings, K=[1.0, 20.0]))
    for bad in ([1.0], [1.0, math.nan], "gain"):
        with pytest.raises(ValueError):
            build("lqr", {"update_interval_s": 0.5, "K": bad})


def test_fixed_gain_applies_the_same_law():
    sc = scenario()
    a = simulate(sc, build("lqr", frozen("nominal", "lqr"), sc))
    b = simulate(sc, build("lqr", load_controllers(ROOT / FIXED_FILES["nominal"])["lqr"], sc))
    np.testing.assert_allclose(a.arrays["p"], b.arrays["p"], rtol=0, atol=1e-9)


# --- sampled-data stability --------------------------------------------------------------

@pytest.mark.parametrize("Kp,Kv,mass", [(0.963, 21.75, 11.0), (0.371, 12.80, 11.0),
                                        (0.66, 22.12, 6.6), (5.0, 3.0, 11.0)])
def test_pd_stability_limits_match_the_eigenvalues(Kp, Kv, mass):
    limits = analysis.pd_stability_limits(mass, Kp, Kv)
    T_limit = min(limits.values())

    def radius(T):
        return np.max(np.abs(np.linalg.eigvals(analysis.lqr_closed_loop(mass, (Kp, Kv), T)[0])))
    assert radius(0.98 * T_limit) < 1.0
    assert radius(1.02 * T_limit) > 1.0
    assert radius(0.2 * T_limit) < 1.0
    if limits["flip_interval_s"] < limits["oscillatory_interval_s"]:
        # The eigenvalue leaves through -1, where the first-order estimate is exact.
        found = analysis.flip_interval(lambda T: analysis.lqr_closed_loop(mass, (Kp, Kv), T)[0],
                                       0.01, 2 * T_limit)
        assert found == pytest.approx(limits["flip_interval_s"], rel=1e-6)
        assert analysis.fast_eigenvalue_approx(Kv, limits["flip_interval_s"], mass) \
            == pytest.approx(-1.0)
    else:
        A = analysis.lqr_closed_loop(mass, (Kp, Kv), 1.02 * T_limit)[0]
        eig = np.linalg.eigvals(A)
        assert np.max(np.abs(eig.imag)) > 0                   # a complex pair leaves


def test_effectiveness_scales_the_flip_interval():
    a = analysis.pd_stability_limits(11.0, 1.0, 20.0)
    b = analysis.pd_stability_limits(11.0, 1.0, 20.0, effectiveness=0.5)
    assert b["flip_interval_s"] == pytest.approx(2 * a["flip_interval_s"])
    assert b["oscillatory_interval_s"] == pytest.approx(a["oscillatory_interval_s"])


def test_flip_interval_returns_none_when_nothing_crosses():
    assert analysis.flip_interval(lambda T: analysis.lqr_closed_loop(M, (0.9, 20.0), T)[0],
                                  0.01, 0.5) is None


def test_pid_flip_interval_equals_the_pd_limit():
    """The held-force position response has a zero at lambda = -1 (the factor lambda + 1 of
    T^2 (lambda + 1) / (2 m (lambda - 1)^2)), so at the alternation boundary neither K_p
    nor the integral term acts: the crossing is at T = 2 m / (eta K_d) for the PID too."""
    design = build("pid", frozen("nominal", "pid")).design
    Kp, Ki, Kd = design["Kp_N_per_m"], design["Ki_N_per_m_s"], design["Kd_N_s_per_m"]
    found = analysis.flip_interval(lambda T: analysis.pid_closed_loop(M, Kp, Ki, Kd, T)[0], 0.01, 5.0)
    pd = analysis.pd_stability_limits(M, Kp, Kd)["flip_interval_s"]
    assert found == pytest.approx(pd, rel=1e-9)
    assert found == pytest.approx(analysis.flip_interval(
        lambda T: analysis.pid_closed_loop(M, Kp, 50 * Ki, Kd, T)[0], 0.01, 5.0), rel=1e-9)
    A = analysis.pid_closed_loop(M, Kp, Ki, Kd, 1.01 * found)[0]
    assert A.shape == (3, 3)
    assert analysis.fast_eigenvalue(A) < -1.0
    assert analysis.fast_eigenvalue(analysis.pid_closed_loop(M, Kp, Ki, Kd, 0.99 * found)[0]) > -1.0


def test_frequency_adjusted_lqr_stays_stable_where_the_fixed_gain_does_not():
    settings = frozen("nominal", "lqr")
    K = build("lqr", settings).design["K"]
    for T in (2.0, 4.0):
        adjusted = build("lqr", dict(settings, update_interval_s=T)).design
        assert adjusted["spectral_radius"] < 1.0
        assert np.max(np.abs(np.linalg.eigvals(analysis.lqr_closed_loop(M, K, T)[0]))) > 1.0


def test_lqr_gain_helper_matches_the_controller():
    controller = build("lqr", frozen("ensemble", "lqr", update_interval_s=1.0))
    Q, R = controller.design["Q"], controller.design["R"]
    assert analysis.lqr_gain(M, 1.0, Q, R) == pytest.approx(tuple(controller.design["K"]))


# --- horizon, iterations, samples ----------------------------------------------------------

@pytest.mark.parametrize("horizon", [5.0, 10.0, 20.0, 40.0, 60.0, 80.0])
def test_mpc_horizon_setting(horizon):
    for family in FAMILY_FILES:
        design = build("mpc", frozen(family, "mpc", horizon_s=horizon)).design
        assert design["horizon_steps"] == round(horizon / 0.5)
        assert design["horizon_s"] == pytest.approx(horizon)


@pytest.mark.parametrize("name", ["mpc", "mppi"])
@pytest.mark.parametrize("interval,horizon", [(0.5, 20.2), (4.0, 30.0), (0.5, 0.5), (2.0, 2.0)])
def test_horizon_must_be_a_whole_number_of_steps(name, interval, horizon):
    with pytest.raises(ValueError):
        build(name, frozen("nominal", name, update_interval_s=interval, horizon_s=horizon))


def test_mppi_knots_are_not_reduced_silently():
    """Ensemble MPPI: 20 s horizon and 8 knots. At 4 s there are 5 steps: rejected."""
    settings = frozen("ensemble", "mppi")
    assert settings["noise_knots"] == 8 and settings["horizon_s"] == 20.0
    with pytest.raises(ValueError, match="noise_knots"):
        build("mppi", dict(settings, update_interval_s=4.0))
    with pytest.raises(ValueError, match="noise_knots"):
        build("mppi", dict(settings, horizon_s=2.0))
    assert build("mppi", dict(settings, update_interval_s=2.0)).design["noise_knots"] == 8


@pytest.mark.parametrize("budget", [1, 5, 20, 100])
def test_mpc_iteration_budget_is_used(budget):
    sc = scenario()
    controller = build("mpc", frozen("nominal", "mpc", iterations=budget, first_iterations=7), sc)
    assert controller.design["iterations"] == budget
    assert controller.design["first_iterations"] == 7
    result = simulate(sc, controller)
    used = np.asarray(result.arrays["diag/iterations"])
    assert used[0] <= 7
    assert np.max(used[1:]) <= budget
    if budget <= 5:
        assert np.all(used[1:] == budget)                     # tolerance 0: the budget is spent


def test_mpc_optimizer_diagnostics_are_recorded():
    sc = scenario()
    result = simulate(sc, build("mpc", frozen("nominal", "mpc", iterations=5), sc))
    for key in ("diag/cost", "diag/cost_initial", "diag/grad_norm", "diag/iterations",
                "diag/status"):
        assert key in result.arrays
    out = metrics.optimizer_metrics(result.arrays, sc.metrics)
    assert out["opt_iterations_max"] == 50.0                  # the cold start keeps its budget
    assert out["opt_iterations_first"] == 50.0
    assert 5.0 <= out["opt_iterations_mean"] < 7.0
    assert out["opt_nonfinite_fraction"] == 0.0
    assert out["opt_cost_increase_fraction"] == 0.0           # never worse than the warm start
    assert out["opt_cost_mean"] > 0 and math.isfinite(out["opt_grad_norm_median"])
    assert set(out) <= set(metrics.UNITS)


def test_more_mpc_iterations_do_not_raise_the_plan_cost():
    sc = scenario()
    controller = build("mpc", frozen("nominal", "mpc"), sc)
    y = np.array([0.4, 0.02])
    trace = np.asarray(mpc.solve_trace(controller, y, iterations=60)["cost"])
    assert np.all(np.diff(trace) <= 1e-12 * trace[0])
    _, optimum = mpc.reference_solution(controller, y)
    assert trace[-1] >= optimum * (1 - 1e-6)                  # the independent optimum bounds it
    assert trace[-1] == pytest.approx(optimum, rel=1e-2)


@pytest.mark.parametrize("samples", [64, 512, 2048])
def test_mppi_sample_and_iteration_settings(samples):
    sc = scenario()
    controller = build("mppi", frozen("nominal", "mppi", samples=samples, iterations=4), sc)
    assert controller.design["samples"] == samples
    assert controller.design["iterations"] == 4
    result = simulate(sc, controller)
    out = metrics.optimizer_metrics(result.arrays, sc.metrics)
    assert 1.0 <= out["opt_ess_min"] <= out["opt_ess_mean"] <= samples
    assert "opt_iterations_mean" not in out


def test_mppi_rejects_fewer_than_two_samples():
    with pytest.raises(ValueError):
        build("mppi", frozen("nominal", "mppi", samples=1))


def test_mppi_annealing_schedule_depends_on_the_round_count():
    """The schedule runs from noise_sigma to final_sigma_fraction * noise_sigma over the
    rounds, whatever their number: fewer rounds take larger steps between the same ends."""
    for rounds in (1, 4, 32):
        controller = build("mppi", frozen("nominal", "mppi", iterations=rounds))
        design = controller.design
        schedule = np.array([float(mppi.sigma_schedule(controller.params, i, rounds))
                             for i in range(rounds)])
        assert schedule[0] == pytest.approx(design["noise_sigma"])
        if rounds > 1:
            assert schedule[-1] == pytest.approx(
                design["final_sigma_fraction"] * design["noise_sigma"])
            assert np.all(np.diff(schedule) < 0)
            np.testing.assert_allclose(schedule[1:] / schedule[:-1],
                                       design["final_sigma_fraction"] ** (1 / (rounds - 1)))


def test_optimizer_metrics_are_empty_without_a_plan_cost():
    sc = scenario()
    result = simulate(sc, build("pid", frozen("nominal", "pid"), sc))
    assert metrics.optimizer_metrics(result.arrays, sc.metrics) == {}


# --- structural offset of a receding-horizon cost -----------------------------------------

def test_receding_horizon_offset_is_an_equilibrium_of_the_exact_optimum():
    controller = build("mpc", frozen("nominal", "mpc"))
    offset = analysis.receding_horizon_offset(controller, -0.01)
    assert 0.0 < offset < 0.1
    hold = 0.1
    plan, _ = mpc.reference_solution(controller, [1.0 - offset, 0.0], d_prev=hold)
    assert float(plan[0]) == pytest.approx(hold, abs=1e-4)
    # A weaker force needs a smaller offset; no force, none.
    assert analysis.receding_horizon_offset(controller, -0.005) < offset


@pytest.mark.slow
def test_mpc_holds_the_structural_offset():
    sc = scenario(simulation={"dt_s": 0.05, "duration_s": 400.0})
    controller = build("mpc", frozen("nominal", "mpc"), sc)
    result = simulate(sc, controller)
    e = 1.0 - np.asarray(result.arrays["p"])[-200:]
    assert float(np.mean(e)) == pytest.approx(
        analysis.receding_horizon_offset(controller, -0.01), rel=0.05)


# --- timing statistics -------------------------------------------------------------------

def test_utilization_and_latency_statistics():
    latency = np.array([0.001, 0.002, 0.003, 0.004, 0.110])
    np.testing.assert_allclose(benchmarking.utilization(latency, 0.1),
                               [0.01, 0.02, 0.03, 0.04, 1.1])
    s = benchmarking.latency_stats(latency, 0.1)
    assert s["updates"] == 5
    assert s["mean_s"] == pytest.approx(0.024)
    assert s["median_s"] == pytest.approx(0.003)
    assert s["std_s"] == pytest.approx(np.std(latency, ddof=1))
    assert s["max_s"] == pytest.approx(0.110)
    assert s["p95_s"] == pytest.approx(np.percentile(latency, 95))
    assert s["p99_s"] == pytest.approx(np.percentile(latency, 99))
    assert s["utilization_median"] == pytest.approx(0.03)
    assert s["utilization_p95"] == pytest.approx(np.percentile(latency, 95) / 0.1)
    assert s["utilization_max"] == pytest.approx(1.1)
    assert s["deadline_exceeded_fraction"] == pytest.approx(0.2)
    assert benchmarking.latency_stats(latency, 1.0)["deadline_exceeded_fraction"] == 0.0
    assert benchmarking.latency_stats([0.002], 0.5)["std_s"] == 0.0


def test_phase_labels():
    t = np.arange(0.0, 100.0, 0.5)
    v = np.where(t < 10, 0.004 * t, np.maximum(0.04 - 0.004 * (t - 10), 0.0))
    e = 1.0 - np.cumsum(v) * 0.5
    e = e - e[-1]
    trace = {"t": t, "e": e, "v": v, "position_tolerance_m": 0.02,
             "velocity_tolerance_m_s": 0.002}
    labels = benchmarking.phase_labels(trace, [(60.0, 70.0)])
    assert set(labels[t <= 10.0]) == {"acceleration"}
    assert labels[t == 12.0][0] == "braking"
    assert labels[t == 50.0][0] == "regulation"
    assert set(labels[(t >= 60) & (t < 70)]) == {"recovery"}
    assert labels[t == 70.0][0] == "regulation"
    assert list(labels).index("braking") < list(labels).index("regulation")
    # A loop that never settles has no regulation phase.
    never = dict(trace, e=np.ones_like(t))
    assert "regulation" not in set(benchmarking.phase_labels(never))


def test_benchmark_controller_returns_the_states_it_timed():
    sc = scenario()
    controller = build("mpc", frozen("nominal", "mpc", iterations=3, first_iterations=3), sc)
    bench = benchmarking.benchmark_controller(sc, controller, n_updates=12)
    assert len(bench["latencies_s"]) == 11                    # the first update is the cold one
    assert len(bench["trace"]["t"]) == 12
    assert bench["compile_s"] == pytest.approx(
        max(bench["first_call_s"] - bench["cold_update_s"], 0.0))
    assert bench["compile_s"] > bench["cold_update_s"]
    assert bench["trace"]["e"][0] == pytest.approx(1.0)
    assert bench["trace"]["e"][-1] < 1.0                      # the loop was closed
    reference = simulate(sc, controller)
    np.testing.assert_allclose(bench["trace"]["u_cmd"],
                               np.asarray(reference.arrays["u_cmd"])[::10][:12], atol=1e-9)


def test_scaling_exponent_and_nondominated_set():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    assert analysis.scaling_exponent(x, 3.0 * x ** 1.5) == pytest.approx(1.5)
    assert math.isnan(analysis.scaling_exponent([1.0], [2.0]))
    assert analysis.scaling_exponent([1.0, 2.0, math.nan, 4.0], [2.0, 4.0, 1.0, 8.0]) \
        == pytest.approx(1.0)
    points = [(1.0, 5.0), (2.0, 3.0), (3.0, 4.0), (4.0, 1.0), (2.0, 3.0), (5.0, math.nan)]
    assert analysis.nondominated(points) == [0, 1, 3, 4]


# --- failure-aware aggregation -------------------------------------------------------------

def _row(outcome, J=math.nan):
    return {"outcome": outcome, "J": J}


def test_outcome_summary_counts_every_run_once():
    rows = [_row("objectives_met", 1.0), _row("objectives_met", 2.0), _row("settled", 3.0),
            _row("bounded"), _row("bounded"), _row("unbounded"), _row("invalid")]
    out = stats.outcome_summary(rows, "J")
    assert out["attempted"] == 7
    assert (out["invalid"], out["left_bounds"], out["bounded_not_settled"],
            out["settled_not_objectives"], out["objectives_met"]) == (1, 1, 2, 1, 2)
    assert sum(out[k] for k in ("invalid", "left_bounds", "bounded_not_settled",
                                "settled_not_objectives", "objectives_met")) == 7
    assert out["metric_defined"] == 3
    assert out["metric_undefined_by_outcome"] == {"bounded_not_settled": 2, "left_bounds": 1,
                                                  "invalid": 1}
    assert "metric_defined" not in stats.outcome_summary(rows)


def test_undefined_objective_is_not_counted_as_a_success():
    """A condition whose runs never settle has no J; its summary must show that, and the
    aggregate of J must not report a value for it."""
    rows = [dict(_row("bounded"), controller="pid", condition="c", scenario_id="s",
                 replicate=i, status="ok") for i in range(3)]
    out = stats.outcome_summary(rows, "J")
    assert out["metric_defined"] == 0 and out["objectives_met"] == 0
    unit = stats.aggregate_replications(rows, ["J"], unit=("controller", "condition"))
    assert len(unit) == 1
    assert unit[0]["J__n_seeds"] == 0
    assert not math.isfinite(stats.number(unit[0]["J"]))


def test_outcome_summary_classifies_rows_without_an_outcome():
    sc = scenario()
    result = simulate(sc, build("lqr", frozen("nominal", "lqr"), sc))
    row = dict(metrics.result_metrics(result), status="ok")
    out = stats.outcome_summary([row])
    assert out["attempted"] == 1 and out["invalid"] == 0


# --- templates and configuration expansion -------------------------------------------------

EXPECTED = {"O1_update_interval": 126, "O2_update_interval_mppi": 72, "O3_stability_map": 160,
            "O4_fixed_gain_lqr": 80, "O5_update_interval_noise": 160, "O6_multirate": 15,
            "P1_mpc_horizon": 48, "P2_mpc_horizon_noise": 60, "Q1_mpc_iterations": 48,
            "Q2_mpc_first_iterations": 24, "Q3_mpc_iterations_noise": 60,
            "R1_mppi_samples": 180, "R2_mppi_samples_noise": 480, "S1_mppi_horizon": 72,
            "S2_mppi_iterations": 60, "S3_mppi_temperature": 60,
            "S4_mppi_temperature_noise": 200, "S5_mppi_iterations_noise": 200}
ALLOWED_FAMILIES = set(FAMILY_FILES.values()) | set(FIXED_FILES.values()) \
    | {"config/control/multirate.yaml"}


def test_phase3c_templates_expand():
    files = sorted(glob.glob(str(ROOT / "config/experiments/phase3c/*.yaml")))
    assert len(files) == len(EXPECTED)
    for path in files:
        out = run_experiment(path, dry_run=True)
        name = out["spec"]["name"]
        assert out["counts"]["runs"] == EXPECTED[name], name
        assert out["counts"]["duplicate_conditions_dropped"] == 0
        assert set(out["spec"]["families"].values()) <= ALLOWED_FAMILIES
        assert str(out["output"]).endswith(f"results/phase3c/{name}")
        assert "latency" not in (out["spec"].get("execution") or {})
    assert sum(EXPECTED.values()) == 2105


def test_phase3c_experiments_do_not_touch_the_frozen_design_files():
    """Each experiment varies settings through factors; the tuned files stay as committed
    (their hashes are recorded in the methodology and checked by the audit)."""
    for path in glob.glob(str(ROOT / "config/experiments/phase3c/*.yaml")):
        spec = yaml.safe_load(open(path))
        assert isinstance(spec["controllers"], list), path      # names, no inline redefinition
        assert all(isinstance(name, str) for name in spec["controllers"])


def test_only_the_designated_setting_varies():
    """P1: every run differs from its frozen design in the horizon and in nothing else."""
    out = run_experiment(ROOT / "config/experiments/phase3c/P1_mpc_horizon.yaml", dry_run=True)
    for condition in out["conditions"]:
        assert [path for path, _, _ in condition["controller"]] == ["controller.mpc.horizon_s"]
    seen = set()
    for row in out["rows"]:
        varied = json.loads(row["varied_settings"])
        assert set(varied) == {"horizon_s"}
        assert row["controller"] == "mpc"
        seen.add((row["family"], varied["horizon_s"]))
    assert len(seen) == 12
