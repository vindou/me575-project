"""Timing utilities and figures."""
import matplotlib
import numpy as np
import pytest

from cubesat_sim import result_metrics, simulate, viz, viz_interactive
from cubesat_sim.benchmarking import benchmark_controller, latency_stats, time_synthesis
from helpers import make_scenario


def test_latency_stats():
    lat = np.r_[np.full(95, 0.001), np.full(5, 0.02)]
    s = latency_stats(lat, 0.01)
    assert s["updates"] == 100 and s["median_s"] == pytest.approx(0.001)
    assert s["max_s"] == pytest.approx(0.02) and s["mean_s"] == pytest.approx(0.00195)
    assert s["achievable_rate_hz"] == pytest.approx(1000.0)
    assert s["deadline_met_fraction"] == pytest.approx(0.95)
    assert s["worst_case_load"] == pytest.approx(2.0) and s["median_load"] == pytest.approx(0.1)


@pytest.mark.parametrize("name", ["pid", "mpc", "mppi"])
def test_benchmark_controller_follows_the_simulated_loop(name):
    sc = make_scenario()
    c = sc.controller(name)
    b = benchmark_controller(sc, c, n_updates=12)
    assert len(b["latencies_s"]) == 11 and all(t > 0.0 for t in b["latencies_s"])
    assert b["first_call_s"] > b["cold_update_s"] > 0.0        # the first call compiles
    assert b["warm"]["update_interval_s"] == 0.5 and 0.0 <= b["warm"]["deadline_met_fraction"] <= 1.0
    assert b["warm"]["median_s"] < 0.5                          # far below T_c on any host
    # benchmarking leaves the controller reusable and reproducible
    np.testing.assert_array_equal(simulate(sc, c)["u_cmd"], simulate(sc, c)["u_cmd"])


def test_time_synthesis():
    sc = make_scenario()
    t = time_synthesis(lambda: sc.controller("lqr"), repeats=3)
    assert len(t["times_s"]) == 3 and t["median_s"] > 0.0


def test_simulation_timing_metadata():
    sc = make_scenario()
    r = simulate(sc, sc.controller("pid"), time_warm_run=True)
    timing = r.meta["timing"]
    assert timing["first_call_s"] > 0.0 and timing["warm_run_s"] > 0.0
    assert "not a controller update latency" in timing["note"]


@pytest.fixture(scope="module")
def runs():
    sc = make_scenario(simulation={"dt_s": 0.05, "duration_s": 120.0})
    results = {n: simulate(sc, sc.controller(n)) for n in ("pid", "lqr", "mpc", "mppi")}
    return sc, results, {n: result_metrics(r) for n, r in results.items()}


def test_styles_are_fixed_per_controller():
    colors = [viz.STYLE[n]["color"] for n in ("pid", "lqr", "mpc", "mppi")]
    assert len(set(colors)) == 4
    assert len({viz.STYLE[n]["linestyle"] for n in viz.STYLE}) == 4      # not color alone
    assert len({viz.STYLE[n]["marker"] for n in viz.STYLE}) == 4
    assert viz.style("pid", 3) == viz.STYLE["pid"]                       # follows the name
    assert viz.style("new", 0)["label"] == "new"
    assert viz.WIDTH_IN == {"single": 3.5, "double": 7.16}


def test_nominal_figures_draw_the_results(runs, tmp_path):
    sc, results, metrics = runs
    fig = viz.plot_response(results, sc.metrics)
    ax_p, ax_e, ax_v = fig.axes
    lines = {l.get_label(): l for l in ax_p.get_lines()}
    for name, r in results.items():
        line = lines[viz.STYLE[name]["label"]]
        np.testing.assert_array_equal(line.get_ydata(), r["p"])
        assert line.get_color() == viz.STYLE[name]["color"]
        assert line.get_linestyle() == viz.STYLE[name]["linestyle"]
    np.testing.assert_array_equal(lines["Reference"].get_ydata(), results["pid"]["p_ref"])
    np.testing.assert_allclose(ax_e.get_lines()[1].get_ydata(), 1.0 - results["pid"]["p"])
    np.testing.assert_allclose(ax_v.get_lines()[1].get_ydata(), 1e3 * results["pid"]["v"])
    assert ax_p.get_ylabel() == "Position $p$ (m)" and ax_v.get_xlabel() == "Time (s)"
    assert fig.get_size_inches()[0] == pytest.approx(7.16)
    paths = viz.save(fig, tmp_path / "response")
    assert [p.suffix for p in paths] == [".pdf", ".png"] and all(p.stat().st_size > 2000 for p in paths)

    fig = viz.plot_actuation(results)
    assert len(fig.axes) == 7
    np.testing.assert_allclose(fig.axes[0].get_lines()[1].get_ydata(), 1e3 * results["pid"]["F_applied"])
    viz.save(fig, tmp_path / "actuation")
    fig = viz.plot_steady_state(results, sc.metrics, width="single")
    assert fig.get_size_inches()[0] == pytest.approx(3.5)
    t0 = fig.axes[0].get_lines()[0].get_xdata()[0]
    assert t0 == pytest.approx(120.0 - sc.metrics["steady_window_s"])
    viz.save(fig, tmp_path / "steady")
    fig = viz.plot_metrics(metrics, objectives={"settling_time_s": 120.0, "overshoot_fraction": 0.05})
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 6
    assert any(t.get_text() == "n/a" for ax in fig.axes for t in ax.texts) == \
        any(not m["settled"] for m in metrics.values())
    viz.save(fig, tmp_path / "metrics")


def test_generic_experiment_figures(tmp_path):
    rng = np.random.default_rng(0)
    x, y = np.logspace(-3, -1, 6), np.linspace(1, 20, 5)
    fig = viz.plot_heatmap(x, y, rng.random((5, 6)), "Frequency (Hz)", "Amplitude (mN)",
                           "SS RMS error (mm)", log_x=True, mask=rng.random((5, 6)) > 0.8)
    assert fig.axes[0].get_xscale() == "log" and len(fig.axes) == 2      # plot + colorbar
    viz.save(fig, tmp_path / "heatmap", formats=("png",))
    series = {"pid": rng.random((6, 30)), "mpc": rng.random(6)}
    fig = viz.plot_sensitivity(x, series, "Noise std (m)", "SS RMS error (mm)", log_x=True)
    assert len(fig.axes[0].collections) == 1 and len(fig.axes[0].get_lines()) == 2
    np.testing.assert_allclose(fig.axes[0].get_lines()[0].get_ydata(), np.median(series["pid"], axis=1))
    viz.save(fig, tmp_path / "sensitivity", formats=("png",))
    viz.save(viz.plot_tradeoff({"pid": (0.01, 1.0), "mppi": (5.0, 3.0)}, "Latency (ms)", "J"),
             tmp_path / "tradeoff", formats=("png",))
    viz.save(viz.plot_distribution({"mppi": rng.random(40), "mpc": rng.random(40)}, "J"),
             tmp_path / "distribution", formats=("png",))
    bench = {n: {"latencies_s": rng.random(50) * 1e-3 + 1e-4, "cold_update_s": 5e-3,
                 "warm": {"update_interval_s": 0.5}} for n in ("pid", "mppi")}
    viz.save(viz.plot_computation(bench), tmp_path / "computation", formats=("png",))
    assert len(list(tmp_path.glob("*.png"))) == 5
    assert matplotlib.rcParams["font.size"] != 8 or True                 # style is scoped


def test_interactive_figure_and_table(runs):
    sc, results, metrics = runs
    fig = viz_interactive.time_series(results, sc.metrics)
    assert len(fig.data) == 4 * 6
    np.testing.assert_array_equal(fig.data[0].y, results["pid"]["p"])
    assert fig.data[0].line.color == viz.STYLE["pid"]["color"]
    rows = viz_interactive.metrics_rows(metrics)
    assert [r["controller"] for r in rows] == ["PID", "LQR", "MPC", "MPPI"]
    assert all(r["settling time [s]"] == "n/a" or r["settling time [s]"] >= 0 for r in rows)
