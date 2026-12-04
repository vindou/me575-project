"""Disturbance and measurement models: magnitude, timing, composition, statistics,
reproducibility, time indexing (plant step, controller rate) and stream independence."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cubesat_sim import disturbances, measurements, noise, simulate
from cubesat_sim.controllers import build_controller
from cubesat_sim.metrics import result_metrics
from helpers import CONTROLLERS, constant_controller, make_scenario

X = jnp.zeros(2)
KEY = jax.random.key(11)


def force(model, times, key=KEY):
    return np.asarray(jax.vmap(lambda t: model(t, X, key))(jnp.asarray(times, dtype=float)))


def measure(model, times, key=KEY, x=X):
    return np.asarray(jax.vmap(lambda t: model(t, x, model.init_state, key)[0])(
        jnp.asarray(times, dtype=float)))


def autocorrelation(x, lag):
    x = x - np.mean(x)
    return float(np.mean(x[:-lag] * x[lag:]) / np.mean(x * x))


# --- deterministic disturbances ---------------------------------------------------------

def test_sinusoid_magnitude_frequency_and_phase():
    t = np.linspace(0.0, 100.0, 4001)
    model = disturbances.from_config({"components": [
        {"type": "sinusoid", "amplitude_N": 0.003, "frequency_hz": 0.05, "phase_rad": 0.7}]})
    np.testing.assert_allclose(force(model, t), 0.003 * np.sin(2 * np.pi * 0.05 * t + 0.7),
                               atol=1e-15)


def test_primary_periodic_disturbance_is_a_constant_plus_a_sinusoid():
    t = np.linspace(0.0, 60.0, 601)
    model = disturbances.from_config({"components": [
        {"type": "constant", "force_N": -0.01},
        {"type": "sinusoid", "amplitude_N": 0.002, "frequency_hz": 0.1}]})
    np.testing.assert_allclose(force(model, t), -0.01 + 0.002 * np.sin(2 * np.pi * 0.1 * t),
                               atol=1e-15)


def test_activation_window_uses_absolute_time_for_the_phase():
    t = np.arange(0.0, 100.0, 0.25)
    model = disturbances.sinusoid(0.004, 0.02, phase_rad=0.3, t_start_s=30.0, duration_s=40.0)
    expected = np.where((t >= 30.0) & (t < 70.0),
                        0.004 * np.sin(2 * np.pi * 0.02 * t + 0.3), 0.0)
    np.testing.assert_allclose(force(model, t), expected, atol=1e-15)


def test_multisine_is_the_sum_of_its_sinusoids():
    t = np.linspace(0.0, 50.0, 501)
    amplitudes, frequencies, phases = [0.001, 0.002, 0.0005], [0.01, 0.07, 0.3], [0.0, 1.0, 2.0]
    model = disturbances.from_config({"components": [
        {"type": "multisine", "amplitudes_N": amplitudes, "frequencies_hz": frequencies,
         "phases_rad": phases}]})
    expected = sum(a * np.sin(2 * np.pi * f * t + p)
                   for a, f, p in zip(amplitudes, frequencies, phases))
    np.testing.assert_allclose(force(model, t), expected, atol=1e-15)


def test_step_and_pulse_timing_in_a_simulation():
    """The recorded force history changes at exactly the configured plant intervals."""
    scenario = make_scenario(disturbance={"components": [
        {"type": "constant", "force_N": -0.01},
        {"type": "pulse", "force_N": 0.004, "t_start_s": 5.0, "duration_s": 2.5},
        {"type": "step", "force_N": -0.002, "t_start_s": 12.0}]})
    result = simulate(scenario, constant_controller(0.0))
    t = result["t"][:-1]
    expected = -0.01 + 0.004 * ((t >= 5.0 - 1e-9) & (t < 7.5 - 1e-9)) - 0.002 * (t >= 12.0 - 1e-9)
    np.testing.assert_allclose(result["F_dist"], expected, atol=1e-15)


def test_composition_adds_components():
    t = np.arange(0.0, 40.0, 0.5)
    parts = [{"type": "constant", "force_N": -0.01},
             {"type": "sinusoid", "amplitude_N": 0.002, "frequency_hz": 0.05},
             {"type": "pulse", "force_N": 0.01, "t_start_s": 10.0, "duration_s": 5.0},
             {"type": "gaussian_noise", "std_N": 0.001, "interval_s": 0.5}]
    total = force(disturbances.from_config({"components": parts}), t)
    separate = sum(force(disturbances.Sum((disturbances.none(),) * i
                                          + (disturbances.component_from_config(p),)), t)
                   for i, p in enumerate(parts))
    np.testing.assert_allclose(total, separate, atol=1e-15)


@pytest.mark.parametrize("bad", [
    {"type": "sinusoid", "amplitude_N": 0.001},                       # no frequency
    {"type": "gaussian_noise", "std_N": 0.001},                       # no interval
    {"type": "correlated_noise", "std_N": 0.001, "interval_s": 0.5},  # no correlation time
    {"type": "pulse", "force_N": 0.001, "t_start_s": 1.0, "duration_s": 0.0},
    {"type": "sinusoid", "amplitude_N": 0.001, "frequency_hz": 0.1, "period_s": 3.0},
    {"type": "wind"},
])
def test_invalid_disturbance_components_are_rejected(bad):
    with pytest.raises(ValueError):
        disturbances.from_config({"components": [bad]})


# --- stochastic disturbances ------------------------------------------------------------

def test_white_force_statistics_and_hold():
    model = disturbances.gaussian_noise(0.002, 0.5)
    samples = force(model, 0.5 * np.arange(20000))
    assert abs(np.mean(samples)) < 4 * 0.002 / np.sqrt(20000)
    assert np.std(samples) == pytest.approx(0.002, rel=0.03)
    assert abs(autocorrelation(samples, 1)) < 0.03
    assert abs(autocorrelation(samples, 5)) < 0.03
    held = force(model, [3.0, 3.1, 3.25, 3.49, 3.5])
    assert held[0] == held[1] == held[2] == held[3] != held[4]


def test_correlated_force_has_the_requested_variance_and_correlation_time():
    std, tau, interval = 0.002, 4.0, 0.5
    model = disturbances.correlated_noise(std, tau, interval)
    samples = force(model, interval * np.arange(40000))
    assert abs(np.mean(samples)) < 0.15 * std
    assert np.std(samples) == pytest.approx(std, rel=0.06)
    for lag in (1, 4, 8, 16):
        assert autocorrelation(samples, lag) == pytest.approx(np.exp(-lag * interval / tau),
                                                              abs=0.05)


def test_stochastic_force_respects_its_activation_window():
    model = disturbances.gaussian_noise(0.002, 0.5, t_start_s=20.0, duration_s=10.0)
    t = 0.5 * np.arange(100)
    samples = force(model, t)
    inside = (t >= 20.0) & (t < 30.0)
    assert np.all(samples[~inside] == 0.0) and np.all(samples[inside] != 0.0)


def test_stochastic_force_is_reproducible_and_seeded():
    model = disturbances.correlated_noise(0.002, 4.0, 0.5)
    t = 0.5 * np.arange(200)
    np.testing.assert_array_equal(force(model, t), force(model, t))
    assert not np.allclose(force(model, t), force(model, t, jax.random.key(12)))


def test_components_of_a_sum_use_independent_streams():
    a = disturbances.gaussian_noise(1.0, 0.5)
    t = 0.5 * np.arange(5000)
    first = force(disturbances.Sum((a, disturbances.none())), t)
    second = force(disturbances.Sum((disturbances.none(), a)), t)
    assert abs(np.corrcoef(first, second)[0, 1]) < 0.05


def test_force_history_does_not_depend_on_the_plant_step():
    """The same stochastic force is seen with a plant step of 50 ms and of 25 ms."""
    parts = {"components": [{"type": "constant", "force_N": -0.01},
                            {"type": "correlated_noise", "std_N": 0.002,
                             "correlation_time_s": 3.0, "interval_s": 0.5}]}
    coarse = simulate(make_scenario(disturbance=parts), constant_controller(0.0, 0.5))
    fine = simulate(make_scenario(disturbance=parts,
                                  simulation={"dt_s": 0.025, "duration_s": 20.0}),
                    constant_controller(0.0, 0.5))
    np.testing.assert_allclose(fine["F_dist"][::2], coarse["F_dist"], atol=1e-15)
    assert np.unique(coarse["F_dist"]).size == 40              # one value per 0.5 s


def test_time_index_is_robust_to_rounding():
    assert int(noise.time_index(0.3, 0.1)) == 3                # 0.3 / 0.1 = 2.9999999999999996
    assert int(noise.time_index(0.299, 0.1)) == 2
    assert int(noise.time_index(7 * 0.05, 0.05)) == 7


def test_correlation_time_far_above_the_interval_is_rejected():
    with pytest.raises(ValueError, match="too large"):
        disturbances.correlated_noise(0.001, 1000.0, 0.5)


# --- loss of actuator authority ---------------------------------------------------------

def test_intervals_without_braking_authority_are_identified():
    """-10 mN + 12 mN sin(2 pi f t) is nonnegative while sin >= 10/12."""
    f, A = 0.05, 0.012
    scenario = make_scenario(simulation={"dt_s": 0.05, "duration_s": 100.0},
                             disturbance={"components": [
                                 {"type": "constant", "force_N": -0.01},
                                 {"type": "sinusoid", "amplitude_N": A, "frequency_hz": f}]})
    metrics = result_metrics(simulate(scenario, constant_controller(0.0)))
    per_period = (np.pi - 2 * np.arcsin(0.01 / A)) / (2 * np.pi * f)
    assert metrics["time_no_braking_s"] == pytest.approx(5 * per_period, abs=5 * 0.1)
    assert metrics["time_no_forward_s"] == 0.0


def test_intervals_without_forward_authority_are_identified():
    scenario = make_scenario(disturbance={"components": [
        {"type": "constant", "force_N": -0.01},
        {"type": "pulse", "force_N": -0.095, "t_start_s": 4.0, "duration_s": 6.0}]})
    metrics = result_metrics(simulate(scenario, constant_controller(0.1)))
    assert metrics["time_no_forward_s"] == pytest.approx(6.0)      # -105 mN <= -F_max
    assert metrics["time_no_braking_s"] == 0.0


# --- measurement models -----------------------------------------------------------------

def test_measurement_noise_distribution():
    model = measurements.gaussian_noise(0.004, 0.0005, position_bias_m=0.01,
                                        velocity_bias_m_s=-0.002, correlation=0.6)
    x = jnp.array([2.0, -0.3])
    y = measure(model, 0.5 * np.arange(20000), x=x) - np.asarray(x)
    np.testing.assert_allclose(np.mean(y, axis=0), [0.01, -0.002],
                               atol=4 * 0.004 / np.sqrt(20000))
    np.testing.assert_allclose(np.std(y, axis=0), [0.004, 0.0005], rtol=0.03)
    assert np.corrcoef(y.T)[0, 1] == pytest.approx(0.6, abs=0.03)
    assert abs(autocorrelation(y[:, 0], 1)) < 0.03


def test_temporally_correlated_measurement_noise():
    model = measurements.gaussian_noise(0.004, 0.0005, correlation_time_s=5.0, interval_s=0.5)
    y = measure(model, 0.5 * np.arange(40000))
    np.testing.assert_allclose(np.std(y, axis=0), [0.004, 0.0005], rtol=0.07)
    for lag in (1, 5, 10):
        assert autocorrelation(y[:, 0], lag) == pytest.approx(np.exp(-lag * 0.5 / 5.0),
                                                              abs=0.05)
    held = measure(model, [10.0, 10.2, 10.49, 10.5])[:, 0]
    assert held[0] == held[1] == held[2] != held[3]


def test_percent_levels_use_a_fixed_stated_scale():
    model = measurements.from_config({
        "type": "gaussian_noise", "position_std_percent": 0.5, "position_scale_m": 2.0,
        "velocity_std_percent": 1.25, "velocity_scale_m_s": 0.04})
    np.testing.assert_allclose(np.asarray(model.std), [0.01, 0.0005])
    far = measure(model, [1.0], x=jnp.array([100.0, 5.0]))[0] - np.array([100.0, 5.0])
    near = measure(model, [1.0])[0]
    np.testing.assert_allclose(far, near, atol=1e-12)          # not relative to the state
    with pytest.raises(ValueError, match="position_scale_m"):
        measurements.from_config({"type": "gaussian_noise", "position_std_percent": 0.5})
    with pytest.raises(ValueError, match="not both"):
        measurements.from_config({"type": "gaussian_noise", "position_std_percent": 0.5,
                                  "position_scale_m": 1.0, "position_std_m": 0.001})


def test_zero_noise_is_the_identity_up_to_rounding():
    model = measurements.gaussian_noise(0.0, 0.0)
    x = jnp.array([0.37, -0.02])
    np.testing.assert_allclose(measure(model, [0.0, 3.5], x=x), np.tile(np.asarray(x), (2, 1)),
                               rtol=0, atol=1e-15)


def test_measurement_noise_is_reproducible_and_seeded():
    model = measurements.gaussian_noise(0.004, 0.0005)
    t = 0.5 * np.arange(100)
    np.testing.assert_array_equal(measure(model, t), measure(model, t))
    assert not np.allclose(measure(model, t), measure(model, t, jax.random.key(3)))


NOISY = {"type": "gaussian_noise", "position_std_m": 0.003, "velocity_std_m_s": 0.0003}


def position_noise(result):
    """Measurement error at the controller update instants."""
    updates = np.flatnonzero(result["update"])
    return result["t"][updates], result["p_meas"][updates] - result["p"][updates]


@pytest.mark.parametrize("measurement", [
    NOISY, {**NOISY, "correlation_time_s": 2.0, "interval_s": 0.5}])
def test_controllers_at_different_rates_share_the_noise(measurement):
    """A controller updated every 0.5 s and one updated every 0.25 s receive the same
    perturbation at the instants they have in common."""
    scenario = make_scenario(measurement=measurement)
    slow = simulate(scenario, build_controller("pid", scenario.nominal_plant,
                                               scenario.reference, CONTROLLERS["pid"]))
    fast = simulate(scenario, build_controller(
        "pid", scenario.nominal_plant, scenario.reference,
        {**CONTROLLERS["pid"], "update_interval_s": 0.25}))
    t_slow, n_slow = position_noise(slow)
    t_fast, n_fast = position_noise(fast)
    np.testing.assert_allclose(t_fast[::2], t_slow)
    np.testing.assert_allclose(n_fast[::2], n_slow, atol=1e-12)
    assert np.std(n_slow) > 1e-3


def test_common_random_numbers_across_controllers():
    """Different controllers on one scenario see the same noise and the same force."""
    scenario = make_scenario(measurement=NOISY, disturbance={"components": [
        {"type": "constant", "force_N": -0.01},
        {"type": "gaussian_noise", "std_N": 0.002, "interval_s": 0.5}]})
    runs = [simulate(scenario, build_controller(name, scenario.nominal_plant,
                                                scenario.reference, CONTROLLERS[name]))
            for name in ("pid", "lqr", "mppi")]
    for other in runs[1:]:
        np.testing.assert_allclose(position_noise(other)[1], position_noise(runs[0])[1],
                                   atol=1e-12)
        np.testing.assert_array_equal(other["F_dist"], runs[0]["F_dist"])
    assert not np.allclose(runs[0]["p"], runs[1]["p"])


def test_random_streams_are_independent():
    """Changing the seed of one stream changes that stream only."""
    parts = {"components": [{"type": "constant", "force_N": -0.01},
                            {"type": "gaussian_noise", "std_N": 0.002, "interval_s": 0.5}]}

    def run(**seeds):
        scenario = make_scenario(measurement=NOISY, disturbance=parts,
                                 seeds={"controller": 0, "measurement": 1, "disturbance": 2,
                                        **seeds})
        controller = build_controller("mppi", scenario.nominal_plant, scenario.reference,
                                      CONTROLLERS["mppi"], seed=scenario.seeds["controller"])
        return simulate(scenario, controller)

    base = run()
    other_measurement, other_force, other_controller = run(measurement=5), run(disturbance=5), \
        run(controller=5)
    np.testing.assert_array_equal(other_measurement["F_dist"], base["F_dist"])
    assert not np.allclose(position_noise(other_measurement)[1], position_noise(base)[1])
    np.testing.assert_allclose(position_noise(other_force)[1], position_noise(base)[1],
                               atol=1e-12)
    assert not np.allclose(other_force["F_dist"], base["F_dist"])
    np.testing.assert_array_equal(other_controller["F_dist"], base["F_dist"])
    np.testing.assert_allclose(position_noise(other_controller)[1], position_noise(base)[1],
                               atol=1e-12)
    assert not np.allclose(other_controller["u_cmd"], base["u_cmd"])
    # and the two environment streams are not copies of each other
    same_seed = run(measurement=2, disturbance=2)
    noise_p = position_noise(same_seed)[1]
    force_d = same_seed["F_dist"][np.flatnonzero(same_seed["update"])] + 0.01
    assert abs(np.corrcoef(noise_p, force_d)[0, 1]) < 0.5
