import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="Controller comparison")


@app.cell
def _():
    import dataclasses
    import functools
    import sys
    from pathlib import Path

    import marimo as mo

    _nb = mo.notebook_dir()
    ROOT = _nb.parent if _nb is not None else Path.cwd()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from cubesat_sim import load_scenario, result_metrics, simulate, viz_interactive
    return (ROOT, dataclasses, functools, load_scenario, mo, result_metrics, simulate,
            viz_interactive)


@app.cell
def _(mo):
    mo.md(r"""
    # Controller comparison: PID, LQR, MPC, MPPI

    Runs the four controllers on one scenario file with the fixed designs of its control
    file (the same objects `run_sim.py` and `experiments/nominal.py` use) and compares the
    standardized results. The sliders change the **true** plant and the disturbance only;
    the controllers keep their nominal design and are never told the disturbance.
    """)
    return


@app.cell
def _(ROOT, mo):
    _files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "config/scenarios").glob("*.yaml"))
    scenario_file = mo.ui.dropdown(_files, value="config/scenarios/nominal_matched.yaml",
                                   label="Scenario")
    names = mo.ui.multiselect(["pid", "lqr", "mpc", "mppi"], value=["pid", "lqr", "mpc", "mppi"],
                              label="Controllers")
    mass = mo.ui.slider(6.0, 16.0, step=0.5, value=11.0, show_value=True, label="True mass [kg]")
    force = mo.ui.slider(-50.0, 0.0, step=1.0, value=-10.0, show_value=True,
                         label="Constant external force [mN]")
    override = mo.ui.checkbox(False, label="Override true mass and constant force")
    seed = mo.ui.number(0, 10_000, value=0, label="MPPI seed")
    mo.vstack([mo.hstack([scenario_file, names, seed], justify="start", gap=2),
               mo.hstack([override, mass, force], justify="start", gap=2)])
    return force, mass, names, override, scenario_file, seed


@app.cell
def _(ROOT, dataclasses, functools, load_scenario, result_metrics, simulate):
    @functools.lru_cache(maxsize=64)
    def run_case(path, name, mass, force_mN, seed):
        """One closed-loop run. mass and force_mN are None for the scenario's own values."""
        from cubesat_sim import disturbances, make_plant
        scenario = load_scenario(ROOT / path)
        if mass is not None:
            true = scenario.true_plant
            scenario = dataclasses.replace(
                scenario,
                true_plant=make_plant(mass, float(true.F_max), float(true.effectiveness)),
                disturbance=disturbances.constant(force_mN * 1e-3))
        scenario = dataclasses.replace(scenario, seeds={**scenario.seeds, "controller": seed})
        result = simulate(scenario, scenario.controller(name))
        return scenario, result, result_metrics(result)
    return (run_case,)


@app.cell
def _(force, mass, mo, names, override, run_case, scenario_file, seed):
    mo.stop(not names.value, mo.callout("Select at least one controller.", kind="warn"))
    _mass, _force = (mass.value, force.value) if override.value else (None, None)
    _cases = {n: run_case(scenario_file.value, n, _mass, _force, seed.value if n == "mppi" else 0)
              for n in names.value}
    scenario = next(iter(_cases.values()))[0]
    results = {n: c[1] for n, c in _cases.items()}
    metrics = {n: c[2] for n, c in _cases.items()}
    return metrics, results, scenario


@app.cell
def _(metrics, mo, viz_interactive):
    mo.ui.table(viz_interactive.metrics_rows(metrics), selection=None, pagination=False)
    return


@app.cell
def _(results, scenario, viz_interactive):
    comparison_fig = viz_interactive.time_series(results, scenario.metrics)
    comparison_fig
    return (comparison_fig,)


@app.cell
def _(mo, results):
    mo.accordion({f"{n.upper()} design": mo.json(r.meta["controller"]["design"])
                  for n, r in results.items()})
    return


if __name__ == "__main__":
    app.run()
