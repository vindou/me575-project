import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="Experiment datasets")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    _nb = mo.notebook_dir()
    ROOT = _nb.parent if _nb is not None else Path.cwd()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from cubesat_sim import stats, viz_interactive
    from cubesat_sim.runner import load_dataset
    return ROOT, load_dataset, mo, stats, viz_interactive


@app.cell
def _(mo):
    mo.md(r"""
    # Experiment datasets

    Reads a dataset written by `experiments/run_experiment.py` (`runs.csv` and the files
    next to it). Nothing is simulated here. Definitions of the columns:
    `docs/experiment_metrics.md`.
    """)
    return


@app.cell
def _(ROOT, mo):
    _base = ROOT / "results" / "experiments"
    _found = sorted(p.parent.name for p in _base.glob("*/runs.csv")) if _base.is_dir() else []
    mo.stop(not _found, mo.callout(
        "No dataset under `results/experiments`. Run for example "
        "`python experiments/run_experiment.py config/experiments/08_mass_uncertainty.yaml "
        "--reduced` first.", kind="warn"))
    dataset_name = mo.ui.dropdown(_found, value=_found[0], label="Dataset")
    dataset_name
    return (dataset_name,)


@app.cell
def _(ROOT, dataset_name, load_dataset, mo):
    data = load_dataset(ROOT / "results" / "experiments" / dataset_name.value)
    _counts = data["provenance"]["counts"]
    mo.md(f"""
    **{data['spec']['name']}** — {data['spec'].get('description', '').strip()}

    {_counts['conditions']} conditions, {_counts['runs']} runs, {_counts['failed']} failed,
    commit `{(data['provenance'].get('git_commit') or '')[:7]}`
    """)
    return (data,)


@app.cell
def _(data, mo):
    _rows = data["rows"]
    _numeric = sorted({k for row in _rows for k, v in row.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool)
                       and not k.startswith("x_")})
    _factors = sorted({k for row in _rows for k in row if k.startswith("x_")}) or ["condition"]
    _default = "iae_m_s" if "iae_m_s" in _numeric else _numeric[0]
    x_column = mo.ui.dropdown(_factors, value=_factors[0], label="Horizontal axis")
    y_column = mo.ui.dropdown(_numeric, value=_default, label="Metric")
    log_x = mo.ui.checkbox(label="log x")
    log_y = mo.ui.checkbox(label="log y")
    mo.hstack([x_column, y_column, log_x, log_y], justify="start")
    return log_x, log_y, x_column, y_column


@app.cell
def _(data, log_x, log_y, viz_interactive, x_column, y_column):
    viz_interactive.experiment_curves(data["rows"], x_column.value, y_column.value,
                                      log_x=log_x.value, log_y=log_y.value)
    return


@app.cell
def _(data, mo, stats, x_column, y_column):
    _table = stats.summarize(data["rows"], ["controller", "family", x_column.value],
                             [y_column.value])
    _keep = ("controller", "family", x_column.value, "n_runs", "n_failed", "settled__rate",
             *[f"{y_column.value}__{s}" for s in ("n", "mean", "ci_low", "ci_high", "q05",
                                                  "q50", "q95", "max")])
    mo.ui.table([{k: (round(v, 6) if isinstance(v, float) else v)
                  for k, v in row.items() if k in _keep} for row in _table],
                label="Statistics per controller, family and level", page_size=20)
    return


@app.cell
def _(data, mo):
    _failed = [{k: row[k] for k in ("run_id", "status", "finite", "constraints_ok")}
               for row in data["rows"] if row["failed"]]
    mo.ui.table(_failed, label="Failed runs") if _failed else mo.md("No failed runs.")
    return


if __name__ == "__main__":
    app.run()
