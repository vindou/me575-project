import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="Saved runs")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    _nb = mo.notebook_dir()
    ROOT = _nb.parent if _nb is not None else Path.cwd()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from cubesat_sim import load_result, result_metrics, viz_interactive
    return Path, ROOT, load_result, mo, result_metrics, viz_interactive


@app.cell
def _(mo):
    mo.md(r"""
    # Saved runs

    Shows results written by `run_sim.py` and `experiments/nominal.py`: every folder below
    the path that holds a `run.npz` and a `meta.json`.
    """)
    return


@app.cell
def _(mo):
    folder = mo.ui.text(value="results/nominal_matched", label="Folder", full_width=True)
    folder
    return (folder,)


@app.cell
def _(Path, ROOT, folder, mo):
    _p = Path(folder.value).expanduser()
    base = _p.resolve() if _p.is_absolute() or _p.exists() else (ROOT / _p).resolve()
    _found = sorted(p.parent for p in base.rglob("run.npz")
                    if (p.parent / "meta.json").is_file()) if base.is_dir() else []
    mo.stop(not _found, mo.callout(
        f"No saved run under `{base}`. Run `python experiments/nominal.py` first, or change "
        "the folder.", kind="warn"))
    run_folders = {str(p.relative_to(base)) if p != base else p.name: p for p in _found}
    return (run_folders,)


@app.cell
def _(mo, run_folders):
    selected = mo.ui.multiselect(list(run_folders), value=list(run_folders)[:6], label="Runs")
    selected
    return (selected,)


@app.cell
def _(load_result, mo, result_metrics, run_folders, selected):
    mo.stop(not selected.value, mo.callout("Select at least one run.", kind="warn"))
    results = {n: load_result(run_folders[n]) for n in selected.value}
    metrics = {n: result_metrics(r) for n, r in results.items()}
    return metrics, results


@app.cell
def _(metrics, mo, viz_interactive):
    mo.ui.table(viz_interactive.metrics_rows(metrics), selection=None, pagination=False)
    return


@app.cell
def _(results, viz_interactive):
    _first = next(iter(results.values()))
    runs_fig = viz_interactive.time_series(results, _first.meta.get("metrics_settings"))
    runs_fig
    return (runs_fig,)


@app.cell
def _(mo, results):
    mo.accordion({name: mo.json(r.meta) for name, r in results.items()})
    return


if __name__ == "__main__":
    app.run()
