"""The command-line runner, the experiment scripts and the notebooks (slow)."""
import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from cubesat_sim import load_result
from cubesat_sim.config import ROOT

pytestmark = pytest.mark.slow


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True,
                          cwd=ROOT)


@pytest.mark.parametrize("name", ["pid", "lqr", "mpc", "mppi"])
def test_run_sim(tmp_path, name):
    out = run(ROOT / "run_sim.py", "config/scenarios/nominal_matched.yaml", "--controller", name,
              "--output", tmp_path / name)
    assert out.returncode == 0, out.stderr
    for label in ("Final position error", "Overshoot", "Settling time", "Thrust impulse"):
        assert label in out.stdout
    result = load_result(tmp_path / name)
    assert result.meta["controller"]["name"] == name and result["p"].shape == (6001,)
    metrics = json.loads((tmp_path / name / "metrics.json").read_text())
    assert metrics["finite"] and metrics["constraints_ok"]


def test_run_sim_rejects_bad_input(tmp_path):
    out = run(ROOT / "run_sim.py", "--controller", "pd")
    assert out.returncode != 0 and "invalid choice" in out.stderr
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "x"}))
    out = run(ROOT / "run_sim.py", bad)
    assert out.returncode != 0 and "nominal_plant is missing" in out.stderr


def test_tuning_script_without_writing(tmp_path):
    config = yaml.safe_load((ROOT / "config/tuning/matched.yaml").read_text())
    config["name"] = "pytest_tmp"
    config["search"] = {"pid": {**config["search"]["pid"], "stages": [{"samples": 5}]}}
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config))
    before = (ROOT / "config/control/matched.yaml").read_text()
    out = run(ROOT / "experiments/tune_controllers.py", path, "--no-write")
    record = ROOT / "results/tuning/pytest_tmp/pid.json"
    try:
        assert out.returncode == 0, out.stderr
        report = json.loads(record.read_text())
        assert report["evaluations"] == 11 and report["selected"] is not None
        assert (ROOT / "config/control/matched.yaml").read_text() == before
    finally:
        record.unlink(missing_ok=True)
        record.parent.rmdir()


@pytest.mark.parametrize("notebook", ["compare_controllers.py", "view_run.py",
                                      "explore_experiment.py"])
def test_notebooks_run_as_scripts(notebook):
    if notebook == "view_run.py" and not (ROOT / "results/nominal_matched/pid/run.npz").is_file():
        pytest.skip("needs results/nominal_matched (python experiments/nominal.py)")
    if notebook == "explore_experiment.py" and not list(
            (ROOT / "results/experiments").glob("*/runs.csv")):
        pytest.skip("needs a dataset under results/experiments")
    out = run(ROOT / "notebooks" / notebook)
    assert out.returncode == 0, out.stderr[-2000:]


def test_experiment_scripts_end_to_end(tmp_path):
    """A reduced template through the command line: all four controllers, both families,
    worker processes, dataset, figures; then resumed and re-plotted without simulating."""
    spec = "config/experiments/08_mass_uncertainty.yaml"
    out = run(ROOT / "experiments/run_experiment.py", spec, "--dry-run")
    assert out.returncode == 0 and "9 conditions, 108 runs" in out.stdout
    assert not (ROOT / "results/experiments/08_mass_uncertainty").exists()
    folder = tmp_path / "mass"
    out = run(ROOT / "experiments/run_experiment.py", spec, "--reduced", "--workers", 2,
              "--output", folder)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "3 conditions, 24 runs, 24 simulated, 0 failed" in out.stdout
    provenance = json.loads((folder / "provenance.json").read_text())
    assert provenance["counts"]["runs"] == 24 and provenance["workers"] == 2
    figures = sorted(p.name for p in (folder / "figures").glob("*.pdf"))
    assert "sensitivity_iae_m_s_mass.pdf" in figures and len(figures) == 5
    again = run(ROOT / "experiments/run_experiment.py", spec, "--reduced", "--output", folder,
                "--no-figures")
    assert again.returncode == 0 and "0 simulated" in again.stdout
    plots = run(ROOT / "experiments/plot_experiment.py", folder, "--formats", "svg")
    assert plots.returncode == 0 and len(list((folder / "figures").glob("*.svg"))) == 5


def test_experiment_script_reports_an_invalid_specification(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({
        "name": "bad", "base": "config/scenarios/nominal_matched.yaml", "controllers": ["pid"],
        "families": {"nominal": "config/control/matched.yaml"},
        "factors": {"m": {"path": "nominal_plant.mass_kg", "values": [10.0]}}}))
    out = run(ROOT / "experiments/run_experiment.py", bad, "--dry-run")
    assert out.returncode != 0 and "never varied" in out.stderr
