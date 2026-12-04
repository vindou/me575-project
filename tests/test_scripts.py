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


@pytest.mark.parametrize("notebook", ["compare_controllers.py", "view_run.py"])
def test_notebooks_run_as_scripts(notebook):
    if notebook == "view_run.py" and not (ROOT / "results/nominal_matched/pid/run.npz").is_file():
        pytest.skip("needs results/nominal_matched (python experiments/nominal.py)")
    out = run(ROOT / "notebooks" / notebook)
    assert out.returncode == 0, out.stderr[-2000:]
