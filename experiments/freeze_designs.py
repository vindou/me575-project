"""Write the frozen control files of the integrated model from the search reports, and
record their hashes.

Usage:
    python experiments/freeze_designs.py            # write control files and the record
    python experiments/freeze_designs.py --check    # verify the files against the record

For each family (nominal, ensemble) the selected settings of every controller are read
from results/integrated/tuning/<family>/<controller>.json, or from the second-round report
results/integrated/tuning/<family>_r2/<controller>.json where a second round was run
(MPC and MPPI; docs/integrated_tuning.md) and its selection scored better on the same
validation and regulation sets, and stored in
config/integrated/control/<family>.yaml. config/integrated/control/frozen.json records the
SHA-256 of each control file and of each design's settings (canonical JSON), and the
search report each design came from. Experiments load the control files and never retune.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from tune_controllers import write_control_file  # noqa: E402

CONTROL = ROOT / "config" / "integrated" / "control"
TUNING = ROOT / "results" / "integrated" / "tuning"
FAMILIES = ("nominal", "ensemble")
NAMES = ("pid", "lqr", "mpc", "mppi")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def report_path(family, name):
    """The report a design is taken from. Where a second search round was run, the round
    whose selected design has the lower selection objective (validation + regulation, the
    same scenario sets and seeds in both rounds) provides the design."""
    paths = [p for p in (TUNING / family / f"{name}.json", TUNING / f"{family}_r2" / f"{name}.json")
             if p.is_file()]
    def score(path):
        selected = json.loads(path.read_text())["selected"]
        return float("inf") if selected is None else selected["selection_objective"]
    return min(paths, key=score)


def record():
    out = {"families": {}}
    for family in FAMILIES:
        path = CONTROL / f"{family}.yaml"
        controllers = yaml.safe_load(path.read_text())["controllers"]
        out["families"][family] = {
            "file": path.relative_to(ROOT).as_posix(),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "designs": {name: {"settings_sha256": digest(controllers[name]),
                               "report": report_path(family, name).relative_to(ROOT).as_posix()}
                        for name in NAMES if name in controllers}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frozen = CONTROL / "frozen.json"
    if args.check:
        stored = json.loads(frozen.read_text())
        current = record()
        ok = stored["families"] == current["families"]
        for family in FAMILIES:
            for name, d in current["families"][family]["designs"].items():
                report = json.loads((ROOT / d["report"]).read_text())
                same = digest(report["selected"]["settings"]) == d["settings_sha256"]
                ok = ok and same
                print(f"{family}/{name}: {d['settings_sha256'][:16]} "
                      f"{'matches its search report' if same else 'DIFFERS from its report'}")
        print("frozen designs verified" if ok else "MISMATCH")
        sys.exit(0 if ok else 1)
    for family in FAMILIES:
        selected = {}
        for name in NAMES:
            report = json.loads(report_path(family, name).read_text())
            if report["selected"] is None:
                raise SystemExit(f"{family}/{name}: the search selected no design")
            selected[name] = report["selected"]["settings"]
        write_control_file(CONTROL / f"{family}.yaml",
                           f"config/integrated/tuning/{family}.yaml", selected,
                           script="experiments/tune_ensemble.py",
                           records=f"results/integrated/tuning/{family}/",
                           method="docs/integrated_tuning.md")
    frozen.write_text(json.dumps(record(), indent=1) + "\n")
    print(json.dumps(record(), indent=1))


if __name__ == "__main__":
    main()
