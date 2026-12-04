"""The common simulation result structure and its files.

SimResult.arrays : dict of numpy arrays (conventions in sim.py and ARRAYS below).
SimResult.meta   : JSON-serializable dict: scenario, controller design, nominal and true
                   plant, seeds, timing.

A result is saved as a folder with `run.npz` (the arrays) and `meta.json`.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# name: (where it is defined, unit, meaning)
ARRAYS = {
    "t": ("state sample", "s", "time t[k] = k dt, k = 0..N"),
    "p": ("state sample", "m", "true position"),
    "v": ("state sample", "m/s", "true velocity"),
    "p_ref": ("state sample", "m", "reference position"),
    "v_ref": ("state sample", "m/s", "reference velocity"),
    "u_cmd": ("interval", "N", "force requested by the controller over [t[k], t[k+1])"),
    "F_applied": ("interval", "N", "thrust applied by the plant"),
    "duty": ("interval", "-", "duty cycle D = clip(u_cmd / F_max, 0, 1) of the true plant"),
    "F_dist": ("interval", "N", "external disturbance force"),
    "p_meas": ("interval", "m", "position measurement the controller used"),
    "v_meas": ("interval", "m/s", "velocity measurement the controller used"),
    "sat_upper": ("interval", "bool", "u_cmd >= F_max of the true plant"),
    "sat_lower": ("interval", "bool", "u_cmd <= 0"),
    "update": ("interval", "bool", "the controller was evaluated at t[k]"),
    "t_update": ("controller update", "s", "controller evaluation times"),
}


@dataclass
class SimResult:
    arrays: dict
    meta: dict

    def __getitem__(self, name):
        return self.arrays[name]

    @property
    def diagnostics(self):
        """Controller-specific per-update diagnostics, without the "diag/" prefix."""
        return {k[5:]: v for k, v in self.arrays.items() if k.startswith("diag/")}

    def save(self, folder, diagnostics=True):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in self.arrays.items()
                  if diagnostics or not k.startswith("diag/")}
        np.savez_compressed(folder / "run.npz", **arrays)
        (folder / "meta.json").write_text(json.dumps(to_jsonable(self.meta), indent=2))
        return folder


def load_result(folder):
    folder = Path(folder)
    with np.load(folder / "run.npz") as data:
        arrays = {k: data[k] for k in data.files}
    return SimResult(arrays, json.loads((folder / "meta.json").read_text()))


def to_jsonable(obj):
    """Convert numpy / JAX scalars and arrays, tuples and non-finite floats for JSON.
    NaN and infinities become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, bool)) or obj is None:
        return obj
    if hasattr(obj, "tolist") and not isinstance(obj, (int, float)):
        return to_jsonable(np.asarray(obj).tolist())
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return str(obj)
