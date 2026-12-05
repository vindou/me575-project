"""External loads on the true plant: a force in the inertial frame and a torque in the
body frame.

    force, torque = wrench(t, true_state, key)

Every load is a scalar signal from cubesat_sim.disturbances (constant, step, pulse,
piecewise, sinusoid, multisine, gaussian_noise, correlated_noise) multiplied by a fixed
direction:

    disturbance:
      components:            # along the positioning axis a (same format as the 1D model)
        - {type: constant, force_N: -0.01}
      force:                 # any inertial direction
        - {type: constant, force_N: 0.001, direction: [1, 0, 0]}
      torque:                # body frame, N m
        - {type: constant, torque_Nm: 1.0e-6, axis: [1, 0, 0]}
        - {type: sinusoid, amplitude_Nm: 1.0e-6, frequency_hz: 0.01, axis: [0, 1, 0]}

`components` is kept so that scenario files, experiment factor paths
(disturbance.components.0.force_N) and ensembles written for the 1D model address the
axial force in the same way. Torque components use the keys torque_Nm, amplitude_Nm,
amplitudes_Nm and std_Nm in place of the *_N keys.

Controllers never receive these objects. Stochastic components draw from the simulator's
disturbance stream: the axial components use the stream exactly as the 1D model does,
the other forces and the torques use separate sub-streams.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import disturbances as dist

TORQUE_KEYS = {"torque_Nm": "force_N", "amplitude_Nm": "amplitude_N",
               "amplitudes_Nm": "amplitudes_N", "std_Nm": "std_N"}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Wrench:
    axis: jax.Array            # (3,) positioning axis, inertial
    axial: object              # scalar signal along `axis` (a disturbances model)
    forces: tuple              # scalar signals
    force_dirs: jax.Array      # (n, 3) inertial unit vectors
    torques: tuple             # scalar signals
    torque_dirs: jax.Array     # (m, 3) body unit vectors

    def __call__(self, t, x, key):
        force = self.axis * self.axial(t, x, key)
        for i, signal in enumerate(self.forces):
            force = force + self.force_dirs[i] * signal(t, x, jax.random.fold_in(key, 100 + i))
        torque = jnp.zeros(3, dtype=x.dtype)
        for i, signal in enumerate(self.torques):
            torque = torque + self.torque_dirs[i] * signal(t, x, jax.random.fold_in(key, 200 + i))
        return force, torque


def _unit(value, where):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-12:
        raise ValueError(f"{where} must be a nonzero 3-vector")
    return v / np.linalg.norm(v)


def _directed(specs, key, where, rename=None):
    signals, directions = [], []
    for i, spec in enumerate(specs or []):
        here = f"{where}.{i}"
        if not isinstance(spec, dict):
            raise ValueError(f"{here} must be a mapping")
        spec = dict(spec)
        directions.append(_unit(spec.pop(key, [1.0, 0.0, 0.0]), f"{here}.{key}"))
        if rename:
            wrong = set(spec) & set(rename.values())
            if wrong:
                raise ValueError(f"{here}: use the N m keys ({', '.join(rename)}), not "
                                 f"{', '.join(sorted(wrong))}")
            spec = {rename.get(k, k): v for k, v in spec.items()}
        signals.append(dist.component_from_config(spec, here))
    return tuple(signals), jnp.asarray(np.array(directions, dtype=float).reshape(-1, 3))


def from_config(section, axis):
    """Build the Wrench of a scenario from its `disturbance` section and the positioning
    axis. A missing section gives no load."""
    section = section or {}
    if not isinstance(section, dict):
        raise ValueError("disturbance must be a mapping")
    extra = set(section) - {"components", "force", "torque"}
    if extra:
        raise ValueError(f"disturbance has unknown keys: {', '.join(sorted(extra))}")
    axial = dist.from_config({"components": section.get("components") or []})
    forces, force_dirs = _directed(section.get("force"), "direction", "disturbance.force")
    torques, torque_dirs = _directed(section.get("torque"), "axis", "disturbance.torque",
                                     TORQUE_KEYS)
    return Wrench(jnp.asarray(_unit(axis, "reference.axis")), axial, forces, force_dirs,
                  torques, torque_dirs)
