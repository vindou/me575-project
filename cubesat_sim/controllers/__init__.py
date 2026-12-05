"""Controllers for the 1D thruster plant and the factory that builds them.

    controller = build_controller(name, nominal_model, reference, controller_config, seed=0)
    state = controller.init_state
    u_cmd, state = controller(t, measured_state, state)

To add a controller: write a module with `build(nominal, reference, *, update_interval_s,
seed=0, **settings) -> Controller` (see base.py for the interface) and add it to
CONTROLLERS. Nothing in the simulator, the metrics or the experiments needs to change.
"""
from . import lqr, mpc, mppi, pid
from .base import Controller, Reference, hold_steps, stream_key

CONTROLLERS = {
    "pid": pid.build,
    "lqr": lqr.build,
    "mpc": mpc.build,
    "mppi": mppi.build,
}


def build_controller(name, nominal_model, reference, controller_config, seed=0):
    """Build a registered controller.

    name              : key of CONTROLLERS.
    nominal_model     : PlantParams the controller is designed for (not the true plant).
    reference         : Reference(position, velocity), or a (position, velocity) pair.
    controller_config : mapping of the controller's settings; must hold update_interval_s.
    seed              : seed of the controller's own random stream (used by MPPI).
    """
    from ..integrated.plant import SpacecraftParams
    registry = CONTROLLERS
    if isinstance(nominal_model, SpacecraftParams):      # integrated model
        from ..integrated.controllers import CONTROLLERS as registry
    elif not isinstance(reference, Reference):
        reference = Reference(*reference)
    if name not in registry:
        raise ValueError(f"unknown controller {name!r}; choose from {', '.join(registry)}")
    config = dict(controller_config or {})
    if "update_interval_s" not in config:
        raise ValueError(f"{name}: update_interval_s is missing")
    try:
        return registry[name](nominal_model, reference, seed=seed, **config)
    except TypeError as exc:
        raise ValueError(f"{name}: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


__all__ = ["CONTROLLERS", "Controller", "Reference", "build_controller", "hold_steps",
           "stream_key"]
