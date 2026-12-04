"""1D CubeSat translational position control: plant, controllers, simulation, analysis (JAX)."""
import jax

# Double precision: the analytical checks and millimetre-level steady-state errors need it.
jax.config.update("jax_enable_x64", True)

from .config import Scenario, load_scenario  # noqa: E402
from .controllers import Reference, build_controller  # noqa: E402
from .metrics import compute_metrics, result_metrics  # noqa: E402
from .results import SimResult, load_result  # noqa: E402
from .sim import rollout, simulate  # noqa: E402
from .thruster1d import PlantParams, make_plant  # noqa: E402

__all__ = ["PlantParams", "Reference", "Scenario", "SimResult", "build_controller",
           "compute_metrics", "load_result", "load_scenario", "make_plant", "result_metrics",
           "rollout", "simulate"]
