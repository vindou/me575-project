import pytest

import cubesat_sim  # noqa: F401  (turns on float64 before any test builds arrays)
from cubesat_sim import load_scenario
from helpers import make_scenario


@pytest.fixture(scope="session")
def nominal():
    """The tuned nominal scenario (matched rates) from the config files."""
    return load_scenario("config/scenarios/nominal_matched.yaml")


@pytest.fixture(scope="session")
def scenario():
    """A short scenario with small test controller settings."""
    return make_scenario()
