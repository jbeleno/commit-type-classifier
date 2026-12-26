import pytest

from commit_type.model import Model, default_model


@pytest.fixture(scope="session")
def model() -> Model:
    """The model published in the repository."""
    return default_model()
