"""Unit tests for custom exceptions."""

from gate_learner.error import (
    FeatureNotEnabledError,
    GateLearnerError,
    InvalidArchitectureError,
    PlottingError,
)


def test_exception_hierarchy() -> None:
    """Verify that all custom exceptions inherit from GateLearnerError."""
    assert issubclass(InvalidArchitectureError, GateLearnerError)
    assert issubclass(PlottingError, GateLearnerError)
    assert issubclass(FeatureNotEnabledError, GateLearnerError)


def test_exception_messages() -> None:
    """Verify that exception messages are preserved correctly."""
    err = InvalidArchitectureError("Invalid layer size.")
    assert str(err) == "Invalid layer size."
