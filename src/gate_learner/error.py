"""Centralised error handling for the Gate Learner package."""


class GateLearnerError(Exception):
    """Base exception for all errors in the gate_learner package."""


class InvalidArchitectureError(GateLearnerError):
    """Raised when the network architecture configuration is invalid."""


class PlottingError(GateLearnerError):
    """Raised when plotting fails."""


class FeatureNotEnabledError(GateLearnerError):
    """Raised when a requested feature is not compiled or installed."""
