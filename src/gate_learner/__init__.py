"""Gate Learner Library.

This library provides a modern multilayer perceptron (MLP) implementation built from scratch,
dataset generation for N-input logic gates (OR and XOR), model and history serialisation,
and optional training history plotting.
"""

from gate_learner.core import ActivationType, AdamOptimizer, Layer, MultilayerPerceptron, NetworkConfig
from gate_learner.dataset import generate_or, generate_xor
from gate_learner.error import GateLearnerError

__all__ = [
    "ActivationType",
    "AdamOptimizer",
    "GateLearnerError",
    "Layer",
    "MultilayerPerceptron",
    "NetworkConfig",
    "generate_or",
    "generate_xor",
]
