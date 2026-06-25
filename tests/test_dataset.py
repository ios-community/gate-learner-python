"""Unit tests for the dataset generator."""

import pytest

from gate_learner.dataset import generate_or, generate_xor
from gate_learner.error import InvalidArchitectureError


def test_generate_or_success() -> None:
    """Verify the generation of OR gate truth tables."""
    dataset = generate_or(2)
    assert len(dataset) == 4
    assert dataset[0] == ([0.0, 0.0], [0.0])
    assert dataset[1] == ([1.0, 0.0], [1.0])
    assert dataset[2] == ([0.0, 1.0], [1.0])
    assert dataset[3] == ([1.0, 1.0], [1.0])


def test_generate_xor_success() -> None:
    """Verify the generation of XOR gate truth tables."""
    dataset = generate_xor(2)
    assert len(dataset) == 4
    assert dataset[0] == ([0.0, 0.0], [0.0])
    assert dataset[1] == ([1.0, 0.0], [1.0])
    assert dataset[2] == ([0.0, 1.0], [1.0])
    assert dataset[3] == ([1.0, 1.0], [0.0])


def test_dataset_generation_bounds() -> None:
    """Verify that requesting too many inputs raises an error."""
    with pytest.raises(InvalidArchitectureError):
        generate_or(20)

    with pytest.raises(InvalidArchitectureError):
        generate_xor(20)
