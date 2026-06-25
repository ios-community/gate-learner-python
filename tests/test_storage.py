"""Unit tests for the storage and serialisation module."""

import json
from pathlib import Path

from gate_learner.core import ActivationType, MultilayerPerceptron, NetworkConfig
from gate_learner.storage import TrainingHistory, load_model, save_history, save_model


def test_training_history_serialisation() -> None:
    """Verify that training history can be converted to and from dictionaries."""
    history = TrainingHistory(loss=[0.5, 0.2], accuracy=[0.5, 0.9])
    data = history.to_dict()
    assert data["loss"] == [0.5, 0.2]
    assert data["accuracy"] == [0.5, 0.9]

    loaded = TrainingHistory.from_dict(data)
    assert loaded.loss == [0.5, 0.2]
    assert loaded.accuracy == [0.5, 0.9]


def test_save_and_load_model(tmp_path: Path) -> None:
    """Verify that a model can be saved to and loaded from a JSON file."""
    config = NetworkConfig(input_size=2, hidden_sizes=[3], output_size=1, hidden_activation=ActivationType.RELU)
    original_model = MultilayerPerceptron(config, seed=42)
    file_path = tmp_path / "model.json"

    save_model(original_model, file_path)
    assert file_path.exists()

    loaded_model = load_model(file_path)
    assert len(loaded_model.layers) == len(original_model.layers)
    assert loaded_model.layers[0].input_size == original_model.layers[0].input_size
    assert loaded_model.layers[0].output_size == original_model.layers[0].output_size


def test_save_history(tmp_path: Path) -> None:
    """Verify that training history can be saved to a JSON file."""
    history = TrainingHistory(loss=[0.5, 0.2], accuracy=[0.5, 0.9])
    file_path = tmp_path / "history.json"

    save_history(history, file_path)
    assert file_path.exists()

    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["loss"] == [0.5, 0.2]
