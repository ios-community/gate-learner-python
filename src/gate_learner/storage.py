"""Serialisation and deserialisation of models and training history."""

import json
from pathlib import Path
from typing import Any

from gate_learner.core import ActivationType, MultilayerPerceptron, NetworkConfig


class TrainingHistory:
    """Represents the training history of a model.

    Attributes:
        loss: Loss value per epoch.
        accuracy: Accuracy value per epoch.
    """

    def __init__(self, loss: list[float], accuracy: list[float]) -> None:
        """Initialise the training history.

        Args:
            loss: Loss value per epoch.
            accuracy: Accuracy value per epoch.
        """
        self.loss = loss
        self.accuracy = accuracy

    def to_dict(self) -> dict[str, list[float]]:
        """Convert the history to a dictionary."""
        return {"loss": self.loss, "accuracy": self.accuracy}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingHistory":
        """Create a TrainingHistory instance from a dictionary."""
        return cls(loss=data["loss"], accuracy=data["accuracy"])


def save_model(model: MultilayerPerceptron, path: str | Path) -> None:
    """Save the trained model to a JSON file.

    Args:
        model: The MultilayerPerceptron instance.
        path: File path to save the model.
    """
    data = {
        "layers": [
            {
                "input_size": layer.input_size,
                "output_size": layer.output_size,
                "weights": layer.weights,
                "biases": layer.biases,
                "activation": layer.activation,
            }
            for layer in model.layers
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_model(path: str | Path) -> MultilayerPerceptron:
    """Load a model from a JSON file.

    Args:
        path: File path to load the model from.

    Returns:
        The loaded MultilayerPerceptron instance.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    input_size = data["layers"][0]["input_size"]
    hidden_sizes = [layer["output_size"] for layer in data["layers"][:-1]]
    output_size = data["layers"][-1]["output_size"]
    hidden_activation = ActivationType(data["layers"][0]["activation"])

    config = NetworkConfig(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        hidden_activation=hidden_activation,
    )

    model = MultilayerPerceptron(config)
    for idx, layer_data in enumerate(data["layers"]):
        layer = model.layers[idx]
        layer.weights = layer_data["weights"]
        layer.biases = layer_data["biases"]

    model.ensure_buffers()
    return model


def save_history(history: TrainingHistory, path: str | Path) -> None:
    """Save the training history to a JSON file.

    Args:
        history: The TrainingHistory instance.
        path: File path to save the history.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history.to_dict(), f, indent=4)
