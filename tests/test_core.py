import pytest

from gate_learner.core import (
    ActivationType,
    AdamOptimizer,
    Layer,
    MultilayerPerceptron,
    NetworkConfig,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
)
from gate_learner.error import InvalidArchitectureError


def test_activation_functions() -> None:
    """Verify the correctness of activation functions and their derivatives."""
    assert abs(sigmoid(0.0) - 0.5) < 1e-7
    assert abs(sigmoid_derivative(0.5) - 0.25) < 1e-7
    assert relu(2.5) == 2.5
    assert relu(-1.5) == 0.0
    assert relu_derivative(2.5) == 1.0
    assert relu_derivative(0.0) == 0.0


def test_sigmoid_overflow() -> None:
    """Verify sigmoid behavior under overflow conditions."""
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(1000.0) == 1.0


def test_layer_initialisation() -> None:
    """Verify that layers are initialised with correct dimensions and weights."""
    layer = Layer(input_size=2, output_size=3, activation=ActivationType.RELU, seed=42)
    assert layer.input_size == 2
    assert layer.output_size == 3
    assert len(layer.weights) == 6
    assert len(layer.biases) == 3
    assert layer.activation == ActivationType.RELU


def test_layer_forward() -> None:
    """Verify the forward pass of a single layer."""
    layer = Layer(input_size=2, output_size=2, activation=ActivationType.RELU, seed=42)
    layer.weights = [0.1, 0.3, 0.2, 0.4]
    layer.biases = [0.0, 0.0]
    input_data = [1.0, 1.0]
    output_data = [0.0, 0.0]
    layer.forward(input_data, output_data)
    assert abs(output_data[0] - 0.4) < 1e-7
    assert abs(output_data[1] - 0.6) < 1e-7


def test_invalid_architectures() -> None:
    """Verify that invalid network configurations raise appropriate errors."""
    with pytest.raises(InvalidArchitectureError):
        config = NetworkConfig(input_size=0, hidden_sizes=[3], output_size=1, hidden_activation=ActivationType.RELU)
        MultilayerPerceptron(config)

    with pytest.raises(InvalidArchitectureError):
        config = NetworkConfig(input_size=2, hidden_sizes=[3], output_size=0, hidden_activation=ActivationType.RELU)
        MultilayerPerceptron(config)

    with pytest.raises(InvalidArchitectureError):
        config = NetworkConfig(input_size=2, hidden_sizes=[3, 0], output_size=1, hidden_activation=ActivationType.RELU)
        MultilayerPerceptron(config)


def test_mlp_buffer_allocation() -> None:
    """Verify that internal buffers are correctly allocated and sized."""
    config = NetworkConfig(input_size=2, hidden_sizes=[3, 4], output_size=1, hidden_activation=ActivationType.RELU)
    mlp = MultilayerPerceptron(config)
    assert len(mlp.activations) == 4
    assert len(mlp.activations[0]) == 2
    assert len(mlp.activations[1]) == 3
    assert len(mlp.activations[2]) == 4
    assert len(mlp.activations[3]) == 1


def test_mlp_forward_and_backward() -> None:
    """Verify forward propagation and gradient accumulation in MLP."""
    config = NetworkConfig(input_size=2, hidden_sizes=[2], output_size=1, hidden_activation=ActivationType.RELU)
    mlp = MultilayerPerceptron(config, seed=42)
    input_data = [1.0, 0.0]
    output_data = [0.0]
    mlp.forward(input_data, output_data)
    assert 0.0 <= output_data[0] <= 1.0

    mlp.zero_gradients()
    loss, output = mlp.accumulate_gradients(input_data, [1.0])
    assert loss > 0.0
    assert len(output) == 1


def test_adam_optimizer_update() -> None:
    """Verify that the Adam Optimizer updates weights and biases correctly."""
    config = NetworkConfig(input_size=2, hidden_sizes=[2], output_size=1, hidden_activation=ActivationType.RELU)
    mlp = MultilayerPerceptron(config, seed=42)
    optimizer = AdamOptimizer(mlp)
    initial_weights = list(mlp.layers[0].weights)

    mlp.zero_gradients()
    mlp.accumulate_gradients([1.0, 0.0], [1.0])
    optimizer.update(mlp, learning_rate=0.1, l2_lambda=0.0001, batch_size=1)

    updated_weights = mlp.layers[0].weights
    assert any(w1 != w2 for w1, w2 in zip(initial_weights, updated_weights, strict=True))
