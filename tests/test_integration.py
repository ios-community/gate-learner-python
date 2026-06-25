"""Integration tests for the Gate Learner."""

from gate_learner.core import ActivationType, AdamOptimizer, MultilayerPerceptron, NetworkConfig
from gate_learner.dataset import generate_or, generate_xor


def test_or_gate_convergence() -> None:
    """Verify that the MLP converges on the OR gate dataset."""
    dataset = generate_or(2)
    config = NetworkConfig(
        input_size=2,
        hidden_sizes=[4],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp = MultilayerPerceptron(config, seed=42)
    optimizer = AdamOptimizer(mlp)

    converged = False
    for _ in range(1000):
        epoch_loss = 0.0
        mlp.zero_gradients()
        for input_data, target in dataset:
            loss, _ = mlp.accumulate_gradients(input_data, target)
            epoch_loss += loss

        optimizer.update(mlp, 0.1, 0.0001, len(dataset))
        avg_loss = epoch_loss / len(dataset)
        if avg_loss < 0.01:
            converged = True
            break

    assert converged


def test_xor_gate_convergence() -> None:
    """Verify that the MLP converges on the XOR gate dataset."""
    dataset = generate_xor(2)
    config = NetworkConfig(
        input_size=2,
        hidden_sizes=[4],
        output_size=1,
        hidden_activation=ActivationType.SIGMOID,
    )
    mlp = MultilayerPerceptron(config, seed=12345)
    optimizer = AdamOptimizer(mlp)

    converged = False
    for _ in range(5000):
        epoch_loss = 0.0
        mlp.zero_gradients()
        for input_data, target in dataset:
            loss, _ = mlp.accumulate_gradients(input_data, target)
            epoch_loss += loss

        optimizer.update(mlp, 0.1, 0.0001, len(dataset))
        avg_loss = epoch_loss / len(dataset)
        if avg_loss < 0.01:
            converged = True
            break

    assert converged
