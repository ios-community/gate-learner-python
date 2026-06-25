"""Core mathematical engine for the Multilayer Perceptron and Adam Optimizer."""

import math
import random
from enum import StrEnum


class ActivationType(StrEnum):
    """Supported activation function types."""

    SIGMOID = "sigmoid"
    RELU = "relu"


def sigmoid(x: float) -> float:
    """Calculate the Sigmoid activation function.

    Args:
        x: The input value.

    Returns:
        The sigmoid of the input value.

    Examples:
        >>> round(sigmoid(0.0), 1)
        0.5
    """
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def sigmoid_derivative(y: float) -> float:
    """Calculate the derivative of the Sigmoid activation function.

    Args:
        y: The sigmoid activation value.

    Returns:
        The derivative value.

    Examples:
        >>> sigmoid_derivative(0.5)
        0.25
    """
    return y * (1.0 - y)


def relu(x: float) -> float:
    """Calculate the ReLU activation function.

    Args:
        x: The input value.

    Returns:
        The ReLU of the input value.

    Examples:
        >>> relu(2.5)
        2.5
        >>> relu(-1.5)
        0.0
    """
    return max(0.0, x)


def relu_derivative(y: float) -> float:
    """Calculate the derivative of the ReLU activation function.

    Args:
        y: The ReLU activation value.

    Returns:
        The derivative value.

    Examples:
        >>> relu_derivative(2.5)
        1.0
        >>> relu_derivative(0.0)
        0.0
    """
    return 1.0 if y > 0.0 else 0.0


class NetworkConfig:
    """Configuration for the artificial neural network architecture.

    Attributes:
        input_size: Number of neurons in the input layer.
        hidden_sizes: Number of neurons in each hidden layer.
        output_size: Number of neurons in the output layer.
        hidden_activation: Activation function for the hidden layers.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        hidden_activation: ActivationType,
    ) -> None:
        """Initialise the network configuration.

        Args:
            input_size: Number of neurons in the input layer.
            hidden_sizes: Number of neurons in each hidden layer.
            output_size: Number of neurons in the output layer.
            hidden_activation: Activation function for the hidden layers.
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.hidden_activation = hidden_activation


class Layer:
    """Representation of a single layer in the neural network.

    Attributes:
        input_size: Number of input neurons.
        output_size: Number of output neurons.
        weights: Weights stored in a flat list.
        biases: Biases for each output neuron.
        activation: Activation function used by this layer.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: ActivationType,
        seed: int | None = None,
    ) -> None:
        """Initialise the layer with He or Xavier Uniform weight initialisation.

        Args:
            input_size: Number of input neurons.
            output_size: Number of output neurons.
            activation: Activation function used by this layer.
            seed: Optional seed for reproducibility.
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        rng = random.Random(seed) if seed is not None else random.Random()

        if activation == ActivationType.RELU:
            limit = math.sqrt(6.0 / input_size)
        else:
            limit = math.sqrt(6.0 / (input_size + output_size))

        self.weights = [rng.uniform(-limit, limit) for _ in range(input_size * output_size)]
        self.biases = [0.0] * output_size

    def forward(self, input_data: list[float], output_data: list[float]) -> None:
        """Perform forward propagation for a single layer in-place.

        Args:
            input_data: The input activations.
            output_data: The pre-allocated list to store output activations.
        """
        for j in range(self.output_size):
            val = self.biases[j]
            for i in range(self.input_size):
                val += input_data[i] * self.weights[j * self.input_size + i]

            if self.activation == ActivationType.SIGMOID:
                output_data[j] = sigmoid(val)
            else:
                output_data[j] = relu(val)


class MultilayerPerceptron:
    """Representation of the Multi-Layer Perceptron neural network.

    Attributes:
        layers: Layers constituting the neural network.
    """

    def __init__(self, config: NetworkConfig, seed: int | None = None) -> None:
        """Initialise the Multilayer Perceptron.

        Args:
            config: The network configuration.
            seed: Optional seed for reproducibility.

        Raises:
            InvalidArchitectureError: If any layer size is zero.
        """
        from gate_learner.error import InvalidArchitectureError

        if config.input_size == 0:
            raise InvalidArchitectureError("Input size cannot be zero.")
        if config.output_size == 0:
            raise InvalidArchitectureError("Output size cannot be zero.")
        for i, size in enumerate(config.hidden_sizes):
            if size == 0:
                raise InvalidArchitectureError(f"Hidden layer {i} size cannot be zero.")

        self.layers: list[Layer] = []
        prev_size = config.input_size

        for hidden_size in config.hidden_sizes:
            self.layers.append(Layer(prev_size, hidden_size, config.hidden_activation, seed))
            prev_size = hidden_size

        self.layers.append(Layer(prev_size, config.output_size, ActivationType.SIGMOID, seed))

        self.activations: list[list[float]] = []
        self.deltas: list[list[float]] = []
        self.weight_grads: list[list[float]] = []
        self.bias_grads: list[list[float]] = []
        self.ensure_buffers()

    def ensure_buffers(self) -> None:
        """Ensure that the internal buffers are allocated and correctly sized."""
        num_layers = len(self.layers)
        if len(self.activations) != num_layers + 1:
            self.activations = [[] for _ in range(num_layers + 1)]
            self.activations[0] = [0.0] * self.layers[0].input_size
            for idx, layer in enumerate(self.layers):
                self.activations[idx + 1] = [0.0] * layer.output_size

        if len(self.deltas) != num_layers:
            self.deltas = [[0.0] * layer.output_size for layer in self.layers]

        if len(self.weight_grads) != num_layers:
            self.weight_grads = [[0.0] * len(layer.weights) for layer in self.layers]

        if len(self.bias_grads) != num_layers:
            self.bias_grads = [[0.0] * len(layer.biases) for layer in self.layers]

    def forward(self, input_data: list[float], output_data: list[float]) -> None:
        """Perform forward propagation for the given input in-place.

        Args:
            input_data: The input features.
            output_data: The pre-allocated list to store the final output.
        """
        self.ensure_buffers()
        for i in range(len(input_data)):
            self.activations[0][i] = input_data[i]

        for idx in range(len(self.layers)):
            self.layers[idx].forward(self.activations[idx], self.activations[idx + 1])

        for i in range(len(output_data)):
            output_data[i] = self.activations[-1][i]

    def zero_gradients(self) -> None:
        """Zero out the accumulated gradients."""
        self.ensure_buffers()
        for grads in self.weight_grads:
            for i in range(len(grads)):
                grads[i] = 0.0
        for grads in self.bias_grads:
            for i in range(len(grads)):
                grads[i] = 0.0

    def accumulate_gradients(self, input_data: list[float], target: list[float]) -> tuple[float, list[float]]:
        """Accumulate gradients for a single input-target pair using BCE Loss.

        Args:
            input_data: The input features.
            target: The target outputs.

        Returns:
            A tuple containing the loss value and the output activations.
        """
        self.ensure_buffers()

        for i in range(len(input_data)):
            self.activations[0][i] = input_data[i]
        for idx in range(len(self.layers)):
            self.layers[idx].forward(self.activations[idx], self.activations[idx + 1])

        output_act = self.activations[-1]

        loss = 0.0
        for out, tar in zip(output_act, target, strict=True):
            out_clipped = max(1e-7, min(1.0 - 1e-7, out))
            loss -= tar * math.log(out_clipped) + (1.0 - tar) * math.log(1.0 - out_clipped)

        num_layers = len(self.layers)

        out_delta = self.deltas[-1]
        for j in range(len(out_delta)):
            out_delta[j] = output_act[j] - target[j]

        for idx in range(num_layers - 2, -1, -1):
            layer = self.layers[idx + 1]
            act = self.activations[idx + 1]
            next_delta = self.deltas[idx + 1]
            current_delta = self.deltas[idx]

            for i in range(len(current_delta)):
                sum_val = 0.0
                for j in range(layer.output_size):
                    sum_val += next_delta[j] * layer.weights[j * layer.input_size + i]

                a = act[i]
                deriv = (
                    sigmoid_derivative(a)
                    if self.layers[idx].activation == ActivationType.SIGMOID
                    else relu_derivative(a)
                )
                current_delta[i] = sum_val * deriv

        for idx in range(num_layers):
            act = self.activations[idx]
            delta = self.deltas[idx]
            layer = self.layers[idx]
            w_grads = self.weight_grads[idx]
            b_grads = self.bias_grads[idx]

            for i in range(layer.input_size):
                for j in range(layer.output_size):
                    w_grads[j * layer.input_size + i] += delta[j] * act[i]

            for j in range(layer.output_size):
                b_grads[j] += delta[j]

        return loss, output_act


class AdamOptimizer:
    """Adam Optimizer for updating the weights and biases of a MultilayerPerceptron."""

    def __init__(self, mlp: MultilayerPerceptron) -> None:
        """Initialise the Adam Optimizer.

        Args:
            mlp: The MultilayerPerceptron instance to optimize.
        """
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.t = 0

        self.m_weights = [[0.0] * len(layer.weights) for layer in mlp.layers]
        self.v_weights = [[0.0] * len(layer.weights) for layer in mlp.layers]
        self.m_biases = [[0.0] * len(layer.biases) for layer in mlp.layers]
        self.v_biases = [[0.0] * len(layer.biases) for layer in mlp.layers]

    def update(
        self,
        mlp: MultilayerPerceptron,
        learning_rate: float,
        l2_lambda: float,
        batch_size: int,
    ) -> None:
        """Update the weights and biases of the MLP using accumulated gradients.

        Args:
            mlp: The MultilayerPerceptron instance to update.
            learning_rate: The learning rate.
            l2_lambda: L2 regularisation coefficient.
            batch_size: The size of the current batch.
        """
        self.t += 1
        scale = 1.0 / batch_size
        correction1 = 1.0 - (self.beta1**self.t)
        correction2 = 1.0 - (self.beta2**self.t)

        for idx in range(len(mlp.layers)):
            layer = mlp.layers[idx]
            w_grads = mlp.weight_grads[idx]
            b_grads = mlp.bias_grads[idx]

            for i in range(len(layer.weights)):
                g = w_grads[i] * scale + l2_lambda * layer.weights[i]
                self.m_weights[idx][i] = self.beta1 * self.m_weights[idx][i] + (1.0 - self.beta1) * g
                self.v_weights[idx][i] = self.beta2 * self.v_weights[idx][i] + (1.0 - self.beta2) * g * g

                m_hat = self.m_weights[idx][i] / correction1
                v_hat = self.v_weights[idx][i] / correction2

                layer.weights[i] -= (learning_rate / (math.sqrt(v_hat) + self.epsilon)) * m_hat

            for i in range(len(layer.biases)):
                g = b_grads[i] * scale
                self.m_biases[idx][i] = self.beta1 * self.m_biases[idx][i] + (1.0 - self.beta1) * g
                self.v_biases[idx][i] = self.beta2 * self.v_biases[idx][i] + (1.0 - self.beta2) * g * g

                m_hat = self.m_biases[idx][i] / correction1
                v_hat = self.v_biases[idx][i] / correction2

                layer.biases[i] -= (learning_rate / (math.sqrt(v_hat) + self.epsilon)) * m_hat
