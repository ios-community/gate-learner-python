from gate_learner.core import (
    ActivationType,
    AdamOptimizer,
    MultilayerPerceptron,
    NetworkConfig,
    relu,
    sigmoid,
)


def main():
    for _ in range(10000):
        sigmoid(0.5)
        relu(0.5)

    config_wide = NetworkConfig(
        input_size=2,
        hidden_sizes=[128],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_wide = MultilayerPerceptron(config_wide, seed=42)
    out_wide = [0.0]
    for _ in range(10000):
        mlp_wide.forward([1.0, 0.0], out_wide)

    config_deep = NetworkConfig(
        input_size=2,
        hidden_sizes=[4, 4, 4, 4, 4],
        output_size=1,
        hidden_activation=ActivationType.SIGMOID,
    )
    mlp_deep = MultilayerPerceptron(config_deep, seed=42)
    out_deep = [0.0]
    for _ in range(10000):
        mlp_deep.forward([1.0, 0.0], out_deep)

    config_in2 = NetworkConfig(
        input_size=2,
        hidden_sizes=[4],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_in2 = MultilayerPerceptron(config_in2, seed=42)
    out_in2 = [0.0]
    for _ in range(10000):
        mlp_in2.forward([1.0, 0.0], out_in2)

    config_in32 = NetworkConfig(
        input_size=32,
        hidden_sizes=[64],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_in32 = MultilayerPerceptron(config_in32, seed=42)
    out_in32 = [0.0]
    in_32 = [1.0] * 32
    for _ in range(10000):
        mlp_in32.forward(in_32, out_in32)

    for batch_size in [1, 16, 64]:
        config_adam = NetworkConfig(
            input_size=2,
            hidden_sizes=[4],
            output_size=1,
            hidden_activation=ActivationType.RELU,
        )
        mlp_adam = MultilayerPerceptron(config_adam, seed=42)
        optimizer = AdamOptimizer(mlp_adam)
        mlp_adam.accumulate_gradients([1.0, 0.0], [1.0])
        for _ in range(10000):
            optimizer.update(mlp_adam, 0.01, 0.0001, batch_size)


if __name__ == "__main__":
    main()
