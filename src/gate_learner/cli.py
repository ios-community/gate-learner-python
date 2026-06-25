"""Core CLI application logic for the Gate Learner."""

import random
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from gate_learner.core import ActivationType, AdamOptimizer, MultilayerPerceptron, NetworkConfig
from gate_learner.dataset import generate_or, generate_xor
from gate_learner.error import FeatureNotEnabledError, GateLearnerError
from gate_learner.plot import plot_history
from gate_learner.storage import TrainingHistory, save_history, save_model

app = typer.Typer(help="Train an MLP to learn N-input logic gates (OR/XOR)")


class GateType(StrEnum):
    """Type of logic gate."""

    OR = "or"
    XOR = "xor"


def parse_hidden_sizes(value: str) -> list[int]:
    """Parse comma-separated hidden layer sizes.

    Args:
        value: Comma-separated string of integers.

    Returns:
        A list of parsed integers.

    Raises:
        ValueError: If any value is not a valid integer.
    """
    return [int(x) for x in value.split(",") if x.strip()]


@app.command()
def train(
    gate: Annotated[GateType, typer.Option("--gate", "-g", help="Logic gate type.")] = GateType.XOR,
    inputs: Annotated[int, typer.Option("--inputs", "-i", min=1, max=19, help="Number of inputs.")] = 2,
    epochs: Annotated[int, typer.Option("--epochs", "-e", min=1, help="Maximum training epochs.")] = 10000,
    lr: Annotated[float, typer.Option("--lr", "-l", min=0.0, help="Learning rate.")] = 0.01,
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", min=1, help="Batch size.")] = 4,
    l2: Annotated[float, typer.Option("--l2", help="L2 regularisation penalty.")] = 0.0001,
    model_out: Annotated[Path, typer.Option("--model-out", help="Path to save model JSON.")] = Path("model.json"),
    history_out: Annotated[Path, typer.Option("--history-out", help="Path to save history JSON.")] = Path(
        "history.json"
    ),
    plot_out: Annotated[Path, typer.Option("--plot-out", help="Path to save plot PNG.")] = Path("plot.png"),
    hidden_sizes: Annotated[
        str,
        typer.Option("--hidden-sizes", help="Comma-separated hidden layer sizes."),
    ] = "4",
    hidden_activation: Annotated[
        ActivationType, typer.Option("--hidden-activation", help="Hidden activation function.")
    ] = ActivationType.RELU,
    seed: Annotated[int | None, typer.Option("--seed", help="Seed for reproducibility.")] = None,
) -> None:
    """Train the MLP on the specified logic gate."""
    try:
        actual_hidden_sizes = parse_hidden_sizes(hidden_sizes)
    except ValueError as e:
        typer.secho("Error: Hidden sizes must be comma-separated integers.", fg=typer.colors.RED)
        raise typer.Exit(code=1) from e

    typer.echo("--- Boole Project: MLP Logic Gate Learner (Python) ---")
    typer.echo(f"Gate Type:         {gate}")
    typer.echo(f"Inputs (N):        {inputs}")
    typer.echo(f"Epochs:            {epochs}")
    typer.echo(f"Learning Rate:     {lr}")
    typer.echo(f"Batch Size:        {batch_size}")
    typer.echo(f"L2 Penalty:        {l2}")
    typer.echo(f"Hidden Sizes:      {actual_hidden_sizes}")
    typer.echo(f"Hidden Activation: {hidden_activation}")
    typer.echo(f"Seed:              {seed}")

    try:
        if gate == GateType.OR:
            dataset = generate_or(inputs)
        else:
            dataset = generate_xor(inputs)

        config = NetworkConfig(
            input_size=inputs,
            hidden_sizes=actual_hidden_sizes,
            output_size=1,
            hidden_activation=hidden_activation,
        )
        mlp = MultilayerPerceptron(config, seed=seed)
        optimizer = AdamOptimizer(mlp)

        shuffle_rng = random.Random(seed) if seed is not None else random.Random()

        loss_history = []
        acc_history = []

        for epoch in range(epochs):
            shuffle_rng.shuffle(dataset)

            epoch_loss = 0.0
            correct_predictions = 0

            for b in range(0, len(dataset), batch_size):
                batch = dataset[b : b + batch_size]
                current_batch_size = len(batch)

                mlp.zero_gradients()

                for input_data, target in batch:
                    loss, output = mlp.accumulate_gradients(input_data, target)
                    epoch_loss += loss

                    predicted = 1.0 if output[0] >= 0.5 else 0.0
                    if abs(predicted - target[0]) < 1e-7:
                        correct_predictions += 1

                optimizer.update(mlp, lr, l2, current_batch_size)

            avg_loss = epoch_loss / len(dataset) if dataset else 0.0
            accuracy = correct_predictions / len(dataset) if dataset else 0.0

            loss_history.append(avg_loss)
            acc_history.append(accuracy)

            if epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1:
                typer.echo(f"Epoch {epoch:5} | Loss (BCE): {avg_loss:.6f} | Accuracy: {accuracy * 100.0:.2f}%")

            if avg_loss < 0.01:
                typer.echo(
                    f"Early stopping triggered: Model is 'Already Smart' (Loss {avg_loss:.6f} < 0.01) at epoch {epoch}."
                )
                break

            if len(loss_history) >= 50:
                window = loss_history[-50:]
                max_loss = max(window)
                min_loss = min(window)
                diff = max_loss - min_loss
                if diff < 1e-6:
                    typer.echo(
                        f"Early stopping triggered: Model is 'Stuck/Stalled' "
                        f"(Loss change {diff:.8f} < 1e-6 over last 50 epochs) at epoch {epoch}."
                    )
                    break

        typer.echo(f"Saving model to {model_out}")
        save_model(mlp, model_out)

        history = TrainingHistory(loss=loss_history, accuracy=acc_history)
        typer.echo(f"Saving history to {history_out}")
        save_history(history, history_out)

        typer.echo(f"Generating plot to {plot_out}")
        try:
            plot_history(history, plot_out)
            typer.echo("Plot successfully generated.")
        except FeatureNotEnabledError as e:
            typer.echo("==================================================")
            typer.echo(" WARNING: Plot generation skipped!")
            typer.echo(f" Reason: {e}")
            typer.echo("==================================================")

        typer.echo("Training complete.")

    except GateLearnerError as e:
        typer.secho(f"Error: {e}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from e
