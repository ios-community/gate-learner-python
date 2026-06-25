"""Plotting engine for visualising training history."""

from pathlib import Path

from gate_learner.error import FeatureNotEnabledError, PlottingError
from gate_learner.storage import TrainingHistory

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_history(history: TrainingHistory, path: str | Path) -> None:
    """Render a dual-axis PNG plot showing Loss and Accuracy over epochs.

    Args:
        history: The TrainingHistory instance.
        path: File path to save the generated PNG.

    Raises:
        FeatureNotEnabledError: If matplotlib is not installed.
        PlottingError: If rendering fails.
    """
    if not HAS_MATPLOTLIB:
        raise FeatureNotEnabledError(
            "The 'visualise' feature is required to generate plots. Install matplotlib to enable."
        )

    if not history.loss:
        raise PlottingError("Cannot plot empty history.")

    try:
        epochs = range(len(history.loss))

        fig, ax1 = plt.subplots(figsize=(10, 6))

        color = "tab:red"
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss (BCE)", color=color)
        ax1.plot(epochs, history.loss, color=color, label="Loss")
        ax1.tick_params(axis="y", labelcolor=color)

        ax2 = ax1.twinx()
        color = "tab:blue"
        ax2.set_ylabel("Accuracy", color=color)
        ax2.plot(epochs, history.accuracy, color=color, label="Accuracy")
        ax2.tick_params(axis="y", labelcolor=color)

        plt.title("Training Loss & Accuracy")
        fig.tight_layout()

        plt.savefig(path, dpi=100)
        plt.close()
    except Exception as e:
        raise PlottingError(f"Failed to generate plot: {e}") from e
