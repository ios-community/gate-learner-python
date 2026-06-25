from pathlib import Path

import pytest
from typer.testing import CliRunner

from gate_learner.cli import app, parse_hidden_sizes

runner = CliRunner()


def test_parse_hidden_sizes() -> None:
    """Verify parsing of hidden layer sizes from string."""
    assert parse_hidden_sizes("4,4") == [4, 4]
    assert parse_hidden_sizes("128") == [128]


def test_parse_hidden_sizes_invalid() -> None:
    """Verify that invalid hidden sizes raise ValueError."""
    with pytest.raises(ValueError):
        parse_hidden_sizes("invalid")


def test_cli_train_command_help() -> None:
    """Verify that the help command displays correctly."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "usage" in result.stdout.lower()
    assert "gate" in result.stdout.lower()


def test_cli_train_execution(tmp_path: Path) -> None:
    """Verify a complete training run via CLI with minimal epochs."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--gate",
            "or",
            "--inputs",
            "2",
            "--epochs",
            "5",
            "--lr",
            "0.1",
            "--batch-size",
            "2",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
            "--hidden-sizes",
            "2",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert model_path.exists()
    assert history_path.exists()


def test_cli_train_xor(tmp_path: Path) -> None:
    """Verify a complete training run via CLI for XOR gate."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--gate",
            "xor",
            "--inputs",
            "2",
            "--epochs",
            "5",
            "--lr",
            "0.1",
            "--batch-size",
            "2",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
            "--hidden-sizes",
            "2",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert model_path.exists()
    assert history_path.exists()


def test_cli_train_already_smart(tmp_path: Path) -> None:
    """Verify that early stopping triggers when model converges quickly."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--gate",
            "or",
            "--inputs",
            "2",
            "--epochs",
            "200",
            "--lr",
            "0.5",
            "--batch-size",
            "4",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
            "--hidden-sizes",
            "4",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert "Early stopping triggered: Model is 'Already Smart'" in result.stdout


def test_cli_train_stuck_stalled(tmp_path: Path) -> None:
    """Verify that early stopping triggers when loss stalls."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--gate",
            "or",
            "--inputs",
            "1",
            "--epochs",
            "150",
            "--lr",
            "0.0",
            "--batch-size",
            "2",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
            "--hidden-sizes",
            "2",
            "--hidden-activation",
            "sigmoid",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert "Early stopping triggered: Model is 'Stuck/Stalled'" in result.stdout


def test_cli_train_feature_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify warning message when plotting feature is disabled."""
    monkeypatch.setattr("gate_learner.plot.HAS_MATPLOTLIB", False)
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--gate",
            "or",
            "--inputs",
            "2",
            "--epochs",
            "2",
            "--lr",
            "0.1",
            "--batch-size",
            "2",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
            "--hidden-sizes",
            "2",
            "--seed",
            "42",
        ],
    )

    assert result.exit_code == 0
    assert "WARNING: Plot generation skipped!" in result.stdout


def test_cli_train_gate_learner_error(tmp_path: Path) -> None:
    """Verify error handling when a GateLearnerError is raised."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--hidden-sizes",
            "0",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
        ],
    )

    assert result.exit_code == 1
    assert "Error: " in result.stdout


def test_cli_train_invalid_hidden_sizes(tmp_path: Path) -> None:
    """Verify that invalid hidden sizes cause CLI to exit with an error."""
    model_path = tmp_path / "model.json"
    history_path = tmp_path / "history.json"
    plot_path = tmp_path / "plot.png"

    result = runner.invoke(
        app,
        [
            "--hidden-sizes",
            "invalid",
            "--model-out",
            str(model_path),
            "--history-out",
            str(history_path),
            "--plot-out",
            str(plot_path),
        ],
    )

    assert result.exit_code == 1
    assert "Error: Hidden sizes must be comma-separated integers." in result.stdout
