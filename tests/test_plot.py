from pathlib import Path

import pytest

from gate_learner.error import FeatureNotEnabledError, PlottingError
from gate_learner.plot import HAS_MATPLOTLIB, plot_history
from gate_learner.storage import TrainingHistory


def test_plot_history_empty_error(tmp_path: Path) -> None:
    """Verify that plotting empty history raises an error."""
    if not HAS_MATPLOTLIB:
        pytest.skip("Matplotlib is not installed.")

    history = TrainingHistory(loss=[], accuracy=[])
    file_path = tmp_path / "plot.png"

    with pytest.raises(PlottingError):
        plot_history(history, file_path)


def test_plot_history_success(tmp_path: Path) -> None:
    """Verify that plotting succeeds when matplotlib is available."""
    if not HAS_MATPLOTLIB:
        pytest.skip("Matplotlib is not installed.")

    history = TrainingHistory(loss=[0.5, 0.2, 0.1], accuracy=[0.5, 0.8, 0.9])
    file_path = tmp_path / "plot.png"

    plot_history(history, file_path)
    assert file_path.exists()


def test_plot_history_save_exception(tmp_path: Path) -> None:
    """Verify that plotting raises PlottingError when saving fails."""
    if not HAS_MATPLOTLIB:
        pytest.skip("Matplotlib is not installed.")

    history = TrainingHistory(loss=[0.5], accuracy=[0.5])
    invalid_path = tmp_path / "nonexistent_directory" / "plot.png"

    with pytest.raises(PlottingError):
        plot_history(history, invalid_path)


def test_plot_history_feature_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that FeatureNotEnabledError is raised when matplotlib is missing."""
    monkeypatch.setattr("gate_learner.plot.HAS_MATPLOTLIB", False)
    history = TrainingHistory(loss=[0.5], accuracy=[0.5])
    file_path = tmp_path / "plot.png"

    with pytest.raises(FeatureNotEnabledError):
        plot_history(history, file_path)


def test_plot_import_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify import error handling when matplotlib is not available."""
    import importlib
    import sys

    import gate_learner.plot

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    try:
        importlib.reload(gate_learner.plot)
        assert not gate_learner.plot.HAS_MATPLOTLIB
    finally:
        monkeypatch.undo()
        importlib.reload(gate_learner.plot)
