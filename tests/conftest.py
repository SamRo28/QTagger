"""Shared pytest fixtures."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from qcclass.config import DatasetConfig, load_dataset_config

REPO_ROOT = Path(__file__).resolve().parents[1]

ConfigFactory = Callable[..., DatasetConfig]


@pytest.fixture(autouse=True)
def short_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server retries of a fraction of a second (production: about 10 minutes)."""
    monkeypatch.setenv("QCCLASS_REINTENTO_ESPERA_INICIAL", "0.05")
    monkeypatch.setenv("QCCLASS_REINTENTO_ESPERA_MAXIMA", "0.1")
    monkeypatch.setenv("QCCLASS_REINTENTO_TOTAL", "0.3")


@pytest.fixture
def repo_root() -> Path:
    """Repository root directory."""
    return REPO_ROOT


@pytest.fixture
def dataset_yaml() -> Path:
    """Path to the project's dataset configuration."""
    return REPO_ROOT / "configs" / "dataset.yaml"


@pytest.fixture
def splits_yaml() -> Path:
    """Path to the project's split configuration."""
    return REPO_ROOT / "configs" / "splits.yaml"


@pytest.fixture
def make_config(tmp_path: Path, dataset_yaml: Path) -> ConfigFactory:
    """Factory of dataset configurations whose data directories live under ``tmp_path``.

    The project's ``dataset.yaml`` is copied to ``tmp_path/configs/`` (so ``raiz: ..``
    resolves to ``tmp_path``) after applying the given top-level overrides.
    """

    def factory(**overrides: Any) -> DatasetConfig:
        data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
        data.update(overrides)
        path = tmp_path / "configs" / "dataset.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_dataset_config(path)

    return factory


class FakeClient:
    """Records MLflow client calls; raises while ``down``."""

    def __init__(self, log: list, state: dict) -> None:
        self.log, self.state = log, state

    def _check(self) -> None:
        if self.state["down"]:
            raise ConnectionError("Max retries exceeded")

    def get_experiment_by_name(self, name):  # noqa: ANN001, ANN201
        self._check()
        return None

    def create_experiment(self, name):  # noqa: ANN001, ANN201
        self._check()
        return "1"

    def create_run(self, experiment_id, tags=None, run_name=None):  # noqa: ANN001, ANN201
        self._check()
        self.log.append(("create", run_name, dict(tags)))
        return type("R", (), {"info": type("I", (), {"run_id": "abc"})()})()

    def log_batch(self, run_id, metrics=(), params=(), tags=()):  # noqa: ANN001, ANN201
        self._check()
        self.log.append(("batch", len(metrics), len(params), len(tags)))

    def log_artifact(self, run_id, path, artifact_path=None):  # noqa: ANN001, ANN201
        self._check()
        self.log.append(("artifact", Path(path).name))

    def log_artifacts(self, run_id, path, artifact_path=None):  # noqa: ANN001, ANN201
        self._check()

    def set_terminated(self, run_id, status):  # noqa: ANN001, ANN201
        self._check()
        self.log.append(("end", status))


@pytest.fixture
def fake_mlflow(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    from qcclass.seguimiento import mlflow_cliente, registro
    from qcclass.seguimiento.entorno import ServerConnectionError

    log, state = [], {"down": False}

    def check(uri, timeout=5):  # noqa: ANN001, ANN202
        if state["down"]:
            raise ServerConnectionError("down")
        return "3.18.0"

    monkeypatch.setenv("QCCLASS_MLFLOW_URI", "http://127.0.0.1:1")
    monkeypatch.setattr(mlflow_cliente, "check_mlflow", check)
    monkeypatch.setattr(registro.ResilientRun, "_client", lambda self: FakeClient(log, state))
    return log, state
