"""Backups of the final models in MLflow, checked by SHA-256 (``entrenamiento.copias``)."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from qcclass.entrenamiento.copias import (
    MissingRunError,
    check_backups,
    final_models,
    sha256,
    write_report,
)
from qcclass.seguimiento.reintentos import Backoff

QUICK = Backoff(inicial=0.01, maxima=0.02, total=0.1)


class ArtifactStore:
    """MLflow client reduced to the artifacts at the root of each run, kept in a folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.uploads: list[tuple[str, str]] = []

    def _run(self, run_id: str) -> Path:
        path = self.folder / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def list_artifacts(self, run_id: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(path=p.name) for p in sorted(self._run(run_id).iterdir())]

    def log_artifact(self, run_id: str, local_path: str) -> None:
        self.uploads.append((run_id, Path(local_path).name))
        shutil.copy(local_path, self._run(run_id))

    def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
        return shutil.copy(self._run(run_id) / path, dst_path)


def _model(directory: Path, run_id: str, files: dict[str, bytes], gnn: bool) -> None:
    directory.mkdir(parents=True)
    for name, content in files.items():
        (directory / name).write_bytes(content)
    hashes = {name: sha256(directory / name) for name in files}
    if gnn:
        (name,) = files
        info = {"pesos": {"archivo": name, "sha256": hashes[name]}}
    else:
        info = {
            "archivos": {
                str(i): {"archivo": n, "sha256": h} for i, (n, h) in enumerate(hashes.items())
            }
        }
    (directory / "modelo.json").write_text(json.dumps(info))
    (directory / "mlflow").mkdir()
    (directory / "mlflow" / "run.json").write_text(json.dumps({"run_id": run_id}))


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, ArtifactStore]:
    root = tmp_path / "modelos_finales"
    store = ArtifactStore(tmp_path / "mlflow")
    gnn = root / "gnn" / "abierto" / "s100"
    _model(gnn, "g", {"modelo.pt": b"pesos"}, gnn=True)
    for name in ("modelo.pt", "modelo.json"):  # uploaded by the training
        store.log_artifact("g", str(gnn / name))
    _model(
        root / "linea_base" / "aleatorio" / "e7",
        "b",
        {"s100.joblib": b"uno", "s101.joblib": b"dos"},
        gnn=False,
    )
    store.log_artifact("b", str(root / "linea_base" / "aleatorio" / "e7" / "modelo.json"))
    store.uploads.clear()
    return root, store


def test_missing_copies_are_reported_then_uploaded_and_checked(models) -> None:
    root, store = models
    found = list(final_models(root))
    assert [m.run_id for m in found] == ["g", "b"]
    rows = check_backups(found, root=root, upload=False, client=store, backoff=QUICK)
    missing = {r["archivo"] for r in rows if r["sha256_copia"] is None}
    assert missing == {"s100.joblib", "s101.joblib"} and store.uploads == []
    assert all(r["ok"] for r in rows if r["sha256_copia"] is not None)
    rows = check_backups(found, root=root, upload=True, client=store, backoff=QUICK)
    assert all(r["ok"] for r in rows) and len(rows) == 5
    assert sorted(store.uploads) == [("b", "s100.joblib"), ("b", "s101.joblib")]
    store.uploads.clear()
    check_backups(found, root=root, upload=True, client=store, backoff=QUICK)
    assert store.uploads == []  # nothing uploaded twice
    report = write_report(rows, root, "m3pro")
    assert report.name == "copias_m3pro.json" and len(json.loads(report.read_text())) == 5


def test_a_different_copy_or_original_is_never_ok_nor_replaced(models) -> None:
    root, store = models
    (store.folder / "g" / "modelo.pt").write_bytes(b"otra cosa")
    rows = check_backups(
        list(final_models(root)), root=root, upload=True, client=store, backoff=QUICK
    )
    bad = {r["archivo"]: r for r in rows if not r["ok"]}
    assert set(bad) == {"modelo.pt"} and not bad["modelo.pt"]["subido"]
    assert (store.folder / "g" / "modelo.pt").read_bytes() == b"otra cosa"  # not replaced
    (store.folder / "g" / "modelo.pt").write_bytes(b"pesos")
    (root / "gnn" / "abierto" / "s100" / "modelo.pt").write_bytes(b"cambiado")  # local damage
    rows = check_backups(
        list(final_models(root)), root=root, upload=True, client=store, backoff=QUICK
    )
    assert {r["archivo"] for r in rows if not r["ok"]} == {"modelo.pt"}


def test_a_model_without_run_asks_for_enviar_pendientes(models) -> None:
    root, _ = models
    (root / "gnn" / "abierto" / "s100" / "mlflow" / "run.json").unlink()
    with pytest.raises(MissingRunError, match="enviar-pendientes"):
        list(final_models(root))
