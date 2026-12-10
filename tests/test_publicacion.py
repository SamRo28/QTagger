"""Publication packages (phase 18): privacy control, deterministic archives, MLflow summary."""

import hashlib
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from qcclass.publicacion import (
    CHECKSUMS_FILE,
    PRIVATE_COLUMNS,
    Entry,
    PrivateDataError,
    check_private,
    distribution_license,
    grouped_listing,
    load_publication_config,
    public_runs,
    write_archive,
)

ROOT = Path(__file__).resolve().parents[1]


def test_check_private_text_and_binary():
    check_private("a.json", b'{"equipo": "rtx3050", "ruta": "results/final"}')
    with pytest.raises(PrivateDataError):
        check_private("a.json", b'{"uri": "http://192.168.1.10:5050"}')
    with pytest.raises(PrivateDataError):
        check_private("a.csv", b"x,/Users/alguien/QTagger/data\n")
    with pytest.raises(PrivateDataError):
        check_private("modelo.pt", b"\x00\x01/home/alguien/QTagger/x.pt\x00")
    check_private("modelo.pt", b"\x00\x01\x02 10.5 weights")


def test_write_archive_is_deterministic_and_checked(tmp_path):
    entries = [Entry("b/x.txt", content=b"hola\n"), Entry("a.json", content=b"{}\n")]
    first = write_archive(tmp_path / "p1.tar.gz", "paquete", entries, mtime=1_700_000_000)
    write_archive(tmp_path / "p2.tar.gz", "paquete", list(reversed(entries)), 1_700_000_000)
    assert (tmp_path / "p1.tar.gz").read_bytes() == (tmp_path / "p2.tar.gz").read_bytes()
    assert [n for n, _ in first] == ["a.json", "b/x.txt", CHECKSUMS_FILE]
    with tarfile.open(tmp_path / "p1.tar.gz") as tar:
        members = tar.getmembers()
        assert {m.uname for m in members} == {""} and {m.uid for m in members} == {0}
        sums = tar.extractfile(f"paquete/{CHECKSUMS_FILE}").read().decode()
    assert f"{hashlib.sha256(b'hola' + bytes([10])).hexdigest()}  b/x.txt" in sums
    with pytest.raises(PrivateDataError):
        write_archive(tmp_path / "p3.tar.gz", "p", [Entry("c.md", content=b"10.0.0.7")], 0)
    assert not (tmp_path / "p3.tar.gz").exists()


def test_public_runs_drops_private_columns_and_cleans_text():
    runs = pd.DataFrame(
        {
            "run_id": ["r1", "r2"],
            "experiment_id": ["1", "2"],
            "start_time": ["2026-12-01", "2026-12-02"],
            "artifact_uri": ["mlflow-artifacts:/1/r1/artifacts", "file:///home/u/x"],
            "tags.mlflow.user": ["alguien", "otro"],
            "tags.mlflow.source.name": ["/home/alguien/QTagger/.venv/bin/qcclass", ""],
            "tags.mlflow.source.type": ["LOCAL", "LOCAL"],
            "tags.equipo": ["rtx3050", "m3pro"],
            "tags.nota": ["servidor en 192.168.1.2:5050", "ver /Users/alguien/QTagger/docs/x.md"],
            "metrics.f1": [0.9, 0.8],
        }
    )
    table = public_runs(runs, {"1": "modelos_finales", "2": "posterior"}, "QTagger")
    assert not set(PRIVATE_COLUMNS) & set(table.columns)
    assert table["experiment"].tolist() == ["modelos_finales", "posterior"]
    assert table["tags.nota"].tolist() == ["servidor en IP local", "ver docs/x.md"]
    assert table["tags.equipo"].tolist() == ["rtx3050", "m3pro"]


def test_publication_config_and_mqt_bench_license():
    pub = load_publication_config(ROOT / "configs" / "publicacion.yaml", ROOT)
    assert [a.family for a in pub.authors] == ["Rodero", "García-Rodríguez de Guzmán", "Serrano"]
    assert pub.dataset["licencia"] == "cc-by-4.0" and pub.models["licencia"] == "MIT"
    notice = distribution_license(pub.mqt_bench["paquete"])
    assert notice.startswith("MIT License") and "Chair for Design Automation, TUM" in notice


def test_grouped_listing():
    listing = [("data/canonical/a/x.qasm", 3), ("data/canonical/b/y.qpy", 5), ("README.md", 1)]
    assert grouped_listing(listing) == [("README.md", 1, 1), ("data/canonical/", 2, 8)]


def test_refresh_phases_needs_an_export(tmp_path):
    from types import SimpleNamespace

    from qcclass.demo.definitiva import refresh_phases

    demo = SimpleNamespace(output=tmp_path / "final", repository="QTagger")
    with pytest.raises(FileNotFoundError):
        refresh_phases(demo, ROOT, mlflow_client=None)
