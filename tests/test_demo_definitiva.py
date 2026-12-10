"""Final demo export (phase 18, task 3): gallery rule (D-18-13, D-18-14), the counts over
the seeds, and the export of this machine checked against ``results/final/RESUMEN.md``."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qcclass.demo.definitiva import (
    GalleryException,
    Rule,
    ladder,
    pick_gallery,
    seed_columns,
)

RULE = Rule(
    max_qubits=10,
    min_gates=30,
    max_gates=400,
    target_gates=120,
    candidate_min_gates=20,
    candidate_max_gates=1500,
)


def _rows(spec: list[tuple[str, str, int, int, bool]]) -> pd.DataFrame:
    return pd.DataFrame(spec, columns=["id", "algoritmo", "nq", "ng", "correct_ref"])


def _pick(known: pd.DataFrame, reserved: pd.DataFrame | None = None, exceptions=()):
    reserved = reserved if reserved is not None else _rows([])
    return pick_gallery(
        known,
        reserved,
        rule=RULE,
        classes=tuple(sorted(set(known["algoritmo"]))),
        main_algorithm="grover",
        main_qubits=(3, 4),
        reserved_algorithms=tuple(sorted(set(reserved["algoritmo"]))),
        per_class=2,
        exceptions=tuple(exceptions),
        known_protocol="aleatorio",
        unknown_protocol="abierto",
    )


def test_ladder_rungs_and_the_fewest_qubits_in_the_last_one() -> None:
    readable = _rows([("a", "x", 5, 200, True), ("b", "x", 4, 125, True)])
    ordered, rung = ladder(readable, RULE)
    assert rung == 0 and list(ordered["id"]) == ["b", "a"]
    gates_ignored = _rows([("a", "x", 8, 499, True), ("b", "x", 10, 635, True)])
    ordered, rung = ladder(gates_ignored, RULE)
    assert rung == 1 and ordered.iloc[0]["id"] == "a"
    # rung 2: the fewest qubits first (never the 40-qubit one closest to 120 gates)
    wide = _rows([("g40", "x", 40, 42, True), ("g22", "x", 22, 24, True), ("g5", "x", 5, 7, True)])
    ordered, rung = ladder(wide, RULE)
    assert rung == 2 and list(ordered["id"]) == ["g22", "g40"]  # g5: under 20 gates
    assert ladder(wide, RULE, rungs=2)[1] == -1


def test_second_circuit_only_within_the_qubit_limit() -> None:
    known = _rows(
        [
            ("gr3", "grover", 3, 161, True),
            ("w15", "wstate", 15, 253, True),
            ("w21", "wstate", 21, 361, True),
            ("q9", "qft", 9, 219, True),
            ("q22", "qft", 22, 1254, True),
        ]
    )
    picks, _ = _pick(known)
    by_class = {}
    for p in picks:
        by_class.setdefault(p.id[0], []).append(p.id)
    assert [p.id for p in picks if p.id.startswith("w")] == ["w15"]  # the class keeps one
    assert [p.id for p in picks if p.id.startswith("q")] == ["q9"]
    assert picks[0].role == "main" and picks[0].id == "gr3"
    first = next(p for p in picks if p.id == "w15")
    assert first.rung == 2 and "fewest qubits" in first.reason


def test_the_choice_does_not_look_at_the_prediction_except_the_error_slot() -> None:
    base = [
        ("gr3", "grover", 3, 161, True),
        ("a1", "ae", 3, 92, True),
        ("a2", "ae", 4, 140, True),
        ("a3", "ae", 2, 43, True),
    ]
    right, _ = _pick(_rows(base))
    assert [p.id for p in right if p.id.startswith("a")] == ["a2", "a1"]  # 140, 92 gates
    # the first one does not change when it is wrong...
    flipped = [(*r[:4], False) if r[0] == "a2" else r for r in base]
    picks, _ = _pick(_rows(flipped))
    assert [p.id for p in picks if p.id.startswith("a")] == ["a2", "a1"]
    # ...and a wrong circuit within the qubit limit takes the second slot
    error = [(*r[:4], False) if r[0] == "a3" else r for r in base]
    picks, _ = _pick(_rows(error))
    second = [p for p in picks if p.id.startswith("a")][1]
    assert second.id == "a3" and second.role == "error"


def test_an_exception_takes_the_second_slot_with_its_reason() -> None:
    known = _rows(
        [
            ("gr3", "grover", 3, 161, True),
            ("n4", "qnn", 4, 75, True),
            ("n2", "qnn", 2, 37, True),
            ("n6", "qnn", 6, 130, True),
        ]
    )
    picks, _ = _pick(known, exceptions=[GalleryException("n2", "seeds disagree")])
    qnn = [p for p in picks if p.id.startswith("n")]
    assert [p.id for p in qnn] == ["n6", "n2"]
    assert qnn[1].reason.startswith("exception: seeds disagree") and qnn[1].rung == -1
    with pytest.raises(ValueError, match="not known test candidates"):
        _pick(known, exceptions=[GalleryException("zz", "x")])


def test_reserved_algorithms_use_the_whole_ladder() -> None:
    known = _rows([("gr3", "grover", 3, 161, True)])
    reserved = _rows([("h5", "hrs", 5, 437, False), ("h9", "hrs", 9, 1710, False)])
    picks, _ = _pick(known, reserved)
    hrs = [p for p in picks if p.role == "reserved"]
    assert [p.id for p in hrs] == ["h5"] and hrs[0].protocol == "abierto" and hrs[0].rung == 1


def test_seed_columns_read_the_saved_results() -> None:
    rows = pd.DataFrame({"id": ["a", "b", "u"], "y_algoritmo": [0, 1, -1]})
    probabilities = np.zeros((3, 3, 2))
    probabilities[:, 0, 0] = 1  # a: right in every seed
    probabilities[:2, 1, 0] = 1  # b: wrong in seeds 100 and 101
    probabilities[2, 1, 1] = 1
    probabilities[:, 2, 1] = 1
    predictions = SimpleNamespace(
        ids=["a", "b", "u"], seeds=(100, 101, 102), algorithm=probabilities
    )
    unknowns = {
        seed: pd.DataFrame(
            {"id": ["a", "b", "u"], "aceptado_mahalanobis": [True, True, seed == 100]}
        )
        for seed in (100, 101, 102)
    }
    out = seed_columns(rows, predictions, unknowns, 100, ("c0", "c1"))
    assert list(out["pred_ref"]) == ["c0", "c0", "c1"]
    assert out.loc[0, "correct_ref"] and not out.loc[1, "correct_ref"]
    assert list(out["correct_seeds"][:2]) == [3, 1] and pd.isna(out.loc[2, "correct_seeds"])
    assert list(out["unknown_seeds"]) == [0, 0, 2]


# ---- the export of this machine against results/final/RESUMEN.md ------------------------


def _final_export(repo_root: Path) -> dict:
    path = repo_root / "exports" / "demo" / "final" / "global.json"
    report = repo_root / "results" / "final" / "RESUMEN.md"
    if not path.is_file() or not report.is_file():
        pytest.skip("no final export or final report here")
    return json.loads(path.read_text(encoding="utf-8"))


def _gnn_row(report: str, protocol: str) -> list[str]:
    """Cells of the GNN row of the algorithm table of ``protocol`` in RESUMEN.md."""
    section = report.split(f"### `{protocol}`", 1)[1]
    line = next(x for x in section.splitlines() if x.startswith("| GNN |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_final_export_matches_the_final_report(repo_root: Path) -> None:
    """Three figures of the export (read from results/final) equal the ones written in
    RESUMEN.md: F1 macro of the GNN in aleatorio and in abierto, and comparison C1."""
    data = _final_export(repo_root)
    report = (repo_root / "results" / "final" / "RESUMEN.md").read_text(encoding="utf-8")
    metrics = data["final_metrics"]["data"]

    def f1(protocol: str) -> dict:
        return next(
            m
            for m in metrics
            if (m["protocolo"], m["modelo"], m["cabeza"], m["metrica"])
            == (protocol, "gnn", "algoritmo", "f1_macro")
        )

    for protocol in ("aleatorio", "abierto"):
        cells = _gnn_row(report, protocol)
        mean, std = (float(v) for v in re.findall(r"[\d.]+", cells[3]))
        row = f1(protocol)
        assert f"{100 * row['media']:.1f}" == f"{mean:.1f}"
        assert f"{100 * row['desviacion']:.1f}" == f"{std:.1f}"
        assert int(cells[2]) == row["n"]
    c1 = next(c for c in data["comparisons"]["data"] if c["id"] == "C1")
    line = next(x for x in report.splitlines() if x.startswith("| C1 |"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert f"{100 * c1['valor_modelo']:.1f}" == cells[4]
    assert f"{100 * c1['valor_rival']:.1f}" == cells[5]
    assert f"{100 * c1['diferencia']:.2f}" == cells[6]


def test_final_export_provenance_and_reference_models(repo_root: Path) -> None:
    """Test figures are final or posterior; the gallery names its protocol and seeds."""
    from qcclass.demo.exportar import check_privacy, check_provenance

    data = _final_export(repo_root)
    output = repo_root / "exports" / "demo" / "final"
    check_provenance(output)
    check_privacy(output)
    assert not data["provisional"]
    assert [(m["protocol"], m["seed"]) for m in data["reference_models"]] == [
        ("aleatorio", 100),
        ("abierto", 100),
    ]
    for entry in data["gallery"]:
        circuit = json.loads((output / entry["path"]).read_text(encoding="utf-8"))
        assert circuit["provenance"] == "posterior" and circuit["parts"]
        protocols = {p["protocol"] for p in circuit["parts"]}
        assert "abierto" in protocols  # the unknown check is always abierto s100
        if entry["role"] not in ("unknown",):
            assert circuit["seeds"]["seeds"] == list(range(100, 110))
