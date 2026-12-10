"""Phase 19: the live inference service.

Without models: the safe QASM reading, the limits, the API and the worker pool with a fake
analyzer (errors, timeout, busy). With the final export and the models on the machine (skipped
otherwise): the analysis of the QASM of three circuits of the definitive export gives what the
export says, and nothing asks for the evaluation permit.
"""

import base64
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from qcclass.servicio import errores as e
from qcclass.servicio.api import create_app, read_body  # noqa: F401
from qcclass.servicio.configuracion import ServiceSettings, load_service_settings
from qcclass.servicio.qasm import check_supported, parse_qasm
from qcclass.servicio.trabajadores import WorkerPool

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "exports" / "demo" / "final"
CIRCUITS = FINAL / "circuitos"
STATE = REPO / "exports" / "servicio" / "estado.npz"

QASM2 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
measure q -> c;
"""
QASM3 = """OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""


def settings(**changes: Any) -> ServiceSettings:
    base = load_service_settings(REPO / "configs" / "servicio.yaml", REPO)
    import dataclasses

    return dataclasses.replace(base, **changes)


def code_of(call: Any) -> str:
    with pytest.raises(e.ServiceError) as caught:
        call()
    return caught.value.code


# --- reading QASM --------------------------------------------------------------------------


def test_valid_qasm_2_and_3() -> None:
    assert parse_qasm(QASM2).version == "2"
    assert parse_qasm(QASM3).version == "3"
    check_supported(parse_qasm(QASM3).circuit)  # final measurements are removed, not refused


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("  // nothing\n", "empty_file"),
        ("qreg q[1];", "invalid_qasm"),
        ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nfoo q[0];', "invalid_qasm"),
        ('OPENQASM 2.0;\ninclude "/etc/passwd";\nqreg q[1];', "include_not_allowed"),
        ('OPENQASM 2.0;\ninclude "../secret.inc";\nqreg q[1];', "include_not_allowed"),
        ('OPENQASM 3;\ninclude "other.inc";\nqubit q;', "include_not_allowed"),
        ("OPENQASM 2.0;\ninclude qelib1.inc;\nqreg q[1];", "invalid_qasm"),
        ('OPENQASM 2.0;\ninclude "stdgates.inc";\nqreg q[1];', "invalid_qasm"),
    ],
)
def test_bad_qasm(text: str, code: str) -> None:
    assert code_of(lambda: parse_qasm(text)) == code


def test_include_inside_a_comment_is_ignored() -> None:
    text = '// include "/etc/passwd";\nOPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nx q[0];'
    assert parse_qasm(text).circuit.num_qubits == 1


@pytest.mark.parametrize(
    "body",
    [
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
        "h q[0];\nmeasure q[0]->c[0];\nx q[0];",
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];\nreset q[0];',
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nif(c==1) x q[0];',
    ],
)
def test_non_unitary_operations_are_refused(body: str) -> None:
    parsed = parse_qasm(body)
    assert code_of(lambda: check_supported(parsed.circuit)) == "unsupported_operations"


# --- worker pool and API with a fake analyzer ------------------------------------------------


class FakeAnalyzer:
    info = {"fake": True}

    def analyze(self, data: bytes) -> bytes:
        if data == b"slow":
            time.sleep(30)
        if data == b"bad":
            raise e.error(e.INVALID_QASM, "no good")
        if data == b"boom":
            raise RuntimeError("secret content must not leak")
        return json.dumps({"size": len(data)}).encode()


def make_fake(_: ServiceSettings) -> FakeAnalyzer:
    return FakeAnalyzer()


META = {
    "limits": {},
    "dataset": {},
    "commit": "x",
    "code_dirty": False,
}


@pytest.fixture
def client() -> Any:
    config = settings(workers=1, queue_size=0, timeout_seconds=1.5, queue_wait_seconds=0.5)
    pool = WorkerPool(config, factory=f"{__name__}:make_fake", start_method="fork")
    with TestClient(create_app(config, pool, META)) as test_client:
        yield test_client


def post(client: TestClient, body: bytes, **headers: str) -> Any:
    return client.post("/v1/analyze", content=body, headers=headers)


def test_health_and_answer(client: TestClient) -> None:
    health = client.get("/v1/health").json()
    assert health["status"] == "ok"
    assert health["schema_version"] == "0.2.2"
    assert post(client, b"abc").json() == {"size": 3}


def test_error_shapes(client: TestClient) -> None:
    empty = post(client, b"  \n")
    assert (empty.status_code, empty.json()["error"]["code"]) == (400, "empty_file")
    bad = post(client, b"bad")
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "invalid_qasm")
    crash = post(client, b"boom")
    assert crash.status_code == 500
    assert "secret" not in crash.text
    assert post(client, b"abc").status_code == 200  # the worker survived
    assert client.get("/v1/nothing").json()["error"]["code"] == "not_found"


def test_multipart_is_refused(client: TestClient) -> None:
    answer = client.post("/v1/analyze", files={"file": ("a.qasm", b"x")})
    assert (answer.status_code, answer.json()["error"]["code"]) == (415, "unsupported_media_type")


def test_file_too_large() -> None:
    config = settings(workers=1, max_bytes=100)
    pool = WorkerPool(config, factory=f"{__name__}:make_fake", start_method="fork")
    with TestClient(create_app(config, pool, META)) as test_client:
        answer = post(test_client, b"x" * 101)
        assert (answer.status_code, answer.json()["error"]["code"]) == (413, "file_too_large")
        assert post(test_client, b"x" * 100).status_code == 200


def test_timeout_stops_the_worker_and_it_is_replaced(client: TestClient) -> None:
    started = time.perf_counter()
    answer = post(client, b"slow")
    assert (answer.status_code, answer.json()["error"]["code"]) == (504, "timeout")
    assert time.perf_counter() - started < 10
    for _ in range(40):  # the replacement loads in the background
        if post(client, b"abc").status_code == 200:
            return
        time.sleep(0.25)
    raise AssertionError("the worker was not replaced")


def test_busy_when_no_worker_is_free() -> None:
    import threading

    config = settings(workers=1, queue_size=0, timeout_seconds=3, queue_wait_seconds=0.2)
    pool = WorkerPool(config, factory=f"{__name__}:make_fake", start_method="fork")
    with TestClient(create_app(config, pool, META)) as test_client:
        first = threading.Thread(target=lambda: post(test_client, b"slow"))
        first.start()
        time.sleep(0.5)
        answer = post(test_client, b"abc")
        assert (answer.status_code, answer.json()["error"]["code"]) == (503, "busy")
        first.join()


def test_cors_only_for_configured_origins(client: TestClient) -> None:
    def preflight(origin: str) -> Any:
        return client.options(
            "/v1/analyze",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )

    assert preflight("http://localhost:5173").headers["access-control-allow-origin"] == (
        "http://localhost:5173"
    )
    assert preflight("http://localhost:4173").headers["access-control-allow-origin"] == (
        "http://localhost:4173"
    )
    assert "access-control-allow-origin" not in preflight("http://evil.example").headers


def test_wildcard_cors_is_not_accepted(tmp_path: Path) -> None:
    from qcclass.config import ConfigError

    text = (REPO / "configs" / "servicio.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "servicio.yaml"
    bad.write_text(re.sub(r"cors: \[.*\]", 'cors: ["*"]', text))
    with pytest.raises(ConfigError):
        load_service_settings(bad, REPO)


# --- real models -----------------------------------------------------------------------------

needs_models = pytest.mark.skipif(
    not (CIRCUITS.is_dir() and STATE.is_file()),
    reason="the definitive export or the service state is not on this machine",
)
SLUGS = ["main_grover_grover_n3_o440954086", "class_qft_qft_n9_p0", "class_vqe_su2_vqe_su2_n6_p0"]


@pytest.fixture(scope="module")
def analyzer() -> Any:
    from qcclass.servicio.analisis import Analyzer

    return Analyzer(settings(torch_threads=2))


def tensors(trace: dict[str, Any], blob: bytes) -> dict[str, np.ndarray]:
    return {
        t["name"]: np.frombuffer(
            blob, dtype="<f2", count=int(np.prod(t["shape"])), offset=t["offset"]
        ).reshape(t["shape"])
        for t in trace["tensors"]
    }


@needs_models
@pytest.mark.parametrize("slug", SLUGS)
def test_live_answer_matches_the_export(analyzer: Any, slug: str) -> None:
    exported = json.loads((CIRCUITS / slug / "circuito.json").read_text(encoding="utf-8"))
    live = json.loads(analyzer.analyze(exported["original"]["qasm"].encode("utf-8")))
    assert live["schema_version"] == "0.2.2"  # the export is regenerated at the close
    assert live["provenance"] == "live"
    # what an uploaded circuit does not have
    assert live["prediction"]["algorithm"]["true"] is None
    assert live["explanation_true_class"] is None
    assert live["explanation_occlusion"] is None
    assert live["unknown"]["map_position"] is None
    # what it has, equal to the export
    a, b = live["prediction"], exported["prediction"]
    assert a["algorithm"]["predicted"] == b["algorithm"]["predicted"]
    assert a["family"]["predicted"] == b["family"]["predicted"]
    np.testing.assert_allclose(
        a["algorithm"]["probabilities"], b["algorithm"]["probabilities"], atol=1e-4
    )
    np.testing.assert_allclose(
        a["family"]["probabilities"], b["family"]["probabilities"], atol=1e-4
    )
    assert live["canonical"]["gates"] == exported["canonical"]["gates"]
    assert live["graph"]["edges"] == exported["graph"]["edges"]
    for key in ("mean", "std"):
        np.testing.assert_allclose(
            live["explanation"]["gates"][key],
            exported["explanation"]["gates"][key],
            atol=2e-3,
            rtol=1e-2,
        )
    assert live["unknown"]["verdict"] == exported["unknown"]["verdict"]
    np.testing.assert_allclose(
        [d["distance"] for d in live["unknown"]["distances"]],
        [d["distance"] for d in exported["unknown"]["distances"]],
        rtol=1e-3,
    )
    blob = (CIRCUITS / slug / "trazas.bin").read_bytes()
    mine = tensors(live["trace"], base64.b64decode(live["trace"]["binary_base64"]))
    theirs = tensors(exported["trace"], blob)
    assert mine.keys() == theirs.keys()
    for name, array in theirs.items():
        np.testing.assert_allclose(
            mine[name].astype(float), array.astype(float), atol=2e-2, rtol=2e-2
        )
    # the votes: the exported circuit says how many seeds were right
    votes = live["live"]
    assert len(votes["votes"]) == 10
    if exported["prediction"]["algorithm"]["correct"]:
        assert votes["agreeing"] == exported["seeds"]["correct"]


@needs_models
def test_a_circuit_with_gate_definitions_flattens_as_the_export(analyzer: Any) -> None:
    """The generated random circuit (QASM 3 with its own gate definitions) gives the same gates,
    graph and input features; its exported prediction is by the ``abierto`` model (it is an
    unknown there), so only the structure is compared."""
    exported = json.loads(
        (CIRCUITS / "unknown_aleatorio_generado" / "circuito.json").read_text(encoding="utf-8")
    )
    live = json.loads(analyzer.analyze(exported["original"]["qasm"].encode("utf-8")))
    assert live["canonical"]["gates"] == exported["canonical"]["gates"]
    assert live["graph"]["edges"] == exported["graph"]["edges"]
    assert live["graph"]["node_features_tensor"] == exported["graph"]["node_features_tensor"]


@needs_models
def test_oversized_and_flat_circuits_are_refused(analyzer: Any) -> None:
    head = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
    big = f"{head}qreg q[{analyzer.limits.max_qubits + 1}];\nx q[0];\n"
    assert code_of(lambda: analyzer.analyze(big.encode())) == "circuit_too_large"
    many = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n' + "x q[0];\n" * (
        analyzer.limits.max_gates + 1
    )
    assert code_of(lambda: analyzer.analyze(many.encode())) == "circuit_too_large"
    barrier = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nbarrier q[0];\n'
    assert code_of(lambda: analyzer.analyze(barrier.encode())) == "no_gates"
    assert code_of(lambda: analyzer.analyze(b"\xff\xfe\x00")) == "invalid_qasm"


@needs_models
def test_the_analysis_never_asks_for_the_evaluation_permit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qcclass import versionado
    from qcclass.servicio.analisis import Analyzer

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the live service asked for the evaluation permit")

    for name in ("final_evaluation_permit", "posterior_permit"):
        monkeypatch.setattr(versionado, name, forbidden)
    original = versionado.split_ids

    def only_open_sets(config: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        assert name not in ("test", "desconocido"), f"the service read the set {name}"
        return original(config, name, *args, **kwargs)

    monkeypatch.setattr(versionado, "split_ids", only_open_sets)
    exported = json.loads((CIRCUITS / SLUGS[0] / "circuito.json").read_text(encoding="utf-8"))
    Analyzer(settings(torch_threads=2)).analyze(exported["original"]["qasm"].encode())


@needs_models
def test_the_threshold_is_the_one_stored_by_phase_16(analyzer: Any) -> None:
    """The detector's threshold is the saved one, not what the CPU refit gives (the phase 16
    was computed on a GPU); the refit only has to reproduce it within the tolerance."""
    from qcclass.final.ejecutar import phase16_summary
    from qcclass.servicio.analisis import _paths

    config, _, _, final = _paths(settings())
    summary = phase16_summary(config)
    stored = summary["desconocidos"]["umbrales"]["mahalanobis"]["por_semilla"][
        list(summary["semillas"]).index(final.reference_seed)
    ]
    assert analyzer.context.detector.threshold == float(stored)
