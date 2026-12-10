"""Reading an uploaded OpenQASM 2 or 3 file safely.

The text is checked before any parser sees it: only the standard libraries
(``qelib1.inc``, ``stdgates.inc``) can be included, and the parsers are called so that they
read nothing from the disk (``include_path=()`` for OpenQASM 2; OpenQASM 3 only knows
``stdgates.inc``). After parsing, only unitary gates are accepted: no mid-circuit measurement,
reset, classical control, delay or unbound parameter, as the flattening of the dataset
(:func:`qcclass.data.normalizar.strip_non_unitary`) removes final measurements and barriers
and nothing else.
"""

import re
from dataclasses import dataclass

from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit import Gate

from qcclass.data.normalizar import strip_non_unitary
from qcclass.servicio import errores as e

ALLOWED_INCLUDES = ("qelib1.inc", "stdgates.inc")
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_HEADER = re.compile(r"^\s*OPENQASM\s+(\d+)(?:\.\d+)?\s*;")
_INCLUDE_WORD = re.compile(r"\binclude\b")
_INCLUDE = re.compile(r"""\binclude\s*(["'])([^"']*)\1\s*;""")
_MESSAGE_LIMIT = 300


@dataclass(frozen=True)
class ParsedQasm:
    """An uploaded circuit and the version of its OpenQASM."""

    circuit: QuantumCircuit
    version: str  # "2" or "3"


def _short(text: str) -> str:
    return " ".join(text.split())[:_MESSAGE_LIMIT]


def qasm_version(text: str) -> str:
    """``"2"`` or ``"3"`` from the ``OPENQASM`` header, once the includes were checked.

    Raises:
        ServiceError: ``empty_file`` for a file without code, ``invalid_qasm`` without a
            supported header, ``include_not_allowed`` for an include other than the standard
            libraries.
    """
    code = _COMMENTS.sub(" ", text)
    if not code.strip():
        raise e.error(e.EMPTY_FILE, "The file is empty (it has no OpenQASM code).")
    header = _HEADER.match(code)
    if header is None or header.group(1) not in ("2", "3"):
        raise e.error(e.INVALID_QASM, "The file must start with 'OPENQASM 2.0;' or 'OPENQASM 3;'.")
    named = [match.group(2) for match in _INCLUDE.finditer(code)]
    if len(_INCLUDE_WORD.findall(code)) != len(named):
        raise e.error(e.INVALID_QASM, "An include statement is malformed.")
    if bad := sorted({name for name in named if name not in ALLOWED_INCLUDES}):
        raise e.error(
            e.INCLUDE_NOT_ALLOWED,
            f"Only the standard libraries can be included ({', '.join(ALLOWED_INCLUDES)}); "
            f"found {', '.join(repr(name) for name in bad)}.",
        )
    return header.group(1)


def parse_qasm(text: str) -> ParsedQasm:
    """The circuit of an OpenQASM 2 or 3 text.

    Raises:
        ServiceError: see :func:`qasm_version`; ``invalid_qasm`` if a parser rejects the text
            and ``unsupported_operations`` for an OpenQASM 3 feature the importer lacks.
    """
    version = qasm_version(text)
    try:
        if version == "2":
            circuit = qasm2.loads(text, include_path=())
        else:
            circuit = qasm3.loads(text)
    except qasm3.QASM3ImporterError as exc:
        message = _short(str(exc))
        if "stdgates" in message or "not currently supported" in message:
            raise e.error(
                e.UNSUPPORTED_OPERATIONS,
                f"OpenQASM 3 feature not supported: {message} (OpenQASM 3 files can only "
                "include 'stdgates.inc'; qelib1.inc belongs to OpenQASM 2).",
            ) from None
        raise e.error(e.INVALID_QASM, f"Not valid OpenQASM 3: {message}") from None
    except Exception as exc:  # the parsers raise their own error types
        message = _short(str(exc))
        if "stdgates.inc" in message:
            message += " (stdgates.inc belongs to OpenQASM 3; OpenQASM 2 uses qelib1.inc)"
        raise e.error(e.INVALID_QASM, f"Not valid OpenQASM {version}: {message}") from None
    if circuit.num_qubits == 0:
        raise e.error(e.INVALID_QASM, "The circuit has no qubits.")
    return ParsedQasm(circuit, version)


def check_supported(circuit: QuantumCircuit) -> None:
    """Only unitary gates, with every parameter bound, can be flattened like the dataset.

    Raises:
        ServiceError: ``unsupported_operations`` naming what is not accepted.
    """
    body = strip_non_unitary(circuit, drop_idle_qubits=False)
    if body.num_parameters:
        raise e.error(
            e.UNSUPPORTED_OPERATIONS,
            "The circuit has unbound parameters; give every gate a number.",
        )
    names = sorted({i.operation.name for i in body.data if not isinstance(i.operation, Gate)})
    if names:
        raise e.error(
            e.UNSUPPORTED_OPERATIONS,
            f"Operations that the flattening does not accept: {', '.join(names)}. Only unitary "
            "gates are supported (final measurements and barriers are removed; mid-circuit "
            "measurement, reset, classical control and delays are not).",
        )
