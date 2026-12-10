"""Rows of the decision log (``docs/DECISIONES.md``) as :class:`~qcclass.demo.esquema.Decision`.

A row is a table line that starts with a date: ``| 2026-11-23 | phase | decision | reason |
alternative |``. An escaped ``\\|`` is part of the text, not a cell separator. The id of a
decision is written at the start of its decision cell, ```D-<phase>-<nn>``` (schema 0.2.0,
P12 of the demo; :func:`add_ids` wrote those of the rows that existed): it never moves when
rows are inserted, and the exported text of the decision leaves it out.

Kept apart from :mod:`qcclass.demo.exportar` so that ``qcclass exportar-codigo`` reads the log
without loading the libraries of the demo export.
"""

import re
from pathlib import Path

from qcclass.demo import esquema as s

DECISIONS_FILE = Path("docs") / "DECISIONES.md"
DECISION_ROW = re.compile(r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|(.*)\|\s*$")
PIPE = re.compile(r"(?<!\\)\|")  # cell separator (an escaped \| is part of the text)
#: stable id of a row, ``D-<phase>-<nn>`` (P12 of the demo): the phase is the first token of
#: its phase cell (``G``, general, for ``—``) and ``nn`` its order within that phase. It is
#: written in the log, at the start of the decision cell, so it never moves with the rows.
DECISION_ID = re.compile(r"D-(?:\d+[a-z]?|M|G)-\d{2}")
ID_PREFIX = re.compile(r"`(D-[^`]*)` ")
GENERAL_PHASE = "G"


def id_phase(phase_cell: str) -> str:
    """Phase part of the id of a row with that phase cell."""
    token = phase_cell.split()[0] if phase_cell.split() else ""
    return GENERAL_PHASE if token in ("", "—") else token


def _decision_start(line: str) -> int:
    """Offset where the decision cell of a dated row starts (after ``| ``)."""
    pipes = [m.start() for m in PIPE.finditer(line)]
    start = pipes[2] + 1
    if line[start] != " ":
        raise ValueError(f"no space after the phase cell: {line[:60]}")
    return start + 1


def add_ids(text: str) -> str:
    """The log with an id at the start of every dated row that has none."""
    counts: dict[str, int] = {}
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not (match := DECISION_ROW.match(line)):
            continue
        phase = id_phase(PIPE.split(match.group(2))[0].strip())
        start = _decision_start(line)
        if ID_PREFIX.match(line, start):
            raise ValueError(f"line {i + 1} already has an id")
        counts[phase] = counts.get(phase, 0) + 1
        lines[i] = f"{line[:start]}`D-{phase}-{counts[phase]:02d}` {line[start:]}"
    return "\n".join(lines)


def strip_ids(text: str) -> str:
    """The log without the ids of its rows (inverse of :func:`add_ids`)."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if DECISION_ROW.match(line):
            start = _decision_start(line)
            if prefix := ID_PREFIX.match(line, start):
                lines[i] = line[:start] + line[prefix.end() :]
    return "\n".join(lines)


def parse_decisions(text: str) -> list[s.Decision]:
    """Every decision of the text of a decision log, in its order.

    Raises:
        ValueError: if a row has no id or repeats one.
    """
    rows: list[s.Decision] = []
    for number, line in enumerate(text.splitlines(), 1):
        if match := DECISION_ROW.match(line):
            cells = [c.strip().replace("\\|", "|") for c in PIPE.split(match.group(2))]
            if len(cells) >= 4:
                prefix = ID_PREFIX.match(cells[1] + " ")
                if not prefix or not DECISION_ID.fullmatch(prefix.group(1)):
                    raise ValueError(f"line {number}: decision row without its id (D-<fase>-<nn>)")
                if any(r.id == prefix.group(1) for r in rows):
                    raise ValueError(f"line {number}: repeated decision id {prefix.group(1)}")
                rows.append(
                    s.Decision(
                        id=prefix.group(1),
                        date=match.group(1),
                        phase=cells[0],
                        decision=cells[1][prefix.end() :].strip(),
                        reason=cells[2],
                        alternative=" | ".join(cells[3:]),
                    )
                )
    return rows


def read_decisions(root: Path) -> list[s.Decision]:
    """Every decision of ``docs/DECISIONES.md`` under ``root``, in the order of the log."""
    return parse_decisions((Path(root) / DECISIONS_FILE).read_text(encoding="utf-8"))


__all__ = [
    "DECISIONS_FILE",
    "add_ids",
    "parse_decisions",
    "read_decisions",
    "strip_ids",
]
