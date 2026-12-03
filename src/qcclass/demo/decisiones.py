"""Rows of the decision log (``docs/DECISIONES.md``) as :class:`~qcclass.demo.esquema.Decision`.

A row is a table line that starts with a date: ``| 2026-11-23 | phase | decision | reason |
alternative |``. An escaped ``\\|`` is part of the text, not a cell separator. The id of a
decision is the position of its row in the log, counted from 1.

Kept apart from :mod:`qcclass.demo.exportar` so that ``qcclass exportar-codigo`` reads the log
without loading the libraries of the demo export.
"""

import re
from pathlib import Path

from qcclass.demo import esquema as s

DECISIONS_FILE = Path("docs") / "DECISIONES.md"
DECISION_ROW = re.compile(r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|(.*)\|\s*$")
PIPE = re.compile(r"(?<!\\)\|")  # cell separator (an escaped \| is part of the text)


def parse_decisions(text: str) -> list[s.Decision]:
    """Every decision of the text of a decision log, in its order."""
    rows: list[s.Decision] = []
    for line in text.splitlines():
        if match := DECISION_ROW.match(line):
            cells = [c.strip().replace("\\|", "|") for c in PIPE.split(match.group(2))]
            if len(cells) >= 4:
                rows.append(
                    s.Decision(
                        id=len(rows) + 1,
                        date=match.group(1),
                        phase=cells[0],
                        decision=cells[1],
                        reason=cells[2],
                        alternative=" | ".join(cells[3:]),
                    )
                )
    return rows


def read_decisions(root: Path) -> list[s.Decision]:
    """Every decision of ``docs/DECISIONES.md`` under ``root``, in the order of the log."""
    return parse_decisions((Path(root) / DECISIONS_FILE).read_text(encoding="utf-8"))


__all__ = ["DECISIONS_FILE", "parse_decisions", "read_decisions"]
