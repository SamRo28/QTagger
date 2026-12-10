"""Phases of the project for QTaggerDemo (``phases`` of ``global.json``, schema 0.2.0).

The source is ``docs/FASES.yaml`` (maintained by hand: every phase closing commit updates it,
``PLAN_Modelos.md``, phase 11b). Each entry has ``id``, ``grupo``, ``nombre``, ``estado``,
``inicio``, ``cierre``, ``commit_cierre`` (dates and commits from the git history),
``equipos``, optional ``horas_perdidas`` (entries ``equipo``, ``horas``, ``en_compute_hours``,
``causa``), ``metricas`` (``clave``, ``nombre``, ``valor``, ``desviacion``, ``unidad``,
``archivo``, ``procedencia``, ``destacada``) and ``experimentos_mlflow`` (the MLflow
experiments whose runs belong to the phase). :func:`load_phases` checks the file: the phases
in the plan's order, their group, the dates and commit their status needs, unique metric
keys, at most one headline per phase, a ``procedencia`` that agrees with the source
(:func:`provenance_of`), and that every metric figure (value and deviation) is
written as it is in its source file, which must be a report or a ``RESUMEN.md`` of the
repository.

Added at export time:

* ``compute_hours`` per machine (tag ``equipo``): the sum of the durations of the finished
  runs of the phase's experiments (running ones left out). A run tagged ``descartado=true``
  is not counted there: its hours become a ``lost_hours`` entry of its machine. The
  duration of a run is its own ``segundos_totales`` when it logged it (training time,
  without the time stopped before a resumption: in the phase 13 runner a relaunch closes
  the finished runs again and moves their end time), otherwise end minus start; ``null``
  when the phase has no experiment, or when ``horas_no_medidas`` says why its runs do not
  measure the work (``compute_hours_note``; the discarded runs still become lost hours);
* ``decision_ids``: the ids of the decisions section whose phase is the phase (the first
  token of the phase cell, so ``12 (anotado en la 10)`` belongs to 12).
"""

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from qcclass.demo import esquema as s

PHASE_ORDER = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "11b",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "17b",
    "18",
    "19",
)
GROUPS = {
    **dict.fromkeys(("1", "2", "3", "4", "5", "6", "7", "8"), "data"),
    **dict.fromkeys(("9", "10"), "foundations"),
    **dict.fromkeys(("11", "11b", "12"), "network"),
    **dict.fromkeys(("13", "14"), "understanding"),
    **dict.fromkeys(("15", "16", "17", "17b"), "verdict"),
    **dict.fromkeys(("18", "19"), "sharing"),
}
TIME_METRIC = "segundos_totales"
FINISHED_STATES = ("FINISHED", "FAILED", "KILLED")
UNKNOWN_MACHINE = "desconocido"


@dataclass(frozen=True)
class PhaseEntry:
    """One phase of ``docs/FASES.yaml`` before the export adds hours and decisions."""

    info: s.PhaseInfo
    experiments: tuple[str, ...]
    hours_not_measured: str | None = None  # why the runs do not measure the work


def _text(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, date) else str(value)


def _written_forms(number: float) -> set[str]:
    forms = {f"{number:g}", f"{number}", f"{number:.1f}", f"{number:.2f}", f"{number:+.2f}"}
    if float(number).is_integer():
        forms.add(str(int(number)))
    return forms


def _check_metric(metric: s.PhaseMetric, root: Path, phase: str) -> None:
    path = root / metric.source
    if not path.is_file():
        raise ValueError(f"phase {phase}, {metric.name}: {metric.source} does not exist")
    if not (path.name == "RESUMEN.md" or path.name.startswith("informe")):
        raise ValueError(f"phase {phase}, {metric.name}: {metric.source} is not a report")
    text = path.read_text(encoding="utf-8")
    for number in (metric.value, metric.std):
        if number is not None and not any(f in text for f in _written_forms(number)):
            raise ValueError(f"phase {phase}, {metric.name}: {number} is not in {metric.source}")


def provenance_of(source: str) -> str:
    """Provenance of a figure by the report it comes from: ``results/final/`` (``qcclass
    evaluar-final``) is final, ``results/posterior/`` is posterior, anything else (search,
    cross-validation, noise, dev) is validation: nothing else reads test."""
    if source.startswith("results/final/"):
        return "final"
    if source.startswith("results/posterior/"):
        return "posterior"
    return "validation"


def _phase_info(raw: dict[str, Any], phase: str, status: str) -> s.PhaseInfo:
    return s.PhaseInfo(
        id=phase,
        group=raw["grupo"],
        name=str(raw["nombre"]),
        status=status,
        started=_text(raw.get("inicio")),
        closed=_text(raw.get("cierre")),
        closing_commit=_text(raw.get("commit_cierre")),
        machines=[str(m) for m in raw.get("equipos") or []],
        lost_hours=[
            s.LostHours(
                machine=str(h["equipo"]),
                hours=float(h["horas"]),
                in_compute_hours=bool(h["en_compute_hours"]),
                cause=str(h["causa"]),
            )
            for h in raw.get("horas_perdidas") or []
        ],
        metrics=[
            s.PhaseMetric(
                key=str(m["clave"]),
                name=str(m["nombre"]),
                headline=bool(m.get("destacada", False)),
                provenance=m["procedencia"],
                value=m["valor"],
                std=m.get("desviacion"),
                unit=str(m["unidad"]),
                source=str(m["archivo"]),
            )
            for m in raw.get("metricas") or []
        ],
        compute_hours=None,
        decision_ids=[],
    )


def load_phases(path: Path, root: Path) -> list[PhaseEntry]:
    """Read and check ``docs/FASES.yaml`` (see the module docstring).

    Raises:
        ValueError: if the file breaks one of the rules.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    entries = []
    keys: set[str] = set()
    for raw in data["fases"]:
        phase = str(raw["id"])
        status = str(raw["estado"])
        try:
            info = _phase_info(raw, phase, status)
        except KeyError as exc:
            raise ValueError(f"phase {phase}: missing key {exc}") from exc
        if GROUPS.get(phase) != info.group:
            raise ValueError(
                f"phase {phase}: group {info.group}, the plan says {GROUPS.get(phase)}"
            )
        if status == "closed" and not (info.started and info.closed and info.closing_commit):
            raise ValueError(f"phase {phase}: a closed phase needs inicio, cierre and commit")
        if status == "running" and (not info.started or info.closed or info.closing_commit):
            raise ValueError(f"phase {phase}: a running phase has inicio and no cierre")
        if status == "pending" and (info.started or info.closed or info.metrics):
            raise ValueError(f"phase {phase}: a pending phase has no dates nor metrics")
        if sum(m.headline for m in info.metrics) > 1:
            raise ValueError(f"phase {phase}: more than one headline metric")
        for metric in info.metrics:
            expected = provenance_of(metric.source)
            if metric.provenance != expected:
                raise ValueError(
                    f"phase {phase}, {metric.key}: procedencia {metric.provenance}, but "
                    f"{metric.source} gives {expected}"
                )
            if metric.key in keys:
                raise ValueError(f"phase {phase}: metric key {metric.key} repeated")
            keys.add(metric.key)
            _check_metric(metric, root, phase)
        experiments = tuple(str(e) for e in raw.get("experimentos_mlflow") or ())
        unmeasured = raw.get("horas_no_medidas")
        entries.append(PhaseEntry(info, experiments, str(unmeasured) if unmeasured else None))
    order = tuple(e.info.id for e in entries)
    if order != PHASE_ORDER:
        raise ValueError(f"phases must be {PHASE_ORDER} in this order, got {order}")
    return entries


def run_hours(run: Any) -> float | None:
    """Hours of a finished run (see the module docstring); ``None`` while it runs."""
    if run.info.status not in FINISHED_STATES:
        return None
    seconds = run.data.metrics.get(TIME_METRIC)
    if seconds is not None and math.isfinite(seconds) and seconds >= 0:
        return seconds / 3600
    if not run.info.end_time:
        return None
    return (run.info.end_time - run.info.start_time) / 3.6e6


DISCARDED_TAG = "descartado"
DISCARD_REASON_TAG = "motivo_descarte"


def compute_hours(
    client: Any, experiments: tuple[str, ...], discarded: list[s.LostHours] | None = None
) -> dict[str, float] | None:
    """Hours per machine of the runs of ``experiments`` (``None`` without experiments); the
    runs tagged ``descartado=true`` are left out and appended to ``discarded``."""
    if not experiments:
        return None
    hours: dict[str, float] = {}
    for name in experiments:
        found = client.get_experiment_by_name(name)
        if found is None:
            raise ValueError(f"no MLflow experiment '{name}'")
        for run in client.search_runs([found.experiment_id], max_results=10000):
            value = run_hours(run)
            if value is None:
                continue
            machine = run.data.tags.get("equipo", UNKNOWN_MACHINE)
            if run.data.tags.get(DISCARDED_TAG) == "true":
                if discarded is not None:
                    reason = run.data.tags.get(DISCARD_REASON_TAG, "")
                    discarded.append(
                        s.LostHours(
                            machine=machine,
                            hours=round(value, 4),  # a discarded run may last seconds
                            in_compute_hours=False,
                            cause=f"discarded MLflow run {run.info.run_id[:8]}: {reason}".strip(),
                        )
                    )
                continue
            hours[machine] = hours.get(machine, 0.0) + value
    return {m: round(h, 2) for m, h in sorted(hours.items())}


def phase_of(cell: str) -> str:
    """Phase of a decision row: the first token of its phase cell."""
    return cell.split()[0] if cell.split() else ""


def phases_section(
    entries: list[PhaseEntry], decisions: list[s.Decision], client: Any
) -> s.Section:
    """The ``phases`` section of the global file."""
    rows = []
    for entry in entries:
        ids = [d.id for d in decisions if phase_of(d.phase) == entry.info.id]
        discarded: list[s.LostHours] = []
        hours = compute_hours(client, entry.experiments, discarded)
        if entry.hours_not_measured:
            hours = None
        rows.append(
            entry.info.model_copy(
                update={
                    "compute_hours": hours,
                    "compute_hours_note": entry.hours_not_measured,
                    "lost_hours": [*entry.info.lost_hours, *discarded],
                    "decision_ids": ids,
                }
            )
        )
    note = (
        "docs/FASES.yaml; compute_hours from the MLflow runs of each phase (segundos_totales "
        "when logged, otherwise end - start; running and discarded runs left out)"
    )
    return s.Section(status="available", note=note, data=rows)


__all__ = [
    "PhaseEntry",
    "compute_hours",
    "load_phases",
    "phase_of",
    "phases_section",
    "provenance_of",
    "run_hours",
]
