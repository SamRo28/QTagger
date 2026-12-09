"""The rows of the phase 17, real or rehearsal; the only place that reads the splits.

* **Real run** (``--evaluar-test``): the test of every protocol and the unknown circuits of
  ``abierto``, read with the permit of :func:`qcclass.versionado.final_evaluation_permit`
  (every read is logged in ``results/accesos_test.log``).
* **Rehearsal** (``--ensayo``): the same code with val in place of test, without the permit:
  only train and val are requested, so ``split_ids`` cannot hand over a protected set and
  nothing is logged. The unknown circuits are replaced by the val circuits of ``abierto``
  without an algorithm class (-1), which play both the unknowns and the -1 row. The figures
  of a rehearsal mean nothing (the models of four protocols were trained on that val): it only
  runs the code from end to end.

Every evaluated row gets a ``papel`` (role): ``conocido`` (an algorithm class),
``solo_familia`` (-1), ``desconocido`` (an unknown circuit of ``abierto``).
"""

import json
from dataclasses import dataclass

import pandas as pd

from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.data.particiones import VAL, candidate_rows
from qcclass.formatos.comun import NO_LABEL, LabelVocabulary
from qcclass.metadatos import METADATA_COLUMNS, read_table
from qcclass.versionado import (
    LABEL_VOCABULARY_FILE,
    PROTECTED_SETS,
    FinalEvaluationPermit,
    split_ids,
)

TEST, UNKNOWN_SET = "test", "desconocido"
KNOWN, FAMILY_ONLY, UNKNOWN = "conocido", "solo_familia", "desconocido"


class RehearsalLeakError(RuntimeError):
    """A protected set reached the rehearsal."""


@dataclass(frozen=True)
class Mode:
    """Real run or rehearsal."""

    rehearsal: bool
    permit: FinalEvaluationPermit | None = None

    @property
    def name(self) -> str:
        return "ensayo" if self.rehearsal else "final"

    @property
    def evaluated(self) -> str:
        """The set that plays the test."""
        return VAL if self.rehearsal else TEST


def vocabulary(config: DatasetConfig) -> LabelVocabulary:
    return LabelVocabulary.from_json(
        json.loads((config.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )


def _with_targets(rows: pd.DataFrame, labels: LabelVocabulary) -> pd.DataFrame:
    targets = [labels.targets(row) for row in rows.to_dict("records")]
    return rows.assign(y_algoritmo=[t[0] for t in targets], y_familia=[t[1] for t in targets])


def evaluated_rows(
    config: DatasetConfig,
    splits: SplitsConfig,
    protocol: str,
    mode: Mode,
    experiment: str,
    *,
    with_unknowns: bool = False,
) -> pd.DataFrame:
    """The evaluated rows of ``protocol`` (and, with ``with_unknowns``, the unknown circuits
    of ``abierto``), with targets and role, sorted by id.

    Raises:
        RehearsalLeakError: if a protected set reaches a rehearsal.
    """
    labels = vocabulary(config)
    if mode.rehearsal:
        table = split_ids(config, protocol, [VAL], experiment=experiment)
        if leaked := sorted(set(table["conjunto"]) & set(PROTECTED_SETS)):
            raise RehearsalLeakError(f"protected sets {leaked} reached the rehearsal")
    else:
        sets = [TEST, UNKNOWN_SET] if with_unknowns else [TEST]
        table = split_ids(config, protocol, sets, experiment=experiment, permit=mode.permit)
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata).drop(columns="solo_evaluacion")
    rows = rows.merge(table, on="id", how="inner", validate="one_to_one")
    rows = _with_targets(rows, labels)
    role = pd.Series(KNOWN, index=rows.index, dtype=object)
    role[rows["y_algoritmo"] == NO_LABEL] = FAMILY_ONLY
    role[rows["conjunto"] == UNKNOWN_SET] = UNKNOWN
    rows = rows.assign(papel=role, id_original=rows["id"])
    if mode.rehearsal and with_unknowns:  # the -1 circuits of val also play the unknowns
        stand_in = rows[rows["papel"] == FAMILY_ONLY].assign(papel=UNKNOWN)
        stand_in = stand_in.assign(id_original=stand_in["id"], id=stand_in["id"] + "#ensayo")
        rows = pd.concat([rows, stand_in], ignore_index=True)
    return rows.sort_values("id").reset_index(drop=True)
