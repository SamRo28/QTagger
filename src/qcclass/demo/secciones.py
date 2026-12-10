"""Sections of ``global.json`` added by schema 0.2.0 (requests P5-P11 of QTaggerDemo).

* :func:`levels_example` (P5): one group of the train split of ``aleatorio`` in its four
  levels, chosen by a rule of the configuration (``niveles``), with each circuit flattened
  (F2) and laid out in columns as the gallery does.
* :func:`training_section` (P6-P9, P11): the search configuration and space
  (``gnn_busqueda.yaml``), the fixed training settings (that file and the code), the
  cross-validation blocks of the pool, what was done after the search (read from the results
  of phases 13, 15 and 17, not from the plan) and the machines by alias.
* :func:`optuna_trials` (P10): one typed row per trial of the phase 12 search, from its
  report (``historial.csv``) plus the intermediate values kept in the Optuna storage.

Nothing here reads test: the levels example comes from train, the rest from configurations,
reports and the access log. Machines carry no address, user name or path (the web is
public): only their alias, memory, device and role.
"""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from qcclass.circuitos import qpy_path, read_qpy
from qcclass.config import DatasetConfig, SplitsConfig
from qcclass.demo import esquema as s
from qcclass.demo.disposicion import columns
from qcclass.formatos.comun import gate_sequence

LEVELS = ("alg", "indep", "nativegates", "mapped")
LEVELS_SPLIT = "train"
LEVELS_PROTOCOL = "aleatorio"
STATES = {"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "failed", "RUNNING": "running"}
FAIL_REASONS = ("techo_tiempo", "divergencia", "error")
N_BLOCKS = 5
FINAL_EXPERIMENT = "evaluacion_final"


# --------------------------------------------------------------------------------------------
# P5: one group in its four levels
# --------------------------------------------------------------------------------------------


def _view(config: DatasetConfig, row: pd.Series, span: bool) -> s.LevelView:
    circuit = read_qpy(qpy_path(config.rutas.raiz / row["ruta_canonical"]))
    gates = gate_sequence(circuit)
    placed = columns([g.qubits for g in gates], circuit.num_qubits, span=span)
    counts = pd.Series([g.name for g in gates]).value_counts().sort_index()
    return s.LevelView(
        level=row["nivel"],
        id=row["id"],
        num_qubits=circuit.num_qubits,
        num_gates=len(gates),
        depth=circuit.depth(),
        gate_counts={str(k): int(v) for k, v in counts.items()},
        canonical=s.CanonicalCircuit(
            num_columns=max(placed) + 1 if placed else 0,
            gates=[
                s.CanonicalGate(
                    node=i,
                    name=g.name,
                    qubits=list(g.qubits),
                    column=placed[i],
                    angle=None if g.angle is None else round(g.angle, 6),
                    block=None,
                )
                for i, g in enumerate(gates)
            ],
            block_extents=[],
            blocks_known=False,
        ),
    )


def level_rows(config: DatasetConfig, splits: SplitsConfig, experiment: str) -> pd.DataFrame:
    """Rows of the train split of ``aleatorio`` (no evaluation-only variants)."""
    from qcclass.data.particiones import candidate_rows
    from qcclass.metadatos import METADATA_COLUMNS, read_table
    from qcclass.versionado import split_ids

    table = split_ids(config, LEVELS_PROTOCOL, [LEVELS_SPLIT], experiment=experiment)
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    rows = candidate_rows(config, splits, metadata).drop(columns="solo_evaluacion")
    rows = rows.merge(table, on="id", how="inner", validate="one_to_one")
    return rows[~rows["solo_evaluacion"] & (rows["ruta_canonical"] != "")]


@dataclass(frozen=True)
class LevelRule:
    """Which group shows the four levels (P5): the readability of the gallery (phase 11b)
    and a routing step that can be seen (the mapped circuit has more two-qubit gates than
    the nativegates one: the SWAPs added by routing)."""

    variant: str  # compiler variant of the four circuits
    max_qubits: int
    min_gates: int  # every level within [min_gates, max_gates]
    max_gates: int
    target_gates: int  # the mapped circuit closest to it

    def text(self) -> str:
        return (
            f"train group of '{LEVELS_PROTOCOL}' with the four levels (compiler variant "
            f"{self.variant}), at most {self.max_qubits} qubits and {self.min_gates}-"
            f"{self.max_gates} gates at every level (readability of the gallery), whose mapped "
            "circuit has more two-qubit gates than the nativegates one (SWAPs added by "
            f"routing); the one whose mapped circuit is closest to {self.target_gates} gates "
            "(ties: group id)"
        )


def choose_level_group(
    rows: pd.DataFrame, rule: LevelRule, two_qubit: Callable[[pd.Series], int]
) -> pd.DataFrame:
    """The four rows (one per level) of the group chosen by ``rule``; ``two_qubit`` counts
    the two-qubit gates of a row's circuit (read only for the readable candidates).

    Raises:
        ValueError: if no group qualifies.
    """
    chosen = rows[rows["variante_comp"] == rule.variant]
    chosen = chosen.sort_values("id").drop_duplicates(["group_id", "nivel"])
    chosen = chosen.assign(
        puertas=chosen["n_puertas"].astype(int), cubits=chosen["n_qubits"].astype(int)
    )
    candidates = []
    for group_id, group in chosen.groupby("group_id"):
        group = group.set_index("nivel")
        if set(group.index) != set(LEVELS) or group["cubits"].max() > rule.max_qubits:
            continue
        if not group["puertas"].between(rule.min_gates, rule.max_gates).all():
            continue
        mapped, native = group.loc["mapped"], group.loc["nativegates"]
        if two_qubit(mapped) > two_qubit(native):
            candidates.append((abs(int(mapped["puertas"]) - rule.target_gates), str(group_id)))
    if not candidates:
        raise ValueError(f"no train group has the four levels under the rule: {rule.text()}")
    best = min(candidates)[1]
    group = chosen[chosen["group_id"] == best]
    return group.set_index("nivel").loc[list(LEVELS)].reset_index()


def levels_example(
    config: DatasetConfig,
    splits: SplitsConfig,
    *,
    rule: LevelRule,
    span: bool,
    experiment: str,
) -> s.LevelsExample:
    """The group of :func:`choose_level_group` with its four F2 views."""

    def two_qubit(row: pd.Series) -> int:
        circuit = read_qpy(qpy_path(config.rutas.raiz / row["ruta_canonical"]))
        return sum(1 for gate in gate_sequence(circuit) if len(gate.qubits) == 2)

    group = choose_level_group(level_rows(config, splits, experiment), rule, two_qubit)
    first = group.iloc[0]
    return s.LevelsExample(
        group_id=str(first["group_id"]),
        algorithm=str(first["algoritmo"]),
        class_label=str(first["clase"]) or None,
        family=str(first["familia"]) or None,
        split=LEVELS_SPLIT,
        selection=rule.text(),
        levels=[_view(config, row, span) for _, row in group.iterrows()],
    )


# --------------------------------------------------------------------------------------------
# P10: the trials of the search
# --------------------------------------------------------------------------------------------


def _value(cell: Any) -> Any:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    return cell.item() if hasattr(cell, "item") else cell


def _int(cell: Any) -> int | None:
    value = _value(cell)
    return None if value is None else int(value)


def _pct(cell: Any) -> float | None:
    """An F1 of the search (a fraction, as Optuna keeps it) in %, like the phase metrics."""
    value = _value(cell)
    return None if value is None else round(100 * float(value), 4)


def _stamp(cell: Any, zone: ZoneInfo) -> str | None:
    """A time of the Optuna storage (no offset: the clock of the storage machine, in
    ``zone``) as ISO 8601 with its offset."""
    value = _value(cell)
    if value is None:
        return None
    moment = datetime.fromisoformat(str(value))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=zone)
    return moment.isoformat(timespec="seconds")


def optuna_trials(
    history: Path, intermediate: dict[int, dict[int, float]], zone: ZoneInfo
) -> list[s.OptunaTrial]:
    """Every trial of ``historial.csv`` with its intermediate values (trial number -> step ->
    value, read from the Optuna storage by :func:`intermediate_values`). F1 values in %;
    times with the offset of ``zone`` (time zone of the storage machine)."""
    table = pd.read_csv(history)
    rows = []
    for row in table.to_dict("records"):
        number = int(row["intento"])
        state = STATES[str(row["estado"])]
        reason = _value(row.get("motivo"))
        if state == "failed" and reason not in FAIL_REASONS:
            raise ValueError(f"trial {number}: unknown failure reason {reason!r}")
        blocks = json.loads(row["f1_bloques"]) if isinstance(row.get("f1_bloques"), str) else []
        blocks = [_pct(b) for b in blocks]
        if len(blocks) > N_BLOCKS:
            raise ValueError(f"trial {number}: {len(blocks)} block values")
        rows.append(
            s.OptunaTrial(
                number=number,
                state=state,  # type: ignore[arg-type]
                fail_reason=reason if state == "failed" else None,
                machine=_value(row.get("equipo")),
                started_at=_stamp(row.get("inicio"), zone),
                finished_at=_stamp(row.get("fin"), zone),
                hours=_value(row.get("horas")),
                params={
                    k.removeprefix("param_"): _value(v)
                    for k, v in row.items()
                    if k.startswith("param_")
                },
                value=_pct(row.get("f1_algoritmo")),
                value_family=_pct(row.get("f1_familia")),
                block_values=[*blocks, *[None] * (N_BLOCKS - len(blocks))],
                intermediate=[
                    s.IntermediateValue(step=step, value=_pct(value))  # type: ignore[arg-type]
                    for step, value in sorted(intermediate.get(number, {}).items())
                ],
                duplicate_of=_int(row.get("repite_intento")),
                requeued_from=_int(row.get("reencolado_de")),
                best_so_far=_pct(row.get("mejor_hasta_ahora")),
            )
        )
    return rows


def intermediate_values(study: Any) -> dict[int, dict[int, float]]:
    """Trial number -> step -> intermediate value of an Optuna study (read only)."""
    return {
        t.number: {int(k): float(v) for k, v in t.intermediate_values.items()}
        for t in study.get_trials(deepcopy=False)
    }


# --------------------------------------------------------------------------------------------
# P6-P9, P11: how QTagger learns
# --------------------------------------------------------------------------------------------


def search_settings(search: Any, trials: list[s.OptunaTrial], workers: list[s.Worker]) -> Any:
    """P6: the search as configured, with its first start and its deadline."""
    import optuna

    from qcclass.entrenamiento.bloques import CV_PROTOCOL
    from qcclass.entrenamiento.busqueda_gnn import BLOCK_STEP_OFFSET

    starts = [datetime.fromisoformat(t.started_at) for t in trials if t.started_at]
    first = min(starts)
    zone = first.tzinfo
    deadline = (first.astimezone(UTC) + timedelta(hours=search.max_hours)).astimezone(zone)
    return s.SearchSettings(
        study=search.name,
        protocol=CV_PROTOCOL,
        objective=s.Objective(
            metric="f1_macro_algorithm",
            aggregation="mean over the cross-validation blocks",
            secondary=["f1_macro_family"],
        ),
        sampler=s.Sampler(
            name="TPE",
            n_startup_trials=int(optuna.samplers.TPESampler()._n_startup_trials),
            constant_liar=True,
            seeded_per_worker=True,
            seed=search.seed,
        ),
        pruner=s.Pruner(
            name="median",
            after_complete_trials=search.pruning_startup,
            checkpoints=(
                f"block 0 every {search.report_every} epochs (step = % of its epochs), then "
                f"the running mean after each block (step {BLOCK_STEP_OFFSET} + block)"
            ),
        ),
        limits=s.SearchLimits(
            max_trials=search.trials,
            time_limit_hours=search.max_hours,
            skip_if_cannot_finish=True,
            forecast_overhead=search.overhead,
        ),
        workers=workers,
        started_at=first.isoformat(timespec="seconds"),
        deadline=deadline.isoformat(timespec="seconds"),
    )


def search_space(search: Any) -> list[s.SpaceParameter]:
    """P7: every searched hyperparameter with its range or values."""
    out = []
    for name, spec in search.space.items():
        kind = spec["tipo"]
        if kind == "categorica":
            out.append(
                s.SpaceParameter(name=name, kind="choice", log=False, values=spec["valores"])
            )
        elif kind == "fijo":
            out.append(
                s.SpaceParameter(name=name, kind="choice", log=False, values=[spec["valor"]])
            )
        else:
            out.append(
                s.SpaceParameter(
                    name=name,
                    kind="int_range" if kind == "int" else "float_range",
                    log=bool(spec.get("log", False)),
                    low=int(spec["min"]) if kind == "int" else float(spec["min"]),
                    high=int(spec["max"]) if kind == "int" else float(spec["max"]),
                )
            )
    return out


def fixed_training(search: Any) -> s.FixedTraining:
    """P8: what every trial shares (fixed settings of the search plus what the code does)."""
    from qcclass.entrenamiento.gnn import TrainingSettings
    from qcclass.modelos.aristas import VARIANTS
    from qcclass.modelos.gnn import GNNConfig

    training = TrainingSettings.from_mapping(
        {
            "epocas": 1,
            "tasa_aprendizaje": 1e-3,
            "regularizacion_pesos": 0.0,
            **search.fixed_training,
        }
    )
    model = GNNConfig.from_mapping(
        dict(search.fixed_model), node_dim=1, edge_dim=1, num_classes=2, num_families=2
    )
    edges = VARIANTS[training.variante_aristas]
    return s.FixedTraining(
        optimizer="AdamW",
        schedule=s.Schedule(type="cosine", warmup_fraction=training.calentamiento, per="step"),
        node_budget=training.presupuesto_nodos,
        microbatching=True,
        class_weights=True,
        label_smoothing=0.0,
        precision=training.tipo_precision_mixta if training.precision_mixta else "float32",
        residual=True,
        normalization="batch",
        jumping_knowledge=model.jumping_knowledge,
        attention_heads=model.cabezas_atencion,
        edges=s.EdgeSettings(both_directions=edges.reverse, direction_attribute=edges.direction),
        loss="L_alg + λ·L_fam (weighted cross-entropies; λ = lambda_familia)",
        evaluate_every_epochs=training.evaluar_cada,
    )


def cross_validation(pool_rows: pd.DataFrame) -> s.CrossValidation:
    """P9: groups and circuits of every block of the pool (train + val of aleatorio)."""
    blocks = pool_rows.groupby("bloque").agg(
        groups=("group_id", "nunique"), circuits=("id", "size")
    )
    return s.CrossValidation(
        n_blocks=len(blocks),
        stratified_by="label",
        grouped_by="group_id",
        seeds_per_block=1,
        blocks=[
            s.CrossValidationBlock(block=int(b), groups=int(r.groups), circuits=int(r.circuits))
            for b, r in blocks.sort_index().iterrows()
        ],
    )


def test_evaluations(access_log: Path) -> int:
    """Final evaluations that read test: distinct runs of ``evaluar-final`` in the log (a
    relaunch that continues a run is the same one)."""
    runs = set()
    for line in access_log.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) > 1 and fields[1] == FINAL_EXPERIMENT:
            for field in fields:
                if field.startswith("ejecucion="):
                    runs.add(field.removeprefix("ejecucion=").split(" ")[0])
    return len(runs)


def after_search(
    final_models: Path, train_only: Iterable[str], ablation_runs: Path, access_log: Path
) -> s.AfterSearch:
    """P11: seeds and protocols of the GNN models the final evaluation read
    (``results/final/modelos.json``), their data (``solo_train`` of the final models
    configuration), the final evaluations in the access log and the ablations run."""
    evaluated = json.loads(final_models.read_text(encoding="utf-8"))
    gnn = [k.split("/") for k in evaluated if k.startswith("gnn/")]
    seeds = sorted({int(parts[2].removeprefix("s")) for parts in gnn})
    protocols = sorted({parts[1] for parts in gnn})
    only_train = set(train_only)
    variants = pd.read_csv(ablation_runs)["variante"].unique()
    return s.AfterSearch(
        final_seeds=seeds,
        final_training={p: "train" if p in only_train else "train + val" for p in protocols},
        test_evaluations=test_evaluations(access_log),
        ablations=sorted(str(v) for v in variants if v != "completo"),
    )


def machines(entries: list[dict[str, Any]]) -> list[s.Machine]:
    """P11: the machines of the configuration, by alias."""
    return [
        s.Machine(
            id=str(e["id"]),
            name=str(e["id"]),
            memory_gb=float(e["memoria_gb"]),
            gpu_memory_gb=None if e.get("memoria_gpu_gb") is None else float(e["memoria_gpu_gb"]),
            device_used=str(e["dispositivo"]),
            role=str(e["papel"]),
        )
        for e in entries
    ]


def workers(trials: list[s.OptunaTrial], fleet: list[s.Machine], precision: str) -> list[s.Worker]:
    """The machines that ran trials, with their device and the training precision."""
    used = sorted({t.machine for t in trials if t.machine})
    devices = {m.id: m.device_used for m in fleet}
    if missing := [m for m in used if m not in devices]:
        raise ValueError(f"machines {missing} ran trials but are not in equipos")
    return [s.Worker(machine=m, device=devices[m], precision=precision) for m in used]


__all__ = [
    "LevelRule",
    "after_search",
    "choose_level_group",
    "cross_validation",
    "fixed_training",
    "intermediate_values",
    "levels_example",
    "machines",
    "optuna_trials",
    "search_settings",
    "search_space",
    "test_evaluations",
    "workers",
]
