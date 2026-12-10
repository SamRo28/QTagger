"""The final demo export (phase 18, task 3; ``qcclass exportar-demo`` without
``--provisional``).

* **Models.** The GNN final models of the two protocols (``aleatorio`` for the known
  circuits, ``abierto`` for the reserved ones and the unknown check), seeds 100-109, are read
  from ``results/modelos_finales/gnn/<protocol>/s<seed>/``; on a machine that does not have
  them they are downloaded from their MLflow run (experiment ``modelos_finales``, the backup
  of D-15-09). Every ``modelo.pt`` must have the SHA-256 that the final evaluation recorded
  in ``results/final/modelos.json``.
* **Reference network.** Traces, PCA of the layers, prediction, Mahalanobis distances and the
  place in the map come from one network per protocol, the first seed (100), fixed before
  looking at any result: traces of different networks cannot be averaged. The importances
  (integrated gradients and block occlusion) are the mean and the deviation over the 10
  seeds of the protocol, towards the classes of the reference network. A known circuit mixes
  two protocols: prediction, traces and importances from ``aleatorio``; unknown verdict and
  map from ``abierto`` (the only protocol with a detector). ``parts`` of every circuit file
  says which network made what.
* **Unknown check.** The detector of ``abierto`` s100 refitted exactly as the final
  evaluation did (train vectors, Ledoit-Wolf, the phase 16 threshold after checking the
  refit reproduces it); every refitted score and verdict of test must equal the saved one
  (``results/final/desconocidos/s100.csv``).
* **Ten seeds in context.** How many of the 10 seeds get the class right (saved predictions,
  ``results/final/predicciones/``) and how many mark the circuit unknown
  (``results/final/desconocidos/s<seed>.csv``), both checked against the SHA-256 of the
  phase 17 backup. Nothing is recomputed.
* **Gallery** (D-18-13, D-18-14), from test read with the post-hoc permit
  ``exportacion-demo`` (logged in ``results/accesos_test.log``), ``etiquetada`` variants:
  the main circuit (the smallest Grover with the configured qubits); per trainable class, a
  first circuit by the reserve ladder of phase 11b (readable; else at most ``max_cubits``
  qubits with the gate range ignored; else the fewest qubits, then the closest to the target)
  and a second one only within the qubit limit (rungs 1-2); one per reserved algorithm by the
  same ladder; the random circuit generated now. The choice never looks at the prediction,
  except the error slot (a class whose reference network fails a circuit within the qubit
  limit shows that error as its second circuit) and the exceptions written in the
  configuration with their reason.
* **Global views** are read from ``results/`` as they are: confusion matrices
  (``resumen.json``), metrics and comparisons (CSV of ``results/final``), post-hoc analyses
  (``results/posterior/*/resumen.json``), ablations (phase 13), the Optuna importance
  (phase 12). The UMAP of the summary vectors of ``abierto`` s100 (test and unknowns) is the
  only global view computed here (provenance ``posterior``).
"""

import json
import logging
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from qcclass.circuitos import qpy_path, read_qpy, write_text_atomic
from qcclass.config import ConfigError, DatasetConfig, SplitsConfig
from qcclass.demo import esquema as s
from qcclass.demo.desconocidos import Mahalanobis
from qcclass.demo.modelo import TrainedModel
from qcclass.demo.privacidad import public_json
from qcclass.versionado import file_sha256

logger = logging.getLogger(__name__)

FINAL_MODELS_DIR = "modelos_finales"
GNN_DIR = "gnn"
FINAL_DIR = "final"
EVALUATED_MODELS = Path(FINAL_DIR) / "modelos.json"
MLFLOW_EXPERIMENT = "modelos_finales"
WEIGHTS = "modelo.pt"
RESULT = "resultado.json"
ARCHITECTURE = "arquitectura.json"
MODEL_INFO = "modelo.json"
SKIPPED_ARTIFACTS = {"predicciones.parquet"}  # predictions of val: not needed here
KNOWN, UNKNOWN = "conocido", "desconocido"
SCORE_TOLERANCE = 1e-3  # relative: refit on the CPU vs the scores of phase 17 (GPU)


class FinalModelMismatchError(ValueError):
    """A final model or a saved result is not the one the final evaluation used."""


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GalleryException:
    """A gallery circuit chosen on purpose, outside the rule (its reason is exported)."""

    id: str
    reason: str


@dataclass(frozen=True)
class FinalSettings:
    """``definitiva`` of the export configuration."""

    known_protocol: str
    unknown_protocol: str
    reference_seed: int
    permit: str
    posterior_config: Path
    final_evaluation: Path
    tuning: Path
    reserved: tuple[str, ...]
    per_class: int
    exceptions: tuple[GalleryException, ...]
    umap_neighbours: int
    umap_min_distance: float
    sources: dict[str, Path]


SOURCE_KEYS = (
    "resumen_final",
    "metricas_finales",
    "comparaciones_finales",
    "posterior",
    "importancia_optuna",
)


def load_final_settings(raw: dict[str, Any], root: Path) -> FinalSettings:
    """Read ``definitiva`` (relative paths from ``root``).

    Raises:
        ConfigError: on a missing key.
    """
    try:
        data = raw["definitiva"]
        umap = data.get("umap") or {}
        sources = data["fuentes"]
        return FinalSettings(
            known_protocol=str(data["protocolo_conocidos"]),
            unknown_protocol=str(data["protocolo_desconocidos"]),
            reference_seed=int(data["semilla_referencia"]),
            permit=str(data["permiso_posterior"]),
            posterior_config=root / str(data["posterior"]),
            final_evaluation=root / str(data["evaluacion_final"]),
            tuning=root / str(data["puesta_a_punto"]),
            reserved=tuple(str(a) for a in data["reservados"]),
            per_class=int(data.get("por_clase", 2)),
            exceptions=tuple(
                GalleryException(str(e["id"]), str(e["motivo"]))
                for e in data.get("excepciones") or []
            ),
            umap_neighbours=int(umap.get("vecinos", 15)),
            umap_min_distance=float(umap.get("distancia_minima", 0.1)),
            sources={
                **{k: root / str(sources[k]) for k in SOURCE_KEYS},
                **{
                    f"ablaciones:{name}": root / str(path)
                    for name, path in sources["ablaciones_tablas"].items()
                },
            },
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"definitiva: {exc}") from exc


# --------------------------------------------------------------------------------------------
# Final models
# --------------------------------------------------------------------------------------------


def gnn_dir(config: DatasetConfig, protocol: str, seed: int) -> Path:
    return config.rutas.resultados / FINAL_MODELS_DIR / GNN_DIR / protocol / f"s{seed}"


def weights_key(protocol: str, seed: int) -> str:
    return f"{GNN_DIR}/{protocol}/s{seed}/{WEIGHTS}"


def recorded_sha(config: DatasetConfig, protocol: str, seed: int) -> str:
    """SHA-256 of the weights the final evaluation read (``results/final/modelos.json``)."""
    recorded = json.loads((config.rutas.resultados / EVALUATED_MODELS).read_text("utf-8"))
    key = weights_key(protocol, seed)
    if key not in recorded:
        raise FinalModelMismatchError(f"{key} was not evaluated in phase 17")
    return str(recorded[key])


def _run_of(client: Any, protocol: str, seed: int) -> str:
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
    runs = [
        r
        for r in client.search_runs([experiment.experiment_id], max_results=1000)
        if r.data.tags.get("modelo") == "gnn"
        and r.data.tags.get("protocolo") == protocol
        and r.data.tags.get("semilla") == str(seed)
        and r.data.tags.get("descartado") != "true"
    ]
    if len(runs) != 1:
        raise FinalModelMismatchError(f"{len(runs)} MLflow runs for gnn {protocol} s{seed}")
    return runs[0].info.run_id


def ensure_final_gnn(config: DatasetConfig, protocol: str, seed: int, client: Any | None) -> Path:
    """The directory of a final GNN model, downloaded from MLflow if it is not here, with
    its weights checked against ``results/final/modelos.json``.

    Raises:
        FinalModelMismatchError: other weights, or the model is not here and there is no
            MLflow client.
    """
    directory = gnn_dir(config, protocol, seed)
    expected = recorded_sha(config, protocol, seed)
    if not (directory / WEIGHTS).is_file():
        if client is None:
            raise FinalModelMismatchError(f"{directory}: missing and no MLflow client")
        run = _run_of(client, protocol, seed)
        directory.mkdir(parents=True, exist_ok=True)
        for artifact in client.list_artifacts(run):
            if artifact.is_dir or artifact.path in SKIPPED_ARTIFACTS:
                continue
            client.download_artifacts(run, artifact.path, str(directory))
    if file_sha256(directory / WEIGHTS) != expected:
        raise FinalModelMismatchError(f"{directory / WEIGHTS}: not the model of phase 17")
    return directory


@dataclass
class FinalModel:
    """A final model: the phase 16/17 object (``FinalGNN``) and the demo view of it."""

    protocol: str
    seed: int
    gnn: Any  # FinalGNN: inference exactly as the final evaluation
    trained: TrainedModel  # the same network, for traces and attributions
    info: dict[str, Any]  # modelo.json


def load_final_model(
    config: DatasetConfig, labels: Any, protocol: str, seed: int, client: Any | None
) -> FinalModel:
    """Load one final GNN on the CPU (checked by :func:`ensure_final_gnn` and by
    ``load_final_gnn``: SHA, classes, families and training set)."""
    from qcclass.final import predicciones

    directory = ensure_final_gnn(config, protocol, seed, client)
    info = json.loads((directory / MODEL_INFO).read_text(encoding="utf-8"))
    expected = predicciones.TRAIN_ONLY if protocol == "abierto" else predicciones.TRAIN_AND_VAL
    gnn = predicciones.load_gnn(
        directory, labels.classes, labels.families, device="cpu", training=expected
    )
    trained = TrainedModel(
        model=gnn.model,
        result=json.loads((directory / RESULT).read_text(encoding="utf-8")),
        architecture=json.loads((directory / ARCHITECTURE).read_text(encoding="utf-8")),
        directory=directory,
        transform=gnn.transform,
    )
    return FinalModel(protocol, seed, gnn, trained, info)


# --------------------------------------------------------------------------------------------
# Test rows with the saved results of the final evaluation
# --------------------------------------------------------------------------------------------


def _checked(config: DatasetConfig, manifest: Path, relative: str) -> Path:
    path = config.rutas.resultados / relative
    recorded = json.loads(Path(manifest).read_text(encoding="utf-8"))["archivos"]
    if relative not in recorded or file_sha256(path) != recorded[relative]:
        raise FinalModelMismatchError(f"{path}: not the file of the phase 17 backup")
    return path


def unknown_tables(
    config: DatasetConfig, manifest: Path, seeds: list[int]
) -> dict[int, pd.DataFrame]:
    """``results/final/desconocidos/s<seed>.csv`` of every seed, checked."""
    return {
        seed: pd.read_csv(_checked(config, manifest, f"{FINAL_DIR}/desconocidos/s{seed}.csv"))
        for seed in seeds
    }


def seed_columns(
    rows: pd.DataFrame,
    predictions: Any,
    unknowns: dict[int, pd.DataFrame],
    reference_seed: int,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Add to ``rows`` (``id``, ``y_algoritmo``) the reference prediction and the counts over
    the seeds: ``pred_ref``, ``correct_ref`` and ``correct_seeds`` (from the saved
    predictions; null for a row without a class) and ``unknown_seeds`` (null for a row absent
    from the unknown tables)."""
    rows = rows.copy()
    position = {i: k for k, i in enumerate(predictions.ids)}
    if missing := [i for i in rows["id"] if i not in position]:
        raise FinalModelMismatchError(f"{len(missing)} rows without saved predictions")
    index = [position[i] for i in rows["id"]]
    predicted = predictions.algorithm[:, index, :].argmax(axis=2)  # seeds x rows
    reference = list(predictions.seeds).index(reference_seed)
    target = rows["y_algoritmo"].to_numpy()
    has_class = target >= 0
    rows["pred_ref"] = [classes[k] for k in predicted[reference]]
    rows["correct_ref"] = pd.array(
        np.where(has_class, predicted[reference] == target, False), dtype="boolean"
    )
    rows["correct_seeds"] = pd.array((predicted == target).sum(axis=0), dtype="Int64")
    rows.loc[~has_class, ["correct_ref", "correct_seeds"]] = pd.NA
    rejected = pd.DataFrame(
        {
            seed: ~table.set_index("id")["aceptado_mahalanobis"].astype(bool)
            for seed, table in unknowns.items()
        }
    )
    rows["unknown_seeds"] = pd.array(rows["id"].map(rejected.sum(axis=1)), dtype="Int64")
    return rows


# --------------------------------------------------------------------------------------------
# Gallery (D-18-13, D-18-14)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """Readability of phase 11b."""

    max_qubits: int
    min_gates: int
    max_gates: int
    target_gates: int
    candidate_min_gates: int
    candidate_max_gates: int

    def text(self) -> str:
        return (
            f"readable: at most {self.max_qubits} qubits and {self.min_gates}-{self.max_gates} "
            f"F2 gates, the closest to {self.target_gates} gates (ties by id)"
        )


RUNGS = (
    "",
    " (none readable: gate range ignored, qubit limit kept)",
    " (none within the qubit limit: the fewest qubits, then closest to the target)",
)


def ladder(options: pd.DataFrame, rule: Rule, rungs: int = 3) -> tuple[pd.DataFrame, int]:
    """The options of the first non-empty rung in order of preference, and the rung (0
    readable, 1 qubit limit only, 2 any; -1 none). In rungs 0 and 1 the closest to the target
    number of gates comes first; in rung 2 the fewest qubits, then the closest to the target
    (D-18-13: the qubits weigh most in readability). ``options`` has ``id``, ``nq`` and
    ``ng``; rows outside the candidate gate range never enter."""
    options = options[
        (options["ng"] >= rule.candidate_min_gates) & (options["ng"] <= rule.candidate_max_gates)
    ]
    few = options[options["nq"] <= rule.max_qubits]
    readable = few[(few["ng"] >= rule.min_gates) & (few["ng"] <= rule.max_gates)]
    for rung, level in enumerate((readable, few, options)[:rungs]):
        if len(level):
            distance = (level["ng"] - rule.target_gates).abs()
            keys = ["nq", "_d", "id"] if rung == 2 else ["_d", "id"]
            ordered = level.assign(_d=distance).sort_values(keys).drop(columns="_d")
            return ordered, rung
    return options.iloc[:0], -1


@dataclass(frozen=True)
class Pick:
    """A gallery circuit chosen from the test rows."""

    id: str
    role: str
    reason: str
    protocol: str
    rung: int  # of the ladder (0 readable); -1 for the main circuit and the exceptions


def _size(row: pd.Series) -> str:
    return f"{int(row['nq'])} qubits, {int(row['ng'])} gates"


def pick_gallery(
    known: pd.DataFrame,
    reserved: pd.DataFrame,
    *,
    rule: Rule,
    classes: tuple[str, ...],
    main_algorithm: str,
    main_qubits: tuple[int, ...],
    reserved_algorithms: tuple[str, ...],
    per_class: int,
    exceptions: tuple[GalleryException, ...],
    known_protocol: str,
    unknown_protocol: str,
) -> tuple[list[Pick], list[str]]:
    """The gallery rule (module docstring) on the candidate rows: ``known`` (``id``,
    ``algoritmo``, ``nq``, ``ng``, ``correct_ref``) and ``reserved`` (the same)."""
    picks: list[Pick] = []
    reason_of = {e.id: e.reason for e in exceptions}
    if unknown_ids := sorted(set(reason_of) - set(known["id"])):
        raise ValueError(f"exceptions {unknown_ids} are not known test candidates")

    def add(row: pd.Series, role: str, reason: str, rung: int, protocol: str = "") -> None:
        picks.append(Pick(str(row["id"]), role, reason, protocol or known_protocol, rung))

    main = known[(known["algoritmo"] == main_algorithm) & known["nq"].isin(main_qubits)]
    if main.empty:
        raise ValueError(f"no {main_algorithm} with {main_qubits} qubits in test")
    first_main = main.sort_values(["ng", "id"]).iloc[0]
    add(
        first_main,
        "main",
        f"smallest {main_algorithm} with {list(main_qubits)} qubits ({_size(first_main)})",
        -1,
    )
    target = f"closest to {rule.target_gates} gates"
    for name in classes:
        options = known[known["algoritmo"] == name]
        taken = [p.id for p in picks if p.id in set(options["id"])]
        if not taken:
            ordered, rung = ladder(options, rule)
            if rung < 0:
                logger.warning("no candidate for class %s", name)
                continue
            first = ordered.iloc[0]
            add(first, "class", f"first of {name}, {target}{RUNGS[rung]} ({_size(first)})", rung)
            taken.append(str(first["id"]))
        while len(taken) < per_class:
            rest = options[~options["id"].isin(taken)]
            mine = [i for i in rest["id"] if i in reason_of]
            errors = rest[(rest["correct_ref"] == False) & (rest["nq"] <= rule.max_qubits)]  # noqa: E712
            if mine:
                row = rest[rest["id"] == mine[0]].iloc[0]
                add(row, "class", f"exception: {reason_of[mine[0]]} ({_size(row)})", -1)
            elif len(errors):
                ordered, rung = ladder(errors, rule, rungs=2)
                if rung < 0:  # an error outside the candidate gate range
                    break
                row = ordered.iloc[0]
                add(
                    row,
                    "error",
                    f"error slot of {name}: the reference network fails it, {target}"
                    f"{RUNGS[rung]} ({_size(row)})",
                    rung,
                )
            else:
                ordered, rung = ladder(rest, rule, rungs=2)
                if rung < 0:
                    break
                row = ordered.iloc[0]
                add(row, "class", f"second of {name}, {target}{RUNGS[rung]} ({_size(row)})", rung)
            taken.append(picks[-1].id)

    for name in reserved_algorithms:
        ordered, rung = ladder(reserved[reserved["algoritmo"] == name], rule)
        if rung < 0:
            logger.warning("no candidate for reserved %s", name)
            continue
        row = ordered.iloc[0]
        add(
            row,
            "reserved",
            f"reserved algorithm {name} (never trained), {target}{RUNGS[rung]} ({_size(row)})",
            rung,
            unknown_protocol,
        )

    criteria = [
        "Test circuits of the final evaluation, 'etiquetada' variant (F2 decomposed block by "
        f"block), read with the post-hoc permit; known classes from '{known_protocol}', "
        f"reserved algorithms from '{unknown_protocol}'.",
        f"Candidates: {rule.candidate_min_gates}-{rule.candidate_max_gates} F2 gates. Ladder "
        f"of phase 11b: {rule.text()}; without a readable one, the closest with at most "
        f"{rule.max_qubits} qubits (gate range ignored); without one, the one with the fewest "
        "qubits (then the closest to the target).",
        f"Main: the smallest {main_algorithm} with {list(main_qubits)} qubits; it is the first "
        "circuit of its class.",
        f"Per class, {per_class} circuits: the first by the whole ladder (every class has one); "
        f"the others only within {rule.max_qubits} qubits (first two rungs), so a class may "
        "keep one (D-18-13).",
        "The choice never looks at the prediction, except the error slot (if the reference "
        f"network fails a circuit of the class with at most {rule.max_qubits} qubits, the "
        "second circuit is that error, the closest to the target) and the exceptions written "
        "with their reason (D-18-14).",
        f"Reserved: one per algorithm ({', '.join(reserved_algorithms)}), whole ladder.",
    ]
    return picks, criteria


# --------------------------------------------------------------------------------------------
# Unknown detector and map
# --------------------------------------------------------------------------------------------


def reference_detector(
    config: DatasetConfig,
    splits: SplitsConfig,
    model: FinalModel,
    labels: Any,
    *,
    acceptance: float,
    tolerance: float,
    experiment: str,
) -> tuple[Mahalanobis, Any]:
    """The detector of ``model`` refitted as ``qcclass evaluar-final`` did (train and known
    val of its protocol; the phase 16 threshold after checking the refit reproduces it).
    Returns the demo view (distances to every class) and the phase 16 detector."""
    from qcclass.final import desconocidos
    from qcclass.final.ejecutar import _graphs, phase16_summary
    from qcclass.puesta_a_punto import atribucion
    from qcclass.puesta_a_punto import desconocidos as detector_module
    from qcclass.puesta_a_punto.datos import load_sets

    phase16 = phase16_summary(config)
    seeds = list(phase16["semillas"])
    if model.seed not in seeds:
        raise FinalModelMismatchError(f"seed {model.seed} has no phase 16 threshold")
    stored = {
        name: phase16["desconocidos"]["umbrales"][name]["por_semilla"][seeds.index(model.seed)]
        for name in desconocidos.SCORES
    }
    sets = load_sets(config, splits, model.protocol, experiment)
    cache: dict[str, Any] = {}
    gnn = model.gnn

    def vectors(ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return atribucion.infer(gnn, [gnn.transform(g) for g in _graphs(config, ids, cache)])

    _, train_vectors = vectors(list(sets.train["id"]))
    val_logits, val_vectors = vectors(list(sets.known_val["id"]))
    detector, _ = detector_module.fit_detector(
        train_vectors, sets.train["y_algoritmo"].to_numpy(), val_vectors, val_logits, acceptance
    )
    detector = desconocidos.fixed_detector(detector, stored, tolerance, model.seed)
    view = Mahalanobis(
        classes=tuple(labels.classes[int(c)] for c in detector.classes),
        means=detector.means,
        precision=detector.precision,
        threshold=float(detector.thresholds["mahalanobis"]),
        acceptance=acceptance,
    )
    return view, detector


def test_vectors(
    config: DatasetConfig, model: FinalModel, ids: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Algorithm logits and summary vectors of the test rows ``ids`` (as phase 17)."""
    from qcclass.final.ejecutar import _graphs
    from qcclass.puesta_a_punto import atribucion

    gnn = model.gnn
    return atribucion.infer(gnn, [gnn.transform(g) for g in _graphs(config, ids, {})])


@dataclass
class ReferenceMapData:
    section: s.ReferenceMap
    reducer: Any
    positions: dict[str, list[float]]


def umap_map(
    rows: pd.DataFrame,
    vectors: np.ndarray,
    predicted: list[str],
    *,
    neighbours: int,
    min_distance: float,
    seed: int,
    source: str,
) -> ReferenceMapData:
    """UMAP 2D of the summary vectors (fixed seed: deterministic, single thread)."""
    import umap

    reducer = umap.UMAP(
        n_components=2, n_neighbors=neighbours, min_dist=min_distance, random_state=seed
    )
    points = reducer.fit_transform(vectors)
    positions = {
        i: [round(float(p[0]), 4), round(float(p[1]), 4)]
        for i, p in zip(rows["id"], points, strict=True)
    }
    section = s.ReferenceMap(
        method=f"umap_2d (n_neighbors {neighbours}, min_dist {min_distance}, seed {seed})",
        source=source,
        explained_variance=[],
        points=[
            s.MapPoint(
                id=r.id,
                x=positions[r.id][0],
                y=positions[r.id][1],
                class_label=r.clase or None,
                family=r.familia or "",
                predicted=k,
            )
            for r, k in zip(rows.itertuples(), predicted, strict=True)
        ],
    )
    return ReferenceMapData(section, reducer, positions)


# --------------------------------------------------------------------------------------------
# Global sections read from results/
# --------------------------------------------------------------------------------------------


def _records(path: Path) -> list[dict[str, Any]]:
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def read_sections(
    settings: FinalSettings, reference_seed: int, protocol: str
) -> dict[str, s.Section]:
    """Confusion, metrics, comparisons, post-hoc analyses, ablations and Optuna importance,
    as they are in ``results/``."""
    summary = json.loads(settings.sources["resumen_final"].read_text(encoding="utf-8"))
    gnn = summary["metricas"]["por_protocolo"][protocol]["gnn"]
    k = list(gnn["semillas"]).index(reference_seed)

    def matrix(head: str) -> s.ConfusionMatrix:
        stored = gnn[head]["matrices_confusion"]
        return s.ConfusionMatrix(labels=list(stored["clases"]), matrix=stored["por_semilla"][k])

    confusion = s.Confusions(
        source=f"results/final/resumen.json: GNN, '{protocol}', seed {reference_seed} (the "
        "reference network), test",
        algorithm=matrix("algoritmo"),
        family=matrix("familia"),
    )
    posterior = {
        p.parent.name: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(settings.sources["posterior"].glob("*/resumen.json"))
    }
    ablations = [
        {"tabla": key.split(":", 1)[1], "filas": _records(path)}
        for key, path in settings.sources.items()
        if key.startswith("ablaciones:")
    ]

    def section(note: str, provenance: str, data: Any) -> s.Section:
        return s.Section(status="available", note=note, provenance=provenance, data=data)

    return {
        "confusion": section("results/final/resumen.json", "final", confusion),
        "final_metrics": section(
            "results/final/metricas.csv", "final", _records(settings.sources["metricas_finales"])
        ),
        "comparisons": section(
            "results/final/comparaciones.csv",
            "final",
            _records(settings.sources["comparaciones_finales"]),
        ),
        "posterior_analyses": section(
            "results/posterior (phase 17b, post-hoc)", "posterior", posterior
        ),
        "ablations": section(
            "results/ablaciones (phase 13, cross-validation)", "validation", ablations
        ),
        "optuna_importance": section(
            "fANOVA on the complete trials (phase 12 report)",
            "validation",
            _records(settings.sources["importancia_optuna"]),
        ),
    }


def final_model_info(model: FinalModel, summary: dict[str, Any]) -> s.ModelInfo:
    """Description of a reference network; its F1 is its seed's value on the test of its
    protocol (``results/final/resumen.json``)."""
    from qcclass.formatos.grafo_dag import NODE_FEATURES
    from qcclass.modelos.aristas import EDGE_FEATURES as MODEL_EDGE_FEATURES

    gnn = summary["metricas"]["por_protocolo"][model.protocol]["gnn"]
    k = list(gnn["semillas"]).index(model.seed)
    result, architecture, info = model.trained.result, model.trained.architecture, model.info
    return s.ModelInfo(
        name=f"gnn.{model.protocol}.s{model.seed}",
        description=f"final GNN of '{model.protocol}', seed {model.seed} (reference network)",
        fingerprint=info["huella"],
        training_code=info["identidad"]["codigo"],
        cv_block=None,
        device=result["dispositivo"],
        precision=result["precision_mixta"],
        epochs=int(info["identidad"]["entrenamiento"]["epocas"]),
        f1_macro_algorithm=float(gnn["algoritmo"]["metricas"]["f1_macro"]["por_semilla"][k]),
        f1_macro_family=float(gnn["familia"]["metricas"]["f1_macro"]["por_semilla"][k]),
        architecture=s.Architecture(
            config=architecture["configuracion"],
            layers=[
                s.LayerDescription(
                    name=layer["nombre"],
                    type=layer["tipo"],
                    inputs=layer["entrada"],
                    outputs=layer["salida"],
                    parameters=layer["parametros"],
                )
                for layer in architecture["capas"]
            ],
            parameters=architecture["parametros"],
        ),
        node_features=list(NODE_FEATURES),
        edge_features=list(MODEL_EDGE_FEATURES),
        provenance="final",
        protocol=model.protocol,
        seed=model.seed,
        trained_on=info["entrenamiento_con"],
        weights=weights_key(model.protocol, model.seed),
        weights_sha256=info["pesos"]["sha256"],
    )


def training_curves(models: list[FinalModel]) -> list[s.TrainingCurve]:
    """Training curves of the final models (``resultado.json``; no test)."""

    def value(row: dict, key: str) -> float | None:
        v = row.get(key)
        return None if v is None or not np.isfinite(v) else round(float(v), 6)

    return [
        s.TrainingCurve(
            run=f"gnn.{m.protocol}.s{m.seed}",
            points=[
                s.TrainingPoint(
                    epoch=int(h["epoca"]),
                    loss=round(h["perdida"], 6),
                    loss_algorithm=round(h["perdida_algoritmo"], 6),
                    loss_family=round(h["perdida_familia"], 6),
                    learning_rate=h["tasa_aprendizaje"],
                    f1_macro_algorithm=value(h, "f1_macro_algoritmo"),
                    f1_macro_family=value(h, "f1_macro_familia"),
                )
                for h in m.trained.result["historial"]
            ],
        )
        for m in models
    ]


# --------------------------------------------------------------------------------------------
# The whole export
# --------------------------------------------------------------------------------------------


def unknown_reference_text(protocol: str, seed: int, acceptance: float) -> str:
    """How the unknown check of a circuit was made (``unknown.reference``)."""
    return (
        f"class means and Ledoit-Wolf covariance of the train vectors of '{protocol}' "
        f"s{seed}; threshold of phase 16 (accepts {acceptance:.0%} of the known "
        "val circuits), reproduced by the refit as in the final evaluation"
    )


def _parts(kind: str, known: str, unknown: str, reference: int, seeds: list[int]) -> tuple:
    """Protocol and seeds behind every part of a circuit file."""
    detector = (
        "detector of phase 16 refitted as qcclass evaluar-final did (train and known val of "
        f"'{unknown}'), threshold of phase 16; map: UMAP of '{unknown}' s{reference}"
    )
    own = unknown if kind in ("reserved", "unknown") else known
    parts = [
        s.PartSource(part="prediction, trace", protocol=own, seeds=[reference]),
        s.PartSource(
            part="explanation, explanation_true_class, explanation_occlusion, "
            "explanation_occlusion_true_class",
            protocol=own,
            seeds=seeds,
            note="mean and deviation over the seeds, towards the class of the reference network",
        ),
        s.PartSource(
            part="unknown",
            protocol=unknown,
            seeds=[reference],
            note=detector
            + (
                f"; another network than the prediction ('{known}' s{reference})"
                if own != unknown
                else ""
            ),
        ),
    ]
    if kind != "unknown":
        parts += [
            s.PartSource(
                part="seeds.correct",
                protocol=own,
                seeds=seeds,
                note="saved predictions of the final evaluation",
            ),
            s.PartSource(
                part="seeds.unknown",
                protocol=unknown,
                seeds=seeds,
                note="saved unknown verdicts of the final evaluation",
            ),
        ]
    return tuple(parts)


def export_final(
    config: DatasetConfig,
    splits: SplitsConfig,
    demo: Any,
    *,
    mlflow_client: Any | None,
    optuna_study: Any | None,
) -> Any:
    """The final export (module docstring); returns an ``ExportReport``."""
    from qcclass.demo import exportar as ex
    from qcclass.demo.fases import load_phases
    from qcclass.entrenamiento.bloques import load_pool
    from qcclass.entrenamiento.busqueda_gnn import load_search_config
    from qcclass.entrenamiento.modelos_finales import load_final_config
    from qcclass.final.configuracion import load_final_evaluation_config
    from qcclass.final.datos import vocabulary
    from qcclass.formatos.etiquetas_puerta import LABELLED_VARIANT
    from qcclass.posterior.comun import load_posterior_config, posterior_rows, saved_predictions
    from qcclass.puesta_a_punto.configuracion import load_tuning_config
    from qcclass.seguimiento.mlflow_cliente import git_state
    from qcclass.versionado import library_versions, version_stamp

    started = time.monotonic()
    root = config.rutas.raiz
    settings = load_final_settings(demo.raw, root)
    if demo.phases is not None:
        load_phases(demo.phases, root)
    if demo.final_models_config is None:
        raise ValueError("globales.modelos_finales is needed by the final export")
    seeds = list(load_final_config(demo.final_models_config, root).gnn_seeds)
    reference = settings.reference_seed
    if seeds[0] != reference:
        raise ValueError(f"the reference seed must be the first final seed ({seeds[0]})")
    tolerance = load_final_evaluation_config(
        settings.final_evaluation, root
    ).unknowns.threshold_tolerance
    tuning = load_tuning_config(settings.tuning)
    if tuning.acceptance != demo.acceptance:
        raise ValueError("desconocidos.aceptacion differs from phase 16")
    manifest = load_posterior_config(settings.posterior_config, root).manifest
    labels = vocabulary(config)
    known, unknown = settings.known_protocol, settings.unknown_protocol
    stamp = version_stamp(config)

    # models (the reference first)
    models = {
        p: [load_final_model(config, labels, p, seed, mlflow_client) for seed in seeds]
        for p in (known, unknown)
    }

    # test rows with the saved results (logged as posterior=<permit>)
    unknowns = unknown_tables(config, manifest, seeds)
    rows = {
        known: posterior_rows(config, splits, known, settings.permit),
        unknown: posterior_rows(config, splits, unknown, settings.permit, with_unknowns=True),
    }
    for protocol, table in rows.items():
        predictions = saved_predictions(config, manifest, protocol, "gnn")
        table = seed_columns(table, predictions, unknowns, reference, labels.classes)
        rows[protocol] = table.assign(
            nq=table["n_qubits"].astype(int), ng=table["n_puertas"].astype(int)
        )
    known_ids = set(rows[known].loc[rows[known]["papel"] == KNOWN, "id"])
    open_known = set(rows[unknown].loc[rows[unknown]["papel"] == KNOWN, "id"])
    if known_ids != open_known:
        raise FinalModelMismatchError(f"known test circuits of {known} and {unknown} differ")

    # gallery
    rule = Rule(
        max_qubits=demo.readable_qubits,
        min_gates=demo.readable_min_gates,
        max_gates=demo.readable_max_gates,
        target_gates=demo.target_gates,
        candidate_min_gates=demo.min_gates,
        candidate_max_gates=demo.max_gates,
    )
    labelled = {p: t[t["variante_comp"] == LABELLED_VARIANT] for p, t in rows.items()}
    candidates = labelled[known][labelled[known]["papel"] == KNOWN]
    reserved = labelled[unknown][
        (labelled[unknown]["papel"] == UNKNOWN)
        & labelled[unknown]["algoritmo"].isin(settings.reserved)
    ]
    picks, criteria = pick_gallery(
        candidates,
        reserved,
        rule=rule,
        classes=labels.classes,
        main_algorithm=demo.main_algorithm,
        main_qubits=demo.main_qubits,
        reserved_algorithms=settings.reserved,
        per_class=settings.per_class,
        exceptions=settings.exceptions,
        known_protocol=known,
        unknown_protocol=unknown,
    )

    # unknown detector, check against the saved scores, and the map
    open_reference = models[unknown][0]
    detector, _ = reference_detector(
        config,
        splits,
        open_reference,
        labels,
        acceptance=tuning.acceptance,
        tolerance=tolerance,
        experiment=demo.name,
    )
    open_rows = rows[unknown]
    logits, vectors = test_vectors(config, open_reference, list(open_rows["id"]))
    saved = unknowns[reference].set_index("id").loc[open_rows["id"]]
    scores = detector.scores(vectors)
    gap = float(np.max(np.abs(scores - saved["puntuacion_mahalanobis"].to_numpy())))
    if gap > SCORE_TOLERANCE * max(1.0, float(np.abs(scores).max())):
        raise FinalModelMismatchError(
            f"refitted Mahalanobis scores differ from phase 17 ({gap:.3g})"
        )
    verdict = scores <= detector.threshold
    flips = int((verdict != saved["aceptado_mahalanobis"].astype(bool).to_numpy()).sum())
    logger.info("detector check: max score gap %.2e, %d verdicts differ", gap, flips)
    if flips:
        raise FinalModelMismatchError(f"{flips} refitted unknown verdicts differ from phase 17")
    predicted = [labels.classes[k] for k in logits.argmax(axis=1)]
    mapped = umap_map(
        open_rows,
        vectors,
        predicted,
        neighbours=settings.umap_neighbours,
        min_distance=settings.umap_min_distance,
        seed=demo.seed,
        source=f"summary vectors of the test circuits and the unknown set of '{unknown}', "
        f"network s{reference} ({len(open_rows)} circuits)",
    )

    def position(circuit_id: str | None, summary: np.ndarray) -> list[float]:
        if circuit_id is not None and circuit_id in mapped.positions:
            return mapped.positions[circuit_id]
        point = mapped.reducer.transform(summary.astype(np.float64))[0]
        return [round(float(point[0]), 4), round(float(point[1]), 4)]

    summary_json = json.loads(settings.sources["resumen_final"].read_text(encoding="utf-8"))
    infos = {p: final_model_info(models[p][0], summary_json) for p in (known, unknown)}
    reference_text = unknown_reference_text(unknown, reference, tuning.acceptance)

    def context(protocol: str) -> Any:
        return ex.Context(
            config=config,
            demo=demo,
            trained=models[protocol][0].trained,
            model_info=infos[protocol],
            classes=labels.classes,
            families=labels.families,
            detector=detector,
            map_pca=None,
            blocks={},
            provisional=False,
            ensemble=[m.trained for m in models[protocol]],
            unknown_model=open_reference.trained,
            unknown_reference=reference_text,
            map_position=position,
        )

    contexts = {p: context(p) for p in (known, unknown)}
    by_id = {p: t.set_index("id", drop=False) for p, t in rows.items()}
    choices: list[tuple[Any, str]] = []
    slugs: set[str] = set()
    for pick in picks:
        row = by_id[pick.protocol].loc[pick.id]
        slug = f"{pick.role}_{row['algoritmo']}_{row['group_id']}"
        if slug in slugs:
            slug = f"{slug}_{row['id'].rsplit('_', 1)[-1]}"
        slugs.add(slug)
        own = unknown if pick.role == "reserved" else known
        correct = row["correct_seeds"]
        agreement = s.SeedAgreement(
            protocol=own,
            seeds=seeds,
            correct=None if pd.isna(correct) else int(correct),
            unknown=None if pd.isna(row["unknown_seeds"]) else int(row["unknown_seeds"]),
            unknown_protocol=unknown,
            source="results/final/predicciones and results/final/desconocidos (phase 17)",
        )
        raw = read_qpy(qpy_path(root / row["ruta_raw"]))
        choice = ex.Choice(
            slug,
            pick.role,
            pick.reason,
            row.to_dict(),
            raw,
            provenance="posterior",
            seeds=agreement,
            parts=_parts(pick.role, known, unknown, reference, seeds),
        )
        choices.append((choice, own))
    generated = ex.generated_choice(
        demo, provenance="posterior", parts=_parts("unknown", known, unknown, reference, seeds)
    )
    choices.append((generated, unknown))
    criteria.append(f"Unknown: a {generated.reason}; every part from '{unknown}'.")

    output = demo.output
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    circuits, gallery = [], []
    for choice, protocol in choices:
        logger.info("exporting %s", choice.slug)
        export = ex.export_circuit(
            choice, contexts[protocol], output / ex.CIRCUITS_DIR / choice.slug
        )
        circuits.append(export)
        gallery.append(
            s.GalleryEntry(
                slug=choice.slug,
                role=choice.role,
                path=f"{ex.CIRCUITS_DIR}/{choice.slug}/{ex.CIRCUIT_FILE}",
                algorithm=export.circuit.algorithm,
                family=export.circuit.family,
            )
        )

    pool = load_pool(config, splits, demo.name)
    classes_info, families_info = ex._classes(config, pool)
    max_trials = None
    if demo.search_config is not None and demo.search_config.is_file():
        max_trials = load_search_config(demo.search_config).trials
    optuna = ex._optuna_history(demo.optuna_history, optuna_study, demo.optuna_zone, max_trials)
    decisions = ex._decisions(root)
    sections = read_sections(settings, reference, known)
    git = git_state(root)
    global_export = s.GlobalExport(
        provisional=False,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        versions=s.Versions(
            qcclass_commit=git.get("git_commit", ""),
            code_dirty=git.get("git_sucio") == "True",
            dataset=stamp["version_dataset"],
            dataset_fingerprint=stamp["huella_dataset"],
            libraries=library_versions(),
        ),
        model=infos[known],
        reference_models=[infos[known], infos[unknown]],
        classes=classes_info,
        families=families_info,
        gallery=gallery,
        selection_criteria=criteria,
        reference_map=s.Section(
            status="available",
            note="UMAP computed for the export (post-hoc permit)",
            provenance="posterior",
            data=mapped.section,
        ),
        confusion=sections["confusion"],
        baseline_ladder=ex._baseline(config),
        training_curves=s.Section(
            status="available",
            note=f"the {len(seeds)} final models of '{known}' and '{unknown}' (no test)",
            provenance="validation",
            data=training_curves(models[known] + models[unknown]),
        ),
        optuna_history=optuna,
        ablations=sections["ablations"],
        decisions=decisions,
        dataset=ex._dataset(config, stamp),
        measurements=ex._measurements(config),
        phases=ex._phases(demo, root, decisions, mlflow_client),
        levels_example=ex._levels(config, splits, demo),
        training=ex._training(config, demo, SimpleNamespace(pool=pool), optuna),
        final_metrics=sections["final_metrics"],
        comparisons=sections["comparisons"],
        optuna_importance=sections["optuna_importance"],
        posterior_analyses=sections["posterior_analyses"],
    )
    write_text_atomic(public_json(global_export, demo.repository), output / ex.GLOBAL_FILE)
    files, over = ex.check_sizes(output, demo)
    logger.info("final export in %.0f s", time.monotonic() - started)
    return ex.ExportReport(output, files, over, gallery, global_export, circuits)


REFRESHED_SECTIONS = ("decisions", "phases")


def refresh_phases(demo: Any, root: Path, *, mlflow_client: Any) -> Path:
    """Rebuild only the sections of :data:`REFRESHED_SECTIONS` of an existing final
    ``global.json`` from ``docs/DECISIONES.md`` and ``docs/FASES.yaml`` (MLflow is only read,
    for the compute hours). Nothing else is read nor changed: not the test set, the models,
    the circuits nor ``generated_at`` and the code commit of the export. For a phase closed
    after the export (phase 18). Returns the file written.

    Raises:
        FileNotFoundError: if there is no export to refresh.
        ValueError: if the export is provisional.
    """
    from qcclass.demo import exportar as ex

    path = demo.output / ex.GLOBAL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no export to refresh; run exportar-demo first")
    current = s.GlobalExport.model_validate_json(path.read_text(encoding="utf-8"))
    if current.provisional:
        raise ValueError(f"{path} is a provisional export")
    decisions = ex._decisions(root)
    phases = ex._phases(demo, root, decisions, mlflow_client)
    refreshed = current.model_copy(update={"decisions": decisions, "phases": phases})
    write_text_atomic(public_json(refreshed, demo.repository), path)
    return path


__all__ = [
    "FinalModelMismatchError",
    "FinalSettings",
    "Pick",
    "Rule",
    "ensure_final_gnn",
    "export_final",
    "gnn_dir",
    "ladder",
    "load_final_settings",
    "pick_gallery",
    "read_sections",
    "recorded_sha",
    "refresh_phases",
    "unknown_reference_text",
    "seed_columns",
]
