"""``qcclass evaluar-final``: the phase 17, run once (docs/PLAN_ANALISIS.md, sec. 7).

Guards, before anything is read: the tag ``preregistro-v1.1`` exists and
``docs/PLAN_ANALISIS.md`` is byte-identical to the one of the tag
(:func:`qcclass.versionado.check_preregistration`); the working tree is clean; the dataset
matches its version (``split_ids``); a real run refuses to start if ``results/final/`` already
holds a report. A rehearsal (``--ensayo``, :mod:`.datos`) runs the same code on val into
``results/ensayo/`` and checks at the end that ``results/accesos_test.log`` did not change.

Steps:

1. **Predictions** of every final model on the evaluated rows of every protocol
   (:mod:`.predicciones`), saved in ``predicciones/<protocol>/<model>.npz``; for ``abierto``,
   the unknowns of sec. 6 per seed (:mod:`.desconocidos`, ``desconocidos/s<seed>.csv``).
2. **Metrics** of sec. 3 (:mod:`.rendimiento`).
3. **Comparisons** of sec. 2 (:mod:`.comparaciones`): C1-C3 with Holm and both verdicts,
   S-a to S-c with the unadjusted p-value, the exploratory ones with their intervals.
4. **Explainability** of sec. 5 on the final models of ``aleatorio``, with the code of the
   phase 16 (:func:`qcclass.puesta_a_punto.ejecutar.explain_seed` and ``analyse``) and the
   detector table of the phase 16 (only the valid pairs enter the pattern comparison);
   resumable per seed (``explicabilidad/semillas/s<seed>/``).
5. ``resumen.json``, ``RESUMEN.md``, ``comparaciones.csv``, ``metricas.csv``,
   ``modelos.json`` (SHA-256 of every model file used) and one MLflow run.
"""

import json
import logging
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qcclass.circuitos import write_text_durable
from qcclass.config import DatasetConfig, EvaluationConfig, SplitsConfig
from qcclass.final import comparaciones, desconocidos, predicciones, rendimiento
from qcclass.final.configuracion import Comparison, FinalEvaluationConfig
from qcclass.final.datos import FAMILY_ONLY, KNOWN, UNKNOWN, Mode, evaluated_rows, vocabulary
from qcclass.semillas import derive_seed
from qcclass.versionado import access_log_path, check_preregistration

logger = logging.getLogger(__name__)

SUMMARY_FILE = "resumen.json"
REPORT_FILE = "RESUMEN.md"
EXPLAIN_DIR = "explicabilidad"
UNKNOWN_DIR = "desconocidos"
PREDICTIONS_DIR = "predicciones"
HEADS = ("algoritmo", "familia")
EXECUTION_FILE = "ejecucion.json"
CONTINUATION = "continuación"


class AlreadyEvaluatedError(RuntimeError):
    """``results/final/`` already holds a report: the evaluation runs once (sec. 7)."""


class ProtectedAccessError(RuntimeError):
    """The rehearsal changed the access log of the protected sets."""


def output_root(config: DatasetConfig, mode: Mode) -> Path:
    """``results/final`` (``results/ensayo`` for the rehearsal)."""
    return config.rutas.resultados / mode.name


def start_execution(root: Path) -> dict[str, Any]:
    """The run this launch belongs to (``ejecucion.json``): a launch over an unfinished run
    (no ``RESUMEN.md``) continues it; otherwise a new run starts. Every launch is recorded."""
    path = root / EXECUTION_FILE
    now = datetime.now(UTC).isoformat(timespec="seconds")
    if path.is_file() and not (root / REPORT_FILE).exists():
        execution = json.loads(path.read_text(encoding="utf-8"))
        execution["lanzamientos"].append(now)
        execution["continuacion"] = True
    else:
        stamp = now.replace(":", "").replace("-", "")
        execution = {
            "id": f"{stamp}-{uuid.uuid4().hex[:8]}",
            "lanzamientos": [now],
            "continuacion": False,
        }
    root.mkdir(parents=True, exist_ok=True)
    write_text_durable(json.dumps(execution, indent=2) + "\n", path)
    return execution


def execution_label(execution: dict[str, Any]) -> str:
    """``<id>``, or ``<id> (continuación)`` for a relaunch of the same run."""
    suffix = f" ({CONTINUATION})" if execution["continuacion"] else ""
    return execution["id"] + suffix


def _graphs(config: DatasetConfig, ids: list[str], cache: dict[str, Any]) -> list:
    from qcclass.puesta_a_punto.ejecutar import _graphs as load

    missing = [i for i in dict.fromkeys(ids) if i not in cache]
    cache.update(zip(missing, load(config, missing), strict=True))
    return [cache[i] for i in ids]


def counted(rows: pd.DataFrame, head: str) -> np.ndarray:
    """Rows of the main metrics of a head: no ``solo_evaluacion``, no unknown circuit, and a
    real target (-1 only in the family head)."""
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    return regular & (rows["papel"].to_numpy() != UNKNOWN) & (rows[f"y_{head}"].to_numpy() >= 0)


def evaluation_variants(rows: pd.DataFrame) -> np.ndarray:
    """The ``solo_evaluacion`` variants with an algorithm class (exploratory table, sec. 3)."""
    return rows["solo_evaluacion"].to_numpy(dtype=bool) & (rows["y_algoritmo"].to_numpy() >= 0)


# ---- step 1: predictions and unknowns --------------------------------------------------


def _unknowns(
    config: DatasetConfig,
    splits: SplitsConfig,
    settings: FinalEvaluationConfig,
    rows: pd.DataFrame,
    phase16: dict[str, Any],
    outputs: dict[int, dict[str, np.ndarray]],
    gnns: dict[int, Any],
    *,
    acceptance: float,
    n_classes: int,
    cache: dict[str, Any],
    root: Path,
    evaluation: EvaluationConfig,
) -> dict[str, Any]:
    from qcclass.puesta_a_punto import atribucion
    from qcclass.puesta_a_punto import desconocidos as detector_module
    from qcclass.puesta_a_punto.datos import load_sets

    sets = load_sets(config, splits, settings.unknowns.protocol, settings.name)
    train_graphs = _graphs(config, list(sets.train["id"]), cache)
    val_graphs = _graphs(config, list(sets.known_val["id"]), cache)
    stored = phase16["desconocidos"]["umbrales"]
    stored_seeds = list(phase16["semillas"])
    per_seed, tables = [], []
    directory = root / UNKNOWN_DIR
    directory.mkdir(parents=True, exist_ok=True)
    for seed, gnn in gnns.items():
        if seed not in stored_seeds:
            raise desconocidos.ThresholdMismatchError(f"seed {seed} has no phase 16 threshold")
        position = stored_seeds.index(seed)
        _, train_vectors = atribucion.infer(gnn, [gnn.transform(g) for g in train_graphs])
        val_logits, val_vectors = atribucion.infer(gnn, [gnn.transform(g) for g in val_graphs])
        detector, _ = detector_module.fit_detector(
            train_vectors, sets.train["y_algoritmo"].to_numpy(), val_vectors, val_logits, acceptance
        )
        detector = desconocidos.fixed_detector(
            detector,
            {name: stored[name]["por_semilla"][position] for name in desconocidos.SCORES},
            settings.unknowns.threshold_tolerance,
            seed,
        )
        out = outputs[seed]
        result, table = desconocidos.seed_results(
            rows,
            detector,
            out["algoritmo"],
            out["familia"],
            out["vectores"],
            n_classes,
            settings.unknowns.hdbscan,
        )
        table.to_csv(directory / f"s{seed}.csv", index=False)
        per_seed.append(result)
        tables.append(table)
        logger.info(
            "unknowns, seed %d: AUROC %.4f",
            seed,
            result["por_puntuacion"]["mahalanobis"]["auroc"] or float("nan"),
        )
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    role = rows["papel"].to_numpy()
    summary = desconocidos.aggregate(
        per_seed,
        tables,
        rows,
        resamples=settings.bootstrap.resamples,
        seed=derive_seed(evaluation.semilla, "final", "desconocidos"),
    )
    summary["circuitos"] = {
        "conocidos": int(((role == KNOWN) & regular).sum()),
        "desconocidos": int(((role == UNKNOWN) & regular).sum()),
        "desconocidos_con_variantes": int((role == UNKNOWN).sum()),
        "solo_familia": int(((role == FAMILY_ONLY) & regular).sum()),
        "desconocidos_por_algoritmo": {
            str(k): int(v)
            for k, v in rows.loc[(role == UNKNOWN) & regular, "algoritmo"]
            .value_counts()
            .sort_index()
            .items()
        },
        "train_detector": int(len(sets.train)),
        "conocidos_val_umbral": int(len(sets.known_val)),
    }
    summary["umbrales_fase_16"] = {
        name: stored[name]["por_semilla"][: len(gnns)] for name in desconocidos.SCORES
    }
    return summary


def _check_unknowns(rows: pd.DataFrame, settings: FinalEvaluationConfig, mode: Mode) -> None:
    """Real run: the 471 unknowns of D7 and the expected families of sec. 6."""
    if mode.rehearsal:
        return
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    unknown = rows[(rows["papel"] == UNKNOWN) & regular]
    if len(unknown) != settings.unknowns.expected_unknowns:
        raise ValueError(
            f"{len(unknown)} unknown circuits, the pre-registration fixes "
            f"{settings.unknowns.expected_unknowns} (D7)"
        )
    for algorithm, family in settings.unknowns.expected_families.items():
        found = set(unknown.loc[unknown["algoritmo"] == algorithm, "familia"])
        if found != {family}:
            raise ValueError(f"{algorithm}: families {sorted(found)}, expected {family}")


def predict_all(
    config: DatasetConfig,
    splits: SplitsConfig,
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    final: Any,
    *,
    mode: Mode,
    models_root: Path,
    device: str,
    root: Path,
    phase16: dict[str, Any],
    acceptance: float,
) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str], Any], dict[str, Any], dict[str, str]]:
    """Step 1: evaluated rows, predictions of every model, the unknowns and the files."""
    from qcclass.entrenamiento.modelos_finales import BASELINE_DIR, gnn_directory
    from qcclass.lineabase.configuracion import load_baseline_config
    from qcclass.lineabase.ejecutar import CACHE_DIR, output_dir

    labels = vocabulary(config)
    classes, families = labels.classes, labels.families
    baseline = load_baseline_config(final.baseline_config)
    wl_settings = next(r.wl for r in baseline.rungs.values() if r.source == "wl")
    cache_dir = output_dir(config) / CACHE_DIR
    graph_cache: dict[str, Any] = {}
    rows_by_protocol, models, files = {}, {}, {}
    unknowns: dict[str, Any] = {}
    for protocol in final.gnn_protocols:
        with_unknowns = protocol == settings.unknowns.protocol
        rows = evaluated_rows(
            config, splits, protocol, mode, settings.name, with_unknowns=with_unknowns
        )
        if with_unknowns:
            _check_unknowns(rows, settings, mode)
        rows_by_protocol[protocol] = rows
        started = time.monotonic()
        graphs = _graphs(config, list(rows["id_original"]), graph_cache)
        training = (
            predicciones.TRAIN_ONLY if protocol in final.train_only else predicciones.TRAIN_AND_VAL
        )
        outputs, gnns = {}, {}
        for seed in final.gnn_seeds:
            directory = gnn_directory(models_root, protocol, seed)
            gnn = predicciones.load_gnn(
                directory, classes, families, device=device, training=training
            )
            outputs[seed] = predicciones.gnn_outputs(gnn, graphs)
            files[
                (directory / gnn.info["pesos"]["archivo"]).relative_to(models_root).as_posix()
            ] = gnn.info["pesos"]["sha256"]
            if with_unknowns:
                gnns[seed] = gnn
        models[(protocol, predicciones.GNN)] = predicciones.ModelPredictions(
            model=predicciones.GNN,
            protocol=protocol,
            seeds=tuple(final.gnn_seeds),
            ids=list(rows["id"]),
            algorithm=np.stack(
                [predicciones.probabilities(o["algoritmo"]) for o in outputs.values()]
            ),
            family=np.stack([predicciones.probabilities(o["familia"]) for o in outputs.values()]),
        )
        logger.info("%s: GNN, %d rows, %.0f s", protocol, len(rows), time.monotonic() - started)
        if with_unknowns:
            unknowns = _unknowns(
                config,
                splits,
                settings,
                rows,
                phase16,
                outputs,
                gnns,
                acceptance=acceptance,
                n_classes=len(classes),
                cache=graph_cache,
                root=root,
                evaluation=evaluation,
            )
        del outputs, gnns
        if protocol in final.baseline_protocols:
            for rung in final.baseline_studies:
                started = time.monotonic()
                result = predicciones.baseline_predictions(
                    config,
                    models_root / BASELINE_DIR / protocol / rung,
                    protocol,
                    list(rows["id_original"]),
                    classes,
                    expected_seeds=tuple(final.baseline_seeds),
                    wl_settings=wl_settings,
                    cache=cache_dir,
                    root=models_root,
                )
                result.ids = list(rows["id"])
                models[(protocol, rung)] = result
                files.update(result.files)
                logger.info("%s: %s, %.0f s", protocol, rung, time.monotonic() - started)
        for (name_protocol, name), result in models.items():
            if name_protocol == protocol:
                result.save(root / PREDICTIONS_DIR / protocol / f"{name}.npz")
    return rows_by_protocol, models, unknowns, files


# ---- step 2: metrics -------------------------------------------------------------------


def all_metrics(
    rows_by_protocol: dict[str, pd.DataFrame],
    models: dict[tuple[str, str], Any],
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    labels: Any,
) -> dict[str, Any]:
    """Sec. 3 for every protocol, model and head, the exploratory table of the
    ``solo_evaluacion`` variants and the combined σ of the GNN (sec. 4)."""
    result: dict[str, Any] = {}
    sigma_input = {}
    for (protocol, name), model in models.items():
        rows = rows_by_protocol[protocol]
        common = {
            "top_k": evaluation.top_k,
            "resamples": settings.bootstrap.resamples,
            "level": settings.bootstrap.level,
        }
        entry: dict[str, Any] = {"semillas": list(model.seeds), "determinista": model.deterministic}
        mask = counted(rows, "algoritmo")
        entry["algoritmo"] = rendimiento.head_metrics(
            rows[mask],
            model.algorithm[:, mask],
            "algoritmo",
            labels.classes,
            seed=derive_seed(evaluation.semilla, "final", "metricas", protocol, name, "algoritmo"),
            **common,
        )
        if model.family is not None and protocol not in settings.without_family_head:
            mask = counted(rows, "familia")
            entry["familia"] = rendimiento.head_metrics(
                rows[mask],
                model.family[:, mask],
                "familia",
                labels.families,
                seed=derive_seed(
                    evaluation.semilla, "final", "metricas", protocol, name, "familia"
                ),
                **common,
            )
        mask = evaluation_variants(rows)
        if mask.any():
            entry["solo_evaluacion"] = rendimiento.head_metrics(
                rows[mask],
                model.algorithm[:, mask],
                "algoritmo",
                labels.classes,
                seed=derive_seed(evaluation.semilla, "final", "metricas", protocol, name, "solo"),
                with_breakdowns=False,
                **common,
            )
        result.setdefault(protocol, {})[name] = entry
        if name == predicciones.GNN:
            sigma_input[protocol] = entry["algoritmo"]["metricas"]["f1_macro"]["por_semilla"]
    return {"por_protocolo": result, "ruido_gnn": rendimiento.combined_gnn_sigma(sigma_input)}


# ---- step 3: comparisons ---------------------------------------------------------------


def _angle_classes(settings: FinalEvaluationConfig, labels: Any) -> list[int]:
    table = pd.read_csv(settings.angle_classes)
    names = table.loc[table["incluida"].astype(str) == "True", "clase"].tolist()
    return [labels.classes.index(n) for n in names]


def compare(
    comparison: Comparison,
    rows_by_protocol: dict[str, pd.DataFrame],
    models: dict[tuple[str, str], Any],
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    labels: Any,
) -> dict[str, Any]:
    """One comparison with the algorithm D3 (sec. 2.1)."""
    rows = rows_by_protocol[comparison.protocol]
    mask = counted(rows, "algoritmo")
    if comparison.rows == "mapped":
        mask &= rows["nivel"].to_numpy() == "mapped"
    if not mask.any():  # sec. 7: what cannot be run as planned stops the evaluation
        raise ValueError(f"{comparison.id}: no rows to compare in {comparison.protocol}")
    metric = comparaciones.f1_macro
    classes = None
    if comparison.classes == "clases_angulos":
        classes = _angle_classes(settings, labels)
        metric = comparaciones.f1_subset(classes)
    first = models[(comparison.protocol, comparison.model)]
    second = models[(comparison.protocol, comparison.rival)]
    result = comparaciones.paired_d3(
        rows["y_algoritmo"].to_numpy()[mask],
        rows["group_id"].to_numpy()[mask],
        comparaciones.SeededPredictions(comparison.model, first.predicted()[:, mask]),
        comparaciones.SeededPredictions(comparison.rival, second.predicted()[:, mask]),
        n_classes=len(labels.classes),
        metric=metric,
        resamples=settings.bootstrap.resamples,
        seed=derive_seed(evaluation.semilla, "final", comparison.id),
        levels=(settings.bootstrap.level, settings.bootstrap.equivalence_level),
    )
    result.update(
        {
            "id": comparison.id,
            "protocolo": comparison.protocol,
            "filas_usadas": comparison.rows,
            "clases": [labels.classes[i] for i in classes] if classes else None,
        }
    )
    return result


def all_comparisons(
    rows_by_protocol: dict[str, pd.DataFrame],
    models: dict[tuple[str, str], Any],
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    labels: Any,
) -> dict[str, Any]:
    """Sec. 2.2-2.4: Holm on the main ones; the unadjusted p-value elsewhere."""
    boot = settings.bootstrap
    level_90 = f"{round(100 * boot.equivalence_level)}"

    def run(items: tuple[Comparison, ...]) -> dict[str, dict]:
        return {
            c.id: compare(c, rows_by_protocol, models, settings, evaluation, labels) for c in items
        }

    main = run(settings.main)
    adjusted = comparaciones.holm_family(main)
    for key, result in main.items():
        result["p_ajustado_holm"] = adjusted[key]
        result.update(
            comparaciones.verdicts(
                {**result, "intervalos": {"90": result["intervalos"][level_90]}},
                adjusted[key],
                alpha=boot.alpha,
                margin=boot.margin,
            )
        )
    secondary = run(settings.secondary)
    for result in secondary.values():
        result.update(
            comparaciones.verdicts(
                {**result, "intervalos": {"90": result["intervalos"][level_90]}},
                result["p_valor"],
                alpha=boot.alpha,
                margin=boot.margin,
            )
        )
    exploratory = run(settings.exploratory)
    return {"principales": main, "secundarias": secondary, "exploratorias": exploratory}


# ---- step 4: explainability ------------------------------------------------------------


def explain(
    config: DatasetConfig,
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    tuning: Any,
    rows: pd.DataFrame,
    phase16: dict[str, Any],
    *,
    seeds: tuple[int, ...],
    models_root: Path,
    device: str,
    root: Path,
    execution: str,
) -> tuple[dict[str, Any], list[int]]:
    """Sec. 5 (amendment 2) with the phase 16 code: the labelled variants with a class.
    A seed already done by this same run (``execution``) is reused (a resumed run) and
    listed; one from another run is redone. Returns the analysis and the reused seeds."""
    from qcclass.entrenamiento.modelos_finales import gnn_directory
    from qcclass.puesta_a_punto.ejecutar import (
        SEED_FILE,
        SEEDS_DIR,
        _load_seed,
        analyse,
        explain_seed,
        prepare_variant_rows,
    )

    labels = vocabulary(config)
    chosen = rows[evaluation_variants(rows)].reset_index(drop=True)
    variants = prepare_variant_rows(config, chosen, labels)
    logger.info("explainability: %d labelled variants with a class", len(variants))
    directory = root / EXPLAIN_DIR
    cache: dict[str, Any] = {}
    raw = None
    reused = []
    for seed in seeds:
        seed_dir = directory / SEEDS_DIR / f"s{seed}"
        if (seed_dir / SEED_FILE).is_file():
            done = json.loads((seed_dir / SEED_FILE).read_text(encoding="utf-8"))
            if done.get("ejecucion") == execution:
                logger.info("explainability, seed %d: done earlier in this run", seed)
                reused.append(seed)
                continue
            logger.info("explainability, seed %d: from another run, redone", seed)
        seed_dir.mkdir(parents=True, exist_ok=True)
        raw = raw or _graphs(config, [v.id for v in variants], cache)
        gnn = predicciones.load_gnn(
            gnn_directory(models_root, settings.explainability.protocol, seed),
            labels.classes,
            labels.families,
            device=device,
            training=predicciones.TRAIN_AND_VAL,
        )
        times: dict[str, float] = {}
        explained = explain_seed(tuning, variants, gnn, seed, raw, seed_dir, times)
        info = {
            "semilla": seed,
            "circuitos": {"variantes": len(variants)},
            "nodos_variantes": explained["nodos_variantes"],
            "segundos": times,
            "dispositivo": device,
            "modelo_sha256": gnn.info["pesos"]["sha256"],
            "ejecucion": execution,
        }
        write_text_durable(json.dumps(info, indent=2) + "\n", seed_dir / SEED_FILE)
        logger.info("explainability, seed %d: done in %.0f s", seed, sum(times.values()))
    loaded = [_load_seed(directory / SEEDS_DIR / f"s{seed}") for seed in seeds]
    detectors = pd.DataFrame(phase16["detectores"])
    return analyse(tuning, evaluation, variants, loaded, directory, detectors), reused


# ---- whole run -------------------------------------------------------------------------


def phase16_summary(config: DatasetConfig) -> dict[str, Any]:
    """``<resultados>/dev/resumen.json``: thresholds and detector table of the phase 16.

    Raises:
        ValueError: if it is missing or lacks the per-seed thresholds or the detector table.
    """
    from qcclass.puesta_a_punto.ejecutar import SUMMARY_FILE as PHASE16_FILE
    from qcclass.puesta_a_punto.ejecutar import output_root as phase16_root

    path = phase16_root(config, False) / PHASE16_FILE
    if not path.is_file():
        raise ValueError(f"{path} is missing: the phase 16 summary fixes the thresholds")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if "detectores" not in summary or "desconocidos" not in summary:
        raise ValueError(f"{path}: no detector table or unknown thresholds")
    return summary


def _access_log_size(config: DatasetConfig) -> int:
    path = access_log_path(config)
    return path.stat().st_size if path.is_file() else -1


def run_final_evaluation(
    config: DatasetConfig,
    splits: SplitsConfig,
    settings: FinalEvaluationConfig,
    evaluation: EvaluationConfig,
    *,
    mode: Mode,
    models_root: Path,
    device: str,
) -> dict[str, Any]:
    """Every step (module docstring); returns the summary.

    Raises:
        AlreadyEvaluatedError: a real run with a report already in ``results/final/``.
        ProtectedAccessError: a rehearsal that changed the access log.
    """
    from qcclass.entrenamiento.modelos_finales import load_final_config, require_clean_tree
    from qcclass.puesta_a_punto.configuracion import load_tuning_config
    from qcclass.seguimiento.procedencia import start_provenance

    root = output_root(config, mode)
    if not mode.rehearsal and (root / REPORT_FILE).exists():
        raise AlreadyEvaluatedError(
            f"{root / REPORT_FILE} exists: the final evaluation runs once (sec. 7); any later "
            "analysis goes in results/posterior/"
        )
    commit = check_preregistration(config.rutas.raiz, settings.tag)
    git = require_clean_tree(config.rutas.raiz)
    if settings.bootstrap.resamples != evaluation.bootstrap.remuestreos:
        raise ValueError("the resamples differ from configs/evaluacion.yaml")
    access_before = _access_log_size(config)
    execution = start_execution(root)
    if mode.permit is not None:
        mode = replace(mode, permit=replace(mode.permit, execution=execution_label(execution)))
    started = time.monotonic()
    provenance = start_provenance(config, settings.name, device=device)
    final = load_final_config(settings.final_models, config.rutas.raiz)
    tuning = load_tuning_config(settings.explainability.tuning_config)
    phase16 = phase16_summary(config)
    if tuple(tuning.seeds) != tuple(final.gnn_seeds):
        raise ValueError("the explainability seeds differ from the final GNN seeds")
    labels = vocabulary(config)
    root.mkdir(parents=True, exist_ok=True)
    times: dict[str, float] = {}

    step = time.monotonic()
    rows_by_protocol, models, unknowns, files = predict_all(
        config,
        splits,
        settings,
        evaluation,
        final,
        mode=mode,
        models_root=models_root,
        device=device,
        root=root,
        phase16=phase16,
        acceptance=tuning.acceptance,
    )
    times["predicciones_y_desconocidos"] = time.monotonic() - step
    step = time.monotonic()
    metrics = all_metrics(rows_by_protocol, models, settings, evaluation, labels)
    comparisons = all_comparisons(rows_by_protocol, models, settings, evaluation, labels)
    times["metricas_y_comparaciones"] = time.monotonic() - step
    step = time.monotonic()
    explainability, reused = explain(
        config,
        settings,
        evaluation,
        tuning,
        rows_by_protocol[settings.explainability.protocol],
        phase16,
        seeds=tuple(final.gnn_seeds),
        models_root=models_root,
        device=device,
        root=root,
        execution=execution["id"],
    )
    times["explicabilidad"] = time.monotonic() - step
    access_after = _access_log_size(config)
    if mode.rehearsal and access_after != access_before:
        raise ProtectedAccessError("the rehearsal changed results/accesos_test.log")
    summary = {
        "modo": mode.name,
        "conjunto_evaluado": mode.evaluated,
        "etiqueta_preregistro": settings.tag,
        "commit_etiqueta": commit,
        "git_commit": git["git_commit"],
        "version_dataset": provenance.tags.get("version_dataset", ""),
        "huella_dataset": provenance.tags.get("huella_dataset", ""),
        "equipo": provenance.machine,
        "dispositivo": device,
        "accesos_test_registrados": not mode.rehearsal,
        "ejecucion": {**execution, "semillas_explicabilidad_reutilizadas": reused},
        "filas_por_protocolo": {
            p: {k: int(v) for k, v in rows["papel"].value_counts().sort_index().items()}
            for p, rows in rows_by_protocol.items()
        },
        "comparaciones": comparisons,
        "metricas": metrics,
        "desconocidos": unknowns,
        "explicabilidad": explainability,
        "segundos": times,
        "segundos_total": time.monotonic() - started,
    }
    write_outputs(summary, files, root)
    return summary


def comparison_table(summary: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for kind, items in summary["comparaciones"].items():
        for result in items.values():
            rows.append(
                {
                    "tipo": kind,
                    "id": result["id"],
                    "protocolo": result["protocolo"],
                    "modelo": result["modelo"],
                    "rival": result["rival"],
                    "filas": result["filas"],
                    "grupos": result["grupos"],
                    "valor_modelo": result["valor_modelo"],
                    "valor_rival": result["valor_rival"],
                    "diferencia": result["diferencia"],
                    "ic95_inf": result["intervalos"]["95"][0],
                    "ic95_sup": result["intervalos"]["95"][1],
                    "ic90_inf": result["intervalos"]["90"][0],
                    "ic90_sup": result["intervalos"]["90"][1],
                    "p": result["p_valor"],
                    "p_holm": result.get("p_ajustado_holm"),
                    "veredicto_estadistico": result.get("veredicto_estadistico"),
                    "veredicto_practico": result.get("veredicto_practico"),
                    "frase_final": result.get("frase_final"),
                }
            )
    return pd.DataFrame(rows)


def metric_table(summary: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for protocol, by_model in summary["metricas"]["por_protocolo"].items():
        for model, entry in by_model.items():
            for head in (*HEADS, "solo_evaluacion"):
                if head not in entry:
                    continue
                for metric, values in entry[head]["metricas"].items():
                    rows.append(
                        {
                            "protocolo": protocol,
                            "modelo": model,
                            "cabeza": head,
                            "metrica": metric,
                            "n": entry[head]["n"],
                            "semillas": entry[head]["semillas"],
                            "media": values["media"],
                            "desviacion": values["desviacion"],
                            "ic95_inf": values["intervalo"][0],
                            "ic95_sup": values["intervalo"][1],
                        }
                    )
    return pd.DataFrame(rows)


def write_outputs(summary: dict[str, Any], files: dict[str, str], root: Path) -> None:
    from qcclass.final.informe import render_report

    write_text_durable(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float) + "\n",
        root / SUMMARY_FILE,
    )
    write_text_durable(json.dumps(files, indent=2, sort_keys=True) + "\n", root / "modelos.json")
    comparison_table(summary).to_csv(root / "comparaciones.csv", index=False)
    metric_table(summary).to_csv(root / "metricas.csv", index=False)
    write_text_durable(render_report(summary), root / REPORT_FILE)


def log_run(summary: dict[str, Any], root: Path, settings: FinalEvaluationConfig) -> bool:
    """One MLflow run with the report (queued on disk if the server does not answer)."""
    from qcclass.seguimiento.registro import ResilientRun

    rehearsal = summary["modo"] == "ensayo"
    run = ResilientRun(
        experiment=settings.mlflow_experiment + ("_ensayo" if rehearsal else ""),
        run_name=f"{settings.name}.{summary['modo']}",
        tags={
            "modo": summary["modo"],
            "equipo": summary["equipo"],
            "etiqueta_preregistro": settings.tag,
        },
        spool=root / "mlflow",
    )
    if run.fresh:
        run.log_params(
            {
                "conjunto_evaluado": summary["conjunto_evaluado"],
                "commit_etiqueta": summary["commit_etiqueta"],
                "git_commit": summary["git_commit"],
                "version_dataset": summary["version_dataset"],
            }
        )
        values = {}
        for kind in ("principales", "secundarias"):
            for key, result in summary["comparaciones"][kind].items():
                values[f"{key}.diferencia"] = result["diferencia"]
                values[f"{key}.p"] = result["p_valor"]
        run.log_metrics(values)
    for name in (SUMMARY_FILE, REPORT_FILE, "comparaciones.csv", "metricas.csv", "modelos.json"):
        run.log_artifact(root / name)
    motifs = root / EXPLAIN_DIR / "motivos"
    if motifs.is_dir():
        run.log_artifacts(motifs, f"{EXPLAIN_DIR}/motivos")
    return run.close("FINISHED")
