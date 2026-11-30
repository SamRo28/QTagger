"""Report of a GNN search (phase 12, ``qcclass informe-busqueda-gnn``).

Read-only on the Optuna study and the MLflow runs. Writes ``<resultados>/busqueda_gnn/<study>/``:

* ``historial.csv``: every trial (state, machine, hyperparameters, value, family F1, F1 per
  block, hours, predicted hours, reason of a failure, best value so far);
* ``importancia.csv``: fANOVA importance of every hyperparameter for the algorithm macro F1
  (the objective) and for the family macro F1, on the complete trials (repeated trials left
  out, seed fixed);
* ``coordenadas_paralelas.csv``: hyperparameters and values of the complete trials;
* ``tiempos.csv``: median training and evaluation seconds per epoch of every complete trial
  (MLflow histories), real and predicted hours;
* ``mejor_intento.{json,md}``: evaluation of the held-out predictions of the best trial
  (:func:`qcclass.evaluacion.informe.evaluate`), with the contingency check of the plan
  (a class below ``F1_FLOOR``);
* ``comparacion_linea_base.{json,csv}``: exploratory comparison with the baseline finalists
  on the same held-out predictions: macro F1 overall, per class and per level, with a paired
  group bootstrap (GNN minus finalist); no multiple-comparison correction;
* ``repeticiones_bloque<b>.csv`` and ``repeticiones_bloque<b>_pares.csv`` (only with
  ``repeats``): block ``b`` of the best trial as the search trained it and every identical
  retraining of it in another MLflow experiment (same hyperparameters, seed and settings;
  ``configs/experimentos/gnn_mejor.yaml``): macro F1 of both heads from the predictions,
  training loss at ``LOSS_EPOCHS`` and, for every pair of runs, the percentage of held-out
  circuits with a different prediction. It measures the nondeterminism of the GPU;
* ``figuras/``: history, importances and parallel coordinates (PNG);
* ``RESUMEN.md``.

It also writes ``<resultados>/medicion/tiempos_busqueda_gnn_<machine>.json`` (median times of
every configuration measured in the search), which :class:`qcclass.modelos.tiempo.TimeModel`
adds to the machine's calibration.
"""

import json
import logging
import statistics
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from qcclass.circuitos import write_text_atomic
from qcclass.config import EvaluationConfig
from qcclass.evaluacion.bootstrap import group_counts, paired_bootstrap
from qcclass.evaluacion.informe import evaluate, write_report
from qcclass.evaluacion.metricas import confusion, per_class, scores_from_confusion
from qcclass.evaluacion.predicciones import attach_metadata, head_rows
from qcclass.modelos.tiempo import SEARCH_TIMES_FILE, TimeModel
from qcclass.semillas import derive_seed

logger = logging.getLogger(__name__)

REPORT_DIR = "busqueda_gnn"
FIGURES_DIR = "figuras"
SUMMARY_FILE = "RESUMEN.md"
HEAD = "algoritmo"
F1_FLOOR = 0.5  # plan, phase 12, task 7: a class below it stops the plan
BASELINE_MARGIN = 0.02  # plan, phase 12, task 7: GNN more than 2 points below the best baseline
MODEL_KEYS = ("tipo_capa", "dim", "capas", "nodo_virtual", "agregacion")
LEVEL_COLUMN = "nivel"
LOSS_EPOCHS = (1, 10, 30, 100)
LOSS_METRIC = "perdida"
REPEATS_FILE = "repeticiones_bloque{block}.csv"
PAIRS_FILE = "repeticiones_bloque{block}_pares.csv"
RUN_PREDICTIONS = "predicciones.parquet"
# Settings that must match for a run to repeat the search trial (the code version, the
# machine and the CPU threads may differ).
IDENTITY_PREFIXES = ("modelo.", "entrenamiento.")
IDENTITY_KEYS = ("semilla", "microlote_inicial", "precision_mixta_efectiva", "dispositivo")


# --------------------------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------------------------


def unique_complete(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    """Complete trials, without those that repeated a complete trial (not trained)."""
    return [
        t
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if "repite_intento" not in t.user_attrs
    ]


def trial_history(study: optuna.Study) -> pd.DataFrame:
    """One row per trial, in trial-number order (see the module docstring)."""
    rows, best = [], float("-inf")
    for t in sorted(study.get_trials(deepcopy=False), key=lambda t: t.number):
        hours = (
            (t.datetime_complete - t.datetime_start).total_seconds() / 3600
            if t.datetime_start and t.datetime_complete
            else None
        )
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
            best = max(best, t.value)
        blocks = t.user_attrs.get("f1_bloques") or []
        last_step = max(t.intermediate_values) if t.intermediate_values else None
        rows.append(
            {
                "intento": t.number,
                "estado": t.state.name,
                "equipo": t.user_attrs.get("equipo"),
                **{f"param_{k}": v for k, v in sorted(t.params.items())},
                "f1_algoritmo": t.value,
                "f1_algoritmo_desviacion": float(np.std(blocks)) if len(blocks) > 1 else None,
                "f1_familia": t.user_attrs.get("f1_familia_media"),
                "f1_bloques": json.dumps([round(v, 5) for v in blocks]) if blocks else "",
                "paso_recorte": last_step if t.state == optuna.trial.TrialState.PRUNED else None,
                "inicio": t.datetime_start.isoformat(timespec="seconds")
                if t.datetime_start
                else None,
                "fin": t.datetime_complete.isoformat(timespec="seconds")
                if t.datetime_complete
                else None,
                "horas": None if hours is None else round(hours, 3),
                "horas_previstas": t.user_attrs.get("horas_previstas"),
                "motivo": t.user_attrs.get("motivo", "error" if t.state.name == "FAIL" else ""),
                "repite_intento": t.user_attrs.get("repite_intento"),
                "reencolado_de": t.user_attrs.get("reencolado_de"),
                "huella": t.user_attrs.get("huella"),
                "mejor_hasta_ahora": None if best == float("-inf") else best,
            }
        )
    return pd.DataFrame(rows)


def _copy_study(trials: list[optuna.trial.FrozenTrial]) -> optuna.Study:
    study = optuna.create_study(direction="maximize")
    study.add_trials(trials)
    return study


def importances(trials: list[optuna.trial.FrozenTrial], seed: int) -> pd.DataFrame:
    """fANOVA importance of every hyperparameter for the algorithm and the family F1."""
    study = _copy_study(trials)
    result = {}
    for name, target in (
        ("algoritmo", None),
        ("familia", lambda t: float(t.user_attrs["f1_familia_media"])),
    ):
        result[name] = optuna.importance.get_param_importances(
            study,
            evaluator=optuna.importance.FanovaImportanceEvaluator(seed=seed),
            target=target,
        )
    table = pd.DataFrame(result).rename_axis("hiperparametro").reset_index()
    return table.sort_values("algoritmo", ascending=False).reset_index(drop=True)


def parallel_table(trials: list[optuna.trial.FrozenTrial]) -> pd.DataFrame:
    """Hyperparameters (alphabetical, so the columns do not depend on the sampling order) and
    values of the complete trials (parallel coordinates)."""
    return pd.DataFrame(
        [
            {
                "intento": t.number,
                **dict(sorted(t.params.items())),
                "f1_algoritmo": t.value,
                "f1_familia": t.user_attrs.get("f1_familia_media"),
            }
            for t in sorted(trials, key=lambda t: t.number)
        ]
    )


def plateau(history: pd.DataFrame) -> dict[str, Any]:
    """Best complete trial and the trials within one block standard deviation of it."""
    complete = history[(history["estado"] == "COMPLETE") & history["repite_intento"].isna()]
    best = complete.loc[complete["f1_algoritmo"].idxmax()]
    floor = best["f1_algoritmo"] - best["f1_algoritmo_desviacion"]
    inside = complete[complete["f1_algoritmo"] >= floor].sort_values(
        "f1_algoritmo", ascending=False
    )
    return {
        "mejor": int(best["intento"]),
        "valor": float(best["f1_algoritmo"]),
        "desviacion_bloques": float(best["f1_algoritmo_desviacion"]),
        "umbral": float(floor),
        "intentos": inside["intento"].astype(int).tolist(),
    }


# --------------------------------------------------------------------------------------------
# Times
# --------------------------------------------------------------------------------------------


def runs_by_fingerprint(client: Any, experiment: str) -> dict[str, Any]:
    """MLflow runs of the search experiment by their ``huella`` tag (a requeued trial keeps
    the run of the trial it repeats)."""
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"no MLflow experiment '{experiment}'")
    runs = client.search_runs([found.experiment_id], max_results=1000)
    return {r.data.tags["huella"]: r for r in runs if "huella" in r.data.tags}


def measured_times(
    trials: list[optuna.trial.FrozenTrial], client: Any, runs: dict[str, Any], blocks: int
) -> pd.DataFrame:
    """Median training and evaluation seconds per epoch of every complete trial."""
    rows = []
    for t in sorted(trials, key=lambda t: t.number):
        run = runs.get(t.user_attrs.get("huella"))
        if run is None:
            logger.warning("trial %d: no MLflow run", t.number)
            continue
        history = {
            name: [
                m.value
                for block in range(blocks)
                for m in client.get_metric_history(run.info.run_id, f"bloque{block}.{name}")
            ]
            for name in ("segundos_entrenamiento", "segundos_evaluacion")
        }
        if not history["segundos_entrenamiento"]:
            continue
        rows.append(
            {
                "intento": t.number,
                "equipo": t.user_attrs.get("equipo"),
                **{k: t.params[k] for k in MODEL_KEYS},
                "epocas": t.params.get("epocas"),
                "segundos_entrenamiento_epoca": statistics.median(
                    history["segundos_entrenamiento"]
                ),
                "segundos_evaluacion": statistics.median(history["segundos_evaluacion"])
                if history["segundos_evaluacion"]
                else None,
                "horas_reales": (t.datetime_complete - t.datetime_start).total_seconds() / 3600,
                "horas_bloques": sum(t.user_attrs.get("segundos_bloques", [])) / 3600,
                "horas_previstas": t.user_attrs.get("horas_previstas"),
            }
        )
    return pd.DataFrame(rows)


def search_time_estimates(times: pd.DataFrame, study_name: str) -> dict[str, dict[str, Any]]:
    """Per machine, the median times of every configuration (``estimaciones`` entries)."""
    files = {}
    for machine, part in times.groupby("equipo"):
        estimates = []
        for key, rows in part.groupby(list(MODEL_KEYS), sort=True):
            model = dict(zip(MODEL_KEYS, key, strict=True))
            model["dim"], model["capas"] = int(model["dim"]), int(model["capas"])
            model["nodo_virtual"] = bool(model["nodo_virtual"])
            estimates.append(
                {
                    "modelo": model,
                    "segundos_entrenamiento_epoca": float(
                        rows["segundos_entrenamiento_epoca"].median()
                    ),
                    "segundos_evaluacion": float(rows["segundos_evaluacion"].median()),
                    "intentos": rows["intento"].astype(int).tolist(),
                }
            )
        files[str(machine)] = {
            "equipo": str(machine),
            "origen": f"estudio {study_name}: mediana de los intentos completos",
            "estimaciones": estimates,
        }
    return files


def time_model_check(
    times: pd.DataFrame, results: Path, blocks: int, evaluate_every: int
) -> pd.DataFrame:
    """Real hours against the refitted time model (without overhead) of every trial."""
    rows = []
    for machine, part in times.groupby("equipo"):
        model = TimeModel.load(results, str(machine))
        if model is None:
            continue
        for row in part.itertuples(index=False):
            settings = {k: getattr(row, k) for k in MODEL_KEYS}
            predicted = model.trial_hours(
                settings,
                epochs=int(row.epocas),
                blocks=blocks,
                evaluate_every=evaluate_every,
                overhead=1.0,
            )
            rows.append(
                {
                    "intento": row.intento,
                    "equipo": machine,
                    "horas_reales": row.horas_reales,
                    "horas_modelo_nuevo": predicted,
                    "real_entre_modelo_nuevo": row.horas_reales / predicted,
                    "real_entre_prevision_busqueda": row.horas_reales / row.horas_previstas
                    if row.horas_previstas
                    else None,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Held-out predictions: best trial and baseline finalists
# --------------------------------------------------------------------------------------------


def best_predictions(
    study: optuna.Study, output: Path, client: Any, runs: dict[str, Any], oof_file: str
) -> tuple[optuna.trial.FrozenTrial, pd.DataFrame]:
    """Held-out predictions of the best trial: the local file of its run directory, or the
    MLflow artifact (downloaded there)."""
    best = study.best_trial
    fingerprint = best.user_attrs["huella"]
    path = output / fingerprint / oof_file
    if not path.is_file():
        run = runs.get(fingerprint)
        if run is None:
            raise ValueError(f"trial {best.number}: no predictions here and no MLflow run")
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download_artifacts(run.info.run_id, oof_file, str(path.parent))
    return best, pd.read_parquet(path)


def _head_table(table: pd.DataFrame) -> pd.DataFrame:
    return head_rows(table, HEAD).sort_values("id").reset_index(drop=True)


def _counts(rows: pd.DataFrame, n_classes: int) -> Any:
    return group_counts(
        rows[f"y_{HEAD}"].to_numpy(),
        rows[f"pred_{HEAD}"].to_numpy(),
        rows["group_id"].to_numpy(),
        n_classes,
    )


def _f1(rows: pd.DataFrame, n_classes: int) -> float:
    matrix = confusion(rows[f"y_{HEAD}"], rows[f"pred_{HEAD}"], n_classes)
    return float(scores_from_confusion(matrix)["f1_macro"])


def compare_with_baseline(
    gnn: pd.DataFrame,
    finalists: dict[str, pd.DataFrame],
    metadata: pd.DataFrame,
    class_names: tuple[str, ...],
    evaluation: EvaluationConfig,
    key: str,
) -> dict[str, Any]:
    """Exploratory comparison of the GNN with every finalist on the same rows (see the module
    docstring). ``finalists``: ``{name: prediction table}``.

    Raises:
        ValueError: if a finalist was not evaluated on the same circuits as the GNN.
    """
    n_classes = len(class_names)
    gnn_rows = attach_metadata(_head_table(gnn), metadata)
    result: dict[str, Any] = {
        "exploratorio": True,
        "remuestreos": evaluation.bootstrap.remuestreos,
        "nivel_confianza": evaluation.bootstrap.nivel,
        "n": len(gnn_rows),
        "finalistas": {},
    }
    for name, table in finalists.items():
        other = _head_table(table)
        if not other["id"].equals(gnn_rows["id"]):
            raise ValueError(f"{name}: not evaluated on the same circuits as the GNN")
        if not other[f"y_{HEAD}"].equals(gnn_rows[f"y_{HEAD}"]):
            raise ValueError(f"{name}: different targets for the same circuits")
        other = other.assign(**{LEVEL_COLUMN: gnn_rows[LEVEL_COLUMN].to_numpy()})

        def paired(first: pd.DataFrame, second: pd.DataFrame, part: str, name: str = name) -> dict:
            return {
                "gnn": _f1(first, n_classes),
                "finalista": _f1(second, n_classes),
                **paired_bootstrap(
                    _counts(first, n_classes),
                    _counts(second, n_classes),
                    resamples=evaluation.bootstrap.remuestreos,
                    level=evaluation.bootstrap.nivel,
                    seed=derive_seed(evaluation.semilla, "comparacion", key, name, part),
                ),
            }

        levels = {
            str(level): paired(
                gnn_rows[gnn_rows[LEVEL_COLUMN] == level],
                other[other[LEVEL_COLUMN] == level],
                f"nivel_{level}",
            )
            | {"n": int((gnn_rows[LEVEL_COLUMN] == level).sum())}
            for level in sorted(gnn_rows[LEVEL_COLUMN].dropna().unique())
        }
        gnn_classes = per_class(
            confusion(gnn_rows[f"y_{HEAD}"], gnn_rows[f"pred_{HEAD}"], n_classes), class_names
        )
        other_classes = per_class(
            confusion(other[f"y_{HEAD}"], other[f"pred_{HEAD}"], n_classes), class_names
        )
        result["finalistas"][name] = {
            "global": paired(gnn_rows, other, "global"),
            "por_nivel": levels,
            "por_clase": [
                {
                    "clase": g["clase"],
                    "soporte": g["soporte"],
                    "gnn": g["f1"],
                    "finalista": o["f1"],
                    "diferencia": g["f1"] - o["f1"],
                }
                for g, o in zip(gnn_classes, other_classes, strict=True)
            ],
        }
    return result


def comparison_rows(comparison: dict[str, Any]) -> pd.DataFrame:
    """Long table of the comparison (one row per finalist, scope and value)."""
    rows = []
    for name, entry in comparison["finalistas"].items():
        rows.append({"finalista": name, "ambito": "global", "valor": "", **entry["global"]})
        for level, values in entry["por_nivel"].items():
            rows.append({"finalista": name, "ambito": "nivel", "valor": level, **values})
        for item in entry["por_clase"]:
            rows.append(
                {
                    "finalista": name,
                    "ambito": "clase",
                    "valor": item["clase"],
                    "n": item["soporte"],
                    "gnn": item["gnn"],
                    "finalista_f1": item["finalista"],
                    "diferencia": item["diferencia"],
                }
            )
    return pd.DataFrame(rows)


def contingency(report: dict[str, Any], comparison: dict[str, Any]) -> dict[str, Any]:
    """Checkpoint of the plan: classes below :data:`F1_FLOOR` and the GNN against the best
    finalist (more than :data:`BASELINE_MARGIN` below stops the plan)."""
    low = [c for c in report[HEAD]["por_clase"] if c["soporte"] and c["f1"] < F1_FLOOR]
    best_name, best = max(
        comparison["finalistas"].items(), key=lambda item: item[1]["global"]["finalista"]
    )
    gap = best["global"]["gnn"] - best["global"]["finalista"]
    return {
        "clases_bajo_umbral": [{"clase": c["clase"], "f1": c["f1"]} for c in low],
        "umbral_f1_clase": F1_FLOOR,
        "mejor_linea_base": best_name,
        "diferencia_con_mejor_linea_base": gap,
        "margen": BASELINE_MARGIN,
        "activar_contingencia": bool(low) or gap < -BASELINE_MARGIN,
    }


# --------------------------------------------------------------------------------------------
# Figures and summary
# --------------------------------------------------------------------------------------------


def _identity(params: dict[str, str]) -> dict[str, str]:
    return {
        k: v for k, v in params.items() if k.startswith(IDENTITY_PREFIXES) or k in IDENTITY_KEYS
    }


def _loss_at(client: Any, run_id: str, metric: str) -> dict[int, float]:
    history = {m.step: m.value for m in client.get_metric_history(run_id, metric)}
    return {epoch: history.get(epoch, float("nan")) for epoch in LOSS_EPOCHS}


def repeat_runs(
    client: Any,
    search_run: Any,
    oof: pd.DataFrame,
    experiment: str,
    block: int,
    cache: Path,
) -> list[dict[str, Any]]:
    """Block ``block`` of the best trial (from the search run and its held-out predictions)
    and every finished run of ``experiment`` on that block, oldest first; each one
    ``{nombre, run_id, codigo, inicio, perdidas, predicciones}``. Raises ``ValueError`` if a
    run does not repeat the trial (different hyperparameters, seed or settings)."""
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"no MLflow experiment '{experiment}'")
    reference = _identity(search_run.data.params)
    runs = [
        r
        for r in client.search_runs(
            [found.experiment_id], order_by=["attributes.start_time ASC"], max_results=1000
        )
        if r.info.status == "FINISHED" and r.data.params.get("bloque") == str(block)
    ]
    if not runs:
        raise ValueError(f"no finished run of block {block} in '{experiment}'")
    entries = [
        {
            "nombre": f"búsqueda ({search_run.info.run_name})",
            "run_id": search_run.info.run_id,
            "codigo": search_run.data.params.get("codigo"),
            "inicio": pd.Timestamp(search_run.info.start_time, unit="ms"),
            "perdidas": _loss_at(client, search_run.info.run_id, f"bloque{block}.{LOSS_METRIC}"),
            "predicciones": oof[oof["bloque"] == block].reset_index(drop=True),
        }
    ]
    for number, run in enumerate(runs, start=1):
        identity = _identity(run.data.params)
        if identity != reference:
            different = sorted(
                k for k in reference.keys() | identity.keys() if reference.get(k) != identity.get(k)
            )
            raise ValueError(
                f"run {run.info.run_id} does not repeat the trial: {', '.join(different)}"
            )
        path = cache / run.info.run_id / RUN_PREDICTIONS
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            client.download_artifacts(run.info.run_id, RUN_PREDICTIONS, str(path.parent))
        entries.append(
            {
                "nombre": f"repetición {number}",
                "run_id": run.info.run_id,
                "codigo": run.data.params.get("codigo"),
                "inicio": pd.Timestamp(run.info.start_time, unit="ms"),
                "perdidas": _loss_at(client, run.info.run_id, LOSS_METRIC),
                "predicciones": pd.read_parquet(path),
            }
        )
    return entries


def _head_f1(table: pd.DataFrame, head: str, n_classes: int) -> float:
    rows = head_rows(table, head)
    matrix = confusion(rows[f"y_{head}"], rows[f"pred_{head}"], n_classes)
    return float(scores_from_confusion(matrix)["f1_macro"])


def repeat_tables(
    entries: list[dict[str, Any]], n_classes: dict[str, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per run: macro F1 of every head and loss at ``LOSS_EPOCHS``; one row per pair
    of runs: circuits compared and percentage with a different prediction, per head).
    Every run must have the same held-out circuits."""
    ids = sorted(entries[0]["predicciones"]["id"])
    for entry in entries[1:]:
        if sorted(entry["predicciones"]["id"]) != ids:
            raise ValueError(f"{entry['nombre']}: not the same held-out circuits")
    runs = pd.DataFrame(
        [
            {
                "ejecucion": e["nombre"],
                "run_id": e["run_id"],
                "codigo": e["codigo"],
                "inicio": e["inicio"].isoformat(timespec="seconds"),
                **{
                    f"f1_{head}": _head_f1(e["predicciones"], head, n)
                    for head, n in n_classes.items()
                },
                **{f"perdida_epoca{k}": v for k, v in e["perdidas"].items()},
            }
            for e in entries
        ]
    )
    pairs = []
    for i, first in enumerate(entries):
        for second in entries[i + 1 :]:
            row: dict[str, Any] = {"a": first["nombre"], "b": second["nombre"]}
            for head in n_classes:
                a = head_rows(first["predicciones"], head).set_index("id")[f"pred_{head}"]
                b = head_rows(second["predicciones"], head).set_index("id")[f"pred_{head}"]
                b = b.reindex(a.index)
                row[f"n_{head}"] = len(a)
                row[f"distintas_{head}"] = int((a != b).sum())
                row[f"porcentaje_distintas_{head}"] = float((a != b).mean())
            pairs.append(row)
    return runs, pd.DataFrame(pairs)


def write_figures(
    study: optuna.Study,
    trials: list[optuna.trial.FrozenTrial],
    importance: pd.DataFrame,
    directory: Path,
) -> list[Path]:
    """History, importances and parallel coordinates (PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization import matplotlib as optuna_plots

    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        axes = optuna_plots.plot_optimization_history(study, target_name="F1 macro algoritmo")
        axes.set_ylim(0.75, 1.0)
        paths.append(directory / "historial.png")
        axes.figure.savefig(paths[-1], dpi=120, bbox_inches="tight")
        plt.close(axes.figure)
        complete = _copy_study(trials)
        axes = optuna_plots.plot_parallel_coordinate(complete, target_name="F1 macro algoritmo")
        axes.figure.set_size_inches(14, 6)
        paths.append(directory / "coordenadas_paralelas.png")
        axes.figure.savefig(paths[-1], dpi=120, bbox_inches="tight")
        plt.close(axes.figure)
    figure, axes = plt.subplots(figsize=(7, 4))
    ordered = importance.sort_values("algoritmo")
    positions = np.arange(len(ordered))
    axes.barh(positions - 0.2, ordered["algoritmo"], height=0.4, label="algoritmo")
    axes.barh(positions + 0.2, ordered["familia"], height=0.4, label="familia")
    axes.set_yticks(positions, ordered["hiperparametro"])
    axes.set_xlabel("Importancia fANOVA (normalizada)")
    axes.legend()
    paths.append(directory / "importancia.png")
    figure.savefig(paths[-1], dpi=120, bbox_inches="tight")
    plt.close(figure)
    return paths


def _pct(value: float | None, digits: int = 2) -> str:
    return "—" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


def summary_markdown(figures: dict[str, Any]) -> str:
    """``RESUMEN.md`` of the search (Spanish, like the other result summaries)."""
    history: pd.DataFrame = figures["historial"]
    states = history["estado"].value_counts().to_dict()
    top: pd.DataFrame = figures["top"]
    importance: pd.DataFrame = figures["importancia"]
    machines: pd.DataFrame = figures["equipos"]
    flat = figures["meseta"]
    best = figures["mejor"]
    report = figures["evaluacion"][HEAD]
    comparison = figures["comparacion"]
    check = figures["contingencia"]
    lines = [
        f"# Búsqueda de hiperparámetros de la GNN: {figures['estudio']} (fase 12)",
        "",
        "Validación cruzada de 5 bloques sobre train + val de `aleatorio`, 1 semilla por "
        "bloque; objetivo = F1 macro medio de algoritmo. **Sin test.** Generado con "
        "`qcclass informe-busqueda-gnn` (solo lectura de Optuna y MLflow).",
        "",
        "## Resumen",
        "",
        f"- Intentos: {len(history)} ("
        + ", ".join(f"{k.lower()} {v}" for k, v in sorted(states.items()))
        + f"); terminados (completos + recortados): "
        f"{states.get('COMPLETE', 0) + states.get('PRUNED', 0)}.",
        f"- Del primer intento al último: {figures['horas_totales']:.1f} h "
        f"({figures['inicio']} → {figures['fin']}).",
        f"- **Configuración elegida: intento {best['intento']}** (mejor media de F1 macro de "
        f"algoritmo, la regla del plan): {_pct(best['valor'])} ± "
        f"{_pct(best['desviacion'])} %; familia {_pct(best['familia'])} %.",
        f"- **Meseta**: {len(flat['intentos'])} intentos completos a menos de una desviación "
        f"entre bloques del mejor (≥ {_pct(flat['umbral'])} %): "
        + ", ".join(str(n) for n in flat["intentos"])
        + ". La regla de selección no cambia; el empate se documenta.",
        "",
        "## Tiempo real por equipo",
        "",
        *_table(
            ["Equipo", "Completos", "Recortados", "Fallidos", "Horas en intentos", "Último fin"],
            [
                [
                    r.equipo,
                    r.completos,
                    r.recortados,
                    r.fallidos,
                    f"{r.horas:.1f}",
                    r.ultimo_fin,
                ]
                for r in machines.itertuples(index=False)
            ],
        ),
        "",
        "Fallidos (detalle en `historial.csv`; causas en `docs/DECISIONES.md`): "
        + "; ".join(
            f"{int(r.intento)} ({r.equipo}, {r.motivo or 'error'}, {r.horas:.1f} h)"
            for r in history[history["estado"] == "FAIL"].itertuples(index=False)
        )
        + ".",
        "",
        "## Diez mejores intentos completos",
        "",
        *_table(
            ["Intento", "Equipo", "Configuración", "F1 alg. (%)", "F1 fam. (%)", "Horas"],
            [
                [
                    int(r.intento),
                    r.equipo,
                    r.configuracion,
                    f"{_pct(r.f1_algoritmo)} ± {_pct(r.f1_algoritmo_desviacion)}",
                    _pct(r.f1_familia),
                    f"{r.horas:.2f}",
                ]
                for r in top.itertuples(index=False)
            ],
        ),
        "",
        "## Importancia de los hiperparámetros (fANOVA, intentos completos)",
        "",
        *_table(
            ["Hiperparámetro", "Algoritmo", "Familia"],
            [
                [r.hiperparametro, f"{r.algoritmo:.3f}", f"{r.familia:.3f}"]
                for r in importance.itertuples(index=False)
            ],
        ),
        "",
        "Con los intentos de TPE concentrados en GINE 128 con media + máximo, la importancia "
        "mide sobre todo lo que separa las primeras configuraciones (aleatorias) de las "
        "últimas; no es una medida causal.",
        "",
        f"## Intento {best['intento']}: predicciones fuera de bloque",
        "",
        f"F1 macro de algoritmo {_pct(report['metricas']['f1_macro']['valor'])} % "
        f"[{_pct(report['metricas']['f1_macro']['ic_inf'])}, "
        f"{_pct(report['metricas']['f1_macro']['ic_sup'])}] (bootstrap de grupos), "
        f"n = {report['n']}, {report['grupos']} grupos. Detalle en `mejor_intento.md`.",
        "",
        *_table(
            ["Clase", "Precisión", "Exhaustividad", "F1", "Soporte"],
            [
                [
                    c["clase"],
                    _pct(c["precision"], 1),
                    _pct(c["exhaustividad"], 1),
                    _pct(c["f1"], 1),
                    c["soporte"],
                ]
                for c in sorted(report["por_clase"], key=lambda c: c["f1"])
            ],
        ),
        "",
        "**Punto de control (contingencia).** "
        + (
            "Clases por debajo de F1 0,5: "
            + ", ".join(f"{c['clase']} ({_pct(c['f1'], 1)} %)" for c in check["clases_bajo_umbral"])
            if check["clases_bajo_umbral"]
            else "ninguna clase por debajo de F1 0,5"
        )
        + f"; diferencia con la mejor línea base ({check['mejor_linea_base']}): "
        f"{100 * check['diferencia_con_mejor_linea_base']:+.2f} puntos (umbral −2). "
        + (
            "**Activar el plan de contingencia.**"
            if check["activar_contingencia"]
            else "No se activa."
        ),
        "",
    ]
    lines += _repeat_section(figures.get("repeticiones"), best)
    lines += [
        "## Comparación con los finalistas de la línea base (EXPLORATORIA)",
        "",
        f"Mismas predicciones fuera de bloque (n = {comparison['n']} circuitos con clase de "
        f"algoritmo). Diferencia = GNN − finalista, en puntos de F1 macro, con bootstrap "
        f"pareado por grupos ({comparison['remuestreos']} remuestreos, IC "
        f"{round(100 * comparison['nivel_confianza'])} %). Sin corrección por comparaciones "
        "múltiples: es exploratoria; las comparaciones confirmatorias son las del "
        "pre-registro (fase 14), en test.",
        "",
    ]
    for name, entry in comparison["finalistas"].items():
        rows = [["global", comparison["n"], *_paired_cells(entry["global"])]]
        rows += [[f"nivel {k}", v["n"], *_paired_cells(v)] for k, v in entry["por_nivel"].items()]
        lines += [f"### {name}", ""]
        lines += _table(
            ["Ámbito", "n", "GNN (%)", "Finalista (%)", "Diferencia (puntos) [IC]", "p"], rows
        )
        ranked = sorted(entry["por_clase"], key=lambda c: c["diferencia"])

        def listed(items: list[dict]) -> str:
            return ", ".join(f"{c['clase']} {100 * c['diferencia']:+.1f}" for c in items)

        lines += [
            "",
            f"F1 por clase, GNN − finalista (puntos): las tres menores {listed(ranked[:3])}; "
            f"las tres mayores {listed(ranked[::-1][:3])}. Tabla completa en "
            "`comparacion_linea_base.csv`.",
            "",
        ]
    lines += [
        "## Archivos",
        "",
        "`historial.csv`, `importancia.csv`, `coordenadas_paralelas.csv`, `tiempos.csv`, "
        "`modelo_tiempo.csv`, `mejor_intento.{json,md}`, `comparacion_linea_base.{json,csv}`, "
        + (
            f"`repeticiones_bloque{figures['repeticiones']['bloque']}{{,_pares}}.csv`, "
            if figures.get("repeticiones") is not None
            else ""
        )
        + "`figuras/*.png`.",
        "",
    ]
    return "\n".join(lines)


def _repeat_section(repeats: dict[str, Any] | None, best: dict[str, Any]) -> list[str]:
    """Section of identical runs of one block (empty without ``repeats``)."""
    if repeats is None:
        return []
    runs: pd.DataFrame = repeats["ejecuciones"]
    pairs: pd.DataFrame = repeats["pares"]
    block = repeats["bloque"]
    spread = runs["f1_algoritmo"].max() - runs["f1_algoritmo"].min()
    lines = [
        f"## Ejecuciones idénticas del bloque {block} del intento {best['intento']} "
        "(ruido de la GPU)",
        "",
        f"Mismos hiperparámetros, semilla, datos y ajustes; cambia la versión del código "
        f"(solo la escritura de los puntos de guardado). F1 calculado sobre las predicciones "
        f"del bloque {block}; pérdida de entrenamiento al final de cada época.",
        "",
        *_table(
            ["Ejecución", "Código", "Inicio", "F1 alg. (%)", "F1 fam. (%)"]
            + [f"Pérdida ép. {k}" for k in LOSS_EPOCHS],
            [
                [
                    r["ejecucion"],
                    f"`{r['codigo']}`",
                    r["inicio"],
                    _pct(r["f1_algoritmo"]),
                    _pct(r["f1_familia"]),
                ]
                + [f"{r[f'perdida_epoca{k}']:.5f}" for k in LOSS_EPOCHS]
                for r in runs.to_dict("records")
            ],
        ),
        "",
        *_table(
            ["Ejecuciones", "Distintas alg. (%)", "Distintas fam. (%)"],
            [
                [
                    f"{r['a']} – {r['b']}",
                    f"{100 * r['porcentaje_distintas_algoritmo']:.2f} "
                    f"({r['distintas_algoritmo']} de {r['n_algoritmo']})",
                    f"{100 * r['porcentaje_distintas_familia']:.2f} "
                    f"({r['distintas_familia']} de {r['n_familia']})",
                ]
                for r in pairs.to_dict("records")
            ],
        ),
        "",
        f"F1 macro de algoritmo: rango {100 * spread:.2f} puntos, desviación típica "
        f"{100 * runs['f1_algoritmo'].std(ddof=1):.2f} entre las {len(runs)} ejecuciones "
        f"(desviación entre bloques del intento {best['intento']}: "
        f"{100 * best['desviacion']:.2f}). Predicciones distintas entre dos ejecuciones: "
        f"{100 * pairs['porcentaje_distintas_algoritmo'].min():.2f}–"
        f"{100 * pairs['porcentaje_distintas_algoritmo'].max():.2f} % de los circuitos.",
        "",
    ]
    return lines


def _paired_cells(values: dict[str, float]) -> list[str]:
    return [
        _pct(values["gnn"]),
        _pct(values["finalista"]),
        f"{100 * values['diferencia']:+.2f} [{100 * values['ic_inf']:+.2f}, "
        f"{100 * values['ic_sup']:+.2f}]",
        f"{values['p_valor']:.3f}",
    ]


def describe(params: dict[str, Any]) -> str:
    """Short description of a configuration."""
    text = f"{params['tipo_capa'].upper()} {params['dim']}×{params['capas']}"
    text += ", nodo virtual" if params.get("nodo_virtual") else ""
    pooling = {"media_max": "media+máx.", "atencion": "atención"}[params["agregacion"]]
    text += f", {pooling}, {params['epocas']} ép."
    return text.replace("GATV2", "GATv2")


def machine_table(history: pd.DataFrame) -> pd.DataFrame:
    """Trials and hours per machine."""
    rows = []
    for machine, part in history.groupby("equipo"):
        rows.append(
            {
                "equipo": machine,
                "completos": int(
                    ((part["estado"] == "COMPLETE") & part["repite_intento"].isna()).sum()
                ),
                "recortados": int((part["estado"] == "PRUNED").sum()),
                "fallidos": int((part["estado"] == "FAIL").sum()),
                "horas": float(part["horas"].fillna(0).sum()),
                "ultimo_fin": part["fin"].dropna().max(),
            }
        )
    return pd.DataFrame(rows)


def write_outputs(directory: Path, figures: dict[str, Any]) -> Path:
    """Write every file of the report (see the module docstring); returns ``RESUMEN.md``."""
    directory.mkdir(parents=True, exist_ok=True)
    figures["historial"].to_csv(directory / "historial.csv", index=False)
    figures["importancia"].to_csv(directory / "importancia.csv", index=False)
    figures["paralelas"].to_csv(directory / "coordenadas_paralelas.csv", index=False)
    figures["tiempos"].to_csv(directory / "tiempos.csv", index=False)
    figures["modelo_tiempo"].to_csv(directory / "modelo_tiempo.csv", index=False)
    write_report(figures["evaluacion"], directory, "mejor_intento")
    payload = {**figures["comparacion"], "contingencia": figures["contingencia"]}
    write_text_atomic(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        directory / "comparacion_linea_base.json",
    )
    comparison_rows(figures["comparacion"]).to_csv(
        directory / "comparacion_linea_base.csv", index=False
    )
    repeats = figures.get("repeticiones")
    if repeats is not None:
        block = repeats["bloque"]
        repeats["ejecuciones"].to_csv(directory / REPEATS_FILE.format(block=block), index=False)
        repeats["pares"].to_csv(directory / PAIRS_FILE.format(block=block), index=False)
    path = directory / SUMMARY_FILE
    write_text_atomic(summary_markdown(figures), path)
    return path


def write_search_times(results: Path, files: dict[str, dict[str, Any]]) -> list[Path]:
    """``<resultados>/medicion/tiempos_busqueda_gnn_<machine>.json``."""
    paths = []
    for machine, content in files.items():
        path = results / "medicion" / SEARCH_TIMES_FILE.format(machine=machine)
        write_text_atomic(json.dumps(content, indent=2, ensure_ascii=False) + "\n", path)
        paths.append(path)
    return paths


def build_report(
    config: Any,
    search: Any,
    study: optuna.Study,
    client: Any,
    evaluation: EvaluationConfig,
    *,
    blocks: int,
    evaluate_every: int,
    repeats: str | None = None,
    repeat_block: int = 0,
) -> Path:
    """Every step of the report (see the module docstring); returns ``RESUMEN.md``.

    ``config`` is the dataset configuration, ``search`` the search configuration;
    ``repeats`` the MLflow experiment with identical runs of block ``repeat_block`` of the
    best trial (``None``: no such section).
    """
    from qcclass.entrenamiento.busqueda_gnn import OOF_FILE
    from qcclass.entrenamiento.gnn_experimento import OUTPUT_DIR
    from qcclass.formatos.comun import LabelVocabulary
    from qcclass.lineabase.ejecutar import OUTPUT_DIR as BASELINE_DIR
    from qcclass.lineabase.estudio import STUDIES_DIR
    from qcclass.lineabase.resumen import collect_results, finalists
    from qcclass.metadatos import METADATA_COLUMNS, read_table
    from qcclass.versionado import LABEL_VOCABULARY_FILE

    results = config.rutas.resultados
    directory = results / REPORT_DIR / search.name
    trials = unique_complete(study)
    history = trial_history(study)
    runs = runs_by_fingerprint(client, search.mlflow_experiment)
    times = measured_times(trials, client, runs, blocks)
    write_search_times(results, search_time_estimates(times, search.name))
    model_check = time_model_check(times, results, blocks, evaluate_every)

    best, oof = best_predictions(study, results / OUTPUT_DIR / search.name, client, runs, OOF_FILE)
    vocabulary = LabelVocabulary.from_json(
        json.loads((config.rutas.graphs / LABEL_VOCABULARY_FILE).read_text(encoding="utf-8"))
    )
    names = {"algoritmo": vocabulary.classes, "familia": vocabulary.families}
    metadata = read_table(config.rutas.metadata, METADATA_COLUMNS)
    report = evaluate(
        attach_metadata(oof, metadata),
        names,
        evaluation,
        name=f"{search.name}.intento{best.number}",
    )
    baseline = results / BASELINE_DIR
    chosen = finalists(collect_results(baseline))
    tables = {
        f"{r.peldano} ({r.clasificador})": pd.read_parquet(
            baseline / STUDIES_DIR / r.estudio / "predicciones.parquet"
        )
        for r in chosen.itertuples(index=False)
    }
    comparison = compare_with_baseline(
        oof, tables, metadata, vocabulary.classes, evaluation, search.name
    )
    repeat_figures = None
    if repeats is not None:
        entries = repeat_runs(
            client,
            runs[best.user_attrs["huella"]],
            oof,
            repeats,
            repeat_block,
            results / OUTPUT_DIR / repeats / "mlflow",
        )
        executions, pairs = repeat_tables(
            entries, {"algoritmo": len(vocabulary.classes), "familia": len(vocabulary.families)}
        )
        repeat_figures = {"bloque": repeat_block, "ejecuciones": executions, "pares": pairs}
    complete = history[(history["estado"] == "COMPLETE") & history["repite_intento"].isna()]
    top = complete.nlargest(10, "f1_algoritmo").assign(
        configuracion=lambda f: [
            describe(
                {k.removeprefix("param_"): v for k, v in row.items() if k.startswith("param_")}
            )
            for row in f.to_dict("records")
        ]
    )
    starts = history["inicio"].dropna()
    ends = pd.concat([history["fin"].dropna(), starts])
    figures = {
        "estudio": search.name,
        "historial": history,
        "importancia": importances(trials, derive_seed(evaluation.semilla, "fanova", search.name)),
        "paralelas": parallel_table(trials),
        "tiempos": times,
        "modelo_tiempo": model_check,
        "evaluacion": report,
        "comparacion": comparison,
        "contingencia": contingency(report, comparison),
        "repeticiones": repeat_figures,
        "meseta": plateau(history),
        "top": top,
        "equipos": machine_table(history),
        "mejor": {
            "intento": best.number,
            "valor": best.value,
            "desviacion": float(np.std(best.user_attrs["f1_bloques"])),
            "familia": best.user_attrs.get("f1_familia_media"),
            "parametros": best.params,
        },
        "inicio": starts.min(),
        "fin": ends.max(),
        "horas_totales": (pd.Timestamp(ends.max()) - pd.Timestamp(starts.min())).total_seconds()
        / 3600,
    }
    write_figures(study, trials, figures["importancia"], directory / FIGURES_DIR)
    return write_outputs(directory, figures)


__all__ = [
    "REPORT_DIR",
    "build_report",
    "compare_with_baseline",
    "contingency",
    "importances",
    "measured_times",
    "parallel_table",
    "plateau",
    "repeat_runs",
    "repeat_tables",
    "search_time_estimates",
    "trial_history",
    "unique_complete",
    "write_outputs",
]
