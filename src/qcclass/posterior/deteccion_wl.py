"""Post-hoc analysis A: the phase 16 unknown detector on WL features instead of the GNN.

The specification, fixed before running it, is ``results/posterior/A/ESPECIFICACION.md``:

* features: the WL histogram of the WL finalist (``h`` and columns read from its
  ``modelo.json``), columns chosen with its rule on the train of the detector's protocol;
* detector: ``puesta_a_punto.desconocidos.fit_detector`` unchanged (class means and
  Ledoit-Wolf covariance from train, threshold at the acceptance quantile of known val);
  only the Mahalanobis score, since WL has no logits;
* secondary: the same detector on a PCA of those features fitted on train;
* rows: those of the final evaluation (known, unknown, −1, with and without variants);
* the GNN side: its saved Mahalanobis scores per seed and its figures in ``results/final``;
* the AUROC difference GNN − WL with the D3 resampling (groups, then GNN seeds).
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from qcclass.posterior import comun

ANALYSIS = "A"
SCORE = "mahalanobis"


def select_columns(train: Any, min_circuits: int, keep: int) -> np.ndarray:
    """The finalist's column rule (``lineabase.clasificadores.prepare``) on ``train``."""
    from qcclass.lineabase.clasificadores import prepare

    prepared = prepare(
        train,
        np.arange(train.shape[0]),
        np.arange(0),
        "hist_gradient_boosting",
        {"min_circuitos": min_circuits, "columnas_wl": keep},
    )
    return prepared.columns


def weighted_auroc(scores: np.ndarray, positive: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC of ``scores`` (high = positive) under each row of ``weights`` ``(R, n)``; ties
    count one half, as in ``roc_auc_score``."""
    order = np.argsort(scores, kind="stable")
    ordered, label = scores[order], positive[order]
    w = np.atleast_2d(weights)[:, order]
    _, start = np.unique(ordered, return_index=True)
    neg = np.add.reduceat(w * ~label, start, axis=1)
    pos = np.add.reduceat(w * label, start, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(divide="ignore", invalid="ignore"):
        return (pos * (below + 0.5 * neg)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def auroc_difference(
    groups: np.ndarray,
    positive: np.ndarray,
    gnn: np.ndarray,
    wl: np.ndarray,
    *,
    resamples: int,
    seed: int,
    level: float,
) -> dict[str, Any]:
    """AUROC GNN − WL and its interval: groups drawn with replacement, then the GNN seeds
    (``gnn``: ``(S, n)`` scores) with replacement within each replicate (D3)."""
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = group_index.max() + 1
    ones = np.ones((1, len(groups)))
    point = float(
        np.mean([weighted_auroc(s, positive, ones)[0] for s in gnn])
        - weighted_auroc(wl, positive, ones)[0]
    )
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, resamples, 250):
        size = min(250, resamples - start)
        counts = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=size)
        weights = counts[:, group_index].astype(float)
        per_seed = np.stack([weighted_auroc(s, positive, weights) for s in gnn], axis=1)
        drawn = rng.integers(0, gnn.shape[0], size=(size, gnn.shape[0]))
        first = np.take_along_axis(per_seed, drawn, axis=1).mean(axis=1)
        values.append(first - weighted_auroc(wl, positive, weights))
    values = np.concatenate(values)
    values = values[np.isfinite(values)]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return {
        "diferencia": point,
        "intervalo": [float(low), float(high)],
        "remuestreos_validos": int(len(values)),
    }


def detector_figures(
    rows: pd.DataFrame,
    score: np.ndarray,
    accepted: np.ndarray,
    predicted: np.ndarray,
    n_classes: int,
) -> dict[str, Any]:
    """The figures of sec. 6 for one detector (as ``final.desconocidos.seed_results``)."""
    from qcclass.final.datos import FAMILY_ONLY, KNOWN, UNKNOWN

    role = rows["papel"].to_numpy()
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    main = role == UNKNOWN
    known, unknown = (role == KNOWN) & regular, main & regular
    minus_one = (role == FAMILY_ONLY) & regular
    algorithms = rows["algoritmo"].to_numpy()
    positive = np.r_[np.zeros(known.sum(), bool), np.ones(unknown.sum(), bool)]
    oriented = np.r_[score[known], score[unknown]]
    y_true = np.r_[rows["y_algoritmo"].to_numpy()[known], np.full(unknown.sum(), n_classes)]
    y_pred = np.where(accepted, predicted, n_classes)
    y_pred = np.r_[y_pred[known], y_pred[unknown]]
    hits = np.sum((y_true == n_classes) & (y_pred == n_classes))
    denominator = np.sum(y_true == n_classes) + np.sum(y_pred == n_classes)
    return {
        "auroc": float(weighted_auroc(oriented, positive, np.ones((1, len(positive))))[0]),
        "falsos_aceptados": float(accepted[unknown].mean()),
        "aceptados_conocidos": float(accepted[known].mean()),
        "f1_desconocido": float(2 * hits / denominator) if denominator else 0.0,
        "rechazo_solo_familia": float(1 - accepted[minus_one].mean()),
        "deteccion_por_algoritmo": {
            str(a): float(1 - accepted[unknown & (algorithms == a)].mean())
            for a in sorted(set(algorithms[unknown]))
        },
        "secundaria_con_variantes": {
            "desconocidos": int(main.sum()),
            "falsos_aceptados": float(accepted[main].mean()),
            "deteccion_por_algoritmo": {
                str(a): float(1 - accepted[main & (algorithms == a)].mean())
                for a in sorted(set(algorithms[main]))
            },
        },
        "circuitos": {
            "conocidos": int(known.sum()),
            "desconocidos": int(unknown.sum()),
            "solo_familia": int(minus_one.sum()),
        },
    }


def _fit(train: np.ndarray, classes: np.ndarray, val: np.ndarray, acceptance: float) -> Any:
    """The phase 16 detector; WL has no logits, so the two logit scores are left unused."""
    from qcclass.puesta_a_punto.desconocidos import fit_detector

    detector, _ = fit_detector(train, classes, val, np.zeros((len(val), 1)), acceptance)
    return detector


def _gnn_scores(config: Any, manifest: Any, ids: pd.Series, seeds: list[int]) -> np.ndarray:
    """Saved Mahalanobis scores of the GNN, ``(S, n)`` in the order of ``ids``, checked."""
    recorded = json.loads(manifest.read_text(encoding="utf-8"))["archivos"]
    out = []
    for seed in seeds:
        path = config.rutas.resultados / comun.FINAL_DIR / "desconocidos" / f"s{seed}.csv"
        key = path.relative_to(config.rutas.resultados).as_posix()
        if recorded.get(key) != comun.file_sha256(path):
            raise comun.PredictionMismatchError(f"{path}: not the file of the phase 17 backup")
        table = pd.read_csv(path).set_index("id")
        out.append(table.loc[list(ids), f"puntuacion_{SCORE}"].to_numpy(dtype=float))
    return np.stack(out)


def run(config: Any, splits: Any, settings: comun.PosteriorConfig) -> dict[str, Any]:
    from sklearn.decomposition import PCA

    from qcclass.config import load_evaluation_config
    from qcclass.entrenamiento.modelos_finales import BASELINE_DIR, load_final_config
    from qcclass.entrenamiento.modelos_finales import OUTPUT_DIR as MODELS_DIR
    from qcclass.final.configuracion import load_final_evaluation_config
    from qcclass.final.datos import vocabulary
    from qcclass.final.predicciones import baseline_info
    from qcclass.lineabase.caracteristicas import wl_features
    from qcclass.lineabase.configuracion import load_baseline_config
    from qcclass.lineabase.ejecutar import CACHE_DIR, output_dir
    from qcclass.puesta_a_punto.configuracion import load_tuning_config
    from qcclass.puesta_a_punto.datos import load_sets
    from qcclass.semillas import derive_seed

    commit = comun.clean_commit(config)
    spec = settings.analyses[ANALYSIS]
    final = load_final_evaluation_config(settings.final_evaluation, config.rutas.raiz)
    evaluation = load_evaluation_config(settings.evaluation)
    tuning = load_tuning_config(final.explainability.tuning_config)
    classes = tuple(vocabulary(config).classes)
    k = len(classes)
    protocol = final.unknowns.protocol
    finalist = baseline_info(
        config.rutas.resultados / MODELS_DIR / BASELINE_DIR / spec["protocolo_wl"] / "wl",
        classes,
    )
    params = finalist["parametros"]
    h, keep, minimum = int(params["h"]), int(params["columnas_wl"]), int(params["min_circuitos"])

    sets = load_sets(config, splits, protocol, f"{comun.POSTERIOR_DIR}.{ANALYSIS}")
    rows = comun.posterior_rows(config, splits, protocol, ANALYSIS, with_unknowns=True)
    models = load_final_config(final.final_models, config.rutas.raiz)
    baseline = load_baseline_config(models.baseline_config)
    wl_settings = next(r.wl for r in baseline.rungs.values() if r.source == "wl")
    cache = output_dir(config) / CACHE_DIR
    features = {
        name: wl_features(config, list(table["id"]), wl_settings, cache).matrix(h)
        for name, table in (("train", sets.train), ("val", sets.known_val), ("test", rows))
    }
    columns = select_columns(features["train"], minimum, keep)
    dense = {name: m[:, columns].toarray() for name, m in features.items()}
    train_classes = sets.train["y_algoritmo"].to_numpy()

    wl_predictions = comun.aligned(
        comun.saved_predictions(config, settings.manifest, spec["protocolo_wl"], "wl"),
        rows.loc[rows["papel"] != "desconocido", "id"],
    ).predicted()[0]
    predicted = np.zeros(len(rows), dtype=int)
    predicted[(rows["papel"] != "desconocido").to_numpy()] = wl_predictions

    variants: dict[str, dict[str, np.ndarray]] = {"principal": dense}
    pca = PCA(int(spec["pca_dimensiones"]), svd_solver="full").fit(dense["train"])
    variants["pca"] = {name: pca.transform(m) for name, m in dense.items()}
    results, scores = {}, {}
    for name, vectors in variants.items():
        detector = _fit(vectors["train"], train_classes, vectors["val"], tuning.acceptance)
        score = detector.mahalanobis(vectors["test"])
        accepted = score <= detector.thresholds[SCORE]
        results[name] = detector_figures(rows, score, accepted, predicted, k)
        results[name]["umbral"] = detector.thresholds[SCORE]
        scores[name] = score

    stored = json.loads(
        (config.rutas.resultados / comun.FINAL_DIR / comun.SUMMARY_FILE).read_text("utf-8")
    )["desconocidos"]
    gnn_figures = stored["por_puntuacion"][SCORE]
    seeds = [int(s) for s in finalist["semillas"]]
    role = rows["papel"].to_numpy()
    regular = ~rows["solo_evaluacion"].to_numpy(dtype=bool)
    chosen = regular & np.isin(role, ["conocido", "desconocido"])
    positive = role[chosen] == "desconocido"
    gnn = _gnn_scores(config, settings.manifest, rows.loc[chosen, "id"], seeds)
    for s, value in enumerate(gnn_figures["auroc"]["por_semilla"]):  # same scores as phase 17
        again = weighted_auroc(gnn[s], positive, np.ones((1, len(positive))))[0]
        if abs(again - value) > 1e-9:
            raise comun.PredictionMismatchError(f"GNN seed {seeds[s]}: AUROC {again} != {value}")
    groups = rows.loc[chosen, "group_id"].to_numpy()
    differences = {
        name: auroc_difference(
            groups,
            positive,
            gnn,
            scores[name][chosen],
            resamples=final.bootstrap.resamples,
            seed=derive_seed(evaluation.semilla, "posterior", ANALYSIS, name),
            level=final.bootstrap.level,
        )
        for name in variants
    }
    gap = results["principal"]["auroc"] - gnn_figures["auroc"]["media"]
    reading = (
        "no es mérito específico de la GNN" if gap > -0.01 else "la representación de la GNN aporta"
    )
    summary = {
        "protocolo": protocol,
        "finalista_wl": finalist["estudio"],
        "h": h,
        "columnas": int(len(columns)),
        "min_circuitos": minimum,
        "pca_dimensiones": int(spec["pca_dimensiones"]),
        "pca_varianza_explicada": float(pca.explained_variance_ratio_.sum()),
        "circuitos_entrenamiento": int(len(sets.train)),
        "circuitos_val_conocidos": int(len(sets.known_val)),
        "aceptacion": tuning.acceptance,
        "wl": results,
        "gnn": gnn_figures,
        "diferencia_auroc_gnn_menos_wl": differences,
        "regla_de_lectura": {
            "auroc_wl_menos_gnn": gap,
            "lectura": reading,
        },
    }
    report = render(summary)
    table = pd.DataFrame(
        {
            "id": rows["id"],
            "papel": role,
            "algoritmo": rows["algoritmo"],
            "solo_evaluacion": rows["solo_evaluacion"],
            **{f"puntuacion_{name}": scores[name] for name in variants},
        }
    )
    root = comun.write_outputs(
        config, ANALYSIS, spec["titulo"], summary, report, {"puntuaciones_wl.csv": table}, commit
    )
    comun.log_run(config, settings, ANALYSIS)
    return {"raiz": str(root), **summary}


def render(summary: dict[str, Any]) -> list[str]:
    wl, gnn = summary["wl"], summary["gnn"]
    main, pca = wl["principal"], wl["pca"]

    def g(entry: dict[str, Any]) -> str:
        return comun.pct_spread(entry)

    lines = [
        "Especificación fijada antes de ejecutarlo: `ESPECIFICACION.md` (en esta carpeta). "
        f"Protocolo `{summary['protocolo']}`; características WL del finalista "
        f"`{summary['finalista_wl']}` con h = {summary['h']} y {summary['columnas']} columnas "
        f"(al menos {summary['min_circuitos']} circuitos), elegidas en los "
        f"{summary['circuitos_entrenamiento']} circuitos de train; umbral en el cuantil "
        f"{summary['aceptacion']:.2f} de los {summary['circuitos_val_conocidos']} conocidos de "
        f"val. PCA: {summary['pca_dimensiones']} dimensiones, "
        f"{100 * summary['pca_varianza_explicada']:.1f} % de la varianza de train.",
        "",
        f"Filas: {main['circuitos']['conocidos']} conocidos, "
        f"{main['circuitos']['desconocidos']} desconocidos y {main['circuitos']['solo_familia']} "
        "circuitos −1 (sin variantes). GNN: media ± desviación de sus 10 semillas "
        "(`results/final/`); WL es determinista. Cifras en %.",
        "",
    ]
    table = [
        ("AUROC", "auroc"),
        ("Falsos aceptados", "falsos_aceptados"),
        ("Conocidos aceptados", "aceptados_conocidos"),
        ("F1 «desconocido» (21 clases)", "f1_desconocido"),
        ("Rechazo de los −1", "rechazo_solo_familia"),
    ]
    frame = pd.DataFrame(
        [(label, g(gnn[key]), comun.pct(main[key]), comun.pct(pca[key])) for label, key in table],
        columns=["Cifra", "GNN (Mahalanobis)", "WL", "WL + PCA 128"],
    )
    lines += comun.markdown_table(frame)
    detection = pd.DataFrame(
        [
            (
                a,
                gnn["deteccion_por_algoritmo"][a]["circuitos"],
                g(gnn["deteccion_por_algoritmo"][a]),
                comun.pct(main["deteccion_por_algoritmo"][a]),
                comun.pct(pca["deteccion_por_algoritmo"][a]),
            )
            for a in main["deteccion_por_algoritmo"]
        ],
        columns=["Algoritmo desconocido", "Circuitos", "GNN", "WL", "WL + PCA 128"],
    )
    lines += ["", "**Detección por algoritmo desconocido:**", ""]
    lines += comun.markdown_table(detection)
    second = gnn["secundaria_con_variantes"]
    lines += [
        "",
        f"Con variantes ({main['secundaria_con_variantes']['desconocidos']} desconocidos), "
        f"falsos aceptados: GNN {g(second['falsos_aceptados'])}, WL "
        f"{comun.pct(main['secundaria_con_variantes']['falsos_aceptados'])}, WL + PCA "
        f"{comun.pct(pca['secundaria_con_variantes']['falsos_aceptados'])}.",
        "",
        "**Diferencia de AUROC GNN − WL** (puntos; IC del 95 % con grupos y semillas de la "
        "GNN remuestreados, D3):",
        "",
    ]
    rows = []
    for name, label in (("principal", "WL"), ("pca", "WL + PCA 128")):
        d = summary["diferencia_auroc_gnn_menos_wl"][name]
        rows.append(
            (
                label,
                f"{100 * d['diferencia']:+.2f}",
                f"{100 * d['intervalo'][0]:+.2f} a {100 * d['intervalo'][1]:+.2f}",
            )
        )
    lines += comun.markdown_table(pd.DataFrame(rows, columns=["Frente a", "Diferencia", "IC 95 %"]))
    rule = summary["regla_de_lectura"]
    lines += [
        "",
        "**Regla de lectura** (fijada en `ESPECIFICACION.md`, solo con la especificación "
        "principal y el AUROC puntual): si el AUROC de WL queda a menos de 1 punto del de la "
        "GNN, o por encima, la detección de desconocidos no es mérito específico de la GNN.",
        "",
        f"AUROC WL − AUROC GNN = **{100 * rule['auroc_wl_menos_gnn']:+.2f} puntos**: "
        f"**{rule['lectura']}**.",
    ]
    return lines
