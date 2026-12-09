"""``qcclass puesta-a-punto``: the phase 16 on val of ``abierto``.

Two stages, both resumable:

1. **Per seed** (GPU if there is one; ``results/dev/semillas/s<seed>/``, finished when its
   ``semilla.json`` exists): summary vectors and logits of train and of the known val
   circuits, the unknown detector and its thresholds (``detector.npz``), predictions on the
   labelled val variants, integrated gradients (with the completeness criterion and the
   retry), occlusion and, for the GNNExplainer seeds, its node masks.
2. **Analysis** (CPU, reads only the per-seed files): exclusions, the well-classified
   circuits (the 10 seeds predict the real class), the metrics against the characteristic
   blocks with their references, the motifs and their patterns and the unknown thresholds;
   ``resumen.json`` and ``RESUMEN.md``, drawings in ``motivos/``.

With ``prueba`` the first seed runs on a stratified sample of the variants (into
``results/dev_prueba/``) and the time of the full run is estimated from the nodes processed.
"""

import json
import logging
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qcclass.circuitos import qpy_path, read_qpy, write_text_durable
from qcclass.config import DatasetConfig, EvaluationConfig, SplitsConfig
from qcclass.formatos.comun import GateRecord, gate_sequence
from qcclass.puesta_a_punto import atribucion, desconocidos, firmas, metricas, motivos
from qcclass.puesta_a_punto.configuracion import TuningConfig
from qcclass.puesta_a_punto.datos import TuningSets, gate_labels, load_sets, raw_path

logger = logging.getLogger(__name__)

OUTPUT_DIR = "dev"
PROBE_DIR = "dev_prueba"
SEEDS_DIR = "semillas"
SEED_FILE = "semilla.json"
SUMMARY_FILE = "resumen.json"
REPORT_FILE = "RESUMEN.md"
MOTIFS_DIR = "motivos"
PROBE_PER_CLASS = 2
LEVELS = ("principal", "secundario")
METHODS = ("gradientes_integrados", "gnnexplainer", "oclusion")


class TooManyExcludedError(RuntimeError):
    """More circuits than allowed fail the completeness criterion: stop and ask."""


@dataclass(frozen=True)
class Variant:
    """A labelled val variant with what every stage needs."""

    id: str
    group_id: str
    clase: str
    target: int
    gates: list[GateRecord]
    num_qubits: int
    labels: list[str]
    block_of_gate: list[int]
    multi_qubit: np.ndarray
    signatures: dict[str, np.ndarray]


def output_root(config: DatasetConfig, probe: bool) -> Path:
    """``results/dev`` (``results/dev_prueba`` for the probe)."""
    return config.rutas.resultados / (PROBE_DIR if probe else OUTPUT_DIR)


# ---- preparation ----------------------------------------------------------------------


def prepare_variants(config: DatasetConfig, sets: TuningSets) -> list[Variant]:
    """Gates, F7 labels, instructions and signatures of every labelled val variant; the
    blocks are rebuilt from the original circuit and checked against the stored ones."""
    return prepare_variant_rows(config, sets.variants_val, sets.vocabulary)


def prepare_variant_rows(
    config: DatasetConfig, rows: pd.DataFrame, vocabulary: Any
) -> list[Variant]:
    """:func:`prepare_variants` for any rows with ``id``, ``group_id``, ``y_algoritmo``,
    ``ruta_canonical`` and ``ruta_raw`` (labelled variants with an algorithm class)."""
    from qcclass.demo.disposicion import blocks_of, check_same_gates

    variants = []
    cache: dict = {}
    for row in rows.to_dict("records"):
        canonical = read_qpy(qpy_path(config.rutas.raiz / row["ruta_canonical"]))
        gates = gate_sequence(canonical)
        labels = gate_labels(config, row["id"])
        original = read_qpy(raw_path(config, row))
        expanded = blocks_of(original)
        check_same_gates(gates, expanded.gates)
        names = [expanded.instructions[b][0] for b in expanded.block_of_gate]
        if names != labels:
            raise ValueError(f"{row['id']}: rebuilt blocks differ from the stored F7 labels")
        decomposition = firmas.decompose(original, gates, cache)
        multi = np.array([len(expanded.instructions[b][1]) > 1 for b in expanded.block_of_gate])
        variants.append(
            Variant(
                id=row["id"],
                group_id=row["group_id"],
                clase=vocabulary.classes[row["y_algoritmo"]],
                target=int(row["y_algoritmo"]),
                gates=gates,
                num_qubits=canonical.num_qubits,
                labels=labels,
                block_of_gate=expanded.block_of_gate,
                multi_qubit=multi,
                signatures=firmas.signatures(decomposition, labels),
            )
        )
    return variants


DETECTOR_FILE = "comprobacion_detectores.csv"
VALID = "válido"
INVALID = "detector no válido para esta clase"
CONTRADICTION = "contradicción en la fuente"


def detector_check(variants: list[Variant], tuning: TuningConfig) -> pd.DataFrame:
    """Amendment 1: for every class of the table of sec. 5.2, the share of its variants in
    which each expected pattern appears (on the whole circuit, without any model), and the
    state of the pair: a contradiction in the source (fixed in the configuration), else
    valid only if the share reaches ``minimo_detector``."""
    rows = []
    for level, expected in (("principal", tuning.expected_main), ("propia", tuning.expected_own)):
        for name, patterns in sorted(expected.items()):
            chosen = [v for v in variants if v.clase == name]
            for pattern in patterns:
                found = sum(bool(v.signatures[pattern].any()) for v in chosen)
                share = found / len(chosen) if chosen else float("nan")
                if pattern in tuning.source_contradictions.get(name, ()):
                    state = CONTRADICTION
                elif chosen and share >= tuning.detector_minimum:
                    state = VALID
                else:
                    state = INVALID
                rows.append(
                    {
                        "clase": name,
                        "nivel": level,
                        "patron": pattern,
                        "variantes": len(chosen),
                        "con_patron": found,
                        "fraccion": share,
                        "estado": state,
                    }
                )
    return pd.DataFrame(rows)


def signature_presence(variants: list[Variant]) -> pd.DataFrame:
    """Share of the val variants of every class in which each signature appears (all the
    signatures, expected or not; UNC is very permissive, see :mod:`.firmas`)."""
    rows = []
    for name in sorted({v.clase for v in variants}):
        chosen = [v for v in variants if v.clase == name]
        row = {"clase": name, "variantes": len(chosen)}
        for pattern in firmas.SIGNATURES:
            row[pattern] = sum(bool(v.signatures[pattern].any()) for v in chosen) / len(chosen)
        rows.append(row)
    return pd.DataFrame(rows)


def probe_sample(variants: list[Variant]) -> list[Variant]:
    """The two largest variants of every class (the slowest ones, for the estimate)."""
    by_class: dict[str, list[Variant]] = defaultdict(list)
    for variant in variants:
        by_class[variant.clase].append(variant)
    chosen = []
    for name in sorted(by_class):
        ordered = sorted(by_class[name], key=lambda v: (-len(v.gates), v.id))
        chosen.extend(ordered[:PROBE_PER_CLASS])
    return chosen


def _graphs(config: DatasetConfig, ids: list[str]) -> list:
    from qcclass.formatos.construir import DAG_DIR
    from qcclass.formatos.grafo_dag import load_graph

    return [load_graph(config.rutas.graphs / DAG_DIR / f"{i}.pt") for i in ids]


# ---- stage 1: per seed ----------------------------------------------------------------


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _ragged(values: list[np.ndarray]) -> dict[str, np.ndarray]:
    lengths = np.array([len(v) for v in values], dtype=np.int64)
    flat = np.concatenate(values) if values else np.zeros(0)
    return {"valores": flat, "longitudes": lengths}


def unragged(stored: Any, prefix: str) -> list[np.ndarray]:
    """Inverse of the ragged storage of per-gate arrays."""
    values, lengths = stored[f"{prefix}_valores"], stored[f"{prefix}_longitudes"]
    return np.split(values, np.cumsum(lengths)[:-1]) if len(lengths) else []


def explain_seed(
    tuning: TuningConfig,
    variants: list[Variant],
    gnn: Any,
    seed: int,
    raw_graphs: list,
    directory: Path,
    times: dict[str, float],
) -> dict[str, Any]:
    """Predictions, integrated gradients, occlusion and (for its seeds) GNNExplainer of one
    model on ``variants`` (``predicciones.csv``, ``gradientes_integrados.csv`` and
    ``atribuciones.npz`` in ``directory``); fills ``times`` and returns the node count."""
    started = time.monotonic()
    variant_graphs = [gnn.transform(g) for g in raw_graphs]
    logits, _ = atribucion.infer(gnn, variant_graphs)
    predictions = pd.DataFrame(
        {
            "id": [v.id for v in variants],
            "real": [v.target for v in variants],
            "predicha": logits.argmax(axis=1),
            "logit_real": logits[np.arange(len(variants)), [v.target for v in variants]],
        }
    )
    predictions.to_csv(directory / "predicciones.csv", index=False)

    ig_rows, ig_values = [], []
    for variant, graph in zip(variants, variant_graphs, strict=True):
        tic = time.monotonic()
        result, ok = atribucion.explain_ig(gnn, graph, variant.target, tuning.ig)
        ig_values.append(result.importance)
        ig_rows.append(
            {
                "id": variant.id,
                "aceptado": ok,
                "pasos": result.steps,
                "delta_f": result.delta,
                "suma": result.total,
                "error": result.error,
                "nodos": graph.num_nodes,
                "segundos": time.monotonic() - tic,
            }
        )
    times["gradientes_integrados"] = time.monotonic() - started

    started = time.monotonic()
    occlusion = []
    for variant in variants:
        drops = atribucion.occlusion(
            gnn, variant.gates, variant.num_qubits, variant.labels, variant.target
        )
        occlusion.append(np.array([drops[label] for label in variant.labels]))
    times["oclusion"] = time.monotonic() - started

    arrays = {f"ig_{k}": v for k, v in _ragged(ig_values).items()}
    arrays |= {f"oclusion_{k}": v for k, v in _ragged(occlusion).items()}
    if seed in tuning.explainer.seeds:
        started = time.monotonic()
        masks = [
            atribucion.gnnexplainer(gnn, graph, variant.target, tuning.explainer, variant.id)
            for variant, graph in zip(variants, variant_graphs, strict=True)
        ]
        arrays |= {f"gnnexplainer_{k}": v for k, v in _ragged(masks).items()}
        times["gnnexplainer"] = time.monotonic() - started
    _save_npz(directory / "atribuciones.npz", **arrays)
    pd.DataFrame(ig_rows).to_csv(directory / "gradientes_integrados.csv", index=False)
    return {"nodos_variantes": int(sum(g.num_nodes for g in variant_graphs))}


def run_seed(
    config: DatasetConfig,
    tuning: TuningConfig,
    sets: TuningSets,
    variants: list[Variant],
    seed: int,
    *,
    directory: Path,
    models_root: Path,
    device: str,
    graphs: dict[str, list],
) -> dict[str, Any]:
    """Stage 1 for one seed (module docstring); returns its ``semilla.json``."""
    from qcclass.puesta_a_punto.modelos import load_final_gnn

    directory.mkdir(parents=True, exist_ok=True)
    gnn = load_final_gnn(models_root / f"s{seed}", sets.vocabulary.classes, device)
    times: dict[str, float] = {}

    def transformed(name: str) -> list:
        return [gnn.transform(g) for g in graphs[name]]

    started = time.monotonic()
    _, train_vectors = atribucion.infer(gnn, transformed("train"))
    val_logits, val_vectors = atribucion.infer(gnn, transformed("known_val"))
    detector, val_scores = desconocidos.fit_detector(
        train_vectors,
        sets.train["y_algoritmo"].to_numpy(),
        val_vectors,
        val_logits,
        tuning.acceptance,
    )
    _save_npz(
        directory / "detector.npz",
        clases=detector.classes,
        medias=detector.means,
        precision=detector.precision,
    )
    pd.DataFrame({"id": sets.known_val["id"], **val_scores}).to_csv(
        directory / "puntuaciones_val.csv", index=False
    )
    times["desconocidos"] = time.monotonic() - started

    explained = explain_seed(tuning, variants, gnn, seed, graphs["variants"], directory, times)
    info = {
        "semilla": seed,
        "umbrales": detector.thresholds,
        "aceptacion": tuning.acceptance,
        "circuitos": {
            "train": len(sets.train),
            "conocidos_val": len(sets.known_val),
            "variantes_val": len(variants),
        },
        "nodos_variantes": explained["nodos_variantes"],
        "segundos": times,
        "dispositivo": device,
        "modelo_sha256": gnn.info["pesos"]["sha256"],
    }
    write_text_durable(json.dumps(info, indent=2) + "\n", directory / SEED_FILE)
    return info


# ---- stage 2: analysis ----------------------------------------------------------------


def _load_seed(directory: Path) -> dict[str, Any]:
    stored = np.load(directory / "atribuciones.npz")
    return {
        "info": json.loads((directory / SEED_FILE).read_text(encoding="utf-8")),
        "predicciones": pd.read_csv(directory / "predicciones.csv"),
        "ig": pd.read_csv(directory / "gradientes_integrados.csv"),
        "ig_valores": unragged(stored, "ig"),
        "oclusion": unragged(stored, "oclusion"),
        "gnnexplainer": unragged(stored, "gnnexplainer")
        if "gnnexplainer_valores" in stored
        else None,
    }


def _block_mask(variant: Variant, blocks: dict[str, tuple[str, ...]]) -> np.ndarray | None:
    names = blocks.get(variant.clase)
    if not names:
        return None
    mask = np.isin(np.asarray(variant.labels, dtype=object), list(names))
    return mask if mask.any() and not mask.all() else None


def _metric_rows(
    variants: list[Variant], masks: dict[str, np.ndarray], importances: dict[str, list]
) -> pd.DataFrame:
    rows = []
    for index, variant in enumerate(variants):
        mask = masks.get(variant.id)
        if mask is None:
            continue
        row = {"id": variant.id, "clase": variant.clase, "group_id": variant.group_id}
        for name, values in importances.items():
            if values is None or values[index] is None:
                row[f"{name}_auroc"] = row[f"{name}_precision"] = float("nan")
                continue
            row[f"{name}_auroc"] = metricas.auroc(values[index], mask)
            row[f"{name}_precision"] = metricas.precision_at_k(values[index], mask)
        names = [gate.name for gate in variant.gates]
        for ref, (auc, precision) in metricas.references(names, mask, variant.multi_qubit).items():
            row[f"{ref}_auroc"], row[f"{ref}_precision"] = auc, precision
        rows.append(row)
    return pd.DataFrame(rows)


def _macro(table: pd.DataFrame, column: str) -> float:
    rows = table[["clase", column]].dropna()
    return float(rows.groupby("clase")[column].mean().mean()) if len(rows) else float("nan")


def _patterns_of_motifs(
    top: dict[str, list[tuple[str, int]]],
    occurrences: list[motivos.Occurrence],
    by_id: dict[str, Variant],
    tuning: TuningConfig,
) -> dict[str, list[dict]]:
    """For every top motif, the share of its gates (over all its occurrences in the class)
    matching each signature, and the patterns it shows."""
    result = {}
    for name, motifs_of_class in top.items():
        rows = []
        for code, circuits in motifs_of_class:
            totals: dict[str, int] = defaultdict(int)
            gates = 0
            for occurrence in occurrences:
                variant = by_id[occurrence.circuit]
                if occurrence.hash != code or variant.clase != name:
                    continue
                nodes = list(occurrence.nodes)
                gates += len(nodes)
                for pattern, mask in variant.signatures.items():
                    totals[pattern] += int(mask[nodes].sum())
            shares = {p: totals[p] / gates for p in firmas.SIGNATURES} if gates else {}
            shown = sorted(p for p, s in shares.items() if s >= tuning.signature_fraction)
            rows.append(
                {"hash": code, "circuitos": circuits, "fraccion_firma": shares, "patrones": shown}
            )
        result[name] = rows
    return result


def analyse(
    tuning: TuningConfig,
    evaluation: EvaluationConfig,
    variants: list[Variant],
    seeds: list[dict[str, Any]],
    root: Path,
    detectors: pd.DataFrame,
) -> dict[str, Any]:
    """Stage 2 (module docstring); writes the drawings and returns the summary. Only the
    pattern-class pairs that pass the detector check (amendment 1) enter the comparison."""
    valid = {(row.clase, row.patron) for row in detectors.itertuples() if row.estado == VALID}
    states = {(row.clase, row.patron): row.estado for row in detectors.itertuples()}
    n = len(variants)
    ids = [v.id for v in variants]
    for seed in seeds:
        if list(seed["predicciones"]["id"]) != ids:
            raise ValueError(f"seed {seed['info']['semilla']}: other variants than expected")

    # exclusions (completeness) and well-classified circuits
    accepted = np.all([s["ig"]["aceptado"].to_numpy() for s in seeds], axis=0)
    excluded = [v for v, ok in zip(variants, accepted, strict=True) if not ok]
    correct = np.all(
        [(s["predicciones"]["real"] == s["predicciones"]["predicha"]).to_numpy() for s in seeds],
        axis=0,
    )
    retried = int(sum((s["ig"]["pasos"] > tuning.ig.steps).sum() for s in seeds))

    ig_mean = [np.mean([s["ig_valores"][i] for s in seeds], axis=0) for i in range(n)]
    ig_used = [v if ok else None for v, ok in zip(ig_mean, accepted, strict=True)]
    occlusion = [np.mean([s["oclusion"][i] for s in seeds], axis=0) for i in range(n)]
    explained = [s["gnnexplainer"] for s in seeds if s["gnnexplainer"] is not None]
    explainer = (
        [np.mean([e[i] for e in explained], axis=0) for i in range(n)] if explained else None
    )
    importances = {
        "gradientes_integrados": ig_used,
        "gnnexplainer": explainer,
        "oclusion": occlusion,
    }
    masks = {v.id: m for v in variants if (m := _block_mask(v, tuning.blocks)) is not None}
    without_block = defaultdict(int)
    for v in variants:
        if v.clase in tuning.blocks and v.id not in masks:
            without_block[v.clase] += 1

    table = _metric_rows(variants, masks, importances)
    well = {v.id for v, ok in zip(variants, correct, strict=True) if ok}
    subsets = {"todos": table, "bien_clasificados": table[table["id"].isin(well)]}
    metric_columns = [c for c in table.columns if c.endswith(("_auroc", "_precision"))]
    block_metrics = {
        subset: {
            column: metricas.aggregate(
                rows,
                column,
                resamples=evaluation.bootstrap.remuestreos,
                level=evaluation.bootstrap.nivel,
                seed=evaluation.semilla,
            )
            for column in metric_columns
        }
        for subset, rows in subsets.items()
    }

    # spread between seeds of every method (sec. 4: reported next to every figure)
    # (GNNExplainer only has its own seeds; integrated gradients keep their exclusions)
    spread: dict[str, dict[str, Any]] = {}
    per_method = {
        "gradientes_integrados": [
            [v if ok else None for v, ok in zip(s["ig_valores"], accepted, strict=True)]
            for s in seeds
        ],
        "gnnexplainer": explained,
        "oclusion": [s["oclusion"] for s in seeds],
    }
    for method, runs in per_method.items():
        per_seed = []
        for values in runs:
            per = _metric_rows(variants, masks, {method: values})
            per_seed.append({c: _macro(per, f"{method}_{c}") for c in ("auroc", "precision")})
        if not per_seed:
            continue
        spread[method] = {
            "semillas": len(per_seed),
            **{
                c: {
                    "media": float(np.mean([p[c] for p in per_seed])),
                    "desviacion": float(np.std([p[c] for p in per_seed], ddof=1))
                    if len(per_seed) > 1
                    else None,
                }
                for c in ("auroc", "precision")
            },
        }

    # motifs (on the mean integrated gradients)
    from qcclass.formatos.grafo_dag import dag_graph

    by_id = {v.id: v for v in variants}
    class_of = {v.id: v.clase for v in variants}
    occurrences: list[motivos.Occurrence] = []
    for variant, values in zip(variants, ig_used, strict=True):
        if values is None:
            continue
        important = motivos.important_gates(
            values, tuning.important_fraction, tuning.important_minimum
        )
        edges = dag_graph(variant.gates, variant.num_qubits).edge_index.numpy()
        occurrences += motivos.motifs_of(
            variant.id,
            variant.gates,
            edges,
            important,
            iterations=tuning.wl_iterations,
            bins=tuning.angle_bins,
            min_gates=tuning.motif_min_gates,
        )
    motif_results = {}
    drawings = root / MOTIFS_DIR
    drawings.mkdir(parents=True, exist_ok=True)
    for subset, chosen in (("todos", set(ids)), ("bien_clasificados", well)):
        found = [o for o in occurrences if o.circuit in chosen]
        top = motivos.count_motifs(found, class_of, tuning.motifs_per_class)
        patterns = _patterns_of_motifs(top, found, by_id, tuning)
        for name, rows in patterns.items():
            for rank, row in enumerate(rows, start=1):
                first = next(
                    o for o in found if o.hash == row["hash"] and class_of[o.circuit] == name
                )
                path = drawings / f"{subset}_{name}_{rank}.svg"
                title = f"{name} #{rank}: {row['circuitos']} circuitos"
                svg = motivos.motif_svg(
                    by_id[first.circuit].gates, first.nodes, tuning.angle_bins, title
                )
                write_text_durable(svg, path)
                row["dibujo"] = path.relative_to(root).as_posix()
                row["ejemplo"] = first.circuit
        comparison = {}
        for level in LEVELS:
            expected = tuning.expected(level)
            comparison[level] = {}
            for name in sorted(expected):
                shown = {p for row in patterns.get(name, []) for p in row["patrones"]}
                kept = [p for p in expected[name] if (name, p) in valid]
                comparison[level][name] = {
                    "esperados": kept,
                    "excluidos": {
                        p: states[(name, p)] for p in expected[name] if (name, p) not in valid
                    },
                    "en_motivos": sorted(shown & set(kept)),
                    "no_esperados": sorted(shown - set(expected[name])),
                }
        motif_results[subset] = {"motivos": patterns, "patrones": comparison}

    # unknown thresholds (phase 16 only: the explainability of phase 17 has none)
    thresholds = {
        name: [s["info"]["umbrales"][name] for s in seeds]
        for name in ("mahalanobis", "probabilidad_maxima", "energia")
        if "umbrales" in seeds[0]["info"]
    }
    unknown = {
        name: {
            "por_semilla": values,
            "media": float(np.mean(values)),
            "desviacion": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
        for name, values in thresholds.items()
    }

    by_class = defaultdict(int)
    for v in excluded:
        by_class[v.clase] += 1
    from importlib.metadata import version

    summary = {
        "versiones": {
            name: version(name) for name in ("torch", "torch_geometric", "networkx", "scikit-learn")
        },
        "semillas": [s["info"]["semilla"] for s in seeds],
        "variantes": n,
        "variantes_por_clase": dict(
            sorted(pd.Series([v.clase for v in variants]).value_counts().items())
        ),
        "bien_clasificados": int(correct.sum()),
        "bien_clasificados_por_clase": dict(
            sorted(
                pd.Series([v.clase for v, ok in zip(variants, correct, strict=True) if ok])
                .value_counts()
                .items()
            )
        ),
        "gradientes_integrados": {
            "repetidos_con_mas_pasos": retried,
            "excluidos": len(excluded),
            "excluidos_por_clase": dict(sorted(by_class.items())),
            "fraccion_excluida": len(excluded) / n if n else 0.0,
        },
        "bloque_caracteristico": {
            "variantes_con_bloque": int(len(masks)),
            "sin_la_etiqueta_por_clase": dict(sorted(without_block.items())),
            "metricas": block_metrics,
            "dispersion_entre_semillas": spread,
        },
        "detectores": detectors.to_dict("records"),
        "firmas_por_clase": signature_presence(variants).to_dict("records"),
        "motivos": motif_results,
    }
    if unknown:
        summary["desconocidos"] = {
            "aceptacion": tuning.acceptance,
            "conocidos_val": seeds[0]["info"]["circuitos"]["conocidos_val"],
            "umbrales": unknown,
        }
    if summary["gradientes_integrados"]["fraccion_excluida"] > tuning.ig.max_excluded:
        summary["parada"] = (
            f"{len(excluded)} of {n} circuits fail the completeness criterion "
            f"(more than {tuning.ig.max_excluded:.0%}): stop and ask (sec. 5.3)"
        )
    return summary


# ---- whole run ------------------------------------------------------------------------


def probe_estimate(info: dict[str, Any], total_nodes: int, tuning: TuningConfig) -> pd.DataFrame:
    """Hours of the full run from one probe seed: the work on the variants scales with their
    nodes; the unknown detector is done once per seed whatever the sample."""
    share = total_nodes / max(1, info["nodos_variantes"])
    rows = []
    for stage, seconds in info["segundos"].items():
        seeds = len(tuning.explainer.seeds) if stage == "gnnexplainer" else len(tuning.seeds)
        per_seed = seconds if stage == "desconocidos" else seconds * share
        rows.append(
            {
                "etapa": stage,
                "segundos_prueba": round(seconds, 1),
                "minutos_por_semilla": round(per_seed / 60, 1),
                "semillas": seeds,
                "horas": round(per_seed * seeds / 3600, 2),
            }
        )
    return pd.DataFrame(rows)


def run_tuning(
    config: DatasetConfig,
    splits: SplitsConfig,
    tuning: TuningConfig,
    evaluation: EvaluationConfig,
    *,
    models_root: Path,
    device: str,
    probe: bool,
) -> dict[str, Any]:
    """Both stages (module docstring); returns the summary (or the probe estimate)."""
    root = output_root(config, probe)
    sets = load_sets(config, splits, tuning.protocol, tuning.name)
    logger.info(
        "abierto: %d train, %d known val, %d labelled val variants",
        len(sets.train),
        len(sets.known_val),
        len(sets.variants_val),
    )
    variants = prepare_variants(config, sets)
    detectors = detector_check(variants, tuning)
    root.mkdir(parents=True, exist_ok=True)
    detectors.to_csv(root / DETECTOR_FILE, index=False)
    logger.info(
        "detector check: %d of %d expected pairs valid",
        int((detectors["estado"] == VALID).sum()),
        len(detectors),
    )
    total_nodes = sum(len(v.gates) for v in variants)
    if probe:
        variants = probe_sample(variants)
    seeds = tuning.seeds[:1] if probe else tuning.seeds
    graphs = None
    for seed in seeds:
        directory = root / SEEDS_DIR / f"s{seed}"
        if (directory / SEED_FILE).is_file():
            logger.info("seed %d: already done (%s)", seed, directory)
            continue
        if graphs is None:
            graphs = {
                "train": _graphs(config, list(sets.train["id"])),
                "known_val": _graphs(config, list(sets.known_val["id"])),
                "variants": _graphs(config, [v.id for v in variants]),
            }
        info = run_seed(
            config,
            tuning,
            sets,
            variants,
            seed,
            directory=directory,
            models_root=models_root,
            device=device,
            graphs=graphs,
        )
        logger.info("seed %d: done in %.0f s", seed, sum(info["segundos"].values()))
    loaded = [_load_seed(root / SEEDS_DIR / f"s{seed}") for seed in seeds]
    if probe:
        estimate = probe_estimate(loaded[0]["info"], total_nodes, tuning)
        estimate.to_csv(root / "prueba_tiempos.csv", index=False)
        return {"estimacion": estimate, "semilla": loaded[0]["info"]}
    summary = analyse(tuning, evaluation, variants, loaded, root, detectors)
    write_text_durable(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", root / SUMMARY_FILE
    )
    write_text_durable(render_report(summary), root / REPORT_FILE)
    return summary


def _pct(value: float | None) -> str:
    return (
        "—"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else f"{100 * value:.1f}"
    )


def render_report(summary: dict[str, Any]) -> str:
    """``RESUMEN.md`` of the phase 16 (Spanish, as every report)."""
    ig = summary["gradientes_integrados"]
    block = summary["bloque_caracteristico"]
    lines = [
        "# Fase 16: puesta a punto en val de `abierto`",
        "",
        "Pre-registro: `docs/PLAN_ANALISIS.md` (etiqueta `preregistro-v1`), secciones 5 y 6. "
        "Solo train y val de `abierto`: ningún desconocido ni nada del test.",
        "",
        f"- Variantes etiquetadas (F7) de val con clase: **{summary['variantes']}**; "
        f"bien clasificadas por las {len(summary['semillas'])} semillas: "
        f"**{summary['bien_clasificados']}**.",
        f"- Gradientes integrados: {ig['repetidos_con_mas_pasos']} repeticiones con más pasos; "
        f"**{ig['excluidos']} circuitos excluidos** ({_pct(ig['fraccion_excluida'])} %).",
        f"- Con bloque característico: {block['variantes_con_bloque']} variantes; sin la "
        "etiqueta del bloque (fuera de las métricas): "
        f"{block['sin_la_etiqueta_por_clase'] or 'ninguna'}.",
    ]
    lines += explainability_lines(summary)
    unknown = summary["desconocidos"]
    lines += [
        "",
        "## Umbral de desconocidos",
        "",
        f"Acepta el {_pct(unknown['aceptacion'])} % de los {unknown['conocidos_val']} conocidos "
        "de val con clase (sin variantes `solo_evaluacion` ni circuitos −1), por semilla.",
        "",
        "| Puntuación | Umbral (media ± desviación, 10 semillas) |",
        "|---|---|",
    ]
    for name, values in unknown["umbrales"].items():
        spread = "—" if values["desviacion"] is None else f"{values['desviacion']:.4f}"
        lines.append(f"| {name} | {values['media']:.4f} ± {spread} |")
    return "\n".join(lines) + "\n"


REFERENCES = ("aleatoria", "todas_cnot")  # sec. 5.3: the two references of the reading


def reading_lines(metrics: dict[str, Any]) -> list[str]:
    """The pre-registered reading of 5.3 (exploratory): an attribution «localiza el bloque
    característico» if the 95 % interval of its macro AUROC lies above both references,
    plus two fixed observations about how to read the methods (not a change of method)."""
    references = {r: metrics[f"{r}_auroc"]["macro"] for r in REFERENCES if f"{r}_auroc" in metrics}
    lines = [
        "",
        "**Lectura (exploratoria, sec. 5.3):** una atribución «localiza el bloque "
        "característico» si el intervalo del 95 % de su AUROC macro queda por encima de las dos "
        "referencias (aleatoria y todas las CNOT).",
        "",
    ]
    for name in METHODS:
        auc = metrics.get(f"{name}_auroc")
        if not auc or auc["intervalo"][0] is None:
            continue
        low = auc["intervalo"][0]
        above = [r for r, value in references.items() if low > value]
        verdict = "sí" if len(above) == len(references) else "no"
        detail = ", ".join(
            f"{r} {_pct(v)} ({'por encima' if r in above else 'no por encima'})"
            for r, v in references.items()
        )
        lines.append(
            f"- {name}: {verdict} localiza el bloque (IC 95 % desde {_pct(low)}; {detail})."
        )
    lines += [
        "",
        "Observaciones para leer la tabla (no cambian el método):",
        "",
        "- Si los gradientes integrados no quedan por encima de «todas las CNOT», no superan una "
        "referencia trivial que solo mira el tipo de puerta.",
        "- La oclusión puntúa bloques F7 enteros (quita todas las puertas de una etiqueta) y el "
        "objetivo, el bloque característico, también es un bloque F7: todas sus puertas reciben "
        "el mismo valor. Su ventaja sobre los métodos que puntúan cada puerta se debe en parte a "
        "esa coincidencia de unidad.",
    ]
    return lines


DETECTOR_TEXT = (
    "Sin modelo, sobre las variantes etiquetadas de val: en qué fracción de las variantes de "
    "cada clase aparece cada patrón esperado (sec. 5.2). Un par por debajo del mínimo queda "
    "fuera de la comparación de patrones como «detector no válido para esta clase»; las "
    "contradicciones en la fuente se fijaron antes de la comprobación."
)


def explainability_lines(
    summary: dict[str, Any],
    detector_text: str = DETECTOR_TEXT,
    heading: str = "##",
    links: str = "",
) -> list[str]:
    """Sections shared by the reports of the phases 16 and 17: detector check, signatures,
    block metrics with their reading, spread between seeds, motifs and patterns (headings
    at ``heading``; ``links`` is the folder of the analysis seen from the report, so that
    the motif drawings open)."""
    block = summary["bloque_caracteristico"]
    lines: list[str] = []
    if "parada" in summary:
        lines += ["", f"**PARADA:** {summary['parada']}"]
    lines += [
        "",
        f"{heading} Comprobación de los detectores (enmienda 1)",
        "",
        detector_text,
        "",
        "| Clase | Nivel | Patrón | Variantes | Con el patrón | % | Estado |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary["detectores"]:
        lines.append(
            f"| {row['clase']} | {row['nivel']} | {row['patron']} | {row['variantes']} | "
            f"{row['con_patron']} | {_pct(row['fraccion'])} | {row['estado']} |"
        )
    lines += [
        "",
        "Presencia de cada firma por clase (% de variantes; esperadas o no). UNC sigue el "
        "algoritmo 2 de Shen et al. tal como lo describe el artículo, muy permisivo: cualquier "
        "capa de puertas autoinversas repetida más adelante ya cuenta, y por eso sale en todas "
        "las variantes de clases como qnn y vqe_two_local.",
        "",
        "| Clase | Variantes | " + " | ".join(firmas.SIGNATURES) + " |",
        "|---|---|" + "---|" * len(firmas.SIGNATURES),
    ]
    for row in summary["firmas_por_clase"]:
        shares = " | ".join(_pct(row[p]) for p in firmas.SIGNATURES)
        lines.append(f"| {row['clase']} | {row['variantes']} | {shares} |")
    for subset, title in (
        ("todos", "Todos los circuitos"),
        ("bien_clasificados", "Solo bien clasificados"),
    ):
        metrics = block["metricas"][subset]
        lines += [
            "",
            f"{heading} Bloque característico: {title.lower()}",
            "",
            "| Importancia | AUROC macro (%) | IC 95 % | Precisión k macro (%) | IC 95 % |",
            "|---|---|---|---|---|",
        ]
        for name in (*METHODS, "aleatoria", "todas_cnot", "instrucciones_multicubit"):
            auc, precision = metrics.get(f"{name}_auroc"), metrics.get(f"{name}_precision")
            if not auc:
                continue
            lines.append(
                f"| {name} | {_pct(auc['macro'])} | "
                f"{_pct(auc['intervalo'][0])}–{_pct(auc['intervalo'][1])} | "
                f"{_pct(precision['macro'])} | "
                f"{_pct(precision['intervalo'][0])}–{_pct(precision['intervalo'][1])} |"
            )
    lines += ["", "Desviación entre semillas (macro, todos los circuitos):", ""]
    for method, values in block["dispersion_entre_semillas"].items():
        lines.append(
            f"- {method} ({values['semillas']} semillas): AUROC {_pct(values['auroc']['media'])} ± "
            f"{_pct(values['auroc']['desviacion'])}; "
            f"precisión {_pct(values['precision']['media'])} ± "
            f"{_pct(values['precision']['desviacion'])}"
        )
    lines += reading_lines(block["metricas"]["todos"])
    for subset in ("todos", "bien_clasificados"):
        lines += ["", f"{heading} Motivos ({subset.replace('_', ' ')})", ""]
        for name, rows in summary["motivos"][subset]["motivos"].items():
            shown = "; ".join(
                f"[#{i}]({links}{row['dibujo']}) {row['circuitos']} circ. "
                f"{','.join(row['patrones']) or '—'}"
                for i, row in enumerate(rows, start=1)
            )
            lines.append(f"- **{name}**: {shown}")
        for level in LEVELS:
            label = "" if level == "principal" else " (incluye asignaciones propias)"
            lines += [
                "",
                f"Patrones esperados en los 3 motivos más frecuentes, nivel {level}{label}:",
                "",
            ]
            for name, row in summary["motivos"][subset]["patrones"][level].items():
                excluded = "; ".join(f"{p}: {s}" for p, s in row["excluidos"].items())
                lines.append(
                    f"- {name}: esperados {', '.join(row['esperados']) or '—'}; en motivos "
                    f"{', '.join(row['en_motivos']) or '—'}; no esperados "
                    f"{', '.join(row['no_esperados']) or '—'}"
                    + (f"; excluidos ({excluded})" if excluded else "")
                )
    return lines


def log_run(summary: dict[str, Any], root: Path, tuning: TuningConfig) -> bool:
    """One MLflow run with the summary (queued on disk if the server does not answer); run
    again on the same run, it uploads the report again."""
    from qcclass.seguimiento.entorno import machine
    from qcclass.seguimiento.registro import ResilientRun

    run = ResilientRun(
        experiment=tuning.mlflow_experiment,
        run_name=f"{tuning.name}.{tuning.protocol}",
        tags={"protocolo": tuning.protocol, "equipo": machine("")},
        spool=root / "mlflow",
    )
    if run.fresh:
        ig = summary["gradientes_integrados"]
        run.log_params({"semillas": ",".join(map(str, summary["semillas"]))})
        run.log_metrics(
            {
                "variantes": summary["variantes"],
                "bien_clasificados": summary["bien_clasificados"],
                "ig_excluidos": ig["excluidos"],
                "ig_repetidos": ig["repetidos_con_mas_pasos"],
            }
        )
    # the report is uploaded again when the analysis is redone on the same run (it replaces
    # the files at the same paths); parameters and metrics do not change
    for name in (SUMMARY_FILE, REPORT_FILE):
        run.log_artifact(root / name)
    run.log_artifacts(root / MOTIFS_DIR, MOTIFS_DIR)
    return run.close("FINISHED")
