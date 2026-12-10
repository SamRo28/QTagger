"""Publication packages of phase 18 (``qcclass empaquetar``): prepared here, uploaded by hand.

* **Dataset** (Zenodo): the canonical circuits (QPY and QASM), ``metadata.csv``, the splits
  (with the cross-validation blocks and the balancing files), the per-gate labels (F7), the
  label vocabulary and ``VERSION.json``, laid out as under ``data/`` so that the paths of
  ``metadata.csv`` and ``VERSION.json`` hold once extracted in the repository root; plus a
  ``README.md`` record, ``zenodo.json`` (Zenodo deposit metadata, also written next to the
  archive), the dataset licence and the MIT notice of MQT Bench read from the installed
  distribution. The dataset files are checked against ``VERSION.json`` first and are never
  rewritten: private data found in them stops the package.
* **Models**: every final model (weights and JSON descriptions, without the MLflow queues),
  checked against the fingerprints evaluated in phase 17 (``results/final/modelos.json``),
  the configurations that produced them and ``mlflow_runs.csv``, the summary of every MLflow
  run (tags, parameters, metrics) without the columns that carry user names, local paths or
  artefact URIs.

The privacy control is the one of the demo export (:mod:`qcclass.demo.privacidad`): text
files of the models package are rewritten (private IPs become ``IP local``, home paths become
relative to the repository) and then every text file of both packages is checked; binary files
are scanned and a finding stops the package. Archives are deterministic: sorted members, fixed
times, no user or group names.
"""

import gzip
import hashlib
import io
import json
import logging
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qcclass.config import DatasetConfig
from qcclass.demo.privacidad import LOCAL_PATH, PRIVATE_IP, clean, clean_text, findings

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = (".csv", ".json", ".md", ".qasm", ".txt", ".yaml", ".yml")
#: MLflow columns that carry user names, local paths or artefact locations
PRIVATE_COLUMNS = (
    "artifact_uri",
    "tags.mlflow.user",
    "tags.mlflow.source.name",
    "tags.mlflow.source.type",
)
MLFLOW_FILE = "mlflow_runs.csv"
CHECKSUMS_FILE = "SHA256SUMS"
ZENODO_FILE = "zenodo.json"
#: files of a final GNN model folder; its MLflow copy also has the predictions, not shipped
MLFLOW_MODEL_FILES = (
    "arquitectura.json",
    "configuracion.json",
    "equipo.json",
    "modelo.json",
    "modelo.pt",
    "resultado.json",
)
MODELS_CACHE = "copias_mlflow"  # under the output folder
SKIPPED_DIRS = ("mlflow",)  # MLflow queues of the training runs
MODELS_DIR = "results/modelos_finales"  # where the commands read the final models
EXTRACT = "tar xzf {archive} --strip-components=1"  # in the repository root


class PrivateDataError(ValueError):
    """A package would carry a private IP or a local home path."""


@dataclass(frozen=True)
class Author:
    given: str
    family: str
    affiliation: str
    orcid: str


@dataclass(frozen=True)
class PublicationConfig:
    output: Path
    repository: str
    authors: tuple[Author, ...]
    dataset: dict[str, Any]
    models: dict[str, Any]
    mqt_bench: dict[str, Any]


def load_publication_config(path: Path, root: Path) -> PublicationConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return PublicationConfig(
        output=Path(root) / data["salida"],
        repository=str(data["repositorio"]),
        authors=tuple(
            Author(str(a["nombre"]), str(a["apellidos"]), str(a["afiliacion"]), str(a["orcid"]))
            for a in data["autores"]
        ),
        dataset=dict(data["dataset"]),
        models=dict(data["modelos"]),
        mqt_bench=dict(data["mqt_bench"]),
    )


# --- archives -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """A member of a package: its name inside the archive and its bytes or source file."""

    name: str
    source: Path | None = None
    content: bytes | None = None

    def data(self) -> bytes:
        return self.content if self.content is not None else Path(self.source).read_bytes()  # type: ignore[arg-type]


def check_private(name: str, data: bytes) -> None:
    """Fail if ``data`` carries a private IP or a home path (text files through
    :func:`~qcclass.demo.privacidad.findings`, binary files by a scan of their bytes).

    Raises:
        PrivateDataError: naming the member and the first matches.
    """
    if name.endswith(TEXT_SUFFIXES):
        found = [match for _, match in findings(data.decode("utf-8"))]
    else:
        text = data.decode("latin-1")
        found = [m.group(0) for p in (PRIVATE_IP, LOCAL_PATH) for m in p.finditer(text)]
    if found:
        raise PrivateDataError(f"{name}: private data: {found[:3]}")


def write_archive(
    path: Path, root: str, entries: Iterable[Entry], mtime: int
) -> list[tuple[str, int]]:
    """A deterministic ``.tar.gz`` with every entry under ``root/`` plus ``SHA256SUMS``, after
    the privacy check of every member; returns ``(name, size)`` of every member."""
    members = sorted(entries, key=lambda e: e.name)
    names = [e.name for e in members]
    if len(set(names)) != len(names):
        raise ValueError("repeated member names")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    listing, sums = [], []
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for entry in members:
                    data = entry.data()
                    check_private(entry.name, data)
                    _add(tar, f"{root}/{entry.name}", data, mtime)
                    listing.append((entry.name, len(data)))
                    sums.append(f"{hashlib.sha256(data).hexdigest()}  {entry.name}\n")
                checksums = "".join(sums).encode("utf-8")
                _add(tar, f"{root}/{CHECKSUMS_FILE}", checksums, mtime)
                listing.append((CHECKSUMS_FILE, len(checksums)))
    temporary.replace(path)
    return listing


def _add(tar: tarfile.TarFile, name: str, data: bytes, mtime: int) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), mtime, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    tar.addfile(info, io.BytesIO(data))


def _table(rows: list[tuple[str, str]]) -> str:
    """A Markdown table of ``(path, content)`` rows."""
    lines = ["| Path | Content |", "|---|---|", *(f"| `{p}` | {c} |" for p, c in rows)]
    return "\n".join(lines)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def distribution_license(package: str) -> str:
    """The licence text shipped in the installed distribution of ``package``."""
    distribution = importlib_metadata.distribution(package)
    for file in distribution.files or []:
        if file.name.upper().startswith(("LICENSE", "LICENCE", "COPYING")):
            return Path(distribution.locate_file(file)).read_text(encoding="utf-8")
    raise ValueError(f"{package}: the installed distribution ships no licence file")


# --- dataset --------------------------------------------------------------------------------


def dataset_entries(config: DatasetConfig) -> list[Entry]:
    """The dataset files, as under ``data/`` (module docstring), after checking them against
    ``VERSION.json``.

    Raises:
        ValueError: if the files differ from ``VERSION.json`` or a canonical circuit is missing.
    """
    from qcclass.versionado import LABEL_VOCABULARY_FILE, version_differences

    if differences := version_differences(config):
        raise ValueError(f"the dataset differs from VERSION.json: {differences[:5]}")
    root = config.rutas.raiz
    files = [
        config.rutas.version,
        config.rutas.metadata,
        config.rutas.graphs / LABEL_VOCABULARY_FILE,
    ]
    files += sorted(p for p in config.rutas.splits.iterdir() if p.is_file())
    files += sorted(config.rutas.gate_labels.rglob("*.json"))
    rows = pd.read_csv(config.rutas.metadata, dtype=str, keep_default_na=False)
    for relative in sorted(rows.loc[rows["ruta_canonical"] != "", "ruta_canonical"]):
        for suffix in (".qasm", ".qpy"):
            path = (root / relative).with_suffix(suffix)
            if not path.is_file():
                raise ValueError(f"missing canonical circuit {path.relative_to(root)}")
            files.append(path)
    return [Entry(p.relative_to(root).as_posix(), source=p) for p in files]


def dataset_record(config: DatasetConfig, pub: PublicationConfig) -> tuple[str, dict[str, Any]]:
    """``README.md`` and ``zenodo.json`` of the dataset package."""
    version = json.loads(config.rutas.version.read_text(encoding="utf-8"))
    rows = pd.read_csv(config.rutas.metadata, dtype=str, keep_default_na=False)
    canonical = rows[rows["ruta_canonical"] != ""]
    origins = canonical["origen"].value_counts().to_dict()
    mqt, libraries = pub.mqt_bench, version["librerias"]
    citation = " ".join(str(mqt["cita"]).split())
    authors = "; ".join(f"{a.family}, {a.given}" for a in pub.authors)
    archive = f"qtagger-{version['nombre']}.tar.gz"
    dataset_rows = [
        (
            "data/canonical/",
            f"{len(canonical)} canonical circuits flattened to `rz`, `sx`, `x`, `cx` (F2), "
            "each as OpenQASM 3 (`.qasm`) and QPY (`.qpy`)",
        ),
        (
            "data/metadata.csv",
            f"One row per circuit file of the pipeline ({len(rows)} rows: algorithm, family, "
            "level, size, origin, group, deduplication, exclusion); only the rows with "
            "`ruta_canonical` have a circuit in this archive (the raw F1 circuits are not "
            "included)",
        ),
        (
            "data/splits/",
            "The split protocols (`id`, `conjunto`, `solo_evaluacion`), the cross-validation "
            "blocks (`aleatorio_bloques.csv`) and the balancing of every protocol",
        ),
        ("data/gate_labels/", "Per-gate block labels (F7) of the labelled variants"),
        ("data/graphs/etiquetas.json", "Label vocabulary (classes and families)"),
        ("data/VERSION.json", "Dataset version, file fingerprints and library versions"),
        (CHECKSUMS_FILE, "SHA-256 of every file"),
    ]
    readme = f"""# {pub.dataset["titulo"]}

Version `{version["nombre"]}` (fingerprint `{version["huella"]}`), generated by the code of
{pub.repository} at commit `{version["git_commit"]}`.

Authors: {authors.rstrip(".")}.

## Content

Every path is the one used by the code: extract the archive in the root of the repository
(`{EXTRACT.format(archive=archive)}`) and run
`qcclass verificar` to check the files against `data/VERSION.json`.

{_table(dataset_rows)}

Origin of the canonical circuits: {", ".join(f"{k}: {v}" for k, v in sorted(origins.items()))}
(`mqt`: generated with MQT Bench; `propio`: oracles generated by this project).

Libraries: Qiskit {libraries.get("qiskit")}, MQT Bench {libraries.get("mqt.bench")}, Python
{libraries.get("python")}.

## Licence

The dataset is published under {str(pub.dataset["licencia"]).upper()}
(https://creativecommons.org/licenses/by/4.0/). See `LICENSE`.

## Attribution: MQT Bench

The circuits of origin `mqt` were generated with MQT Bench ({mqt["url"]}), distributed under the
MIT licence; its copyright and permission notice is reproduced in `NOTICE-MQT-Bench.txt`. When
using these circuits, please cite MQT Bench as well:

> {citation} https://doi.org/{mqt["doi"]}
"""
    zenodo = {
        "metadata": {
            "upload_type": "dataset",
            "title": pub.dataset["titulo"],
            "version": version["nombre"],
            "creators": [
                {"name": f"{a.family}, {a.given}", "affiliation": a.affiliation, "orcid": a.orcid}
                for a in pub.authors
            ],
            "description": (
                f"{len(canonical)} quantum circuits flattened to the basic gates rz, sx, x and cx "
                "(QPY and OpenQASM 3), with their metadata, the train/validation/test split "
                "protocols, cross-validation blocks, per-gate block labels and the dataset "
                f"version file. Circuits of origin mqt were generated with MQT Bench "
                f"({mqt['url']}, MIT licence; {citation})."
            ),
            "license": pub.dataset["licencia"],
            "keywords": list(pub.dataset["palabras_clave"]),
            "related_identifiers": [
                {
                    "identifier": pub.repository,
                    "relation": "isSupplementTo",
                    "resource_type": "software",
                },
                {
                    "identifier": f"https://doi.org/{mqt['doi']}",
                    "relation": "references",
                    "resource_type": "publication-article",
                },
                {
                    "identifier": mqt["url"],
                    "relation": "isDerivedFrom",
                    "resource_type": "software",
                },
            ],
        }
    }
    return readme, zenodo


def dataset_license(pub: PublicationConfig, year: str) -> str:
    holders = ", ".join(f"{a.given} {a.family}" for a in pub.authors)
    return (
        f"Copyright (c) {year} {holders}\n\n"
        "This dataset is licensed under the Creative Commons Attribution 4.0 International "
        "License (CC BY 4.0).\nTo view a copy of this license, visit "
        "https://creativecommons.org/licenses/by/4.0/\n\n"
        "The circuits of origin `mqt` were generated with MQT Bench, distributed under the MIT "
        "License; see NOTICE-MQT-Bench.txt.\n"
    )


def build_dataset_package(
    config: DatasetConfig, pub: PublicationConfig
) -> tuple[Path, list[tuple[str, int]]]:
    """Write the dataset archive and its ``zenodo.json`` next to it."""
    version = json.loads(config.rutas.version.read_text(encoding="utf-8"))
    name = f"qtagger-{version['nombre']}"
    readme, zenodo = dataset_record(config, pub)
    notice = distribution_license(str(pub.mqt_bench["paquete"]))
    extra = [
        Entry("README.md", content=readme.encode("utf-8")),
        Entry(ZENODO_FILE, content=_json_bytes(zenodo)),
        Entry("LICENSE", content=dataset_license(pub, version["creado"][:4]).encode("utf-8")),
        Entry("NOTICE-MQT-Bench.txt", content=notice.encode("utf-8")),
    ]
    mtime = int(pd.Timestamp(version["creado"]).timestamp())
    path = pub.output / f"{name}.tar.gz"
    listing = write_archive(path, name, [*dataset_entries(config), *extra], mtime)
    (pub.output / f"{name}.{ZENODO_FILE}").write_bytes(_json_bytes(zenodo))
    return path, listing


# --- models ---------------------------------------------------------------------------------


def public_runs(runs: pd.DataFrame, experiments: dict[str, str], repository: str) -> pd.DataFrame:
    """The MLflow summary without :data:`PRIVATE_COLUMNS`, with the experiment name and every
    text cell through :func:`~qcclass.demo.privacidad.clean_text`.

    Raises:
        PrivateDataError: if private data is left.
    """
    table = runs.drop(columns=[c for c in PRIVATE_COLUMNS if c in runs.columns])
    table.insert(1, "experiment", table["experiment_id"].astype(str).map(experiments))
    table = table.sort_values(["experiment", "start_time", "run_id"]).reset_index(drop=True)
    for column in table.columns:
        if table[column].dtype == object or pd.api.types.is_string_dtype(table[column]):
            table[column] = table[column].map(
                lambda v: clean_text(v, repository) if isinstance(v, str) else v
            )
    text = table.to_csv(index=False)
    if found := [m for _, m in findings(text)]:
        raise PrivateDataError(f"{MLFLOW_FILE}: private data: {found[:3]}")
    return table


def mlflow_runs(uri: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every run of every MLflow experiment (read only) and the experiment names by id."""
    import mlflow

    mlflow.set_tracking_uri(uri)
    experiments = {e.experiment_id: e.name for e in mlflow.search_experiments()}
    runs = mlflow.search_runs(experiment_ids=list(experiments), max_results=100000)
    return runs, experiments


def fetch_missing_models(
    models: Path, evaluated: dict[str, str], cache: Path, experiment: str
) -> list[str]:
    """Download from MLflow (read only) the GNN models evaluated in phase 17 that are not in
    ``models`` (they are kept on the machine that trained them) into ``cache``, with the same
    files as a local model folder (:data:`MLFLOW_MODEL_FILES`); a model is accepted only if its
    weights have the SHA-256 of ``evaluated``. Returns the keys fetched.

    Raises:
        ValueError: if a missing model has no run in ``experiment`` with those weights.
    """
    import mlflow

    from qcclass.versionado import file_sha256

    missing = [k for k in evaluated if not (models / k).is_file() and not (cache / k).is_file()]
    if not missing:
        return []
    runs = mlflow.search_runs(experiment_names=[experiment])
    client = mlflow.MlflowClient()
    for key in missing:
        kind, protocol, seed = key.split("/")[:3]
        candidates = runs[
            (runs["tags.modelo"] == kind)
            & (runs["tags.protocolo"] == protocol)
            & (runs["tags.semilla"].astype(str) == seed.removeprefix("s"))
        ]
        target = (cache / key).parent
        for run_id in candidates["run_id"]:
            temporary = target.with_name(f".{target.name}.tmp")
            temporary.mkdir(parents=True, exist_ok=True)
            for name in MLFLOW_MODEL_FILES:
                client.download_artifacts(run_id, name, str(temporary))
            if file_sha256(temporary / Path(key).name) == evaluated[key]:
                temporary.replace(target)
                break
            for file in temporary.iterdir():
                file.unlink()
            temporary.rmdir()
        else:
            raise ValueError(f"{key}: no MLflow run of {experiment} has the evaluated weights")
    return missing


def models_entries(
    config: DatasetConfig, pub: PublicationConfig, runs_csv: bytes, cache: Path | None = None
) -> list[Entry]:
    """The final models (module docstring), their configurations and the MLflow summary; a
    model missing in ``results/modelos_finales/`` is read from ``cache``
    (:func:`fetch_missing_models`).

    Raises:
        ValueError: if a weight file evaluated in phase 17 is missing or differs.
    """
    from qcclass.entrenamiento.modelos_finales import load_final_config, output_root
    from qcclass.final.configuracion import load_final_evaluation_config
    from qcclass.versionado import file_sha256

    root = config.rutas.raiz
    sources = [output_root(config, False), *([cache] if cache is not None else [])]
    final_eval = load_final_evaluation_config(root / pub.models["evaluacion_final"], root)
    evaluated_file = config.rutas.resultados / "final" / "modelos.json"
    evaluated = json.loads(evaluated_file.read_text(encoding="utf-8"))
    for key, digest in evaluated.items():
        path = next((s / key for s in sources if (s / key).is_file()), None)
        if path is None or file_sha256(path) != digest:
            raise ValueError(f"{key}: not the model evaluated in phase 17")
    files: dict[str, Path] = {}
    for source in sources:
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            parts = path.relative_to(source).parts
            if len(parts) < 2 or any(d in SKIPPED_DIRS or d.startswith(".") for d in parts):
                continue  # the backup tables of the machines, the MLflow queues, temporaries
            files.setdefault("/".join(parts), path)
    entries = [
        _public_entry(f"{MODELS_DIR}/{name}", path, pub.repository)
        for name, path in sorted(files.items())
    ]
    final = load_final_config(root / pub.models["configuracion"], root)
    configs = {
        root / pub.models["configuracion"],
        final.gnn_config,
        final.baseline_config,
        root / pub.models["evaluacion_final"],
        final_eval.explainability.tuning_config,
        *(root / p for p in pub.models["configuraciones_comunes"]),
    }
    for path in sorted(configs):
        entries.append(
            _public_entry(Path(path).relative_to(root).as_posix(), Path(path), pub.repository)
        )
    entries.append(_public_entry("results/final/modelos.json", evaluated_file, pub.repository))
    entries.append(Entry(MLFLOW_FILE, content=runs_csv))
    return entries


def _public_entry(name: str, path: Path, repository: str) -> Entry:
    """A text file through the privacy rewrite (JSON keeps its structure); others as they are."""
    if path.suffix == ".json":
        value = clean(json.loads(path.read_text(encoding="utf-8")), repository)
        return Entry(name, content=_json_bytes(value))
    if path.suffix in TEXT_SUFFIXES:
        return Entry(
            name, content=clean_text(path.read_text(encoding="utf-8"), repository).encode("utf-8")
        )
    return Entry(name, source=path)


def models_readme(pub: PublicationConfig, version: dict[str, Any], runs: int) -> str:
    authors = "; ".join(f"{a.family}, {a.given}" for a in pub.authors)
    model_rows = [
        (
            f"{MODELS_DIR}/gnn/<protocol>/s<seed>/",
            "The GNN of every protocol and seed: weights (`modelo.pt`), `modelo.json`, "
            "architecture, configuration, training result and machine alias",
        ),
        (
            f"{MODELS_DIR}/linea_base/<protocol>/<rung>/",
            "The baseline finalists (`s<seed>.joblib`) and their `modelo.json`",
        ),
        ("configs/", "The configurations that produced them"),
        ("results/final/modelos.json", "SHA-256 of every weight file of the final evaluation"),
        (
            MLFLOW_FILE,
            f"Summary of the {runs} MLflow runs of the project (tags, parameters and metrics; "
            "without user names, local paths or artefact locations)",
        ),
        (CHECKSUMS_FILE, "SHA-256 of every file"),
    ]
    return f"""# QTagger final models

Final models of the project ({pub.repository}), trained on dataset `{version["nombre"]}`
(fingerprint `{version["huella"]}`). Authors: {authors.rstrip(".")}.
Licence: {pub.models["licencia"]} (see `LICENSE`).

{_table(model_rows)}

Extract the archive in the root of the repository
(`{EXTRACT.format(archive="qtagger-modelos-finales.tar.gz")}`): the models land where
`qcclass evaluar-final`, `puesta-a-punto` and `exportar-demo` read them.
"""


def build_models_package(
    config: DatasetConfig, pub: PublicationConfig, uri: str
) -> tuple[Path, list[tuple[str, int]]]:
    """Write the models archive; ``uri`` is the MLflow tracking server (read only)."""
    version = json.loads(config.rutas.version.read_text(encoding="utf-8"))
    runs, experiments = mlflow_runs(uri)
    from qcclass.entrenamiento.modelos_finales import load_final_config, output_root

    root = config.rutas.raiz
    final = load_final_config(root / pub.models["configuracion"], root)
    evaluated = json.loads(
        (config.rutas.resultados / "final" / "modelos.json").read_text(encoding="utf-8")
    )
    cache = pub.output / MODELS_CACHE
    fetched = fetch_missing_models(
        output_root(config, False), evaluated, cache, final.mlflow_experiment
    )
    if fetched:
        logger.info("%d final models read from their MLflow copies", len(fetched))
    table = public_runs(runs, experiments, config.rutas.raiz.name)
    runs_csv = table.to_csv(index=False).encode("utf-8")
    entries = models_entries(config, pub, runs_csv, cache)
    license_text = (config.rutas.raiz / "LICENSE").read_text(encoding="utf-8")
    entries += [
        Entry("README.md", content=models_readme(pub, version, len(table)).encode("utf-8")),
        Entry("LICENSE", content=license_text.encode("utf-8")),
    ]
    name = "qtagger-modelos-finales"
    path = pub.output / f"{name}.tar.gz"
    mtime = int(pd.Timestamp(version["creado"]).timestamp())
    return path, write_archive(path, name, entries, mtime)


def grouped_listing(listing: list[tuple[str, int]], depth: int = 2) -> list[tuple[str, int, int]]:
    """``(prefix, files, bytes)`` with the members grouped by their first ``depth`` folders."""
    groups: dict[str, list[int]] = {}
    for name, size in listing:
        parts = name.split("/")
        key = "/".join(parts[:depth]) + "/" if len(parts) > depth else name
        groups.setdefault(key, []).append(size)
    return [(k, len(v), sum(v)) for k, v in sorted(groups.items())]
