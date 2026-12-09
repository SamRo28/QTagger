"""Settings of the phase 17 (``configs/experimentos/evaluacion_final.yaml``).

Every value is fixed by the pre-registration (``docs/PLAN_ANALISIS.md``, tag
``preregistro-v1.1``); the file only writes them down so that no number lives in the code.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qcclass.config import ConfigError, load_experiment_config

REQUIRED = (
    "nombre",
    "experimento_mlflow",
    "etiqueta_preregistro",
    "modelos_finales",
    "bootstrap",
    "principales",
    "secundarias",
    "clases_angulos",
    "exploratorias",
    "sin_cabeza_familia",
    "desconocidos",
    "explicabilidad",
)
ROW_FILTERS = ("todas", "mapped")  # S-b: only the rows of level ``mapped``


@dataclass(frozen=True)
class Comparison:
    """One comparison ``modelo - rival`` on the test of ``protocolo`` (sec. 2)."""

    id: str
    model: str
    rival: str
    protocol: str
    rows: str = "todas"
    classes: str | None = None  # "clases_angulos": the F1 of S-c


@dataclass(frozen=True)
class BootstrapSettings:
    resamples: int
    level: float
    equivalence_level: float
    margin: float
    alpha: float


@dataclass(frozen=True)
class UnknownSettings:
    protocol: str
    threshold_tolerance: float
    expected_unknowns: int
    expected_families: dict[str, str]
    without_family: tuple[str, ...]
    hdbscan: dict[str, Any]


@dataclass(frozen=True)
class ExplainabilitySettings:
    protocol: str
    tuning_config: Path


@dataclass(frozen=True)
class FinalEvaluationConfig:
    name: str
    mlflow_experiment: str
    tag: str
    final_models: Path
    bootstrap: BootstrapSettings
    main: tuple[Comparison, ...]
    secondary: tuple[Comparison, ...]
    angle_classes: Path
    exploratory: tuple[Comparison, ...]
    without_family_head: tuple[str, ...]
    unknowns: UnknownSettings
    explainability: ExplainabilitySettings


def _comparisons(values: dict, ctx: str) -> tuple[Comparison, ...]:
    result = []
    for key, value in dict(values).items():
        value = dict(value)
        rows = str(value.get("filas", "todas"))
        if rows not in ROW_FILTERS:
            raise ValueError(f"{ctx}.{key}.filas must be one of {ROW_FILTERS}")
        result.append(
            Comparison(
                id=str(key),
                model=str(value["modelo"]),
                rival=str(value["rival"]),
                protocol=str(value["protocolo"]),
                rows=rows,
                classes=str(value["clases"]) if value.get("clases") else None,
            )
        )
    return tuple(result)


def load_final_evaluation_config(path: Path | str, root: Path) -> FinalEvaluationConfig:
    """Load the phase 17 configuration; relative paths are relative to ``root``.

    Raises:
        ConfigError: if a key is missing or a value is invalid.
    """
    data = load_experiment_config(path, REQUIRED)
    try:
        boot, unknown, explain = (
            dict(data["bootstrap"]),
            dict(data["desconocidos"]),
            dict(data["explicabilidad"]),
        )
        settings = FinalEvaluationConfig(
            name=str(data["nombre"]),
            mlflow_experiment=str(data["experimento_mlflow"]),
            tag=str(data["etiqueta_preregistro"]),
            final_models=Path(root) / str(data["modelos_finales"]),
            bootstrap=BootstrapSettings(
                resamples=int(boot["remuestreos"]),
                level=float(boot["nivel"]),
                equivalence_level=float(boot["nivel_equivalencia"]),
                margin=float(boot["margen_equivalencia"]),
                alpha=float(boot["alfa"]),
            ),
            main=_comparisons(data["principales"], "principales"),
            secondary=_comparisons(data["secundarias"], "secundarias"),
            angle_classes=Path(root) / str(data["clases_angulos"]),
            exploratory=_comparisons(data["exploratorias"], "exploratorias"),
            without_family_head=tuple(str(p) for p in data["sin_cabeza_familia"]),
            unknowns=UnknownSettings(
                protocol=str(unknown["protocolo"]),
                threshold_tolerance=float(unknown["tolerancia_umbral"]),
                expected_unknowns=int(unknown["desconocidos_esperados"]),
                expected_families={
                    str(k): str(v) for k, v in dict(unknown["familia_esperada"]).items()
                },
                without_family=tuple(str(v) for v in unknown["sin_familia"]),
                hdbscan=dict(unknown["hdbscan"]),
            ),
            explainability=ExplainabilitySettings(
                protocol=str(explain["protocolo"]),
                tuning_config=Path(root) / str(explain["configuracion"]),
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    ids = [c.id for c in (*settings.main, *settings.secondary, *settings.exploratory)]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: repeated comparison ids")
    return settings
