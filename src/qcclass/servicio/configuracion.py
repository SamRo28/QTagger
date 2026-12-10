"""Settings of the live service (``configs/servicio.yaml``)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from qcclass.config import ConfigError


@dataclass(frozen=True)
class ServiceSettings:
    """Everything ``qcclass servir`` is configured with."""

    root: Path
    dataset_config: Path
    splits_config: Path
    demo_config: Path
    state_file: Path
    host: str
    port: int
    cors_origins: tuple[str, ...]
    max_bytes: int
    max_qubits: int | None  # None: the largest seen in train
    max_gates: int | None
    max_drawing_instructions: int
    timeout_seconds: float
    workers: int
    queue_size: int
    queue_wait_seconds: float
    torch_threads: int


def _positive(value: Any, name: str, kind: type = int) -> Any:
    try:
        number = kind(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"servicio: {name} must be a number, got {value!r}") from exc
    if number <= 0:
        raise ConfigError(f"servicio: {name} must be positive, got {value!r}")
    return number


def _optional(value: Any, name: str) -> int | None:
    return None if value is None else _positive(value, name)


def load_service_settings(path: Path | str, root: Path) -> ServiceSettings:
    """Read the service settings; relative paths are relative to ``root``.

    Raises:
        ConfigError: on a missing or invalid key.
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        network, limits = data["red"], data["limites"]
        origins = tuple(str(o) for o in network["cors"])
        if "*" in origins:
            raise ConfigError("servicio: cors must list the allowed origins, not '*'")
        return ServiceSettings(
            root=Path(root),
            dataset_config=Path(root) / str(data["datos"]),
            splits_config=Path(root) / str(data["particiones"]),
            demo_config=Path(root) / str(data["demo"]),
            state_file=Path(root) / str(data["estado"]),
            host=str(network["host"]),
            port=_positive(network["puerto"], "red.puerto"),
            cors_origins=origins,
            max_bytes=_positive(limits["bytes_archivo"], "limites.bytes_archivo"),
            max_qubits=_optional(limits.get("cubits"), "limites.cubits"),
            max_gates=_optional(limits.get("puertas"), "limites.puertas"),
            max_drawing_instructions=int(limits["dibujo_instrucciones"]),
            timeout_seconds=_positive(limits["tiempo_segundos"], "limites.tiempo_segundos", float),
            workers=_positive(limits["peticiones_simultaneas"], "limites.peticiones_simultaneas"),
            queue_size=int(limits["cola_maxima"]),
            queue_wait_seconds=_positive(
                limits["espera_cola_segundos"], "limites.espera_cola_segundos", float
            ),
            torch_threads=_positive(limits["hilos_torch"], "limites.hilos_torch"),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ConfigError(f"servicio: missing or invalid key {exc}") from exc
