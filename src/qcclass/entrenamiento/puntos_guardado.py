"""Checkpoints at every epoch and resumption after an interruption.

A checkpoint is ``<directory>/epoca_<NNNN>.pt``: a dictionary with the epoch, the states the
caller passes (model, optimiser, scheduler, gradient scaler, sampler epoch...) and the state
of every random generator. Files are written atomically and durably: temporary file, flushed
and ``fsync``-ed, renamed, then the directory ``fsync``-ed, so neither a process cut nor the
virtual machine dying (WSL, 2026-11-27: the page cache held the last two checkpoints, which
were left empty) leaves a corrupt latest checkpoint. Only the last ``keep`` are kept. Loading
uses ``weights_only=True``; an unreadable checkpoint (written before this change) is renamed
``*.corrupto`` and the previous one is tried, so the run resumes from the last good epoch (or
from the start).
"""

import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any

import torch

from qcclass.entrenamiento.reproducibilidad import restore_rng_state, rng_state

logger = logging.getLogger(__name__)

PATTERN = re.compile(r"^epoca_(\d{4,})\.pt$")
CORRUPT_SUFFIX = ".corrupto"
UNREADABLE = (EOFError, RuntimeError, pickle.UnpicklingError, ValueError, KeyError)


def _fsync_directory(directory: Path) -> None:
    """Make a rename in ``directory`` durable (no-op where directories cannot be opened)."""
    try:
        handle = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


class CheckpointManager:
    """Save, list and load the checkpoints of one training run."""

    def __init__(self, directory: Path, *, keep: int = 2) -> None:
        if keep < 1:
            raise ValueError("keep at least one checkpoint")
        self.directory = Path(directory)
        self.keep = keep

    def path(self, epoch: int) -> Path:
        """``epoca_<NNNN>.pt``."""
        return self.directory / f"epoca_{epoch:04d}.pt"

    def epochs(self) -> list[int]:
        """Saved epochs, in increasing order."""
        if not self.directory.is_dir():
            return []
        found = (PATTERN.match(p.name) for p in self.directory.iterdir())
        return sorted(int(m.group(1)) for m in found if m)

    def save(self, epoch: int, states: dict[str, Any]) -> Path:
        """Save the states after ``epoch`` (plus the generator states) and prune old ones."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(epoch)
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("wb") as handle:
            torch.save({"epoca": epoch, "estados": states, "rng": rng_state()}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        _fsync_directory(self.directory)
        for old in self.epochs()[: -self.keep]:
            self.path(old).unlink(missing_ok=True)
        return path

    def load_latest(
        self, map_location: str | torch.device = "cpu", *, restore_rng: bool = True
    ) -> tuple[int, dict[str, Any]] | None:
        """(epoch, states) of the latest checkpoint, or ``None``; restores the generators."""
        content = None
        for epoch in reversed(self.epochs()):
            path = self.path(epoch)
            try:
                content = torch.load(path, map_location=map_location, weights_only=True)
                break
            except UNREADABLE as error:
                aside = path.with_name(path.name + CORRUPT_SUFFIX)
                path.replace(aside)
                logger.warning(
                    "unreadable checkpoint %s (%r): moved to %s", path, error, aside.name
                )
        if content is None:
            return None
        if restore_rng:
            restore_rng_state(content["rng"])
        logger.info("resuming from epoch %d (%s)", content["epoca"], self.directory)
        return content["epoca"], content["estados"]
