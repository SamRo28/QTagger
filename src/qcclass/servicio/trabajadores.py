"""Worker processes of the live service.

Each worker is a process with its own copy of the models (:class:`Analyzer`). A request goes to
a free worker; if the analysis does not answer within the time limit the process is killed and
replaced, which is the only way to stop Python code that is busy in a parser or in PyTorch.
At most ``peticiones_simultaneas`` requests run at once; a few more wait for a free worker and
the rest are refused (``busy``). The uploaded file travels to the worker and nowhere else: it
is not written to disk nor to the logs.
"""

import asyncio
import importlib
import logging
import multiprocessing
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

from qcclass.servicio import errores as e
from qcclass.servicio.configuracion import ServiceSettings

logger = logging.getLogger(__name__)

DEFAULT_FACTORY = "qcclass.servicio.analisis:build_analyzer"
STARTUP_SECONDS = 300.0  # loading the models and importing the libraries
KILL_GRACE_SECONDS = 3.0


def _resolve(path: str) -> Any:
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def worker_main(conn: Connection, settings: ServiceSettings, factory: str) -> None:
    """Body of a worker process: build the analyzer, say it is ready, answer requests."""
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("qcclass").setLevel(logging.INFO)
    try:
        analyzer = _resolve(factory)(settings)
        conn.send(("ready", analyzer.info))
    except BaseException as exc:
        logger.error("worker failed to start: %s", type(exc).__name__)
        conn.send(("failed", type(exc).__name__, " ".join(str(exc).split())[:300]))
        return
    while True:
        try:
            data = conn.recv_bytes()
        except (EOFError, OSError):
            return
        try:
            conn.send(("ok", analyzer.analyze(data)))
        except e.ServiceError as exc:
            conn.send(("error", exc.code, exc.message, exc.status))
        except BaseException as exc:  # a bug or a library failure: never echo the content
            logger.error("analysis failed: %s", type(exc).__name__)
            conn.send(("error", e.INTERNAL.code, "The analysis failed inside the server.", 500))


@dataclass
class _Worker:
    process: BaseProcess
    conn: Connection
    info: dict[str, Any]


class WorkerPool:
    """The workers and their queue."""

    def __init__(
        self,
        settings: ServiceSettings,
        factory: str = DEFAULT_FACTORY,
        start_method: str = "spawn",
    ) -> None:
        self.settings = settings
        self.factory = factory
        self._context = multiprocessing.get_context(start_method)
        self._idle: asyncio.Queue[_Worker] = asyncio.Queue()
        self._all: list[_Worker] = []
        self._waiting = 0
        self._tasks: set[asyncio.Task[Any]] = set()
        self._starting = settings.workers
        self.info: dict[str, Any] = {}

    # --- life cycle ---------------------------------------------------------------------------

    def _spawn(self) -> _Worker:
        """Start one worker and wait until it has loaded its models (blocking)."""
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=worker_main, args=(child, self.settings, self.factory), daemon=True
        )
        process.start()
        child.close()
        if not parent.poll(STARTUP_SECONDS):
            process.kill()
            raise RuntimeError("a worker did not start in time")
        try:
            message = parent.recv()
        except EOFError:
            process.join(KILL_GRACE_SECONDS)
            raise RuntimeError("a worker died while starting") from None
        if message[0] != "ready":
            process.join(KILL_GRACE_SECONDS)
            raise RuntimeError(f"a worker failed to start: {message[1]}: {message[2]}")
        return _Worker(process, parent, message[1])

    async def start(self) -> None:
        """Start every worker (in parallel) and wait for them to be ready."""
        started = await asyncio.gather(
            *(asyncio.to_thread(self._spawn) for _ in range(self.settings.workers))
        )
        for worker in started:
            self._all.append(worker)
            self._idle.put_nowait(worker)
        self._starting = 0
        self.info = started[0].info
        logger.info("%d workers ready", len(started))

    async def close(self) -> None:
        """Stop every worker."""
        for task in list(self._tasks):
            task.cancel()
        for worker in self._all:
            worker.process.kill()
            worker.conn.close()
        for worker in self._all:
            worker.process.join(KILL_GRACE_SECONDS)
        self._all.clear()

    def status(self) -> dict[str, int]:
        """Workers started, ready (not being replaced) and busy."""
        ready = len(self._all)
        return {
            "total": self.settings.workers,
            "ready": ready,
            "busy": ready - self._idle.qsize(),
            "waiting": self._waiting,
        }

    # --- requests -----------------------------------------------------------------------------

    async def analyze(self, data: bytes) -> bytes:
        """The JSON of ``data``, analysed by a free worker.

        Raises:
            ServiceError: ``busy``, ``not_ready``, ``timeout``, or what the analysis raised.
        """
        worker = await self._acquire()
        task = asyncio.ensure_future(self._run(worker, data))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await asyncio.shield(task)  # a client that leaves does not leak the worker

    async def _acquire(self) -> _Worker:
        if not self._all and self._starting:
            raise e.error(e.NOT_READY, "The server is still loading its models.")
        if self._idle.empty() and self._waiting >= self.settings.queue_size:
            raise e.error(e.BUSY, "The server is busy; try again in a few seconds.")
        self._waiting += 1
        try:
            return await asyncio.wait_for(self._idle.get(), self.settings.queue_wait_seconds)
        except TimeoutError:
            raise e.error(e.BUSY, "The server is busy; try again in a few seconds.") from None
        finally:
            self._waiting -= 1

    def _exchange(self, worker: _Worker, data: bytes) -> tuple[Any, ...] | None:
        """Send ``data`` and wait for the answer; ``None`` if the time limit passed (the worker
        is killed first) (blocking)."""
        try:
            worker.conn.send_bytes(data)
            if not worker.conn.poll(self.settings.timeout_seconds):
                worker.process.kill()
                worker.process.join(KILL_GRACE_SECONDS)
                return None
            return worker.conn.recv()
        except (EOFError, OSError):
            worker.process.kill()
            worker.process.join(KILL_GRACE_SECONDS)
            return ("died",)

    async def _run(self, worker: _Worker, data: bytes) -> bytes:
        started = time.perf_counter()
        message = await asyncio.to_thread(self._exchange, worker, data)
        if message is None or message[0] == "died":
            self._all.remove(worker)
            worker.conn.close()
            self._replace()
            if message is None:
                logger.warning("analysis stopped after %.0f s", time.perf_counter() - started)
                raise e.error(
                    e.TIMEOUT,
                    f"The analysis took longer than {self.settings.timeout_seconds:g} seconds "
                    "and was stopped.",
                )
            raise e.error(e.INTERNAL, "The analysis failed inside the server.")
        self._idle.put_nowait(worker)
        if message[0] == "ok":
            return message[1]
        raise e.ServiceError(message[1], message[2], message[3])

    def _replace(self) -> None:
        async def respawn() -> None:
            try:
                worker = await asyncio.to_thread(self._spawn)
            except RuntimeError as exc:
                logger.error("could not replace a worker: %s", exc)
                return
            self._all.append(worker)
            self._idle.put_nowait(worker)

        task = asyncio.ensure_future(respawn())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
