"""The FastAPI application of the live service.

* ``POST /v1/analyze``: the body is the OpenQASM 2 or 3 file (any content type but multipart);
  the answer is the JSON of ``circuito.schema.json`` (:class:`qcclass.demo.esquema.CircuitExport`)
  with ``provenance`` ``live``.
* ``GET /v1/health``: status, versions, models and limits.

Errors have one shape, ``{"error": {"code": ..., "message": ...}}``, with an HTTP status
(:mod:`qcclass.servicio.errores`). Nothing of an uploaded file is stored or logged. CORS is
limited to the configured origins.
"""

import logging
import time
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from qcclass.demo import esquema as s
from qcclass.servicio import errores as e
from qcclass.servicio.configuracion import ServiceSettings

logger = logging.getLogger(__name__)

API_VERSION = "v1"


async def read_body(request: Request, limit: int) -> bytes:
    """The request body, refusing it as soon as it is known to exceed ``limit`` bytes.

    Raises:
        ServiceError: ``file_too_large``.
    """
    too_large = e.error(e.FILE_TOO_LARGE, f"The file is larger than {limit} bytes.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise too_large
        chunks.append(chunk)
    return b"".join(chunks)


def _error_response(error: e.ServiceError) -> JSONResponse:
    return JSONResponse(error.to_payload(), status_code=error.status)


def create_app(settings: ServiceSettings, pool: Any, meta: dict[str, Any]) -> FastAPI:
    """The application. ``pool`` has ``start``, ``close``, ``analyze`` and ``status``
    (:class:`~qcclass.servicio.trabajadores.WorkerPool`); ``meta`` describes the service for
    ``/v1/health`` (``limits``, ``dataset``, ``commit``, ``code_dirty``)."""

    async def lifespan(_: FastAPI) -> Any:
        await pool.start()
        yield
        await pool.close()

    app = FastAPI(
        title="QTagger live inference", version=s.SCHEMA_VERSION, lifespan=lifespan, docs_url=None
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        max_age=600,
    )

    @app.exception_handler(e.ServiceError)
    async def service_error(_: Request, error: e.ServiceError) -> JSONResponse:
        logger.info("refused: %s", error.code)
        return _error_response(error)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, error: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "bad_request")
        return JSONResponse(
            {"error": {"code": code, "message": str(error.detail)}}, status_code=error.status_code
        )

    @app.exception_handler(Exception)
    async def unexpected(_: Request, error: Exception) -> JSONResponse:
        logger.error("unexpected failure: %s", type(error).__name__)  # never the content
        return _error_response(e.error(e.INTERNAL, "Internal server error."))

    @app.get(f"/{API_VERSION}/health")
    async def health() -> JSONResponse:
        workers = pool.status()
        body = {
            "status": "ok" if workers["ready"] else "starting",
            "schema_version": s.SCHEMA_VERSION,
            "api_version": API_VERSION,
            "commit": meta["commit"],
            "code_dirty": meta["code_dirty"],
            "dataset": meta["dataset"],
            "models": pool.info,
            "limits": meta["limits"],
            "workers": workers,
        }
        return JSONResponse(body, status_code=200 if workers["ready"] else 503)

    @app.post(f"/{API_VERSION}/analyze")
    async def analyze(request: Request) -> Response:
        started = time.perf_counter()
        if request.headers.get("content-type", "").lower().startswith("multipart/"):
            raise e.error(
                e.UNSUPPORTED_MEDIA,
                "Send the .qasm file as the request body (not as multipart/form-data).",
            )
        data = await read_body(request, settings.max_bytes)
        if not data.strip():
            raise e.error(e.EMPTY_FILE, "The file is empty.")
        result = await pool.analyze(data)
        logger.info("answered in %.0f ms", (time.perf_counter() - started) * 1000)
        return Response(
            result, media_type="application/json", headers={"Cache-Control": "no-store"}
        )

    return app
