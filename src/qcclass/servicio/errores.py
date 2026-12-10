"""Errors of the live API: a stable code, an English message and an HTTP status."""

from dataclasses import dataclass


class ServiceError(Exception):
    """An error the client can act on (a bad file, a limit, a busy server)."""

    def __init__(self, code: str, message: str, status: int) -> None:
        super().__init__(code, message, status)
        self.code = code
        self.message = message
        self.status = status

    def to_payload(self) -> dict[str, dict[str, str]]:
        """The JSON body of the error response."""
        return {"error": {"code": self.code, "message": self.message}}


@dataclass(frozen=True)
class ErrorKind:
    """Code and status of one kind of error (the table of the API)."""

    code: str
    status: int


EMPTY_FILE = ErrorKind("empty_file", 400)
BAD_REQUEST = ErrorKind("bad_request", 400)
UNSUPPORTED_MEDIA = ErrorKind("unsupported_media_type", 415)
FILE_TOO_LARGE = ErrorKind("file_too_large", 413)
INVALID_QASM = ErrorKind("invalid_qasm", 422)
INCLUDE_NOT_ALLOWED = ErrorKind("include_not_allowed", 422)
UNSUPPORTED_OPERATIONS = ErrorKind("unsupported_operations", 422)
NO_GATES = ErrorKind("no_gates", 422)
CIRCUIT_TOO_LARGE = ErrorKind("circuit_too_large", 422)
TIMEOUT = ErrorKind("timeout", 504)
BUSY = ErrorKind("busy", 503)
NOT_READY = ErrorKind("not_ready", 503)
INTERNAL = ErrorKind("internal_error", 500)


def error(kind: ErrorKind, message: str) -> ServiceError:
    """A :class:`ServiceError` of ``kind`` with ``message``."""
    return ServiceError(kind.code, message, kind.status)
