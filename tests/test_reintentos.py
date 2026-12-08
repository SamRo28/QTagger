"""Tests of the server retries: backoff, transient errors, Optuna storage wrapper, requeued
trials, buffered reports and the MLflow run with a local queue."""

import json
from pathlib import Path

import optuna
import pytest

from qcclass.seguimiento.entorno import ServerConnectionError
from qcclass.seguimiento.optuna_cliente import (
    MACHINE_ATTR,
    REQUEUED_ATTR,
    BufferedReports,
    fail_stale_trials,
)
from qcclass.seguimiento.reintentos import Backoff, RetryingStorage, is_transient, retry

QUICK = Backoff(inicial=0.01, maxima=0.02, total=0.1)


class FakeRpcError(Exception):
    """Mimics ``grpc.RpcError`` with a status code."""

    def __init__(self, name: str) -> None:
        super().__init__(f"status {name}")
        self.name = name

    def code(self):  # noqa: ANN201
        return type("Code", (), {"name": self.name})()


def test_backoff_doubles_and_stays_within_the_total() -> None:
    delays = list(Backoff(inicial=1, maxima=60, total=600).delays())
    assert delays[:7] == [1, 2, 4, 8, 16, 32, 60]
    assert sum(delays) == pytest.approx(600)
    assert list(Backoff(inicial=1, maxima=4, total=10).delays()) == [1, 2, 4, 3]


def test_backoff_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QCCLASS_REINTENTO_TOTAL", "30")
    assert Backoff.from_env().total == 30
    monkeypatch.setenv("QCCLASS_REINTENTO_TOTAL", "mucho")
    with pytest.raises(ServerConnectionError):
        Backoff.from_env()


def test_transient_errors() -> None:
    assert is_transient(FakeRpcError("UNAVAILABLE"))
    assert not is_transient(FakeRpcError("NOT_FOUND"))
    assert is_transient(ConnectionRefusedError())
    assert is_transient(ServerConnectionError("down"))
    wrapped = RuntimeError("API request failed")
    wrapped.__cause__ = ConnectionError("Max retries exceeded")
    assert is_transient(wrapped)
    assert not is_transient(ValueError("bad value"))
    assert not is_transient(KeyError("trial"))


def test_retry_until_success_and_give_up() -> None:
    calls, waits = [], []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("refused")
        return "ok"

    assert retry(flaky, what="t", backoff=QUICK, sleep=waits.append) == "ok"
    assert waits == [0.01, 0.02]

    def down() -> None:
        raise ConnectionError("refused")

    waits.clear()
    with pytest.raises(ConnectionError):
        retry(down, what="t", backoff=QUICK, sleep=waits.append)
    assert sum(waits) == pytest.approx(0.1)

    def broken() -> None:
        raise ValueError("bug")

    waits.clear()
    with pytest.raises(ValueError):
        retry(broken, what="t", backoff=QUICK, sleep=waits.append)
    assert waits == []


class FlakyStorage(optuna.storages.InMemoryStorage):
    """In-memory storage whose writes fail while ``down`` is set."""

    down = False

    def set_trial_intermediate_value(self, *args, **kwargs):  # noqa: ANN201
        if self.down:
            raise FakeRpcError("UNAVAILABLE")
        return super().set_trial_intermediate_value(*args, **kwargs)

    def get_all_trials(self, *args, **kwargs):  # noqa: ANN201
        if self.down:
            raise FakeRpcError("UNAVAILABLE")
        return super().get_all_trials(*args, **kwargs)


def test_retrying_storage_is_a_storage_and_retries() -> None:
    inner = FlakyStorage()
    storage = RetryingStorage(inner, QUICK)
    assert isinstance(storage, optuna.storages.BaseStorage)
    study = optuna.create_study(study_name="s", storage=storage)
    trial = study.ask()
    inner.down = True
    with pytest.raises(FakeRpcError), storage.single_attempt():
        trial.report(1.0, 0)
    with pytest.raises(FakeRpcError):  # retried until the budget is spent
        trial.report(1.0, 0)
    inner.down = False
    trial.report(1.0, 0)
    study.tell(trial, 1.0)
    assert study.trials[0].intermediate_values == {0: 1.0}


def test_buffered_reports_never_block_and_send_later() -> None:
    inner = FlakyStorage()
    storage = RetryingStorage(inner, QUICK)
    study = optuna.create_study(study_name="s", storage=storage)
    trial = study.ask()
    reports = BufferedReports(trial, storage)
    inner.down = True
    assert reports.report(0.5, 1) is False and reports.report(0.6, 2) is False
    assert reports.should_prune() is False and len(reports.queued) == 2
    inner.down = False
    assert reports.report(0.7, 3) is True and not reports.queued
    study.tell(trial, 0.7)
    assert study.trials[0].intermediate_values == {1: 0.5, 2: 0.6, 3: 0.7}


def test_stale_trials_are_requeued_with_their_hyperparameters() -> None:
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(study_name="s", storage=storage)
    trial = study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    trial.set_user_attr(MACHINE_ATTR, "rtx3050")
    params = dict(trial.params)
    assert fail_stale_trials(study, storage, "rtx3050", requeue=True) == [0]
    again = study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    assert again.params == params and again.user_attrs[REQUEUED_ATTR] == 0
    again.set_user_attr(MACHINE_ATTR, "rtx3050")
    for _ in range(3):  # requeued at most 3 times in a row
        fail_stale_trials(study, storage, "rtx3050", requeue=True, max_requeues=3)
        nxt = study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
        nxt.set_user_attr(MACHINE_ATTR, "rtx3050")
    waiting = [t for t in study.get_trials() if t.state == optuna.trial.TrialState.WAITING]
    assert not waiting
    states = [t.state.name for t in study.get_trials()]
    assert states.count("FAIL") == 4


# --------------------------------------------------------------------------------------------
# MLflow run with a local queue
# --------------------------------------------------------------------------------------------


def test_resilient_run_queues_while_down_and_resumes(fake_mlflow, tmp_path: Path) -> None:
    from qcclass.seguimiento.registro import PENDING_FILE, ResilientRun

    log, state = fake_mlflow
    run = ResilientRun(
        experiment="e", run_name="r", tags={"equipo": "x"}, spool=tmp_path, backoff=QUICK
    )
    run.log_params({"a": 1})
    state["down"] = True
    run.log_metrics({"perdida": 1.0}, step=1)
    assert run.flush(block=False) is False and run.run_id is None
    assert len(json.loads((tmp_path / PENDING_FILE).read_text())) == 3
    # the process stops; a new one with the same spool continues
    again = ResilientRun(
        experiment="e", run_name="r", tags={"equipo": "x"}, spool=tmp_path, backoff=QUICK
    )
    assert again.pending == 3
    state["down"] = False
    again.log_dict({"k": 1}, "configuracion.json")
    assert again.flush(block=False) is True and again.run_id == "abc"
    assert log[0] == ("create", "r", {"mlflow.runName": "r", "equipo": "x"})
    assert ("artifact", "configuracion.json") in log
    state["down"] = True
    again.log_metrics({"perdida": 0.5}, step=2)
    with pytest.raises(ServerConnectionError, match="still unreachable"):
        again.finish()
    state["down"] = False
    ResilientRun(experiment="e", run_name="r", tags={}, spool=tmp_path, backoff=QUICK).flush(
        block=True
    )
    assert log[-1] == ("end", "FINISHED")


def test_retry_counts_the_time_inside_the_calls() -> None:
    """The total is wall-clock time: slow failing calls use it up too (3-12 of phase 13)."""
    now = [0.0]
    waits = []

    def slow_down() -> None:
        now[0] += 60.0  # every call spends a whole HTTP timeout
        raise ConnectionError("timed out")

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    backoff = Backoff(inicial=1, maxima=60, total=600)
    with pytest.raises(ConnectionError):
        retry(slow_down, what="t", backoff=backoff, sleep=sleep, clock=lambda: now[0])
    assert now[0] <= 600 + 60  # at most one call beyond the total, never about an hour
    assert len(waits) < 10


def test_queue_writes_are_fsynced(fake_mlflow, tmp_path: Path, monkeypatch) -> None:
    from qcclass import circuitos
    from qcclass.seguimiento.registro import ResilientRun

    synced = []
    real = circuitos.os.fsync
    monkeypatch.setattr(circuitos.os, "fsync", lambda fd: synced.append(fd) or real(fd))
    run = ResilientRun(experiment="e", run_name="r", tags={}, spool=tmp_path, backoff=QUICK)
    before = len(synced)
    run.log_metrics({"perdida": 1.0}, step=1)
    assert len(synced) >= before + 2  # the file and its directory


def test_close_keeps_the_queue_and_send_pending_sends_it(fake_mlflow, tmp_path: Path, caplog):
    """A run that starts and ends with the server down never raises; its queue is sent
    later by enviar-pendientes, to the same run."""
    from qcclass.seguimiento.registro import (
        PENDING_FILE,
        ResilientRun,
        pending_spools,
        send_pending,
    )

    log, state = fake_mlflow
    state["down"] = True
    spool = tmp_path / "gnn" / "abierto" / "s100" / "mlflow"
    run = ResilientRun(experiment="e", run_name="r", tags={"a": "1"}, spool=spool, backoff=QUICK)
    assert run.fresh
    run.log_params({"x": 1})
    assert run.flush(block=False) is False
    assert "MLflow sin responder desde" in caplog.text
    run.log_metrics({"perdida": 1.0}, step=1)
    assert run.close("FINISHED", deadline=0.05) is False  # no exception
    assert len(json.loads((spool / PENDING_FILE).read_text())) == 4
    again = ResilientRun(experiment="e", run_name="r", tags={"a": "1"}, spool=spool)
    assert not again.fresh  # a relaunch does not log its parameters again
    assert [s.operations for s in pending_spools(tmp_path)] == [4]
    assert send_pending(tmp_path, backoff=QUICK, deadline=0.05)[0][1] is False
    state["down"] = False
    assert send_pending(tmp_path, block=False)[0][1] is True
    assert log[0] == ("create", "r", {"mlflow.runName": "r", "a": "1"})
    assert log[-1] == ("end", "FINISHED")
    assert list(pending_spools(tmp_path)) == []


def test_old_queues_without_experiment_are_reported(fake_mlflow, tmp_path: Path) -> None:
    from qcclass.seguimiento.registro import PENDING_FILE, send_pending

    (tmp_path / "viejo").mkdir()
    (tmp_path / "viejo" / PENDING_FILE).write_text('[{"op": "tags", "values": {}}]')
    assert send_pending(tmp_path, backoff=QUICK, deadline=0.05)[0][1] is False


def test_quick_flush_waits_a_minute_between_attempts_while_down(
    fake_mlflow, tmp_path: Path, monkeypatch
) -> None:
    """With the server down, the quick flush after every epoch asks it at most once a
    minute (each attempt may wait QUICK_CHECK_TIMEOUT seconds); a blocking flush always
    tries, and once the server answers every quick flush sends again."""
    from qcclass.seguimiento import mlflow_cliente
    from qcclass.seguimiento.registro import QUICK_RETRY_INTERVAL, ResilientRun

    log, state = fake_mlflow
    checks = []
    original = mlflow_cliente.check_mlflow

    def counted(uri, timeout=5):  # noqa: ANN001, ANN202
        checks.append(timeout)
        return original(uri, timeout)

    monkeypatch.setattr(mlflow_cliente, "check_mlflow", counted)
    now = [0.0]
    run = ResilientRun(
        experiment="e", run_name="r", tags={}, spool=tmp_path, backoff=QUICK, clock=lambda: now[0]
    )
    state["down"] = True
    for epoch in range(1, 6):  # five epochs of 13 s
        run.log_metrics({"perdida": 1.0}, step=epoch)
        assert run.flush(block=False) is False
        now[0] += 13
    assert len(checks) == 1 and run.pending == 6
    now[0] = QUICK_RETRY_INTERVAL + 0.1
    assert run.flush(block=False) is False and len(checks) == 2
    state["down"] = False
    assert run.flush(block=False) is False and len(checks) == 2  # still within the minute
    assert run.flush(block=True) is True and run.pending == 0  # a blocking flush tries
    run.log_metrics({"perdida": 0.5}, step=6)
    assert run.flush(block=False) is True and len(checks) == 3
    assert log[-1] == ("batch", 1, 0, 0)


def test_cli_enables_faulthandler(monkeypatch) -> None:
    import faulthandler
    import sys

    from qcclass import cli

    calls = []
    monkeypatch.setattr(faulthandler, "enable", lambda **kw: calls.append(kw))
    cli._enable_faulthandler()
    assert calls == [{"file": sys.stderr, "all_threads": True}]
