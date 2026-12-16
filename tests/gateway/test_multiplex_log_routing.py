"""Multiplex gateway log routing (#82936, salvage of #84954).

``setup_logging(mode="gateway")`` binds agent.log/errors.log/gateway.log to
the launch home. Under ``multiplex_profiles`` every secondary profile's
records — emitted inside ``_profile_runtime_scope`` — used to fan out into
the DEFAULT profile's files. The gateway now enables the #99440 profile
routers at startup so each record lands in its owner's ``logs/``.
"""

import contextlib
import logging
import os
import sys
import types
from pathlib import Path

import pytest

import hermes_logging
from gateway import run


@pytest.fixture
def clean_logging():
    hermes_logging._reset_queued_handlers()
    hermes_logging._logging_initialized = False
    yield
    hermes_logging._reset_queued_handlers()
    hermes_logging._logging_initialized = False


def _emit_under(home: Path, name: str, level: int, msg: str) -> None:
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(home)
    try:
        logging.getLogger(name).log(level, msg)
    finally:
        reset_hermes_home_override(token)


def _contains(home: Path, filename: str, needle: str) -> bool:
    path = home / "logs" / filename
    return path.exists() and needle in path.read_text()


def test_multiplex_gateway_routes_profile_records_to_their_own_logs(
    tmp_path, monkeypatch, clean_logging
):
    default_home = tmp_path / "default"
    beta_home = tmp_path / "default" / "profiles" / "beta"
    beta_home.mkdir(parents=True)
    homes = [("default", default_home), ("beta", beta_home)]
    monkeypatch.setattr(run, "_multiplex_profile_homes", lambda _cfg: homes)

    hermes_logging.setup_logging(hermes_home=default_home, mode="gateway")

    # Single-profile gateway: wiring is inert and handlers stay static.
    assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=False)) is False
    assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=True)) is True
    assert hermes_logging._queue_listener is not None
    assert hermes_logging._queue_listener._thread is not None and hermes_logging._queue_listener._thread.is_alive()

    _emit_under(beta_home, "gateway.run", logging.WARNING, "BETA-GATEWAY-WARN")
    _emit_under(default_home, "gateway.run", logging.INFO, "DEFAULT-GATEWAY-INFO")
    hermes_logging.flush_log_queue()

    for filename in ("agent.log", "errors.log", "gateway.log"):
        assert _contains(beta_home, filename, "BETA-GATEWAY-WARN"), filename
        assert not _contains(default_home, filename, "BETA-GATEWAY-WARN"), filename
    assert _contains(default_home, "gateway.log", "DEFAULT-GATEWAY-INFO")
    assert not _contains(beta_home, "gateway.log", "DEFAULT-GATEWAY-INFO")


def test_router_constructor_failure_keeps_gateway_file_sink(
    tmp_path, monkeypatch, clean_logging, capsys
):
    """A half-built routing swap must not retire the launch-profile file sink (#141958)."""
    default_home = tmp_path / "default"
    beta_home = tmp_path / "default" / "profiles" / "beta"
    beta_home.mkdir(parents=True)
    homes = [("default", default_home), ("beta", beta_home)]
    monkeypatch.setattr(run, "_multiplex_profile_homes", lambda _cfg: homes)
    hermes_logging.setup_logging(hermes_home=default_home, mode="gateway")
    original_handlers = list(hermes_logging._queued_file_handlers)

    real_router = hermes_logging._ProfileRoutingFileHandler
    constructed = []

    class FailSecondRouter(real_router):
        def __init__(self, existing, profile_homes):
            constructed.append(existing)
            if len(constructed) == 2:
                raise RuntimeError("second router construction failed")
            super().__init__(existing, profile_homes)

    monkeypatch.setattr(hermes_logging, "_ProfileRoutingFileHandler", FailSecondRouter)

    assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=True)) is False
    assert len(constructed) == 2
    assert list(hermes_logging._queued_file_handlers) == original_handlers
    listener = hermes_logging._queue_listener
    assert listener is not None
    assert listener._thread is not None and listener._thread.is_alive()

    logging.getLogger("gateway.run").warning("POST-CONSTRUCTOR-FAILURE")
    hermes_logging.flush_log_queue()
    for filename in ("agent.log", "errors.log", "gateway.log"):
        assert _contains(default_home, filename, "POST-CONSTRUCTOR-FAILURE"), filename
    assert "per-profile log routing" in capsys.readouterr().err


def test_listener_restart_failure_restores_launch_profile_sink(
    tmp_path, monkeypatch, clean_logging, capsys
):
    """A failed replacement listener rolls back to the proven pre-swap sink (#141958)."""
    default_home = tmp_path / "default"
    beta_home = tmp_path / "default" / "profiles" / "beta"
    beta_home.mkdir(parents=True)
    homes = [("default", default_home), ("beta", beta_home)]
    monkeypatch.setattr(run, "_multiplex_profile_homes", lambda _cfg: homes)
    hermes_logging.setup_logging(hermes_home=default_home, mode="gateway")
    original_handlers = list(hermes_logging._queued_file_handlers)

    real_listener = hermes_logging.QueueListener
    attempts = []

    class FailFirstStartQueueListener(real_listener):
        def start(self):
            if not attempts:
                attempts.append(self)
                raise RuntimeError("replacement listener start failed")
            return super().start()

    monkeypatch.setattr(hermes_logging, "QueueListener", FailFirstStartQueueListener)

    assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=True)) is False
    assert list(hermes_logging._queued_file_handlers) == original_handlers
    listener = hermes_logging._queue_listener
    assert listener is not None
    assert listener._thread is not None and listener._thread.is_alive()

    logging.getLogger("gateway.run").warning("POST-LISTENER-FAILURE")
    hermes_logging.flush_log_queue()
    for filename in ("agent.log", "errors.log", "gateway.log"):
        assert _contains(default_home, filename, "POST-LISTENER-FAILURE"), filename
    assert "per-profile log routing" in capsys.readouterr().err


def test_profile_resolution_failure_reports_loudly_without_propagating(
    tmp_path, monkeypatch, clean_logging, capsys
):
    """Resolver/import-phase failures stay inside the loud failure boundary."""
    default_home = tmp_path / "default"
    hermes_logging.setup_logging(hermes_home=default_home, mode="gateway")

    def fail_resolution(_cfg):
        raise OSError("synthetic profiles-root failure")

    monkeypatch.setattr(run, "_multiplex_profile_homes", fail_resolution)

    assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=True)) is False
    err = capsys.readouterr().err
    assert "could not enable per-profile log routing" in err
    assert "OSError" in err
    assert "synthetic profiles-root failure" in err


def test_unwritable_stderr_does_not_turn_routing_failure_into_a_crash(monkeypatch):
    """Reporting a routing failure is best-effort: a broken stderr pipe must not abort gateway startup."""
    def fail_resolution(_cfg):
        raise OSError("synthetic profiles-root failure")

    monkeypatch.setattr(run, "_multiplex_profile_homes", fail_resolution)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    broken = open(write_fd, "w", encoding="utf-8")
    monkeypatch.setattr(sys, "stderr", broken)
    try:
        assert run._enable_multiplex_log_routing(types.SimpleNamespace(multiplex_profiles=True)) is False
    finally:
        with contextlib.suppress(OSError):
            broken.close()
