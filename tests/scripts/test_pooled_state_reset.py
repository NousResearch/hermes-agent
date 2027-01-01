"""Behavior contracts for pooled-worker cross-file state isolation."""
from __future__ import annotations

import signal
import subprocess
import sys
import textwrap
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests._fixtures import pooled_state_reset as reset
from tests._fixtures.pooled_state_reset import (
    install_importorskip_stub_guard,
    loaded_module,
    capture_initial_singletons_before_test,
    reset_test_state_after_teardown,
)


def test_importorskip_skips_when_sys_modules_only_holds_test_stub(monkeypatch):
    install_importorskip_stub_guard()
    monkeypatch.setitem(sys.modules, "_hermes_fake_sdk_for_test", MagicMock())
    monkeypatch.setitem(sys.modules, "_hermes_fake_ns_for_test", types.SimpleNamespace())

    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("_hermes_fake_sdk_for_test")
    with pytest.raises(pytest.skip.Exception):
        pytest.importorskip("_hermes_fake_ns_for_test")


def test_gateway_mock_installer_preserves_installed_but_unimported_sdk(monkeypatch):
    import importlib.util
    from tests.gateway import conftest as gw_conftest

    monkeypatch.delitem(sys.modules, "telegram", raising=False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *_a, **_kw: object() if name == "telegram" else None,
    )
    gw_conftest._ensure_telegram_mock()
    assert "telegram" not in sys.modules


def test_cross_file_teardown_resets_leaked_singletons_and_contextvars(tmp_path, monkeypatch):
    import hermes_scope
    from hermes_cli import backend_retirement, config_backend, update_receipt

    fake_item = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    same_file = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py"))
    leaked_home = str(tmp_path / "leaked-home")

    hermes_scope.push_state(home=leaked_home)
    config_backend._BOOTSTRAPPED = True
    update_receipt._FINALIZED["leaked-id"] = {"outcome": "success"}
    backend_retirement.retirement._committed = True

    # Within the same file, cross-file-only singletons stay untouched.
    reset_test_state_after_teardown(fake_item, same_file)
    assert hermes_scope.current_state().home == leaked_home
    assert backend_retirement.retirement._committed is True

    # Crossing to another file clears all leaked process singletons and contextvars.
    reset_test_state_after_teardown(fake_item, next_file)
    assert hermes_scope.current_state().home is None
    assert config_backend._BOOTSTRAPPED is False
    assert "leaked-id" not in update_receipt._FINALIZED
    assert backend_retirement.retirement._committed is False


def test_cross_file_teardown_forgets_a_previous_files_session_gateway_and_status(monkeypatch):
    """What one file's gateway turn, stopped gateway or /api/status read leaves behind must not
    answer for the next file: cleared session vars masked its env, a draining runner made its API
    server answer 503, a cached topology came from another HERMES_HOME."""
    import weakref

    from gateway import run as gateway_run
    from gateway import session_context
    from hermes_cli import web_server_gateway

    this_file = types.SimpleNamespace(path=Path("tests/gateway/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/gateway/test_b.py"))

    session_context.clear_session_vars(session_context.set_session_vars(platform="telegram"))
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    assert session_context.get_session_env("HERMES_SESSION_PLATFORM") == ""
    class _StoppedRunner:
        _draining = True

    draining = _StoppedRunner()
    monkeypatch.setattr(gateway_run, "_gateway_runner_ref", weakref.ref(draining))
    monkeypatch.setitem(web_server_gateway._TOPOLOGY_CACHE, "data", {"parked_profiles": []})

    reset_test_state_after_teardown(this_file, next_file)

    assert session_context.get_session_env("HERMES_SESSION_PLATFORM") == "api_server"
    assert session_context.session_context_engaged() is False
    assert gateway_run._gateway_runner_ref() is None
    assert web_server_gateway._TOPOLOGY_CACHE["data"] is None


def test_cross_file_teardown_restores_uvicorn_logging(monkeypatch):
    import io
    import logging

    from hermes_cli.web_server_lifecycle import _uvicorn_console_logging

    here = types.SimpleNamespace(path=Path("tests/test_first.py"))
    there = types.SimpleNamespace(path=Path("tests/test_next.py"))
    first, second = io.StringIO(), io.StringIO()
    loggers = [logging.getLogger(name) for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi")]
    before = [(list(lg.handlers), lg.level, lg.propagate, lg.disabled) for lg in loggers]
    try:
        monkeypatch.setattr(sys, "stdout", first)
        _uvicorn_console_logging()
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # uvicorn.Config(log_level="warning")
        reset_test_state_after_teardown(here, there)

        capture_initial_singletons_before_test()  # entering the second file
        monkeypatch.setattr(sys, "stdout", second)
        _uvicorn_console_logging()
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "peer", "GET", "/new-listener", "1.1", 200)
        assert "/new-listener" in second.getvalue() and not first.getvalue()
    finally:
        # The second _uvicorn_console_logging() is this test's own leak: undo it for the rest of the file.
        for lg, (handlers, level, propagate, disabled) in zip(loggers, before):
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = propagate
            lg.disabled = disabled


def test_a_file_starts_with_the_signal_handlers_the_worker_started_with():
    """Importing ``tui_gateway.entry`` ignores Ctrl-C for the rest of the process; a later file that
    waits for one then hangs until the whole batch is killed."""
    item = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py"))
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def ignore_all() -> None:
        for sig in before:
            signal.signal(sig, signal.SIG_IGN)

    try:
        reset_test_state_after_teardown(item, next_file)
        ignore_all()  # after the last teardown: collection imports a batch's files before any test runs
        capture_initial_singletons_before_test()
        assert {sig: signal.getsignal(sig) for sig in before} == before

        ignore_all()
        reset_test_state_after_teardown(next_file, next_file)
        capture_initial_singletons_before_test()
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN, "a file keeps its own handlers"
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)


def test_teardown_ends_an_update_attempt_left_past_its_commit_point():
    """An in-process ``cmd_update`` that armed its commit point must not make the next test's
    fleet restart read as past it (the stale system-unit check is skipped there)."""
    from hermes_cli import update_cmd_commit

    this_test = types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py"))
    update_cmd_commit._armed_snapshot = {}  # what arm_commit_obligations leaves behind
    assert update_cmd_commit.past_commit_point()

    reset_test_state_after_teardown(this_test, this_test)
    assert not update_cmd_commit.past_commit_point()


def test_cross_file_teardown_undoes_a_mid_run_truststore_injection(monkeypatch):
    """A file that injects truststore must not leave botocore's import-bound stdlib
    ``SSLContext`` recursing for the next file (every boto3 client: RecursionError)."""
    import ssl

    httpsession = pytest.importorskip("botocore.httpsession")  # binds the stdlib class now
    pytest.importorskip("truststore")
    from agent import ssl_verify

    if ssl.SSLContext.__module__ != "ssl":
        pytest.skip("session started injected: nothing to undo")
    monkeypatch.setattr(ssl_verify, "_installed", None)
    assert ssl_verify.install_truststore() is True  # what any provider-client test reaches

    item = types.SimpleNamespace(path=Path("tests/agent/test_a.py"))
    reset_test_state_after_teardown(item, types.SimpleNamespace(path=Path("tests/agent/test_b.py")))

    assert ssl.SSLContext.__module__ == "ssl"
    assert httpsession.create_urllib3_context() is not None
    assert ssl_verify._installed is None  # the next file's first client injects afresh
    assert ssl_verify._CA_CONTEXTS == {}  # no truststore-backed context survives either


def test_cross_file_teardown_drops_check_fn_verdicts_incl_the_last_good_grace():
    """A tool probe that said True in one file (real plugin discovery found a provider) must not
    keep that tool live in the next file, whose own probe says False."""
    from tools import registry

    available = [True]

    def probe():
        return available[0]

    this_test = types.SimpleNamespace(path=Path("tests/agent/test_a.py"))
    next_file = types.SimpleNamespace(path=Path("tests/agent/test_b.py"))
    assert registry._check_fn_cached(probe) is True
    available[0] = False

    reset_test_state_after_teardown(this_test, next_file)
    assert registry._check_fn_cached(probe) is False


def test_cross_file_teardown_drops_a_previous_files_file_ops_and_its_cwd(tmp_path, monkeypatch):
    """The file-ops wrapper a file's terminal env left cached must not hand its directory (often a
    deleted one under that file's tmp_path) to the next file's first file tool call as its cwd."""
    from terminal_backends.lifecycle import cleanup_vm
    from tools import terminal_tool
    from tools.builtin.files import tool as file_tools

    gone = tmp_path / "previous-file" / "gone"
    monkeypatch.setitem(file_tools._file_ops_cache, terminal_tool._resolve_container_task_id("next-file-task"),
                        types.SimpleNamespace(cwd=str(gone), env=object()))
    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/tools/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/tools/test_b.py")))

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    try:
        file_tools._get_file_ops("next-file-task")
        assert terminal_tool.get_session_cwd("next-file-task") is None
    finally:
        terminal_tool.clear_session_cwd("next-file-task")
        cleanup_vm(terminal_tool._resolve_container_task_id("next-file-task"))


def test_cross_file_teardown_forgets_a_previous_files_failed_catalog_fetch(monkeypatch):
    """A live-catalog fetch the network fence failed in one file must not make the next file's
    catalog read as unreachable for the rest of the 60 s failure window."""
    import time

    from hermes_cli import plugin_catalog

    # An hour out, so only the reset (not the window running out on a stalled runner) can clear it.
    monkeypatch.setattr(plugin_catalog, "_live_fetch_failed_until", time.time() + 3600)
    assert plugin_catalog.live_fetch_recently_failed()

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py")))
    assert not plugin_catalog.live_fetch_recently_failed()


def test_cross_file_teardown_forgets_the_inherited_path(monkeypatch):
    """The next file's doctor PATH check reads its own PATH, not the previous file's."""
    from pm import environments

    monkeypatch.setenv("PATH", "/previous-file")
    monkeypatch.setattr(environments, "_inherited_path", None)
    environments.remember_inherited_path()

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py")))
    monkeypatch.setenv("PATH", "/next-file")
    assert environments.inherited_path() == "/next-file"


def test_cross_file_teardown_forgets_a_failed_endpoint_probe(monkeypatch):
    from agent import model_metadata

    url = "http://127.0.0.1:1234"
    client = MagicMock()
    response = client.return_value.__enter__.return_value.get.return_value
    response.status_code = 404
    monkeypatch.setattr("httpx.Client", client)
    assert model_metadata.detect_local_server_type(url) is None
    response.status_code = 200

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/agent/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/agent/test_b.py")))
    assert model_metadata.detect_local_server_type(url) == "lm-studio"


def test_cross_file_teardown_forgets_a_blackholed_endpoint():
    """A mocked connect timeout against a loopback port in one file must not make the next
    file's probe of that port short-circuit to None for the blackhole TTL."""
    from agent import model_metadata

    url = "http://127.0.0.1:1234"
    model_metadata._note_endpoint_blackholed(url)
    assert model_metadata._endpoint_blackholed(url)

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/agent/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/agent/test_b.py")))
    assert not model_metadata._endpoint_blackholed(url)


def test_cross_file_teardown_repoints_a_reexport_bound_to_a_test_double(monkeypatch):
    """A file that first imported ``hermes_cli.setup`` while ``config.get_env_value`` was patched
    leaves setup's re-export on the double after undo; the next file's setup reads env through it."""
    from hermes_cli import config, gateway, setup

    real = config.get_env_value
    monkeypatch.setattr(config, "get_env_value", lambda key, default=None: "n")
    # What ``from hermes_cli.config import get_env_value`` binds on a first import under the patch.
    leaked = config.get_env_value
    setup.get_env_value = gateway.get_env_value = leaked
    try:
        monkeypatch.undo()
        here = types.SimpleNamespace(path=Path("tests/gateway/test_a.py"))
        reset_test_state_after_teardown(here, here)
        assert setup.get_env_value is leaked  # cross-file only: within a file it is the file's own

        reset_test_state_after_teardown(here, types.SimpleNamespace(path=Path("tests/gateway/test_b.py")))
        assert setup.get_env_value is real and gateway.get_env_value is real
    finally:
        setup.get_env_value = gateway.get_env_value = real


def test_cross_file_teardown_repoints_any_module_first_imported_under_a_patched_home(tmp_path):
    """``cron.jobs`` first imported while a test patched ``hermes_constants.get_hermes_home``
    keeps that test's dead home as its ambient cron store, so the next file's jobs are not found.
    The reset finds such a binding in ANY loaded module, not a hand-kept list."""
    import hermes_constants
    from cron import jobs

    real = hermes_constants.get_hermes_home
    jobs.get_hermes_home = lambda: tmp_path  # what a first import under the patch binds
    try:
        reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/cron/test_a.py")),
                                        types.SimpleNamespace(path=Path("tests/cron/test_b.py")))
        assert jobs.get_hermes_home is real
    finally:
        jobs.get_hermes_home = real


def test_cross_file_teardown_drops_a_stop_left_on_the_main_thread():
    """A file that left a Stop pending on the main thread (a by-design pending Stop) made the next
    file's tool-activity heartbeat exit at once: it stops on its worker's interrupt bit."""
    from tools import context

    context.set_interrupt(True, threading.main_thread().ident, reason="left by an earlier file")
    try:
        reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/agent/test_a.py")),
                                        types.SimpleNamespace(path=Path("tests/agent/test_b.py")))
        assert not context.is_thread_interrupted(threading.main_thread().ident)
    finally:
        context.set_interrupt(False, threading.main_thread().ident)


def test_cross_file_teardown_drops_a_turn_trace_left_in_the_main_context():
    """A file driving the gateway turn runner in the main context left its turn trace there, and a
    later file's admission task inherited it (test_turn_timing_line: ``TURN_TRACE.get() is None``)."""
    from agent.stream_diag import TURN_TRACE, turn_trace_begin

    turn_trace_begin("inbound", session_id="left-by-an-earlier-file")
    try:
        reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/gateway/test_a.py")),
                                        types.SimpleNamespace(path=Path("tests/gateway/test_b.py")))
        assert TURN_TRACE.get() is None
    finally:
        TURN_TRACE.set(None)


def test_cross_file_teardown_forgets_a_previous_files_process_sessions():
    """A previous file's killed or hand-injected sessions must not reach the next file's dock."""
    import time

    from hermes_cli.cli_process_dock import process_rows
    from terminal_backends.process_registry import ProcessSession, process_registry

    now = time.time()
    done = ProcessSession(id="proc_prev_done", command="sleep 30", task_id="t", session_key="",
                          cwd="/tmp", started_at=now, exited=True, exited_at=now)
    alive = ProcessSession(id="proc_prev_fake", command="watcher.sh", task_id="t", session_key="",
                           cwd="/tmp", started_at=now)
    process_registry._finished[done.id] = done
    process_registry._running[alive.id] = alive
    assert {r["id"] for r in process_rows(now)} >= {done.id, alive.id}

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py")))
    assert process_rows(now) == []


def test_cross_file_teardown_outlasts_a_killed_process_reader_still_draining():
    """``kill_process`` returns before its reader thread's own ``_move_to_finished``; a reader that
    lands after the reset would put the session back into the next file's dock."""
    import threading
    import time

    from hermes_cli.cli_process_dock import process_rows
    from terminal_backends.process_registry import ProcessSession, process_registry

    now = time.time()
    killed = ProcessSession(id="proc_prev_killed", command="sleep 30", task_id="t", session_key="",
                            cwd="/tmp", started_at=now, exited=True, exited_at=now)
    drained = threading.Event()
    killed._reader_thread = threading.Thread(
        target=lambda: drained.wait(5) and process_registry._move_to_finished(killed), daemon=True)
    killed._reader_thread.start()
    process_registry._finished[killed.id] = killed
    threading.Timer(0.2, drained.set).start()

    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py")))
    killed._reader_thread.join(5)
    assert process_rows(now) == []


def test_a_leftover_thread_importing_modules_never_breaks_another_tests_phase():
    """pytest loops over the logger table around every phase; a background import adds to it."""
    import logging

    loggers = logging.Logger.manager.loggerDict
    walk = iter(loggers.values())
    next(walk)
    try:
        logging.getLogger("hermes_late_import_probe")  # what the leftover thread's import does
        assert len(list(walk)) > 0
    finally:
        loggers.pop("hermes_late_import_probe", None)


def test_resets_skip_a_module_another_thread_is_still_importing(monkeypatch):
    """The module is in ``sys.modules`` before its body ran, so it lacks what a reset reads. The
    per-test room-progress reset in ``tests/conftest.py`` meets this one at teardown."""
    import importlib.machinery

    name = "tui_gateway.hosted_room_member_activity"
    half = types.ModuleType(name)
    half.__spec__ = importlib.machinery.ModuleSpec(name, None)
    half.__spec__._initializing = True
    monkeypatch.setitem(sys.modules, name, half)
    assert loaded_module(name) is None
    assert loaded_module("sys") is sys


def _cross_file():
    reset_test_state_after_teardown(types.SimpleNamespace(path=Path("tests/hermes_cli/test_a.py")),
                                    types.SimpleNamespace(path=Path("tests/hermes_cli/test_b.py")))


def test_cross_file_teardown_forgets_the_owners_an_update_or_boot_left(tmp_path):
    """A cached pause refusal, a held profile lock and a serving engine each
    answer the next file as if its own process had done them."""
    from gateway.runtime_ownership import process_ownership
    from hermes_cli import update_cmd_posix_pause as pause
    from hermes_cli.local_runtime import bootstrap

    pause._RUN = {"posix_pause_verdict": "gateway PID 1 still running"}
    bootstrap._SERVING_ENGINE = object()
    process_ownership.reserve([tmp_path / "home"])
    process_ownership.start_writer(types.SimpleNamespace(start=lambda: None))  # as bare as the fakes get
    _cross_file()
    assert pause.pause_at_commit_point() is None
    assert bootstrap.serving_engine() is None
    assert process_ownership.homes == ()


def test_cross_file_teardown_restores_module_bindings_monkeypatch_cannot(monkeypatch):
    """Both sides of ``import a.b`` name one module again, and ``pm``'s lazy API resolves afresh."""
    import hermes_cli.config
    import pm
    from pm import client

    real = client.venv_is_current
    with monkeypatch.context() as patched:
        patched.setattr(client, "venv_is_current", lambda **_kw: False)
        patched.setattr(pm, "venv_is_current", client.venv_is_current)
    loaded = sys.modules["hermes_cli.config"]
    hermes_cli.config = types.ModuleType("hermes_cli.config")
    try:
        _cross_file()
        assert pm.venv_is_current is real
        assert hermes_cli.config is loaded
    finally:
        hermes_cli.config = loaded


def test_cross_file_teardown_keeps_the_lock_a_live_cron_ticker_still_writes_under(tmp_path):
    """The real ticker wraps its thread rather than being one: its home stays held until it stops."""
    import threading

    from cron.scheduler_thread import SupervisedTickerThread
    from gateway.runtime_ownership import process_ownership

    started, stop = threading.Event(), threading.Event()

    def tick():
        started.set()
        stop.wait(60)
    ticker = SupervisedTickerThread(tick, stop_event=stop)
    process_ownership.reserve([tmp_path / "home"])
    try:
        process_ownership.start_writer(ticker)
        assert started.wait(10)
        _cross_file()
        assert process_ownership.homes == ((tmp_path / "home").resolve(),)
    finally:
        stop.set()
        ticker.join(10)
        process_ownership.close()
    assert process_ownership.homes == ()


@pytest.mark.parametrize("importing", [False, True], ids=["bare-stub", "still-importing"])
def test_cross_file_teardown_keeps_a_real_module_over_a_leftover_stand_in(monkeypatch, importing):
    import importlib.machinery

    import hermes_cli.config

    real, name = hermes_cli.config, "hermes_cli.config"
    stand_in = types.ModuleType(name)
    if importing:
        stand_in.__spec__ = importlib.machinery.ModuleSpec(name, None)
        stand_in.__spec__._initializing = True
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, name, stand_in)
        reset._restore_module_bindings()
        bound = hermes_cli.config
    hermes_cli.config = real
    assert bound is real


def test_cross_file_teardown_rebinds_a_from_import_of_a_dicts_get(monkeypatch):
    """The setup-wizard tests patch ``get_env_value`` with a dict's ``get``."""
    import hermes_cli.config
    import hermes_cli.gateway

    monkeypatch.setattr(hermes_cli.gateway, "get_env_value", {"H3": "stale"}.get)
    _cross_file()
    assert hermes_cli.gateway.get_env_value is hermes_cli.config.get_env_value


def test_cross_file_teardown_forgets_what_a_file_loaded_or_left_running(monkeypatch):
    """One file's import job, ``execute_code`` session and package registry never answer the next."""
    from hermes_cli import web_server_gateway
    from pm import registry
    from tools import code_kernel

    builtin = registry._builtins_loaded()
    monkeypatch.setattr(registry, "_packages", {name: package for name, package in builtin.items() if name != "bws"})
    web_server_gateway._ACTION_PROCS["import"] = types.SimpleNamespace(poll=lambda: None)
    ended = []
    key = ("leftover-session",)
    code_kernel._KERNELS[key] = types.SimpleNamespace(teardown=lambda: ended.append(key))
    _cross_file()
    assert registry.get_package("bws").name == "bws"
    assert web_server_gateway._ACTION_PROCS == {}
    assert ended == [key] and not code_kernel._KERNELS


def test_teardown_takes_back_what_a_dotenv_load_wrote_to_the_environment(tmp_path, monkeypatch):
    """A ``.env`` line is unset again, or its old value returns; a value written after the load stays."""
    import os

    from hermes_cli import env_loader

    for name in ("HX_ADDED", "HX_REPLACED", "HX_CHANGED_SINCE"):
        monkeypatch.setenv(name, "before")
    del os.environ["HX_ADDED"]
    (tmp_path / ".env").write_text("HX_ADDED=file\nHX_REPLACED=file\nHX_CHANGED_SINCE=file\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=tmp_path)
    assert [os.environ[name] for name in ("HX_ADDED", "HX_REPLACED", "HX_CHANGED_SINCE")] == ["file"] * 3
    os.environ["HX_CHANGED_SINCE"] = "later"
    item = types.SimpleNamespace(path=Path("tests/a/test_a.py"))
    reset_test_state_after_teardown(item, item)
    assert "HX_ADDED" not in os.environ
    assert (os.environ["HX_REPLACED"], os.environ["HX_CHANGED_SINCE"]) == ("before", "later")


def test_cross_file_teardown_drops_a_previous_files_cron_pools():
    from cron import scheduler

    pool = scheduler._get_parallel_pool(1)
    _cross_file()
    assert not scheduler._parallel_pools and not scheduler._parallel_pool_max_workers
    with pytest.raises(RuntimeError):
        pool.submit(int)


def test_a_files_first_test_gives_botocore_the_installed_ssl_context(monkeypatch):
    """botocore imported before truststore is injected still builds the injected class, not the one it imported."""
    import ssl

    httpsession = types.ModuleType("botocore.httpsession")
    httpsession.SSLContext = ssl.SSLContext
    monkeypatch.setitem(sys.modules, "botocore.httpsession", httpsession)
    monkeypatch.setattr(reset, "_uvicorn_before_file", {})
    capture_initial_singletons_before_test()

    class Injected:
        def __init__(self, protocol):
            self.protocol = protocol
    monkeypatch.setattr(ssl, "SSLContext", Injected)
    assert isinstance(httpsession.SSLContext(ssl.PROTOCOL_TLS_CLIENT), Injected)


def test_teardown_lets_httpx_translate_errors_after_a_sys_modules_window_built_its_first_client():
    """A child process, because httpcore is already loaded in this one."""
    child = textwrap.dedent("""
        import socket
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import httpx
        from tests._fixtures.pooled_state_reset import reset_test_state_after_teardown

        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{closed.getsockname()[1]}/"

        def refused():
            try:
                httpx.get(url, trust_env=False)
            except httpx.ConnectError:
                return True

        with patch.dict("sys.modules", {"openai": object()}):
            assert refused()
        item = SimpleNamespace(path=Path("test_window.py"))
        reset_test_state_after_teardown(item, item)
        assert refused()
    """)
    result = subprocess.run([sys.executable, "-c", child], cwd=Path(__file__).parents[2], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert result.returncode == 0, result.stderr
