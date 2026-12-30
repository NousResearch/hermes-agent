"""Regression tests for CLI gateway run exit behavior.

``hermes gateway run`` enters through hermes_cli.gateway, not gateway.run.main().
After graceful teardown it must use the same hard-exit backstop as gateway.run.main()
so Python finalization does not wait on non-daemon worker threads (for example
in-flight cron ThreadPoolExecutor jobs) and delay service-managed restarts.
"""

from __future__ import annotations

import types

import pytest


class _HardExitObserved(BaseException):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _prepare(monkeypatch):
    import hermes_cli.gateway as gateway_cli
    import hermes_cli._early_recovery as recovery
    from pm import environments
    # Importing gateway.run executes hermes_bootstrap's import-time side effects against the checkout:
    # the interrupted-update repair (git's marker under the live repo's .git) and dependency
    # activation (reads <checkout>/../manifest.json). Neither is under test here.
    monkeypatch.setattr(recovery, "restore_interrupted_pull", lambda root: False)
    monkeypatch.setattr(environments, "activate_dependencies", lambda root: None)
    import gateway.run as gateway_run

    monkeypatch.setattr(gateway_cli, "_guard_official_docker_root_gateway", lambda: None)
    monkeypatch.setattr(gateway_cli, "_guard_named_profile_under_multiplexer", lambda force=False: None)
    monkeypatch.setattr(gateway_cli, "_attach_to_host_gateway_or_guard", lambda **kwargs: None)
    monkeypatch.setattr(gateway_cli, "_guard_supervised_gateway_conflict", lambda force=False: None)
    monkeypatch.setattr(gateway_cli, "_guard_existing_gateway_process_conflict", lambda replace=False: None)
    monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
    monkeypatch.setattr(gateway_cli.sys, "stdin", types.SimpleNamespace(isatty=lambda: False))
    monkeypatch.setenv("HERMES_GATEWAY_EXIT_DIAG", "0")

    async def _start_gateway(*args, **kwargs):  # pragma: no cover - never awaited by fake run
        return True

    def _hard_exit(code: int) -> None:
        raise _HardExitObserved(code)

    monkeypatch.setattr(gateway_run, "start_gateway", _start_gateway)
    monkeypatch.setattr(gateway_run, "_exit_after_graceful_shutdown", _hard_exit)
    return gateway_cli


def test_run_gateway_hard_exits_after_clean_return(monkeypatch):
    gateway_cli = _prepare(monkeypatch)

    def _fake_run(coro):
        coro.close()
        return True

    monkeypatch.setattr(gateway_cli.asyncio, "run", _fake_run)

    with pytest.raises(_HardExitObserved) as excinfo:
        gateway_cli.run_gateway()

    assert excinfo.value.code == 0


def test_run_gateway_hard_exits_after_keyboard_interrupt(monkeypatch):
    """KeyboardInterrupt (console Ctrl+C) must also hard-exit, not return.

    A bare ``return`` would let Python finalization join non-daemon worker
    threads, the same wedge this backstop prevents on the other exit paths.
    """
    gateway_cli = _prepare(monkeypatch)

    def _fake_run(coro):
        coro.close()
        raise KeyboardInterrupt()

    monkeypatch.setattr(gateway_cli.asyncio, "run", _fake_run)

    with pytest.raises(_HardExitObserved) as excinfo:
        gateway_cli.run_gateway()

    assert excinfo.value.code == 0


def test_run_gateway_exit_is_bounded_when_a_worker_outlives_teardown(monkeypatch):
    """``hermes gateway run`` must not linger in asyncio.run's executor join after teardown (#165416)."""
    import threading

    import gateway.run as gateway_run
    import gateway.run_exit_backstop as backstop

    gateway_cli = _prepare(monkeypatch)
    release, codes = threading.Event(), []

    async def _start_gateway(*args, **kwargs):
        gateway_cli.asyncio.get_running_loop().run_in_executor(None, release.wait)
        return True

    monkeypatch.setattr(backstop, "POST_TEARDOWN_EXIT_GRACE_S", 0.0)
    monkeypatch.setattr(gateway_run, "start_gateway", _start_gateway)
    monkeypatch.setattr(gateway_run, "_exit_after_graceful_shutdown", lambda code: (codes.append(code), release.set()))
    run = threading.Thread(target=gateway_cli.run_gateway, daemon=True)
    run.start()
    run.join(timeout=10)

    assert not run.is_alive()
    assert codes[0] == 0
