"""A scoped managed worker that dies before hello degrades the next turns' spawns.

``managed_worker_scope_argv`` trusts a 60 s probe verdict; a ``systemd-run`` that fails at the
real spawn (user bus lost since the probe, gateway unit stopping) kills the child before hello.
That turn is lost, but the owner must record it so later turns spawn unscoped instead of failing
the same way.
"""
import asyncio
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef


def _run_turn(monkeypatch, *, scoped):
    from gateway import session_managed_worker as managed
    import tools.process_registry as pr

    failures = []
    monkeypatch.setattr(pr, "managed_worker_scope_failed", lambda env: failures.append(env))
    spawn_env = {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus", "PATH": "/usr/bin"}
    monkeypatch.setattr(managed, "_worker_argv_env", lambda env: (["systemd-run-stub"], spawn_env, scoped))
    original = subprocess.Popen

    def dying_wrapper(args, **kwargs):
        # systemd-run failing at spawn: exits before the worker interpreter ever says hello.
        return original([sys.executable, "-c", "raise SystemExit(1)"], **kwargs)

    monkeypatch.setattr(managed.subprocess, "Popen", dying_wrapper)
    ref = SessionRef("profile", "session")
    authority = SimpleNamespace(profile_id="profile", pending_results={}, waiters={},
                                adopt_agent=lambda session_id, generation, worker: None)
    row = {"admission_id": "adm", "principal_id": "owner", "generation": 3, "payload": {"text": "go"}}

    async def scenario():
        async with asyncio.timeout(30):
            await managed.execute_managed(authority, ref, row, policy=None)

    with pytest.raises(EOFError):
        asyncio.run(scenario())
    return failures, spawn_env


@pytest.mark.platforms("linux")
def test_scoped_worker_exiting_before_hello_suspends_scoping(monkeypatch):
    failures, spawn_env = _run_turn(monkeypatch, scoped=True)
    assert failures == [spawn_env]


@pytest.mark.platforms("linux")
def test_unscoped_worker_exiting_before_hello_is_not_blamed_on_the_scope(monkeypatch):
    failures, _ = _run_turn(monkeypatch, scoped=False)
    assert failures == []
