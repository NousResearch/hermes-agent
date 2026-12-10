"""The #70716 wrap for terminal commands spawned by a gateway *unit child* (kanban worker).

``ProcessRegistry.spawn_local`` must scope the commands of a kanban managed worker —
a direct child of the gateway that still runs inside the gateway unit's cgroup, but
not the PID-file owner — exactly like the gateway's own commands: without it, every
terminal a worker spawns loads the whole gateway cgroup. The composition is proven
through the policy helper the registry imports; the underlying
``_is_gateway_unit_child_process`` has its own suite in
``tests/terminal_backends/test_gateway_unit_child_scope.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from terminal_backends.process_registry import ProcessRegistry

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture()
def registry(monkeypatch):
    """A fresh ProcessRegistry. Fake Popen pids never reach the owner-death supervisor:
    a live pgid would start it."""
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids",
                        lambda verb, pgids: None)
    return ProcessRegistry()


@pytest.fixture(autouse=True)
def _reset_systemd_scope_cache():
    """Reset the cached ``systemd-run --user --scope`` availability flag before each
    test, so a probe run on a real systemd host (where ``INVOCATION_ID`` is set)
    doesn't leak into a test that mocks ``subprocess.Popen``."""
    from gateway import systemd_scope

    original = systemd_scope._SYSTEMD_SCOPE_AVAILABLE
    systemd_scope._SYSTEMD_SCOPE_AVAILABLE = False
    yield
    systemd_scope._SYSTEMD_SCOPE_AVAILABLE = original


def test_wraps_in_systemd_scope_when_gateway_unit_child(registry, monkeypatch):
    """A kanban managed_worker (a gateway child inside the unit cgroup, not the
    PID-file owner) gets the same wrap: without it, every terminal command a worker
    spawned loaded the gateway cgroup — the #70716 gap this closes."""
    captured = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["start_new_session"] = kwargs.get("start_new_session")
        proc = MagicMock()
        proc.pid = 4321
        proc.stdout = iter([])
        proc.stdin = MagicMock()
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr("terminal_backends.process_registry._find_shell", lambda: "/bin/bash")
    # Not the gateway process (the PID-file owner) — a managed worker below it. The
    # composition runs through _in_supervised_gateway_context's own module, the way
    # spawn_local actually reaches it.
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: False)
    monkeypatch.setattr("gateway.systemd_scope._is_gateway_unit_child_process", lambda: True)
    monkeypatch.setattr(
        "terminal_backends.process_registry._systemd_run_user_scope_available",
        lambda: True,
    )
    # _build_systemd_scope_argv calls shutil.which — point it at a stub.
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run")

    with (
        patch("subprocess.Popen", side_effect=fake_popen),
        patch("threading.Thread", return_value=MagicMock()),
        patch.object(registry, "_write_checkpoint"),
    ):
        session = registry.spawn_local("echo hello", cwd="/tmp")

    argv = captured["argv"]
    assert argv[0] == "/usr/bin/systemd-run", argv
    assert argv[argv.index("--unit") + 1] == f"hermes-worker-{session.id}", argv
    assert session.systemd_unit == f"hermes-worker-{session.id}.scope"
    assert captured["start_new_session"] is True
