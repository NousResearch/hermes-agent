"""The shared gateway must never carry the launcher's delegated-child fence marker.

A worker/terminal shell exports ``HERMES_DELEGATED_CHILD_CONTEXT`` (the fenced Kanban board
root) so delegate descendants cannot mutate the board. A gateway started from such a shell
used to inherit it: ``kanban_path_is_fenced`` then matches for every board under the root,
``admit_claim`` raises PermissionError before touching the DB, the ``kanban.run`` ws dispatch
crashes and every worker client reports the opaque "Kanban owner refused: request_failed" —
which is exactly how coder2/coder3 workers died on card start. The daemon drops the marker
on boot, so no spawn path (foreground run, Popen start, watcher respawn, service unit) can
fence it.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER, kanban_path_is_fenced
import hermes_cli.gateway as gateway_cli


class _BootReached(Exception):
    """Stop run_gateway at a chosen boot step."""


def _park_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise every conflict/attach guard so run_gateway reaches the boot step."""
    for name in (
        "_guard_official_docker_root_gateway",
        "_attach_to_host_gateway_or_guard",
        "_guard_supervised_gateway_conflict",
        "_guard_existing_gateway_process_conflict",
        "_apply_startup_watchdog_config",
    ):
        monkeypatch.setattr(gateway_cli, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway_cli, "supports_systemd_services", _boot_reached)


def _boot_reached(*args, **kwargs):
    raise _BootReached


def test_run_gateway_drops_the_launcher_fence_marker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    board_root = tmp_path / "hermes"
    board = board_root / "kanban.db"
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, str(board_root))
    # Sanity: with the marker set (as the launching worker shell exports it) the board is fenced.
    assert kanban_path_is_fenced(board) is True

    _park_the_daemon(monkeypatch)
    with pytest.raises(_BootReached):
        gateway_cli.run_gateway(quiet=True)

    assert DELEGATED_CHILD_ENV_MARKER not in os.environ
    assert kanban_path_is_fenced(board) is False


def test_run_gateway_keeps_the_marker_for_other_environments(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pop is a pop of os.environ only — nothing else in the boot env is rewritten."""
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "/somewhere/else")
    monkeypatch.setenv("HERMES_PROFILE", "coder2")
    _park_the_daemon(monkeypatch)
    with pytest.raises(_BootReached):
        gateway_cli.run_gateway(quiet=True)

    assert os.environ.get("HERMES_PROFILE") == "coder2"
    assert DELEGATED_CHILD_ENV_MARKER not in os.environ