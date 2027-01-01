"""The TUI lane's same-pid lease sweeps leave the messaging lane's leases alone.

Regression for #164745: the unified gateway process imports ``tui_gateway.server`` and so runs its
idle reaper next to ``GatewayRunner``. The TUI vouch set (``_own_live_lease_ids``) covers only TUI
session records, so a ``gateway:<platform>`` lease held for a live Telegram turn read as a same-pid
orphan and was dropped, unfencing the chat for a second writer.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import active_sessions
from hermes_cli.active_sessions import active_session_registry_snapshot, try_acquire_active_session
from tui_gateway import server


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_sessions", {})  # no TUI session vouches for anything
    return home


def _acquire(session_id: str, surface: str):
    lease, refusal = try_acquire_active_session(session_id=session_id, surface=surface, config={})
    assert lease is not None and refusal is None
    return lease


def _age_past_self_orphan_grace(home: Path) -> None:
    state_path = active_sessions._state_path(home)
    entries = active_sessions._read_entries(state_path)
    for entry in entries:
        entry["started_at"] = time.time() - 600.0
    active_sessions._write_entries(state_path, entries)


def _held_sessions(home: Path) -> list[str]:
    return sorted(entry["session_id"] for entry in active_session_registry_snapshot(home))


def test_idle_reaper_keeps_messaging_lease_and_drops_tui_orphan(home: Path) -> None:
    _acquire("agent:main:telegram:dm:1", "gateway:telegram")
    _acquire("tui-orphan", "desktop")
    _age_past_self_orphan_grace(home)

    server._reclaim_orphaned_leases()

    assert _held_sessions(home) == ["agent:main:telegram:dm:1"]


def test_tui_finalize_guard_keeps_messaging_lease(home: Path) -> None:
    _acquire("agent:main:telegram:dm:1", "gateway:telegram")
    _age_past_self_orphan_grace(home)

    with server._other_runtime_lease_guard("tui-session", {"profile_home": None}) as sibling_active:
        assert sibling_active is False

    assert _held_sessions(home) == ["agent:main:telegram:dm:1"]
