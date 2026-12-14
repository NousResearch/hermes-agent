"""Per-profile concurrency cap is HOST-wide across boards (S1).

The #21582 cap used to count only the CURRENT board's running tasks, so a
profile whose ``kanban.max_in_progress_per_profile=1`` could run one worker on
each of N boards simultaneously (the 2026-12-12 finding: ``libry`` ran on the
kernel board and the Oracle test board at once). The cap now counts every
board's running workers per assignee, and the effective cap is read from the
ASSIGNEE profile's own config.yaml (dispatcher-level value = fallback default;
absent everywhere = no cap, the documented behaviour).

All boards are temporary fixtures under an isolated HERMES_HOME — no worker is
ever really spawned and no real board is ticked.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def cap_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty default-board kanban DB.

    The board root is deliberately profile-independent (``kanban_home()`` =
    ``HERMES_KANBAN_HOME`` else the default root, never ``HERMES_HOME``), and
    the worker's per-purpose pins (``HERMES_KANBAN_DB`` / ``_BOARD`` /
    ``_WORKSPACES_ROOT`` / ``_ATTACHMENTS_ROOT``) outrank it: without both the
    redirect AND the pin removal, every ``create_board`` / tick here reads —
    and mutates — the LIVE board the kanban worker carries.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for pin in (
        "HERMES_KANBAN_DB",
        "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_ATTACHMENTS_ROOT",
    ):
        monkeypatch.delenv(pin, raising=False)
    kb.init_db()
    return home


def _write_profile(home: Path, name: str, *, cap: int | None = None) -> None:
    """A live profile dir; ``cap`` sets ``kanban.max_in_progress_per_profile``.

    ``cap=None`` writes an identity marker with no ``kanban`` section (the
    profile exists, the cap must then fall back to the dispatcher value).
    """
    prof = home / "profiles" / name
    prof.mkdir(parents=True, exist_ok=True)
    body = "kanban:\n  max_in_progress_per_profile: %d\n" % cap if cap is not None else "{}\n"
    (prof / "config.yaml").write_text(body, encoding="utf-8")


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def _start_running(board: str | None, title: str, assignee: str) -> str:
    """Create + claim a task on ``board`` (the direct claim; no worker spawns)."""
    with kbc.connect_closing(board=board) as conn:
        tid = kb.create_task(conn, title=title, assignee=assignee)
        assert kb.claim_task(conn, tid) is not None
    return tid


def _expire_claim(board: str, task_id: str) -> None:
    """Model a claim whose worker never spawned / died: expired, no PID."""
    with kbc.connect_closing(board=board) as conn:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET claim_expires = ?, worker_pid = NULL, "
                "last_heartbeat_at = NULL WHERE id = ?",
                (int(time.time()) - 60, task_id),
            )


def _dispatch(board: str | None, **caps):
    """One tick on ``board`` (None = the default board); returns (result, spawned ids)."""
    spawns: list = []
    with kbc.connect_closing(board=board) as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn_factory(spawns), **caps)
    return res, [task_id for task_id, *_ in res.spawned]


def _capped_assignees(res) -> list:
    return [assignee for _tid, assignee, _count in res.skipped_per_profile_capped]


# ---------------------------------------------------------------------------
# 1. cap=1 respected cross-board
# ---------------------------------------------------------------------------


def test_cap_respected_across_boards(cap_home):
    """A worker running on ANOTHER board consumes this profile's cap."""
    _write_profile(cap_home, "alpha")
    _write_profile(cap_home, "beta")
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        ready_id = kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    res, spawned = _dispatch(None, max_in_progress_per_profile=1)

    # Host-wide alpha count is already 1 → this board spawns nothing.
    assert spawned == []
    assert _capped_assignees(res) == ["alpha"]
    assert res.skipped_per_profile_capped[0][0] == ready_id
    assert res.skipped_per_profile_capped[0][2] == 1  # count is the host-wide one


def test_local_counting_would_have_allowed_the_second_worker(cap_home):
    """Same shape without the cross-board fix: cap=2 leaves exactly one slot."""
    _write_profile(cap_home, "alpha")
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-a", assignee="alpha")
        kb.create_task(conn, title="alpha-b", assignee="alpha")

    res, spawned = _dispatch(None, max_in_progress_per_profile=2)

    # 1 running elsewhere + budget 2 → exactly one new spawn here.
    assert len(spawned) == 1
    assert _capped_assignees(res) == ["alpha"]


# ---------------------------------------------------------------------------
# 2. cap=2 authorizes two workers host-wide
# ---------------------------------------------------------------------------


def test_cap_two_allows_two_workers_across_boards(cap_home):
    """cap=2 with one worker already elsewhere still spawns here, but no third."""
    _write_profile(cap_home, "alpha")
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-a", assignee="alpha")

    res, spawned = _dispatch(None, max_in_progress_per_profile=2)
    assert len(spawned) == 1
    assert res.skipped_per_profile_capped == []

    # A third worker on yet another spawn tick stays capped (2 of 2 in flight).
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-c", assignee="alpha")
    res2, spawned2 = _dispatch(None, max_in_progress_per_profile=2)
    assert spawned2 == []
    assert _capped_assignees(res2) == ["alpha"]


# ---------------------------------------------------------------------------
# 3. a different profile is unaffected
# ---------------------------------------------------------------------------


def test_other_profile_unaffected(cap_home):
    """The cap is per profile: beta spawns while alpha is capped."""
    _write_profile(cap_home, "alpha")
    _write_profile(cap_home, "beta")
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-ready-here", assignee="alpha")
        beta_ready = kb.create_task(conn, title="beta-ready-here", assignee="beta")

    res, spawned = _dispatch(None, max_in_progress_per_profile=1)

    assert spawned == [beta_ready]
    assert _capped_assignees(res) == ["alpha"]


# ---------------------------------------------------------------------------
# 4. reclaim / expired claim frees the host-wide slot
# ---------------------------------------------------------------------------


def test_expired_claim_frees_the_cross_board_slot(cap_home):
    """Once the owning board reclaims the expired claim, the slot is free again."""
    _write_profile(cap_home, "alpha")
    kb.create_board("second")

    busy_id = _start_running("second", "alpha-busy-elsewhere", "alpha")
    _expire_claim("second", busy_id)
    with kbc.connect_closing() as conn:
        ready_id = kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    # Before the reclaim the expired claim still reads as running.
    res, spawned = _dispatch(None, max_in_progress_per_profile=1)
    assert spawned == []
    assert _capped_assignees(res) == ["alpha"]

    # The owning board's tick reclaims the dead claim (no worker, no heartbeat).
    with kbc.connect_closing(board="second") as conn:
        assert kb.release_stale_claims(conn) == 1
    with kbc.connect_closing(board="second") as conn:
        reclaimed = kb.get_task(conn, busy_id)
        assert reclaimed is not None and reclaimed.status == "ready"

    # The host-wide count drops to 0 → the ready row dispatches here.
    res2, spawned2 = _dispatch(None, max_in_progress_per_profile=1)
    assert spawned2 == [ready_id]
    assert res2.skipped_per_profile_capped == []


# ---------------------------------------------------------------------------
# 5. the cap is read from the assignee profile's own config
# ---------------------------------------------------------------------------


def test_cap_read_from_assignee_profile_config(cap_home):
    """alpha's own config caps it while the dispatcher-level cap is unset."""
    _write_profile(cap_home, "alpha", cap=1)
    _write_profile(cap_home, "beta")
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-ready-here", assignee="alpha")
        beta_ready = kb.create_task(conn, title="beta-ready-here", assignee="beta")

    # NO dispatcher-level cap: only alpha's own config gates.
    res, spawned = _dispatch(None)

    assert spawned == [beta_ready]
    assert _capped_assignees(res) == ["alpha"]


def test_own_config_cap_overrides_the_dispatcher_default(cap_home):
    """The profile's own value is the authority; dispatcher default is only a fallback."""
    _write_profile(cap_home, "alpha", cap=2)
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        alpha_ready = kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    # Dispatcher says 1, alpha says 2 → alpha's 2 wins: the row dispaches.
    res, spawned = _dispatch(None, max_in_progress_per_profile=1)
    assert spawned == [alpha_ready]


def test_dispatcher_cap_applies_when_profile_config_is_absent(cap_home):
    """A profile with no cap of its own inherits the dispatcher-level value."""
    _write_profile(cap_home, "alpha")  # identity marker, no kanban section
    kb.create_board("second")

    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    res, spawned = _dispatch(None, max_in_progress_per_profile=1)
    assert spawned == []
    assert _capped_assignees(res) == ["alpha"]


def test_no_cap_anywhere_means_no_cap(cap_home):
    """Documented default: cap absent in both places → fan-out as before."""
    _write_profile(cap_home, "alpha")
    kb.create_board("second")

    _start_running("second", "alpha-busy-1", "alpha")
    _start_running("second", "alpha-busy-2", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-a", assignee="alpha")
        kb.create_task(conn, title="alpha-b", assignee="alpha")

    res, spawned = _dispatch(None)
    assert len(spawned) == 2
    assert res.skipped_per_profile_capped == []


# ---------------------------------------------------------------------------
# 6. the cross-board registry helper itself
# ---------------------------------------------------------------------------


def test_count_running_by_profile_other_boards(cap_home):
    """Aggregates running counts per assignee across the other boards."""
    _write_profile(cap_home, "alpha")
    _write_profile(cap_home, "beta")
    kb.create_board("second")
    kb.create_board("third")

    _start_running("second", "alpha-1", "alpha")
    _start_running("second", "alpha-2", "alpha")
    _start_running("third", "beta-1", "beta")
    # A running row on the default board itself must be excluded.
    _start_running(None, "alpha-local", "alpha")

    counts = kbd.count_running_tasks_by_profile_other_boards()
    assert counts == {"alpha": 2, "beta": 1}

    # Board-scoped: counting FROM ``second`` excludes it, keeps the rest.
    counts_from_second = kbd.count_running_tasks_by_profile_other_boards("second")
    assert counts_from_second == {"alpha": 1, "beta": 1}


def test_count_running_by_profile_other_boards_fails_open(cap_home, monkeypatch):
    """A broken board enumeration must not brick dispatch (empty dict)."""
    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert kbd.count_running_tasks_by_profile_other_boards() == {}


def test_dispatch_fails_open_when_board_enumeration_breaks(cap_home, monkeypatch):
    """With the cross-board count unreadable, the LOCAL count still applies."""
    _write_profile(cap_home, "alpha")
    kb.create_board("second")
    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    monkeypatch.setattr(
        kb, "list_boards",
        lambda **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    res, spawned = _dispatch(None, max_in_progress_per_profile=1)
    # The other board's worker is invisible; the local count (0) allows it.
    assert len(spawned) == 1


# ---------------------------------------------------------------------------
# 7. the assignee's own config read never kills the tick
# ---------------------------------------------------------------------------


def test_config_plane_outage_during_cap_read_never_kills_the_tick(cap_home, monkeypatch):
    """A SystemExit-class config outage reading the assignee's own cap degrades
    to the dispatcher-level cap — the tick returns, nothing escapes."""
    from hermes_cli import config_backend
    from hermes_cli.config_backend import ConfigBackendUnavailable

    _write_profile(cap_home, "alpha")
    profile_home = cap_home / "profiles" / "alpha"
    kb.create_board("second")
    _start_running("second", "alpha-busy-elsewhere", "alpha")
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="alpha-ready-here", assignee="alpha")

    backend = config_backend.get_config_backend()
    reads = {"read_user_doc", "read_user_doc_readonly", "read_user_layer",
             "version", "probe_readable", "locked"}

    class PlaneDown:
        def __getattr__(self, name):
            def read(home, *args, **kwargs):
                if Path(home) == profile_home:
                    raise ConfigBackendUnavailable("config plane unreachable")
                return getattr(backend, name)(home, *args, **kwargs)
            return read if name in reads else getattr(backend, name)

    monkeypatch.setattr(config_backend, "get_config_backend", PlaneDown)

    # No SystemExit escapes dispatch_once; the outage degrades to the
    # dispatcher-level cap (1), so alpha stays capped behind its other-board
    # worker exactly as it would with the plane healthy.
    res, spawned = _dispatch(None, max_in_progress_per_profile=1)
    assert spawned == []
    assert _capped_assignees(res) == ["alpha"]
    assert res.skipped_per_profile_capped[0][2] == 1