"""`verification_status` resolves a session's whole compression lineage.

Compression ROTATES a conversation's physical ``session_id`` mid-flight, so the edit and
the passing run can land on two different keys. These tests pin the lookup against the
session store's own definition of one conversation (``_LINEAGE_CTE_SQL``): compression
continuations only, so a /branch, delegate or tool fork stays out of scope.

The first two tests are RED controls — an exact-session lookup answers "unverified" for
both, which is what the pre-fix code did.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from agent.verification_evidence import (
    mark_workspace_edited,
    record_terminal_result,
    verification_status,
)


@pytest.fixture(autouse=True)
def _ledger_on(monkeypatch):
    """The ledger is inert unless verify-on-stop is enabled; these tests exercise the ledger."""
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "1")


def _python_project(root: Path) -> None:
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")


def _write_sessions(
    home: Path, rows: dict[str, tuple[str | None, str | None, dict | None]]
) -> None:
    """`state.db` carrying the REAL session-store schema plus one row per id.

    ``rows``: ``id -> (parent_session_id, end_reason, model_config)``. A continuation hop
    needs the PARENT row to have ended with ``end_reason='compression'``.

    The schema comes from the store itself, never a hand-made table: the reader resolves a
    session by joining ``system_prompts``, so a stub without it fails every walk.
    """
    from persistence_assembly import open_persistence, profile_scope

    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True):
        pass  # creates the full schema (system_prompts included); released on exit

    def _depth(sid: str) -> int:
        """Hops from the root, bounded by the row count so a cycle still terminates."""
        seen: list[str] = []
        parent = rows[sid][0]
        while parent is not None and parent in rows and parent not in seen and len(seen) < len(rows):
            seen.append(sid)
            sid, parent = parent, rows[parent][0]
        return len(seen)

    with sqlite3.connect(home / "state.db") as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO sessions"
            " (id, parent_session_id, end_reason, source, started_at, model_config)"
            " VALUES (?, ?, ?, 'cli', ?, ?)",
            [
                (sid, parent, ended, 1_700_000_000.0 + _depth(sid),
                 json.dumps(config) if config else None)
                for sid, (parent, ended, config) in rows.items()
            ],
        )
        conn.commit()


def _passed(session_id: str, cwd: Path) -> None:
    record_terminal_result(
        command="pytest", cwd=cwd, session_id=session_id, exit_code=0, output="3 passed"
    )


def test_rotation_mid_edit_resolves_through_the_lineage(tmp_path, monkeypatch):
    """RED control: the edit is stamped under the id rotation removed, the run under its child."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(session_id="pre-split", cwd=tmp_path, paths=[str(tmp_path / "a.py")])
    _passed("post-split", tmp_path)
    _write_sessions(
        home,
        {
            "current": ("post-split", None, None),
            "post-split": ("pre-split", "compression", None),
            "pre-split": (None, "compression", None),
        },
    )

    status = verification_status(session_id="current", cwd=tmp_path)

    assert status["status"] == "passed", "the split must not orphan the evidence"
    assert status["evidence"]["session_id"] == "post-split"
    assert status["evidence"]["command"] == "pytest"


def test_edit_owner_sees_the_pass_filed_by_its_roll_child(tmp_path, monkeypatch):
    """RED control: the split is DIRECTIONAL — the pass can land downstream of the edit."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(
        session_id="edit-owner", cwd=tmp_path, paths=[str(tmp_path / "a.py")]
    )
    _passed("roll-child", tmp_path)
    _write_sessions(
        home,
        {
            "edit-owner": (None, "compression", None),
            "roll-child": ("edit-owner", None, None),
        },
    )

    status = verification_status(session_id="edit-owner", cwd=tmp_path)

    assert status["status"] == "passed", "a roll must not orphan the downstream pass"
    assert status["evidence"]["session_id"] == "roll-child"


def test_an_unfiled_edit_in_the_lineage_is_not_papered_over(tmp_path, monkeypatch):
    """Widening the lookup must not upgrade a real gap into a pass."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(
        session_id="ancestor", cwd=tmp_path, paths=[str(tmp_path / "a.py")]
    )
    _write_sessions(
        home,
        {
            "current": ("ancestor", None, None),
            "ancestor": (None, "compression", None),
        },
    )

    status = verification_status(session_id="current", cwd=tmp_path)

    assert status["status"] == "unverified"
    assert status["evidence"] is None


def test_an_edit_newer_than_a_lineage_pass_is_stale(tmp_path, monkeypatch):
    """The comparison spans the lineage: a later edit is never masked."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    _passed("roll-child", tmp_path)
    mark_workspace_edited(
        session_id="edit-owner", cwd=tmp_path, paths=[str(tmp_path / "a.py")]
    )
    # Deterministic ordering: the edit is pinned AFTER the evidence rather than relying on
    # two consecutive timestamps differing by a microsecond.
    with sqlite3.connect(home / "verification_evidence.db") as conn:
        conn.execute(
            "UPDATE verification_state SET last_edit_at = ? WHERE session_id = ?",
            ("2099-01-01T00:00:00+00:00", "edit-owner"),
        )
        conn.commit()
    _write_sessions(
        home,
        {
            "edit-owner": (None, "compression", None),
            "roll-child": ("edit-owner", None, None),
        },
    )

    status = verification_status(session_id="edit-owner", cwd=tmp_path)

    assert status["status"] == "stale", "an edit newer than the pass is not a pass"
    assert status["evidence"]["command"] == "pytest"


def test_a_deep_lineage_is_not_truncated(tmp_path, monkeypatch):
    """Termination is the visited set, never a hop count: 70 rotations is not a cycle."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    hops = 70
    _passed(f"s{hops}", tmp_path)
    # A continuation hop needs the PARENT row to have ended on compression: s1..s70 ended,
    # s0 is the live tip.
    rows: dict[str, tuple[str | None, str | None, dict | None]] = {
        f"s{i}": (f"s{i + 1}", None if i == 0 else "compression", None) for i in range(hops)
    }
    rows[f"s{hops}"] = (None, "compression", None)
    _write_sessions(home, rows)

    status = verification_status(session_id="s0", cwd=tmp_path)

    assert status["status"] == "passed", "the deepest row must stay reachable"
    assert status["evidence"]["session_id"] == f"s{hops}"


def test_a_cyclic_chain_terminates_and_still_resolves(tmp_path, monkeypatch):
    """A malformed chain must neither hang the guard nor lose the evidence."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    _passed("b", tmp_path)
    _write_sessions(
        home,
        {
            "a": ("b", "compression", None),
            "b": ("c", "compression", None),
            "c": ("a", "compression", None),
        },
    )

    status = verification_status(session_id="a", cwd=tmp_path)

    assert status["status"] == "passed"
    assert status["evidence"]["session_id"] == "b"


def test_a_child_of_a_non_compression_boundary_is_not_pulled_in(tmp_path, monkeypatch):
    """Negative control: a reset/session-switch child is a different conversation."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(
        session_id="edit-owner", cwd=tmp_path, paths=[str(tmp_path / "a.py")]
    )
    _passed("reset-child", tmp_path)
    _write_sessions(
        home,
        {
            "edit-owner": (None, "session_reset", None),
            "reset-child": ("edit-owner", None, None),
        },
    )

    status = verification_status(session_id="edit-owner", cwd=tmp_path)

    assert status["status"] == "unverified", (
        "another conversation's passing run is not this workspace's evidence"
    )


def test_a_branch_fork_is_not_pulled_in(tmp_path, monkeypatch):
    """Negative control: a /branch child rides a compression edge but is its own conversation."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(
        session_id="edit-owner", cwd=tmp_path, paths=[str(tmp_path / "a.py")]
    )
    _passed("branch-child", tmp_path)
    _write_sessions(
        home,
        {
            "edit-owner": (None, "compression", None),
            "branch-child": ("edit-owner", None, {"_branched_from": "edit-owner"}),
        },
    )

    status = verification_status(session_id="edit-owner", cwd=tmp_path)

    assert status["status"] == "unverified"


def test_absent_state_db_keeps_the_exact_session_behaviour(tmp_path, monkeypatch):
    """Fail-soft: no chain readable -> the pre-existing lookup, unchanged."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    mark_workspace_edited(session_id="s1", cwd=tmp_path, paths=[str(tmp_path / "a.py")])

    assert not (home / "state.db").exists()
    assert verification_status(session_id="s1", cwd=tmp_path)["status"] == "unverified"
    # No chain, no bleed: another id still reads nothing.
    assert verification_status(session_id="other", cwd=tmp_path)["status"] == "unverified"


def test_changed_paths_describe_the_newest_lineage_edit(tmp_path, monkeypatch):
    """A caller with no row of its own still learns what the lineage last changed."""
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _python_project(tmp_path)

    edited = str(tmp_path / "a.py")
    _passed("pre-split", tmp_path)
    mark_workspace_edited(session_id="pre-split", cwd=tmp_path, paths=[edited])
    _write_sessions(
        home,
        {
            "current": ("pre-split", None, None),
            "pre-split": (None, "compression", None),
        },
    )

    status = verification_status(session_id="current", cwd=tmp_path)

    assert status["changed_paths"] == [edited]
