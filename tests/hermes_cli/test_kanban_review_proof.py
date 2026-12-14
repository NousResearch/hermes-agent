"""K-A2 — proof gate for review handoffs.

A card that declares code work (``Preflight: code``) — or a handoff that
declares ``changed_files`` — must carry the proof that was executed
(``changed_files`` + ``checks_run`` + ``limits``) before it can enter the
review column. Read-only / docs / tests-only cards must name their proof type
explicitly (``checks_run=["none: lecture seule — ..."]``). A handoff without
proof is REFUSED: the card stays with the implementer, one
``review_proof_refused`` event records why, and nothing is invented. Legacy
cards whose handoff declares no file change keep the old behaviour, so the
existing board corpus is not blocked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_review_proof as krp

_CODE_BODY = """Do the thing.
Preflight: code
Workspace: /repo
Authorized files: hermes_cli/kanban_*.py
Test command: scripts/run_tests.sh tests/hermes_cli/test_kanban_review_proof.py
Verification criteria: the referenced tests pass
"""

_READONLY_BODY = """Audit the vault.
Preflight: readonly
"""

_LEGACY_BODY = "Operational card, no contract marker."


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB and two installed profiles."""
    home = tmp_path / ".hermes"
    home.mkdir()
    for name in ("worker", "reviewer"):
        (home / "profiles" / name).mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return home


def _claimed(conn, body):
    """Create a card and claim it, as a dispatcher-spawned worker would."""
    tid = kb.create_task(conn, title="demo", body=body, assignee="worker")
    kb.claim_task(conn, tid)
    task = kb.get_task(conn, tid)
    assert task is not None and task.current_run_id is not None
    return tid, task.current_run_id


def _request_review(conn, tid, run_id, metadata, *, summary="implementation done"):
    return kb.request_review(
        conn,
        tid,
        summary=summary,
        metadata=metadata,
        reviewer="reviewer",
        expected_run_id=run_id,
        with_reason=True,
    )


def _events(conn, tid, kind=None):
    rows = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id",
        (tid,),
    ).fetchall()
    out = [
        (r["kind"], json.loads(r["payload"]) if r["payload"] else None) for r in rows
    ]
    if kind is not None:
        out = [event for event in out if event[0] == kind]
    return out


def _status(conn, tid):
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()
    return row["status"]


# --- pure gate decisions ---------------------------------------------------


def test_legacy_handoff_without_file_claim_is_not_gated():
    assert krp.review_proof_check(_LEGACY_BODY, None) is None
    assert (
        krp.review_proof_check(_LEGACY_BODY, {"hermes_teammates": {"run_id": "tm_x"}})
        is None
    )


def test_code_card_requires_files_checks_and_limits():
    refusal = krp.review_proof_check(_CODE_BODY, {"changed_files": ["a.py"]})
    assert refusal is not None
    assert set(refusal["required"]) == {"checks_run", "limits"}


def test_marker_never_covers_a_code_handoff():
    refusal = krp.review_proof_check(
        _CODE_BODY,
        {
            "changed_files": ["a.py"],
            "checks_run": ["none: lecture seule"],
            "limits": ["x"],
        },
    )
    assert refusal is not None and refusal["code"] == krp.REFUSE_CHECKS_RUN_MISSING


def test_readonly_marker_is_accepted_by_the_pure_gate():
    assert (
        krp.review_proof_check(
            _READONLY_BODY,
            {"checks_run": ["none: lecture seule — inventaire du vault"]},
        )
        is None
    )


def test_french_limits_spelling_is_accepted():
    assert (
        krp.review_proof_check(
            _CODE_BODY,
            {
                "changed_files": ["a.py"],
                "checks_run": ["pytest -q -> 3 passed"],
                "limites": ["pas d'E2E"],
            },
        )
        is None
    )


# --- the transition on a temp board ----------------------------------------


def test_valid_code_handoff_is_accepted(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": ["hermes_cli/kanban_review_proof.py"],
                "checks_run": [
                    "scripts/run_tests.sh tests/hermes_cli/test_kanban_review_proof.py -> 12/12 verts"
                ],
                "limits": ["no live-board E2E in this run"],
            },
        )
        assert ok is True, reason
        assert _status(conn, tid) == "review"
        assert _events(conn, tid, "review_requested")


def test_empty_checks_are_refused_and_the_card_stays_with_the_implementer(
    kanban_home: Path,
) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": ["hermes_cli/kanban_review_proof.py"],
                "checks_run": [],
            },
        )
        assert ok is False
        assert "checks_run" in reason
        # The card stays with the implementer: same status, same live run.
        assert _status(conn, tid) == "running"
        task = kb.get_task(conn, tid)
        assert task is not None and task.current_run_id == run_id
        refusals = _events(conn, tid, "review_proof_refused")
        assert len(refusals) == 1
        payload = refusals[0][1]
        assert payload["code"] == krp.REFUSE_CHECKS_RUN_MISSING
        assert payload["required"] == ["checks_run"]
        assert payload["mode"] == "code"
        assert not _events(conn, tid, "review_requested")


def test_readonly_marker_is_accepted(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _READONLY_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {"checks_run": ["none: lecture seule — inventaire du vault"]},
        )
        assert ok is True, reason
        assert _status(conn, tid) == "review"


def test_readonly_without_marker_is_refused(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _READONLY_BODY)
        ok, reason = _request_review(conn, tid, run_id, {})
        assert ok is False
        assert "checks_run" in reason
        assert _status(conn, tid) == "running"
        payload = _events(conn, tid, "review_proof_refused")[0][1]
        assert payload["code"] == krp.REFUSE_PROOF_MARKER_MISSING


def test_existing_non_code_corpus_handoff_is_not_blocked(kanban_home: Path) -> None:
    """A legacy operational card (the shape the board corpus already uses) still goes to review."""
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _LEGACY_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "hermes_teammates": {"run_id": "tm_x", "teammate": "worker"},
            },
        )
        assert ok is True, reason
        assert _status(conn, tid) == "review"


def test_legacy_card_that_declares_files_must_prove_them(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _LEGACY_BODY)
        ok, reason = _request_review(conn, tid, run_id, {"changed_files": ["a.py"]})
        assert ok is False
        assert "checks_run" in reason
        assert _status(conn, tid) == "running"
        payload = _events(conn, tid, "review_proof_refused")[0][1]
        # Both proof pieces missing -> combined code, and the named keys say what to add.
        assert payload["code"] == krp.REFUSE_CODE_PROOF_MISSING
        assert set(payload["required"]) == {"checks_run", "limits"}


def test_code_card_without_limits_is_refused(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": ["a.py"],
                "checks_run": ["pytest -q -> 3 passed"],
            },
        )
        assert ok is False
        assert "limits" in reason
        payload = _events(conn, tid, "review_proof_refused")[0][1]
        assert payload["code"] == krp.REFUSE_LIMITS_MISSING


def test_code_card_without_changed_files_is_refused(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "checks_run": ["pytest -q -> 3 passed"],
                "limits": ["pas d'E2E"],
            },
        )
        assert ok is False
        assert "changed_files" in reason
        payload = _events(conn, tid, "review_proof_refused")[0][1]
        assert payload["code"] == krp.REFUSE_CHANGED_FILES_MISSING


def test_malformed_changed_files_is_refused(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": {"a.py": True},
                "checks_run": ["pytest -q -> 3 passed"],
                "limits": ["pas d'E2E"],
            },
        )
        assert ok is False
        assert "changed_files" in reason
        payload = _events(conn, tid, "review_proof_refused")[0][1]
        assert payload["code"] == krp.REFUSE_CHANGED_FILES_INVALID


def test_dict_form_checks_entries_are_accepted(kanban_home: Path) -> None:
    """The board corpus stores checks as {cmd, result} dicts — those count as evidence."""
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": ["a.py"],
                "checks_run": [{"cmd": "pytest -q", "result": "3 passed"}],
                "limits": ["pas d'E2E"],
            },
        )
        assert ok is True, reason
        assert _status(conn, tid) == "review"


def test_empty_checks_on_a_legacy_card_are_refused(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _LEGACY_BODY)
        ok, reason = _request_review(conn, tid, run_id, {"checks_run": []})
        assert ok is False
        assert "checks_run" in reason
        assert _status(conn, tid) == "running"


def test_a_refused_handoff_can_be_retried_with_the_proof(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid, run_id = _claimed(conn, _CODE_BODY)
        ok, _ = _request_review(conn, tid, run_id, {"changed_files": ["a.py"]})
        assert ok is False
        ok, reason = _request_review(
            conn,
            tid,
            run_id,
            {
                "changed_files": ["a.py"],
                "checks_run": ["pytest -q -> 3 passed"],
                "limits": ["pas d'E2E"],
            },
        )
        assert ok is True, reason
        assert _status(conn, tid) == "review"
        assert len(_events(conn, tid, "review_proof_refused")) == 1
