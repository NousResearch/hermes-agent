"""CAS-safe amendment of a task's PR completion contract."""
from __future__ import annotations

import hashlib
import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    kb.init_db()
    return home


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _events(conn, task_id):
    return [
        (row["kind"], json.loads(row["payload"]) if row["payload"] else {})
        for row in conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id=? ORDER BY id",
            (task_id,),
        )
    ]


def test_amend_contract_writes_before_image_and_hash_only_audit(kanban_home):
    with connect() as conn:
        task_id = kb.create_task(conn, title="publish", completion_contract="acme/old")
        assert kb.amend_completion_contract(
            conn, task_id, new_contract="acme/new",
            expected_contract_hash=_digest("acme/old"), actor="owner",
        )
        task = kb.get_task(conn, task_id)
        assert task.completion_contract == "acme/new"
        kinds = _events(conn, task_id)
        before = next(payload for kind, payload in kinds if kind == "contract_amendment_before")
        audit = next(payload for kind, payload in kinds if kind == "contract_amended")
        assert before == {
            "field": "completion_contract", "value": "acme/old",
            "sha256": _digest("acme/old"), "actor": "owner",
        }
        assert audit == {
            "field": "completion_contract", "old_sha256": _digest("acme/old"),
            "new_sha256": _digest("acme/new"), "actor": "owner",
        }
        assert [kind for kind, _ in kinds][-2:] == [
            "contract_amendment_before", "contract_amended",
        ]


def test_amend_contract_rejects_stale_hash_and_unknown_task(kanban_home):
    with connect() as conn:
        task_id = kb.create_task(conn, title="stale", completion_contract="acme/old")
        assert not kb.amend_completion_contract(
            conn, task_id, new_contract="acme/new",
            expected_contract_hash=_digest("acme/other"),
        )
        assert not kb.amend_completion_contract(
            conn, "missing", new_contract="acme/new",
            expected_contract_hash=_digest("local-only"),
        )
        assert kb.get_task(conn, task_id).completion_contract == "acme/old"
        assert not any(kind.startswith("contract_amendment") or kind == "contract_amended"
                       for kind, _ in _events(conn, task_id))


def test_amend_contract_rejects_invalid_hash_contract_and_noop(kanban_home):
    with connect() as conn:
        task_id = kb.create_task(conn, title="validation", completion_contract="acme/old")
        with pytest.raises(ValueError, match="lowercase SHA-256"):
            kb.amend_completion_contract(
                conn, task_id, new_contract="acme/new", expected_contract_hash="not-a-hash",
            )
        with pytest.raises(ValueError, match="completion_contract"):
            kb.amend_completion_contract(
                conn, task_id, new_contract="../bad", expected_contract_hash=_digest("acme/old"),
            )
        assert not kb.amend_completion_contract(
            conn, task_id, new_contract="acme/old",
            expected_contract_hash=_digest("acme/old"),
        )
        assert kb.get_task(conn, task_id).completion_contract == "acme/old"


def test_amend_contract_refuses_live_and_terminal_tasks(kanban_home):
    with connect() as conn:
        live_id = kb.create_task(conn, title="live", completion_contract="acme/old")
        claimed = kb.claim_task(conn, live_id)
        assert claimed is not None
        assert not kb.amend_completion_contract(
            conn, live_id, new_contract="acme/new",
            expected_contract_hash=_digest("acme/old"),
        )
        assert kb.get_task(conn, live_id).completion_contract == "acme/old"

        done_id = kb.create_task(conn, title="done", completion_contract="acme/old")
        assert kb.complete_task(conn, done_id, summary="completed")
        assert not kb.amend_completion_contract(
            conn, done_id, new_contract="acme/new",
            expected_contract_hash=_digest("acme/old"),
        )
        assert kb.get_task(conn, done_id).completion_contract == "acme/old"


def test_amend_contract_rolls_back_before_image_when_audit_write_fails(kanban_home):
    with connect() as conn:
        task_id = kb.create_task(conn, title="rollback", completion_contract="acme/old")
        conn.execute("""
            CREATE TRIGGER reject_contract_audit
            BEFORE INSERT ON task_events
            WHEN NEW.kind = 'contract_amended'
            BEGIN SELECT RAISE(ABORT, 'injected audit failure'); END
        """)
        with pytest.raises(Exception, match="injected audit failure"):
            kb.amend_completion_contract(
                conn, task_id, new_contract="acme/new",
                expected_contract_hash=_digest("acme/old"),
            )
        assert kb.get_task(conn, task_id).completion_contract == "acme/old"
        assert not any(kind in {"contract_amendment_before", "contract_amended"}
                       for kind, _ in _events(conn, task_id))
