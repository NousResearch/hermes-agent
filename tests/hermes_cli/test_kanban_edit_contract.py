"""``hermes kanban edit --completion-contract``: the completion contract is a
gate, not a task field, so changing it after creation is validated, audited as a
``completion_contract_changed`` event, and refused while a live worker claim owns
the card (issue #121391).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_db_contract_edit import set_completion_contract


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    return home


def _contract(conn, task_id: str):
    return conn.execute(
        "SELECT completion_contract FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()[0]


def _contract_events(conn, task_id: str) -> list:
    return [
        e
        for e in kb.list_events(conn, task_id)
        if e.kind == "completion_contract_changed"
    ]


def test_edit_downgrades_the_contract_and_audits_it(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="gated", completion_contract="acme/widget")
        assert _contract(conn, task_id) == "acme/widget"

    out = kc.run_slash(f"edit {task_id} --completion-contract local-only")

    assert "Edited" in out
    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == "local-only"
        events = _contract_events(conn, task_id)
    assert len(events) == 1
    assert events[0].payload == {"from": "acme/widget", "to": "local-only"}


def test_edit_tightens_a_local_only_card_to_a_repo(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="loose", completion_contract="local-only")

    kc.run_slash(f"edit {task_id} --completion-contract FMCAdvisors/hermes-agent")

    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == "FMCAdvisors/hermes-agent"
        assert _contract_events(conn, task_id)[0].payload == {
            "from": "local-only",
            "to": "FMCAdvisors/hermes-agent",
        }


def test_edit_accepts_an_exact_pr_url(kanban_home):
    pr = "https://github.com/FMCAdvisors/hermes-agent/pull/42"
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="pr gated")

    kc.run_slash(f"edit {task_id} --completion-contract {pr}")

    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == pr


def test_edit_rejects_a_malformed_contract_without_writing(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="gated", completion_contract="acme/widget")

    out = kc.run_slash(f"edit {task_id} --completion-contract not-a-repo")

    assert "completion_contract must be" in out
    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == "acme/widget"
        assert _contract_events(conn, task_id) == []


def test_edit_contract_is_a_no_op_when_the_value_already_stands(kanban_home):
    """A card that never set a contract is gated exactly like ``local-only``;
    writing that value later changes nothing for the gate, so no event."""
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="ungated")

    out = kc.run_slash(f"edit {task_id} --completion-contract local-only")

    assert "Edited" in out
    with kbc.connect_closing() as conn:
        assert _contract_events(conn, task_id) == []


def test_edit_refuses_a_contract_change_under_a_live_claim(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(
            conn, title="busy", assignee="coder", completion_contract="acme/widget"
        )
        assert kb.claim_task(conn, task_id, claimer="coder") is not None
        # This process stands in for the spawned worker: alive, fingerprinted.
        kbd._set_worker_pid(conn, task_id, os.getpid())

    out = kc.run_slash(f"edit {task_id} --completion-contract local-only")

    assert "live worker claim" in out
    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == "acme/widget"
        assert _contract_events(conn, task_id) == []


def test_set_completion_contract_raises_for_a_live_claim(kanban_home):
    """The kernel call shares ``complete_task``'s fence, not just the CLI wording."""
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(
            conn, title="busy", assignee="coder", completion_contract="acme/widget"
        )
        assert kb.claim_task(conn, task_id, claimer="coder") is not None
        kbd._set_worker_pid(conn, task_id, os.getpid())

        with pytest.raises(kb.LiveClaimError):
            set_completion_contract(conn, task_id, "local-only")

        assert _contract(conn, task_id) == "acme/widget"


def test_set_completion_contract_accepts_a_claim_without_a_worker(kanban_home):
    """A library/CLI claim that never spawned a worker protects no run."""
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="claimed", completion_contract="acme/widget")
        assert kb.claim_task(conn, task_id, claimer="local") is not None

        assert set_completion_contract(conn, task_id, "local-only") is True

        assert _contract(conn, task_id) == "local-only"


def test_edit_refuses_an_archived_card(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="gone", completion_contract="acme/widget")
        assert kb.archive_task(conn, task_id)

    out = kc.run_slash(f"edit {task_id} --completion-contract local-only")

    assert "unknown id, or an archived card" in out
    with kbc.connect_closing() as conn:
        assert _contract(conn, task_id) == "acme/widget"


def test_edit_of_an_unknown_card_is_refused(kanban_home):
    out = kc.run_slash("edit t_missing --completion-contract local-only")

    assert "unknown id, or an archived card" in out


def test_edit_still_edits_a_field_alongside_the_contract(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="old", completion_contract="acme/widget")

    out = kc.run_slash(
        f"edit {task_id} --title 'new title' --completion-contract local-only"
    )

    assert "Edited" in out
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
        assert (task.title, task.completion_contract) == ("new title", "local-only")
        assert any(e.kind == "edited" for e in kb.list_events(conn, task_id))
