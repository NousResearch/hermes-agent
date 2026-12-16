"""A Kanban card whose skills load the meeting skill tags the card's own session in the real profile store
before the worker renders it (``tools.meeting_ingest``, WORK-043): the owner writes the tag, the worker turn
refuses to run when its session is not tagged. Ordinary cards never mark."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.meeting_recall import is_meeting
from gateway import session_kanban
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def _skill(home, name, body):
    (home / "skills" / name).mkdir(parents=True)
    (home / "skills" / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: fixture\n---\n\n# {name}\n{body}\n", encoding="utf-8")


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    _skill(home, "meeting-action-items", "MEETING_BODY")
    _skill(home, "plain-fixture", "PLAIN_BODY meeting-action-items")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope()) as store:
        for sid in ("card_meet", "card_plain"):
            seed_session(store, sid, "kanban")
        yield store


def test_owner_tags_a_meeting_card_session_and_refuses_when_it_cannot(store):
    authority = SimpleNamespace()
    mark = session_kanban._mark_meeting_card
    asyncio.run(mark(authority, store, "card_plain", ["plain-fixture"]))
    assert not is_meeting(store, "card_plain")
    asyncio.run(mark(authority, store, "card_meet", ["plain-fixture", "meeting-action-items"]))
    assert is_meeting(store, "card_meet")
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        asyncio.run(mark(authority, store, "card_missing", ["meeting-action-items"]))


class _Agent:
    def __init__(self, session_id, store):
        self.session_id, self._session_db, self.prompts = session_id, store, []

    def run_conversation(self, message, conversation_history=None, turn_author=None):
        self.prompts.append(message)
        return {"final_response": "ok", "messages": []}


def test_worker_turn_runs_only_in_a_tagged_session(store, monkeypatch):
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda context: True)
    monkeypatch.setattr("agent.kanban_turn_recovery.recover_failed_kanban_turns", lambda *a, **k: None)

    def run(sid, skills):
        context = {"skills": skills, "context": "", "goal_mode": False, "task_id": "t1"}
        agent = _Agent(sid, store)
        session_kanban._run_task_turns(agent, {"text": "work", "policy": {"kanban_json": json.dumps(context)}},
                                       [], context)
        return agent.prompts

    assert "PLAIN_BODY" in run("card_plain", ["plain-fixture"])[0]
    assert not is_meeting(store, "card_plain")
    assert "MEETING_BODY" in run("card_meet", ["meeting-action-items"])[0]
    assert is_meeting(store, "card_meet")
    with pytest.raises(ValueError, match="kanban_meeting_skill_unmarked"):
        run("card_missing", ["meeting-action-items"])
