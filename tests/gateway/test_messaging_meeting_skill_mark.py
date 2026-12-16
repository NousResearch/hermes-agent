"""WORK-043 on messaging: a ``/meeting-action-items`` rewrite, a channel-bound preload or a webhook route puts the
meeting skill's content into the turn text without ``skill_view``. The turn marks its session from the loader's
result before running, and withholds the content when the mark fails. Real profile store, real meeting tags."""

import asyncio

import pytest

from agent.meeting_recall import is_meeting
from gateway.platforms.event import MessageEvent
from gateway.run_turn_prepare import GatewayTurnPrepareMixin
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

mark = GatewayTurnPrepareMixin._hmwa_mark_meeting_session


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope()) as store:
        for sid in ("s_meet", "s_plain"):
            seed_session(store, sid, "telegram")
        yield store


def test_loader_result_marks_meeting_session_and_failed_mark_withholds(store):
    # The loader's canonical names (a plugin-qualified one too) mark the session before the turn runs.
    assert asyncio.run(mark("s_meet", ["plain-fixture", "plugin:hermes-meetings:meeting-action-items"]))
    assert is_meeting(store, "s_meet")
    # Ordinary control: a plain skill is no meeting signal, nor is a meeting skill named only in typed text.
    assert asyncio.run(mark("s_plain", ["plain-fixture"]))
    assert not is_meeting(store, "s_plain")
    # A session the store cannot mark refuses: the caller serves no content.
    assert asyncio.run(mark("s_missing", ["meeting-action-items"])) is False


def test_loaded_skills_survive_the_admission_envelope():
    """An admitted turn runs from its durable row: the field must round-trip like ``auto_skill``."""
    from gateway.session_envelope import _CONTEXT_FIELDS
    assert "loaded_skills" in _CONTEXT_FIELDS
    event = MessageEvent(text="x", loaded_skills=["meeting-action-items"])
    assert MessageEvent(text="x", **{name: getattr(event, name) for name in _CONTEXT_FIELDS}).loaded_skills == [
        "meeting-action-items"]
