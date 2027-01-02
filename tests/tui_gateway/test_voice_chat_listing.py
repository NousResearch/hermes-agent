"""A voice-only chat: the chat of a Desktop call the live voice answered itself.

It has no message (its spoken lines are display rows the client keeps, never model history), yet it is a
chat the user had. The Desktop names it with ``session.mutate rename`` + ``voice_chat``: the title lands at
derived authority and the row is marked so the listing's message floor admits it.
"""

import pytest

from persistence.authority.runtime import parse_mutation
from persistence.conversation.sessions import SessionQuery, SessionWindow, TitleSource
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority import _mutation
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.sessions import (
    count_empty_sessions, create_session, end_session, get_session, list_sessions_rich,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    database = open_persistence(profile_scope(home=tmp_path))
    try:
        yield database
    finally:
        database.close()


@pytest.fixture
def holder(db):
    holder = raw_holder(db)
    create_session(holder, "voice-chat-1", "desktop")
    return holder


def _rename(holder, session_id: str, payload: dict, request_id: str = "r1") -> dict:
    epoch = begin_runtime_epoch(holder, instance_id="boot")
    parse_mutation("rename", payload)  # the wire's own validation
    return _mutation.mutate_runtime_session(
        holder, epoch=epoch, principal_id="human", session_id=session_id, request_id=request_id,
        expected_revision=get_session(holder, session_id)["runtime_revision"], operation="rename", payload=payload)[0]


def _listed(holder) -> set[str]:
    return {row["id"] for row in list_sessions_rich(holder, min_message_count=1)}


def test_voice_chat_is_titled_derived_and_listed_with_no_message(db, holder):
    result = _rename(holder, "voice-chat-1", {"title": "What's the tallest mountain in Japan", "voice_chat": True})

    assert result["title"] == "What's the tallest mountain in Japan"
    assert db.sessions.get_title_source("voice-chat-1") is TitleSource.DERIVED
    assert db.sessions.get_model_config_value("voice-chat-1", "_voice_chat") is True
    assert "voice-chat-1" in _listed(holder)
    # The row says so, for clients that keep a listed row on the same floor.
    entries = db.sessions.list_sessions(SessionQuery(min_message_count=1), SessionWindow(limit=5), compact_rows=True)
    assert {entry.as_list_row()["id"]: entry.as_list_row().get("_voice_chat") for entry in entries} == {"voice-chat-1": True}


def test_a_plain_rename_of_an_empty_draft_stays_out_of_the_listing(db, holder):
    _rename(holder, "voice-chat-1", {"title": "Named draft"})

    assert db.sessions.get_title_source("voice-chat-1") is TitleSource.USER
    assert "voice-chat-1" not in _listed(holder)


def test_a_voice_chat_named_like_another_chat_takes_the_next_number(db, holder):
    create_session(holder, "other-chat", "desktop")
    _rename(holder, "other-chat", {"title": "Hi there", "voice_chat": True})

    result = _rename(holder, "voice-chat-1", {"title": "Hi there", "voice_chat": True}, request_id="r2")

    assert result["title"] == "Hi there #2"
    assert _listed(holder) >= {"voice-chat-1", "other-chat"}


def test_a_later_auto_title_still_replaces_it(db, holder):
    _rename(holder, "voice-chat-1", {"title": "Hey there", "voice_chat": True})

    assert db.sessions.set_auto_title("voice-chat-1", "Mount Fuji facts", source=TitleSource.LLM)
    assert db.sessions.get_title("voice-chat-1") == "Mount Fuji facts"


def test_a_chat_already_named_after_its_opener_keeps_that_name(db, holder):
    db.sessions.set_auto_title("voice-chat-1", "Mount Fuji", source=TitleSource.DERIVED)
    _rename(holder, "voice-chat-1", {"title": "Hey there", "voice_chat": True})

    assert db.sessions.get_title("voice-chat-1") == "Mount Fuji"


def test_voice_chat_is_only_a_true_flag_on_a_rename():
    for payload in (
        {"title": "x", "voice_chat": False},
        {"title": "x", "voice_chat": "yes"},
        {"voice_chat": True},
        {"title": "  ", "voice_chat": True},
    ):
        with pytest.raises(AuthorityRefusal):
            parse_mutation("rename", payload)


def test_an_ended_voice_chat_keeps_its_name_and_is_never_swept_as_empty(db, holder):
    _rename(holder, "voice-chat-1", {"title": "Hi there", "voice_chat": True})
    end_session(holder, "voice-chat-1", "tui_close")
    create_session(holder, "abandoned", "desktop")
    end_session(holder, "abandoned", "tui_close")

    # An abandoned empty chat is what the sweep takes; the voice chat is a chat the user had.
    assert count_empty_sessions(holder) == 1
    create_session(holder, "next-call", "desktop")
    result = _rename(holder, "next-call", {"title": "Hi there", "voice_chat": True}, request_id="r2")

    assert result["title"] == "Hi there #2"
    assert db.sessions.get_title("voice-chat-1") == "Hi there"


def test_a_name_the_user_chose_stays_theirs_when_the_voice_chat_flag_follows(db, holder):
    _rename(holder, "voice-chat-1", {"title": "My owl notes"})
    _rename(holder, "voice-chat-1", {"title": "My owl notes", "voice_chat": True}, request_id="r2")

    assert db.sessions.get_title_source("voice-chat-1") is TitleSource.USER
    assert "voice-chat-1" in _listed(holder)


def test_the_voice_chat_clears_only_the_one_message_floor(db, holder):
    _rename(holder, "voice-chat-1", {"title": "Owls", "voice_chat": True})

    assert "voice-chat-1" in _listed(holder)
    assert "voice-chat-1" not in {row["id"] for row in list_sessions_rich(holder, min_message_count=5)}


def test_only_a_true_marker_lists_an_empty_chat(db, holder):
    db.sessions.patch_model_config("voice-chat-1", {"_voice_chat": "yes"})

    assert "voice-chat-1" not in _listed(holder)


def test_a_refused_chosen_name_still_lists_the_voice_chat_under_its_cheap_name(db, holder):
    create_session(holder, "other-chat", "desktop")
    _rename(holder, "other-chat", {"title": "Taken name"})

    with pytest.raises(ValueError, match="already in use"):  # the authority answers it admission_conflict
        _rename(holder, "voice-chat-1", {"title": "Taken name"})
    _rename(holder, "voice-chat-1", {"title": "Tell me about owls", "voice_chat": True}, request_id="r2")

    assert db.sessions.get_title("voice-chat-1") == "Tell me about owls"
    assert "voice-chat-1" in _listed(holder)
