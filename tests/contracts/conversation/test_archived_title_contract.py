"""Contract for a user's rename onto a title an archived chat holds (#169404): which archived rows give it up and what they are called afterwards."""

from __future__ import annotations

import pytest

from persistence import SessionId
from persistence.conversation.sessions import (
    CANONICAL_BOT_CHAT_TITLE,
    MAX_TITLE_LENGTH,
    NewSession,
    TitleConflict,
    TitleSource,
)


def _new(session_id: str) -> NewSession:
    return NewSession(session_id=SessionId(session_id), source="cli")


@pytest.mark.parametrize("idle_sweep", [False, True])
def test_user_rename_takes_a_title_from_an_archived_chat(backend, scope_a, idle_sweep):
    """The holder is archived, so the user cannot see it to free the name."""
    sessions = (store := backend.open(scope_a)).sessions
    old, new, newer = (SessionId(f"sess-prev-{name}") for name in ("old", "new", "newer"))
    for sid in (old, new, newer):
        sessions.create(_new(sid))
    archive = store.maintenance.auto_archive_lineage if idle_sweep else (lambda sid: sessions.set_archived(sid, True))
    sessions.set_title(old, "Finance")
    archive(old)
    # CONTRACT: an automatic title never takes the name; a user's rename does.
    with pytest.raises(TitleConflict):
        sessions.set_auto_title(new, "Finance", source=TitleSource.LLM)
    assert sessions.set_title(new, "Finance") is True
    # CONTRACT: the title opens the renamed chat; the archived one stays archived and opens by its new title.
    assert sessions.resolve_by_title("Finance") == new
    assert sessions.resolve_by_title("Finance (previous)") == old
    assert (sessions.get(old).archived, sessions.get(old).title_source) == (True, TitleSource.USER)
    # CONTRACT: unarchiving keeps both titles.
    sessions.set_archived(old, False)
    assert (sessions.get_title(old), sessions.get_title(new)) == ("Finance (previous)", "Finance")
    # CONTRACT: a visible holder still refuses.
    with pytest.raises(TitleConflict):
        sessions.set_title(newer, "Finance")


@pytest.mark.parametrize("idle_sweep", [False, True])
@pytest.mark.parametrize("title", ["Finance", "x" * MAX_TITLE_LENGTH], ids=["short", "longest"])
def test_every_chat_that_gave_up_the_same_title_opens_by_its_own(backend, scope_a, idle_sweep, title):
    sessions = (store := backend.open(scope_a)).sessions
    archive = store.maintenance.auto_archive_lineage if idle_sweep else (lambda sid: sessions.set_archived(sid, True))
    chats = [SessionId(f"sess-reuse-{number}") for number in range(4)]
    for reuses, sid in enumerate(chats):
        sessions.create(_new(sid))
        assert sessions.set_title(sid, title) is True
        # CONTRACT: after each reuse every title is distinct, within the cap, and opens the chat that shows it.
        shown = {sessions.get_title(chat): chat for chat in chats[:reuses + 1]}
        assert len(shown) == reuses + 1 and max(map(len, shown)) <= MAX_TITLE_LENGTH
        assert {name: sessions.resolve_by_title(name) for name in shown} == shown
        archive(sid)


def test_user_rename_fits_the_archived_title_and_spares_hidden_and_bot_chats(backend, scope_a):
    store_a = backend.open(scope_a)
    sessions = store_a.sessions
    renamed = SessionId("sess-prev-renamed")
    sessions.create(_new(renamed))
    # CONTRACT: the archived chat's new title stays within the cap.
    sessions.create(_new("sess-prev-long"))
    sessions.set_title(SessionId("sess-prev-long"), "x" * MAX_TITLE_LENGTH)
    sessions.set_archived(SessionId("sess-prev-long"), True)
    assert sessions.set_title(renamed, "x" * MAX_TITLE_LENGTH) is True
    moved = sessions.get_title(SessionId("sess-prev-long"))
    assert moved.startswith("xxx") and moved.endswith(" (previous)") and len(moved) <= MAX_TITLE_LENGTH
    # CONTRACT: a hidden row's title is its identity, and "Bot Chat" keeps its own release rule.
    sessions.create(_new("sess-prev-room"))
    sessions.set_title(SessionId("sess-prev-room"), "Group: r1")
    sessions.set_hidden(SessionId("sess-prev-room"), True)
    sessions.set_archived(SessionId("sess-prev-room"), True)
    bot = SessionId("sess-prev-bot")
    sessions.create(_new(bot))
    sessions.set_title(bot, CANONICAL_BOT_CHAT_TITLE)
    store_a.maintenance.auto_archive_lineage(bot)
    for title in ("Group: r1", CANONICAL_BOT_CHAT_TITLE):
        with pytest.raises(TitleConflict):
            sessions.set_title(renamed, title)
