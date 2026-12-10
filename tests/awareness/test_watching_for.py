"""Behaviour contract for "what you asked Hermes to keep an eye on" in the triage "about you" block.

Built in code from the user's own words: their memory entries and their own recent chat messages that
ask to be told about something, never a scheduled run's prompt or the awareness thread's quoted mail;
a request made in one of the user's turns counts from the next batch.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from awareness.consent import WatchAccount, set_watching
from awareness.triage import about_user
from awareness.watching_for import asked_for, note_request
from hermes_time import now as hermes_now


def _chat(session_id: str, source: str, text: str) -> None:
    from awareness.session import open_store
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    store = open_store()
    try:
        store.sessions.create(NewSession(session_id=SessionId(session_id), source=source))
        store.messages.append(SessionId(session_id), NewMessage.from_live({"role": "user", "content": text}))
    finally:
        store.close()


def test_the_about_block_names_what_the_user_asked_to_be_told_about():
    from tools import memory_tool

    folder = memory_tool.get_memory_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "USER.md").write_text("Prefers short replies\n§\nI'm waiting on the visa letter from the embassy",
                                    encoding="utf-8")
    _chat("own-chat", "cli", "Tell me when Dana's signed contract arrives, thanks")
    _chat("a-job", "cron", "Let me know when the invoice from Initech arrives")  # a job's prompt, not the user now
    _chat("own-chat-2", "cli", "Tell me when you're done with the refactor")  # Hermes's own task, not a watch

    asked = json.loads(about_user(hermes_now())).get("asked_to_watch_for")
    assert asked == ["Dana's signed contract arrives", "the visa letter from the embassy"]

    set_watching(WatchAccount.parse("gmail"), True)
    agent = SimpleNamespace(platform="cli", session_id="own-chat-3")
    note_request(agent, "Ping me when the lease renewal from Acme Realty comes in")
    assert json.loads(about_user(hermes_now()))["asked_to_watch_for"][0] == "the lease renewal from Acme Realty comes in"


def test_only_requests_to_be_told_are_read():
    assert asked_for("keep an eye out for the Q3 budget approval.") == "the Q3 budget approval"
    assert asked_for("Can you summarise this thread?") is None
