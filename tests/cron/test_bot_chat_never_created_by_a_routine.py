"""A routine never creates a Bot Chat (Teknium's ruling): a bot's chat is made with the bot. A
``bot-chat`` delivery to a profile with no canonical chat lands in the Inbox as an ordinary run item,
with one warning, and no session titled "Bot Chat" appears.

Real: the scheduler's ``_deliver_result``, the Inbox filing (``cron.inbox.file_run``) and the
profile's store. Seam: the gateway config (no platforms) and the owner discovery, which would hand
the run to the deliver door that mints a missing chat.
"""
import logging

from bots import live_delivery as mailbox
from cron import scheduler_delivery as delivery


def test_a_routine_on_a_bot_with_no_bot_chat_creates_none_and_lands_in_the_inbox(monkeypatch, caplog):
    from cron import jobs
    from cron.inbox import INBOX_MARKER
    from gateway import config
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    monkeypatch.setattr(config, "load_gateway_config", lambda: None)
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    door = []
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: door.append(home) or {"session_id": ""})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", lambda *a, **k: door.append("minted") or {})
    store = open_persistence(profile_scope())
    store.sessions.create(NewSession(session_id=SessionId("cron_weather_1"), source="cron",
                                     model_config={"cron_job_id": "weather"}))
    monkeypatch.setattr("cron.inbox._run_session", lambda store, job: "cron_weather_1")

    job = dict(id="weather", name="Morning weather", execution_id="run-1", deliver="bot-chat")
    with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
        assert delivery._deliver_result(job, "Sunny, 21C.") is None

    assert door == []  # the deliver door, which mints a missing chat, is never reached
    assert store.sessions.get_by_title("Bot Chat") is None
    assert (store.sessions.get("cron_weather_1").model_config or {}).get(INBOX_MARKER, {}).get("job_name") == \
        "Morning weather"
    assert sum("has no Bot Chat" in r.getMessage() for r in caplog.records) == 1
