"""A routine never creates a Bot Chat (Teknium's ruling): a bot's chat is made with the bot. A
``bot-chat`` delivery to a profile with no canonical chat lands in the Inbox as an ordinary run item,
with one warning, and no session titled "Bot Chat" appears.

Real: the scheduler's ``_deliver_result``, the Inbox filing (``cron.inbox.file_run``) and the
profile's store. Seam: the gateway config (no platforms) and the owner discovery, which would hand
the run to the deliver door that mints a missing chat.
"""
import logging

import pytest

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


@pytest.mark.parametrize("admitted_before", [False, True])
def test_a_parked_result_whose_bot_chat_is_gone_goes_to_the_inbox_not_a_new_chat(monkeypatch, admitted_before):
    """Parked while the owner was down, then the Bot Chat was deleted or renamed before the drain: the
    recovered result is filed with this fire's own run, and no chat is minted. An id the door already
    admitted (its ack lost) still replays through the door, never twice."""
    import hashlib
    from cron import jobs
    from cron.bot_chat_legacy import defer, drain_legacy_pending
    from cron.inbox import INBOX_MARKER
    from gateway import config
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    monkeypatch.setattr(config, "load_gateway_config", lambda: None)
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    job = dict(id="weather", name="Morning weather", deliver="bot-chat", prompt="Weather?")
    monkeypatch.setattr(jobs, "get_job", lambda key: dict(job) if key == "weather" else None)
    store = open_persistence(profile_scope())
    for sid, fire in (("cron_weather_0", "run-0"), ("cron_weather_1", "run-1")):  # an earlier fire too
        store.sessions.create(NewSession(session_id=SessionId(sid), source="cron", model_config={"cron_job_id": "weather"}))
    monkeypatch.setattr("cron.inbox._run_session", lambda store, fired: {"run-0": "cron_weather_0",
                                                                         "run-1": "cron_weather_1"}[fired["execution_id"]])
    door = []
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": ""})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", lambda home, owner, message, **kw: door.append(kw["delivery_id"])
                        or {"status": "queued", "message": message, "admission_id": "a1", "session_id": "bot"})
    if admitted_before:
        monkeypatch.setattr(mailbox, "read_delivery_result", lambda home, key: {"admission_id": "a1"})
    key = hashlib.sha256(b"weather/run-1").hexdigest()
    defer(key, dict(job, execution_id="run-1"), "Sunny, 21C.", get_hermes_home().resolve(), for_failure=False)

    drain_legacy_pending()
    drain_legacy_pending()

    filed = {sid: (store.sessions.get(sid).model_config or {}).get(INBOX_MARKER) for sid in ("cron_weather_0", "cron_weather_1")}
    assert store.sessions.get_by_title("Bot Chat") is None
    if admitted_before:
        assert door == [key] and filed == {"cron_weather_0": None, "cron_weather_1": None}
    else:
        assert door == [] and filed["cron_weather_0"] is None
        assert filed["cron_weather_1"]["job_name"] == "Morning weather"


def test_a_rerouted_parked_result_uses_the_ticks_live_adapters(monkeypatch):
    """A parked result whose Bot Chat is gone falls back to, say, a relay-served home channel. Only
    the gateway's live adapters reach that transport, so the drain hands the tick's adapters and
    loop to the reroute's ``_deliver_result`` instead of a standalone send that can never arrive."""
    import hashlib
    from cron import jobs
    from cron import scheduler as sched
    from cron import scheduler_tick
    from cron.bot_chat_legacy import defer
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    # The profile's store, which the drain waits for, holding this fire's run.
    open_persistence(profile_scope()).sessions.create(NewSession(
        session_id=SessionId("cron_weather_1"), source="cron", model_config={"cron_job_id": "weather"}))
    job = dict(id="weather", name="Morning weather", deliver="bot-chat", prompt="Weather?")
    monkeypatch.setattr(jobs, "get_job", lambda key: dict(job) if key == "weather" else None)
    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": ""})
    monkeypatch.setattr(mailbox, "_bot_chat_tip", lambda home: "")
    monkeypatch.setattr(mailbox, "read_delivery_result", lambda home, key: None)
    monkeypatch.setattr("cron.bot_chat_fallback.fallback_deliver", lambda fired, resolve: "relay:home")
    sends = []
    monkeypatch.setattr(delivery, "_deliver_result", lambda fired, content, adapters=None, loop=None, *,
                        for_failure=False: sends.append((fired["deliver"], adapters, loop)))
    monkeypatch.setattr("cron.bot_chat_legacy._settle_parked", lambda record, fired: None)
    monkeypatch.setattr("cron.scheduler_authority.reconcile_pending", lambda **kw: None)
    monkeypatch.setattr(sched, "_maybe_reap_dead_owners", lambda: None)
    key = hashlib.sha256(b"weather/run-1").hexdigest()
    defer(key, dict(job, execution_id="run-1"), "Sunny, 21C.", get_hermes_home().resolve(), for_failure=False)
    adapters, loop = {"relay": object()}, object()

    scheduler_tick._pre_dispatch_housekeeping(sched, False, adapters, loop)

    assert sends == [("relay:home", adapters, loop)]
