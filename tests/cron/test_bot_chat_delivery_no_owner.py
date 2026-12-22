"""A Bot Chat cron delivery whose target owner is not running is parked, never booked failed:
a later tick admits it to the owner once, under the same delivery id."""
from unittest.mock import Mock

from cron import scheduler_delivery as delivery
from bots import live_delivery as mailbox


def test_bot_chat_target_without_live_owner_is_parked_and_admitted_later(tmp_path, monkeypatch):
    from cron import jobs
    from cron.bot_chat_legacy import drain_legacy_pending
    from gateway import config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    monkeypatch.setattr(config, "load_gateway_config", lambda: None)
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    (tmp_path / "state.db").write_text("", encoding="utf-8")
    monkeypatch.setattr(mailbox, "_bot_chat_tip", lambda home: "bot")  # the bot's chat exists (made with the bot)
    monkeypatch.setattr(mailbox, "find_canonical_live_owner",
                        Mock(side_effect=ValueError("profile authority is not ready")))
    job = dict(id="digest", name="Digest", execution_id="run-1", deliver="bot-chat")
    assert delivery._deliver_result(job, "the report") is None  # not a failed delivery
    drain_legacy_pending()  # owner still down: stays parked

    admitted = []

    def deliver(home, owner, message, *, delivery_id, notification_category="result"):
        admitted.append((delivery_id, message))
        return {"status": "queued", "message": message, "delivery_id": delivery_id}

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", deliver)
    drain_legacy_pending()
    drain_legacy_pending()
    key = job["_bot_chat_delivery_receipts"]["bot-chat:(own)"]["delivery_id"]
    assert [(k, "the report" in m) for k, m in admitted] == [(key, True)]
    # Recovered the same way as an immediate delivery: one Inbox entry, headlined by the routine.
    from cron.inbox_messages import list_messages
    assert [(m.headline, m.source) for m in list_messages(tmp_path)] == [("Digest", "Routine")]


def test_a_recovered_result_reopens_the_chat_it_was_admitted_into_after_a_rename(tmp_path, monkeypatch):
    """The Inbox item records the chat the owner admitted the result into (its receipt), not the empty
    pin a delivery that found no chat sends, so it still opens that chat once it is renamed."""
    from cron.inbox_messages import deliver_routine_result, list_messages, locate
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = open_persistence(profile_scope())
    store.sessions.create(NewSession(session_id=SessionId("minted"), source="local"))
    store.sessions.set_title("minted", "Bot Chat")
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", lambda home, owner, message, **kw: {
        "status": "queued", "message": message, "admission_id": "a1", "session_id": "minted"})
    deliver_routine_result(tmp_path, {"session_id": ""}, "the report", {"id": "digest", "name": "Digest"},
                           delivery_id="d" * 32)
    store.sessions.set_title("minted", "Planning notes")
    [message] = list_messages(tmp_path)
    assert (message.session_id, locate(store, tmp_path, message)[0]) == ("minted", "minted")
