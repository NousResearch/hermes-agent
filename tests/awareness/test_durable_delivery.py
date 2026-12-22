"""A wake's alert and the daily digest are kept for delivery before what they are about is consumed.

Where the message goes is resolved first. The digest's items are marked digested in the same commit
that keeps its message for the chat. A wake keeps its early ``woken`` mark and its counted budget (no
paid turn is ever repeated), and its message is kept as soon as the turn returned; a failure before that
returns its items to the digest under "Needs you". A home channel's text is kept once it is the job's
output, so the same holds until the tick returns it.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from awareness import pipeline, posts, queue
from awareness.queue import Change, ChangeState, StateChange, Verdict, commit_tick

LOCKED = sqlite3.OperationalError("database is locked")


@pytest.fixture
def urgent(monkeypatch):
    """One mail triage says needs the user now, outside quiet hours; the wake's turns, as made."""
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {})["quiet_hours"] = {"start": "00:00", "end": "00:00"}
    save_config(config)
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"needs_now": {"0": "r"}, "digest": {}, "ignore": []}'))], usage=None)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: reply)
    turns: list = []

    def run_wake(store, session_id, items):
        turns.append([i.item_id for i in items])
        return SimpleNamespace(reply="Hey, Dana needs your OK.", silent=False, cost_usd=0.0, proposals=(),
                               session_id=session_id, headline="Dana needs your OK")

    monkeypatch.setattr("awareness.wake.run_wake", run_wake)
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "OK?"})], "1")
    return turns


def _later() -> datetime:
    return datetime.now(UTC) + timedelta(hours=1)


def _states() -> list[tuple[str, str, str | None]]:
    rows = queue.list_in_states(*ChangeState)
    return [(r.item_id, r.state.value, r.verdict.value if r.verdict else None) for r in rows]


def _home_channel(monkeypatch) -> None:
    """A home channel and no Inbox client: the job's output is what the scheduler posts."""
    from awareness.session import open_store
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "4242")
    store = open_store()
    try:
        store.sessions.create(NewSession(session_id=SessionId("cli-chat"), source="cli"))
    finally:
        store.close()


@pytest.mark.parametrize("fails", ["finding-the-target", "saving-the-notes"])
def test_a_wake_that_fails_before_its_alert_is_kept_loses_neither_alert_nor_items(monkeypatch, main_chat, urgent,
                                                                                    fails):
    from awareness import session

    if fails == "finding-the-target":
        real = session.resolve_target
        monkeypatch.setattr(session, "resolve_target", lambda store: (_ for _ in ()).throw(LOCKED))
    else:
        real = pipeline._save_notes
        monkeypatch.setattr(pipeline, "_save_notes", lambda store, notes: (_ for _ in ()).throw(LOCKED))
    with pytest.raises(sqlite3.OperationalError):
        pipeline.run_awareness_tick(now=_later())
    assert main_chat.posts == [] and posts.waiting_count() == 0
    if fails == "finding-the-target":
        # Nothing was consumed or spent: the next tick wakes for it and posts the alert.
        assert urgent == [] and _states() == [("m1", "wake", "needs_now")]
        monkeypatch.setattr(session, "resolve_target", real)
        pipeline.run_awareness_tick(now=_later())
        assert urgent == [["m1"]] and [t.split("\n")[0] for t in main_chat.texts()] == ["Hey, Dana needs your OK."]
        return
    # The paid turn ran once and is never repeated; its items wait for the digest under "Needs you".
    assert urgent == [["m1"]] and _states() == [("m1", "digest", "needs_now")]
    monkeypatch.setattr(pipeline, "_save_notes", real)
    pipeline.run_awareness_tick(now=_later())
    assert urgent == [["m1"]] and _states() == [("m1", "digest", "needs_now")]


def test_a_wake_kept_for_the_chat_is_posted_later_and_never_also_returned_to_the_digest(monkeypatch, main_chat,
                                                                                       urgent):
    real = pipeline.flush_posts
    monkeypatch.setattr(pipeline, "flush_posts", lambda store, items=(): (_ for _ in ()).throw(LOCKED))
    with pytest.raises(sqlite3.OperationalError):
        pipeline.run_awareness_tick(now=_later())
    assert posts.waiting_count() == 1 and _states() == [("m1", "woken", "needs_now")]
    monkeypatch.setattr(pipeline, "flush_posts", real)
    pipeline.run_awareness_tick(now=_later())
    assert urgent == [["m1"]] and len(main_chat.posts) == 1 and posts.waiting_count() == 0


def test_a_home_channel_wake_returns_to_the_digest_when_the_tick_fails_before_returning_it(monkeypatch, main_chat,
                                                                                          urgent):
    from awareness import notices

    _home_channel(monkeypatch)
    broken = [notices.WatcherIncident(incident_id="i1", account="gmail", error="gmail: sign-in expired",
                                      state="detected")]
    monkeypatch.setattr(notices, "due_watcher_notices", lambda: broken)
    monkeypatch.setattr(notices, "acknowledge_in", lambda conn, incidents, gaps: (_ for _ in ()).throw(LOCKED))
    with pytest.raises(sqlite3.OperationalError):
        pipeline.run_awareness_tick(now=_later())
    assert urgent == [["m1"]] and main_chat.posts == []
    assert _states() == [("m1", "digest", "needs_now")]  # its alert failed: the digest says it needs them


def test_a_home_channel_wake_is_the_tick_output(monkeypatch, main_chat, urgent):
    _home_channel(monkeypatch)
    output = pipeline.run_awareness_tick(now=_later())
    assert output.startswith("Hey, Dana needs your OK.") and main_chat.posts == []
    assert _states() == [("m1", "woken", "needs_now")] and posts.waiting_count() == 0


def _waiting_for_the_digest(monkeypatch) -> None:
    from awareness import digest

    commit_tick("gmail", [Change(app="gmail", item_id="d1", kind="email", summary={"subject": "photos"})], "1")
    queue.set_states([StateChange("gmail", "d1", ChangeState.digest, Verdict.digest, "no rush")])
    monkeypatch.setattr(digest, "compose_digest", lambda data: ("Hey, Ana sent photos. No rush.", True))


def _digests() -> int:
    return sum(1 for e in queue.events_since("2000-01-01T00:00:00+00:00") if e["kind"] == "digest")


@pytest.mark.parametrize("fails", ["finding-the-target", "keeping-the-message"])
def test_a_digest_that_fails_before_its_message_is_kept_consumes_nothing(monkeypatch, main_chat, fails):
    from awareness import session

    _waiting_for_the_digest(monkeypatch)
    if fails == "finding-the-target":
        patched, name, real = session, "resolve_target", session.resolve_target
        monkeypatch.setattr(session, "resolve_target", lambda store: (_ for _ in ()).throw(LOCKED))
    else:
        patched, name, real = posts, "_insert", posts._insert
        monkeypatch.setattr(posts, "_insert", lambda conn, items, home=None: (_ for _ in ()).throw(LOCKED))
    with pytest.raises(sqlite3.OperationalError):
        pipeline.run_digest()
    assert main_chat.posts == [] and posts.waiting_count() == 0
    assert _states() == [("d1", "digest", "digest")] and _digests() == 0
    monkeypatch.setattr(patched, name, real)
    assert pipeline.run_digest() == ""
    assert main_chat.texts() == ["Hey, Ana sent photos. No rush."]
    assert _states() == [("d1", "digested", "digest")] and _digests() == 1


def test_a_digest_kept_for_the_chat_is_posted_by_a_later_flush(monkeypatch, main_chat):
    _waiting_for_the_digest(monkeypatch)
    main_chat.down = True
    assert pipeline.run_digest() == ""
    assert posts.waiting_count() == 1 and _states() == [("d1", "digested", "digest")]
    main_chat.down = False
    pipeline.drain_waiting_posts()
    assert main_chat.texts() == ["Hey, Ana sent photos. No rush."] and posts.waiting_count() == 0


def test_a_home_channel_digest_is_the_job_output_once_its_items_are_consumed(monkeypatch, main_chat):
    _waiting_for_the_digest(monkeypatch)
    _home_channel(monkeypatch)
    assert pipeline.run_digest() == "Hey, Ana sent photos. No rush."
    assert main_chat.posts == [] and posts.waiting_count() == 0
    assert _states() == [("d1", "digested", "digest")] and _digests() == 1


def test_acknowledging_an_old_notice_does_not_reopen_a_recovered_watcher(main_chat):
    from awareness import notices
    from awareness.watch_jobs import WATCH_RUNNER
    from cron.builtin_jobs import builtin_script
    from cron.incidents import get_incident, set_incident_state, upsert_incident
    from cron.jobs import create_job

    job = create_job(prompt=None, schedule="every 5m", name="Watch gmail", no_agent=True,
                     script=builtin_script(WATCH_RUNNER, "gmail@conn_1"))
    incident_id, _ = upsert_incident(job["id"], "Watcher for gmail is broken: signed out")
    due = notices.due_watcher_notices()
    assert due and set_incident_state(incident_id, "resolved")
    with queue.transaction() as conn:
        notices.acknowledge_in(conn, due, [])
    assert get_incident(incident_id)["state"] == "resolved"


def test_notices_kept_for_the_chat_are_told_once_when_posting_them_fails(monkeypatch, main_chat):
    """A broken watcher and a coverage gap are told in the commit that keeps their notices: a flush that
    fails after it leaves them waiting for the next tick, which posts them and never composes them again."""
    from awareness import notices
    from awareness.watch_jobs import WATCH_RUNNER
    from cron.builtin_jobs import builtin_script
    from cron.incidents import get_incident, upsert_incident
    from cron.jobs import create_job

    job = create_job(prompt=None, schedule="every 5m", name="Watch gmail", no_agent=True,
                     script=builtin_script(WATCH_RUNNER, "gmail@conn_1"))
    incident_id, _ = upsert_incident(job["id"], "Watcher for gmail is broken: signed out")
    queue.note_coverage_gap("gmail@conn_1", "gmail", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00")
    assert notices.due_watcher_notices() and notices.due_coverage_gaps()
    real = pipeline.flush_posts
    monkeypatch.setattr(pipeline, "flush_posts", lambda store, items=(): (_ for _ in ()).throw(LOCKED))
    with pytest.raises(sqlite3.OperationalError):
        pipeline.run_awareness_tick(now=_later())
    assert posts.waiting_count() == 2 and main_chat.posts == []
    assert get_incident(incident_id)["state"] == "alerted" and notices.due_coverage_gaps() == []
    monkeypatch.setattr(pipeline, "flush_posts", real)
    pipeline.run_awareness_tick(now=_later())
    texts = main_chat.texts()
    assert len(texts) == 2 and texts[0].startswith("Hermes could not check") and "may have been missed" in texts[1]
    assert posts.waiting_count() == 0
