"""A home channel's notice, alert, digest or check-in survives a send that failed, through the scheduler.

Each is kept with the exact chat it was meant for in the commit that consumes what it is about, handed
to the scheduler as the run's output, and removed once that send's outcome is known. Only a send that
provably delivered nothing is handed over again, by a later run, as the same text to the same chat: no
model turn is repeated, and a send that may have landed is never repeated.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from awareness import pipeline, queue
from awareness.queue import Change, ChangeState, StateChange, Verdict, commit_tick

OFFLINE = {"error": "offline", "retryable": True}  # the sender's contract for "nothing was sent"


class _Telegram:
    """The Telegram send: each call's (chat, text), answered by ``results`` in turn, then success."""

    def __init__(self, *results):
        self.results, self.sent = list(results), []

    async def __call__(self, platform, pconfig, chat_id, text, **_kw):
        self.sent.append((str(chat_id), text))
        return self.results.pop(0) if self.results else {"success": True, "message_id": "1"}


def _home(monkeypatch, chat: str = "4242") -> None:
    """A Telegram home channel and no Inbox client: what awareness says is the jobs' output."""
    from awareness.session import open_store
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", chat)
    store = open_store()
    try:
        if store.sessions.get("cli-chat") is None:
            store.sessions.create(NewSession(session_id=SessionId("cli-chat"), source="cli"))
    finally:
        store.close()


def _fire(runner: str, send: _Telegram) -> dict:
    """One fire of the awareness job ``runner`` through the scheduler; its saved record after."""
    from cron import scheduler
    from cron.jobs import get_job

    job = pipeline._job(runner)
    with patch("gateway.outbound.send._send_to_platform", new=send), patch("sys.is_finalizing", return_value=False):
        assert scheduler.run_one_job(job) is True
    return get_job(job["id"])


def _later() -> datetime:
    return datetime.now(UTC) + timedelta(hours=1)


def _notice(monkeypatch) -> list:
    from awareness.watch_jobs import WATCH_RUNNER
    from cron.builtin_jobs import builtin_script
    from cron.incidents import upsert_incident
    from cron.jobs import create_job

    job = create_job(prompt=None, schedule="every 5m", name="Watch gmail", no_agent=True,
                     script=builtin_script(WATCH_RUNNER, "gmail@conn_1"))
    upsert_incident(job["id"], "Watcher for gmail is broken: signed out")
    return []


def _wake(monkeypatch) -> list:
    """One mail triage says needs the user now, outside quiet hours; the wake's paid turns, as made."""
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
    monkeypatch.setattr(pipeline, "_hermes_now", _later)
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "OK?"})], "1")
    return turns


def _digest(monkeypatch) -> list:
    from awareness import digest

    composed: list = []
    commit_tick("gmail", [Change(app="gmail", item_id="d1", kind="email", summary={"subject": "photos"})], "1")
    queue.set_states([StateChange("gmail", "d1", ChangeState.digest, Verdict.digest, "no rush")])
    monkeypatch.setattr(digest, "compose_digest",
                        lambda data, **kw: composed.append(1) or ("Hey, Ana sent photos. No rush.", True))
    return composed


def _checkin(monkeypatch) -> list:
    from awareness import checkin
    from awareness.consent import WatchAccount
    from awareness.wake import WakeResult

    turns: list = []
    monkeypatch.setattr(checkin, "checkin_accounts", lambda: [WatchAccount.parse("notion")])
    monkeypatch.setattr(checkin, "_readable", lambda accounts: accounts)
    monkeypatch.setattr(checkin, "_payload", lambda accounts, now: "{}")
    monkeypatch.setattr("awareness.settings.AwarenessSettings.in_quiet_hours", lambda self, now: False)

    def staged_turn(store, payload, kind, prompt):
        turns.append(kind)
        return WakeResult(reply="Hey, Priya assigned you LIN-42.", silent=False, headline="LIN-42",
                          cost_usd=0.0, proposals=(), session_id="s")

    monkeypatch.setattr("awareness.wake.staged_turn", staged_turn)
    return turns


_KINDS = {  # what is said, the job that says it, how it starts, and its text
    "notice": (pipeline.TICK_RUNNER, _notice, "Hermes could not check"),
    "wake": (pipeline.TICK_RUNNER, _wake, "Hey, Dana needs your OK."),
    "digest": (pipeline.DIGEST_RUNNER, _digest, "Hey, Ana sent photos. No rush."),
    "checkin": ("awareness-checkin", _checkin, "Hey, Priya assigned you LIN-42."),
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_a_home_channel_post_whose_send_provably_failed_is_sent_again_by_the_next_run(monkeypatch, kind):
    runner, setup, text = _KINDS[kind]
    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    paid = setup(monkeypatch)
    send = _Telegram(OFFLINE)
    first = _fire(runner, send)
    assert first["last_status"] == "delivery_failed" and send.sent == [("4242", send.sent[0][1])] and text in send.sent[0][1]
    turns = list(paid)
    # The user's home channel moved meanwhile: the post goes to the chat it was meant for.
    _home(monkeypatch, chat="9999")
    _fire(pipeline.TICK_RUNNER, send)
    # The same text to the same chat, nothing recomposed (cron's header names the job that sent it).
    assert send.sent[1][0] == "4242" and text in send.sent[1][1] and paid == turns
    _fire(pipeline.TICK_RUNNER, send)
    assert len(send.sent) == 2  # delivered: never again


def test_a_queued_home_post_keeps_its_destination_until_the_gateway_drains_it(monkeypatch):
    from cron import delivery_queue
    from cron.scheduler_delivery import _resolve_delivery_targets

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    job = pipeline._job(pipeline.DIGEST_RUNNER)
    _digest(monkeypatch)
    text = pipeline.run_digest(job=job)
    assert "Ana sent photos" in text
    delivery_queue.enqueue("held-digest", job, text)
    _home(monkeypatch, chat="9999")
    targets = []

    def deliver(snapshot, content, for_failure):
        targets.extend(_resolve_delivery_targets(snapshot, for_failure=for_failure))

    assert delivery_queue.drain(deliver, execution_id="held-digest") == 1
    assert [(t["platform"], str(t["chat_id"])) for t in targets] == [("telegram", "4242")]
    assert pipeline._job(pipeline.DIGEST_RUNNER)["deliver"] == "telegram"


def test_a_pinned_home_keeps_mirroring_and_a_separate_thread(monkeypatch):
    from awareness import posts
    from cron.scheduler_delivery import _resolve_delivery_targets, _target_mirror_eligible

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    job = pipeline._job(pipeline.TICK_RUNNER)
    home = pipeline._home_of(pipeline.Target("telegram"))
    with queue.transaction() as conn:
        posts.enqueue_in(conn, [posts.Post("Waiting")], home)
    assert pipeline._deliver(None, job, home) == "Waiting"
    target, = _resolve_delivery_targets(job)
    assert _target_mirror_eligible(job, target, global_mirror=True)
    assert not _target_mirror_eligible(job, target, global_mirror=False)
    home = posts.Home("mattermost", '["mattermost", "chat:123", "thread:456"]')
    with queue.transaction() as conn:
        posts.enqueue_in(conn, [posts.Post("Threaded")], home)
    assert pipeline._deliver(None, job, home) == "Threaded"
    target, = _resolve_delivery_targets(job)
    assert (target["chat_id"], target["thread_id"]) == ("chat:123", "thread:456")


def test_an_old_home_refusal_warns_the_new_home_without_redirecting_the_post(monkeypatch):
    from cron.delivery_outcome import _notice_lane
    from cron.scheduler_delivery import _resolve_delivery_targets

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    job = pipeline._job(pipeline.DIGEST_RUNNER)
    _digest(monkeypatch)
    assert pipeline.run_digest(job=job)
    assert _notice_lane(job)[0] is None  # do not send a warning to the chat that just refused
    _home(monkeypatch, chat="9999")
    lane, _ = _notice_lane(job)
    assert lane == "telegram"
    notice = dict(job, failure_deliver=lane)
    assert [t["chat_id"] for t in _resolve_delivery_targets(notice, for_failure=True)] == ["9999"]
    assert [t["chat_id"] for t in _resolve_delivery_targets(job)] == ["4242"]


def test_home_digest_is_literal_text_not_attachment_instructions(monkeypatch):
    from awareness import posts

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    home = pipeline._home_of(pipeline.Target("telegram"))
    text = "Subject: MEDIA:/nonexistent-fixture/example.txt"
    with queue.transaction() as conn:
        posts.enqueue_in(conn, [posts.Post(text)], home)
    send = _Telegram()
    assert _fire(pipeline.TICK_RUNNER, send)["last_status"] == "ok"
    assert len(send.sent) == 1
    delivered = send.sent[0][1]
    assert "MEDIA:" not in delivered  # downstream text adapters may parse the directive again
    assert text in delivered.replace("\u2060", "")


def test_deferred_home_refusals_survive_later_attempts_of_the_same_job(monkeypatch):
    from awareness import posts
    from cron import executions, scheduler_delivery

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    job = pipeline._job(pipeline.TICK_RUNNER)
    home = posts.Home("telegram")
    attempts = []
    for text in ("A", "uncertain", "B"):
        with queue.transaction() as conn:
            posts.enqueue_in(conn, [posts.Post(text)], home)
        attempt = executions.create_execution(job["id"], source="scheduler")["id"]
        assert posts.home_output(dict(job, execution_id=attempt)) == (text, home)
        assert executions.hand_over_output(attempt)
        executions.finish_execution(attempt, success=True, delivery_outcome="queued")
        attempts.append((attempt, text))
    for attempt, text in attempts:
        snapshot = dict(job, execution_id=attempt, _delivery_reached_none=True,
                        _delivery_nothing_sent=text != "uncertain")
        scheduler_delivery._record_delivery_verification(snapshot, [])
        assert executions.settle_delivery_outcome(attempt, "failed")
    assert posts.home_output(None) == ("A\n\nB", home)


def test_a_failed_failure_notice_keeps_the_original_delivery_evidence(monkeypatch):
    from awareness.posts import NOTHING_SENT
    from cron import scheduler
    from cron.jobs import get_job

    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    _digest(monkeypatch)
    send = _Telegram(OFFLINE, OFFLINE)
    job = _fire(pipeline.DIGEST_RUNNER, send)
    original = job[NOTHING_SENT]
    notice = dict(job, execution_id=f"{original}:delivery-failure", failure_deliver="telegram:9999")
    with patch("gateway.outbound.send._send_to_platform", new=send):
        assert scheduler._deliver_result(notice, "Could not deliver", for_failure=True)
    assert get_job(job["id"])[NOTHING_SENT] == original


def test_a_cancelled_tick_cannot_take_a_waiting_home_post():
    from awareness import posts
    from cron import builtin_jobs

    home = posts.Home("telegram")
    with queue.transaction() as conn:
        posts.enqueue_in(conn, [posts.Post("Still waiting")], home)
    control = builtin_jobs._RunControl()
    token = builtin_jobs._control.set(control)
    try:
        control.stop()
        with pytest.raises(builtin_jobs.BuiltinStopped):
            pipeline._deliver(None, {"execution_id": "cancelled"}, home)
    finally:
        builtin_jobs._control.reset(token)
    assert posts.home_output(None, home) == ("Still waiting", home)


def test_a_home_channel_send_that_may_have_landed_is_never_sent_again(monkeypatch):
    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    _digest(monkeypatch)
    send = _Telegram({"error": "read timeout"})  # no proof nothing went out
    assert _fire(pipeline.DIGEST_RUNNER, send)["last_status"] == "delivery_failed"
    _fire(pipeline.TICK_RUNNER, send)
    _fire(pipeline.TICK_RUNNER, send)
    assert len(send.sent) == 1


def _cancel_after_taking(monkeypatch) -> str:
    """The operator cancels the digest run right after it took the post."""
    from cron.cancellation import request_cancel

    real, fired = pipeline.home_output, []

    def take_then_cancel(job, home=None):
        taken = real(job, home)
        if not fired:
            fired.append(request_cancel(job["execution_id"]))
        return taken

    monkeypatch.setattr(pipeline, "home_output", take_then_cancel)
    return "Hey, Ana sent photos. No rush."


def _post_ending_in_a_marker(monkeypatch) -> str:
    """The post's own last line reads like the scheduler's silence marker (a quoted subject, say)."""
    from awareness import digest

    text = "Hey, Ana sent photos. Subject:\n[SILENT]"
    monkeypatch.setattr(digest, "compose_digest", lambda data, **kw: (text, True))
    return text


@pytest.mark.parametrize("trigger", [_cancel_after_taking, _post_ending_in_a_marker])
def test_a_home_post_whose_run_never_started_its_delivery_is_sent_exactly_once(monkeypatch, trigger):
    _home(monkeypatch)
    pipeline.ensure_pipeline_jobs()
    _digest(monkeypatch)
    text = trigger(monkeypatch)
    send = _Telegram()
    _fire(pipeline.DIGEST_RUNNER, send)
    _fire(pipeline.TICK_RUNNER, send)
    _fire(pipeline.TICK_RUNNER, send)
    assert [chat for chat, sent in send.sent if text in sent] == ["4242"]
