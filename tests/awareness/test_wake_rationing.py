"""Behaviour contracts for the awareness budget: no change starts a turn unless triage said it needs
the user now, and past the daily cap a due batch goes to the digest instead of waking."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from awareness import queue
from awareness.queue import Change, ChangeState, Held, QueuedChange, ChangeSource, commit_tick
from awareness.rationing import plan_wake
from awareness.settings import AwarenessSettings


def _reply(verdicts: list[str]):
    reply: dict = {"needs_now": {}, "digest": {}, "ignore": []}
    for i, v in enumerate(verdicts):
        if v == "ignore":
            reply["ignore"].append(i)
        else:
            reply[v][str(i)] = "r"
    body = json.dumps(reply)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)


@pytest.fixture
def wakes(monkeypatch):
    calls: list = []

    def fake_wake(store, session_id, items):
        calls.append(list(items))
        return SimpleNamespace(reply="told", silent=False, cost_usd=0.0, proposals=(), session_id=session_id, headline="")

    monkeypatch.setattr("awareness.wake.run_wake", fake_wake)
    return calls


_UNPARSEABLE = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))], usage=None)


@pytest.mark.parametrize("reply, held", [
    (_reply(["digest", "ignore", "digest"]), None),  # triage says nothing is urgent
    (_UNPARSEABLE, Held.triage_unavailable),
    (None, Held.triage_unavailable),  # the aux call raises (no auxiliary model reachable)
])
def test_no_wake_without_a_needs_now_verdict(monkeypatch, wakes, reply, held):
    from awareness.pipeline import run_awareness_tick

    def fake_call(task, **kwargs):
        if reply is None:
            raise RuntimeError("no auxiliary provider")
        return reply

    monkeypatch.setattr("agent.auxiliary_client.call_llm", fake_call)
    commit_tick("gmail", [Change(app="gmail", item_id=f"m{i}", kind="email", summary={"subject": "urgent!!"})
                          for i in range(3)], "1")
    later = datetime.now(UTC) + timedelta(hours=1)
    run_awareness_tick(now=later)
    run_awareness_tick(now=later + timedelta(hours=1))
    assert wakes == []
    assert queue.list_in_states(ChangeState.wake) == []
    assert {row.held for row in queue.list_in_states(ChangeState.digest)} == {held}


def _pending(n: int, triaged: datetime) -> list[QueuedChange]:
    return [QueuedChange(account="gmail", app="gmail", item_id=f"m{i}", kind="email", summary={"from": "a@x"},
                         received_at=triaged.isoformat(), source=ChangeSource.pull, state=ChangeState.wake,
                         triaged_at=(triaged + timedelta(seconds=i)).isoformat()) for i in range(n)]


def test_a_burst_is_one_wake_and_the_cap_holds():
    noon = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    settings = AwarenessSettings.parse({"max_wakes_per_day": 1, "quiet_hours": {"start": "00:00", "end": "00:00"}})
    burst = _pending(15, noon)
    # Inside the window everything waits; once the oldest item waited it out, all 15 ride ONE wake.
    assert plan_wake(burst, now=noon + timedelta(minutes=5), settings=settings, wakes_today=0).wake == ()
    plan = plan_wake(burst, now=noon + timedelta(minutes=11), settings=settings, wakes_today=0)
    assert len(plan.wake) == 15 and plan.held_by_cap == ()
    # The day's one wake is spent: the next due batch is held for the digest, never woken.
    plan = plan_wake(_pending(4, noon), now=noon + timedelta(minutes=11), settings=settings, wakes_today=1)
    assert plan.wake == () and len(plan.held_by_cap) == 4


def test_a_flood_costs_at_most_the_triage_call_limits(monkeypatch, wakes):
    from awareness import pipeline
    from awareness.queue import ChangeState, Held

    calls: list[int] = []

    def fake_call(task, *, messages, **kwargs):
        count = json.loads(messages[1]["content"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        calls.append(len(count))
        return _reply(["digest"] * len(count))

    monkeypatch.setattr("agent.auxiliary_client.call_llm", fake_call)
    settings = AwarenessSettings.parse({"max_triage_calls_per_tick": 2, "max_triage_calls_per_day": 3})
    monkeypatch.setattr("awareness.settings.awareness_settings", lambda: settings)
    now = datetime.now(UTC)

    def flood(start: int) -> None:
        commit_tick("gmail", [Change(app="gmail", item_id=f"f{i}", kind="email", summary={"subject": "buy"})
                              for i in range(start, start + 500)], str(start))

    flood(0)
    pipeline.run_awareness_tick(now=now)
    assert len(calls) == 2  # the tick's limit: 100 sorted, 400 to the digest unsorted
    limited = [r for r in queue.list_in_states(ChangeState.digest, limit=5000) if r.held is Held.triage_limit]
    assert len(limited) == 400
    for start in (500, 1000):
        flood(start)
        pipeline.run_awareness_tick(now=now)
    assert len(calls) == 3  # the day's limit, however much more mail arrives
    assert queue.list_in_states(ChangeState.new, ChangeState.drained) == []


def test_important_senders_match_the_address_never_the_display_name():
    night = datetime(2026, 12, 7, 23, 30, tzinfo=UTC)
    settings = AwarenessSettings.parse({"important_senders": ["Boss@Example.com", "U024BE7LH"], "window_minutes": 0,
                                        "quiet_hours": {"start": "22:00", "end": "07:00"}})

    def item(item_id: str, **summary: str) -> QueuedChange:
        return QueuedChange(account="gmail", app="gmail", item_id=item_id, kind="email", summary=summary,
                            received_at=night.isoformat(), source=ChangeSource.pull, state=ChangeState.wake,
                            triaged_at=night.isoformat())

    passed = "example.com"  # the watcher's checked DMARC-pass domains
    crafted = [item("a", **{"from": '"boss@example.com" <mallory@evil.example>', "dmarc_pass": passed}),
               item("b", **{"from": "Boss <boss@example.com.evil.example>", "dmarc_pass": passed}),
               item("c", **{"from": "boss@example.com via Mallory <mallory@evil.example>"}),
               item("d", **{"from": "U024BE7LH", "user_id": "U999"}),
               # A forged From: the right address, but the receiving server did not vouch for it.
               item("g", **{"from": "Boss <boss@example.com>", "dmarc_pass": "other.example"}),
               item("h", **{"from": "Boss <boss@example.com>"})]
    assert plan_wake(crafted, now=night, settings=settings, wakes_today=0).wake == ()
    real = [item("e", **{"from": "The Boss <BOSS@example.com>", "dmarc_pass": passed}), item("f", user_id="u024be7lh")]
    assert [i.item_id for i in plan_wake(real, now=night, settings=settings, wakes_today=0).wake] == ["e", "f"]


def test_a_proposal_written_while_the_digest_is_composed_lands_in_the_next_digest(monkeypatch):
    from awareness import digest, pipeline

    seen: list[tuple[str, ...]] = []

    def compose(data):
        seen.append(data.proposals)
        if len(seen) == 1:  # a wake finishes while this digest's aux call runs
            queue.record_event("proposal", ref="Remind me to call Dana at 9")
        return "digest text", True

    monkeypatch.setattr(digest, "compose_digest", compose)
    queue.record_event("proposal", ref="Watch the build")
    pipeline.run_digest()
    pipeline.run_digest()
    assert seen == [("Watch the build",), ("Remind me to call Dana at 9",)]


def test_only_the_providers_own_dmarc_verdict_vouches_for_a_sender():
    from awareness.pull import summarize
    from awareness.watchers import DEFINITIONS

    gmail = DEFINITIONS["gmail"]
    padding = "; ".join(f"dkim=pass header.i=@example.com header.s=s{i} header.b=abcdefgh" for i in range(6))

    def change(auth: str) -> QueuedChange:
        message = {"id": "m1", "labelIds": ["INBOX"], "payload": {"headers": [
            {"name": "From", "value": "Boss <boss@example.com>"},
            {"name": "Authentication-Results", "value": auth}]}}
        return QueuedChange(account="gmail", app="gmail", item_id="m1", kind="email",
                            summary=summarize(gmail, message), received_at="2026-12-07T23:00:00+00:00",
                            source=ChangeSource.pull, state=ChangeState.wake)

    # Gmail's own verdict, with the DMARC clause past 200 characters of DKIM detail: trusted.
    genuine = change(f"mx.google.com; {padding}; spf=pass; dmarc=pass (p=REJECT) header.from=example.com")
    assert genuine.sender_ids == {"boss@example.com"}
    assert change('mx.google.com; dmarc=pass (p=NONE) header.from="example.com"').sender_ids == {"boss@example.com"}
    assert change("mx.google.com; dmarc=fail (p=REJECT) header.from=example.com").sender_ids == frozenset()
    # The same clause in a header the sender wrote (another authserv-id): never trusted.
    assert change("evil.example; dmarc=pass header.from=example.com").sender_ids == frozenset()


def test_triage_dates_the_batch_in_the_user_message_and_keeps_the_system_prompt_stable(monkeypatch):
    from zoneinfo import ZoneInfo

    from agent import auxiliary_client
    from awareness import triage

    sent: list[list[dict]] = []
    monkeypatch.setattr(auxiliary_client, "call_llm", lambda task, messages, **kw: sent.append(messages) or None)
    event = QueuedChange(account="googlecalendar", app="googlecalendar", item_id="e1:1", kind="event",
                         summary={"title": "Design review", "start": "2026-12-07T16:00:00+08:00"},
                         received_at="2026-12-07T15:39:30+08:00", source=ChangeSource.pull, state=ChangeState.drained)
    for hour in (15, 9):
        triage.triage_batch([event], now=datetime(2026, 12, 7, hour, 40, tzinfo=ZoneInfo("Asia/Singapore")))
    assert sent[0][0] == sent[1][0]  # the system part never carries the time: its cache prefix holds
    first = sent[0][1]["content"]
    assert "Now: Monday 2026-12-07 15:40 Asia/Singapore (UTC+0800)" in first and "quiet hours: 22:00-07:00" in first
    assert '"starts": "in 20 min"' in first and '"arrived": "30 s ago"' in first
    assert '"starts": "in 6 h 20 min"' in sent[1][1]["content"]


def test_a_wake_counts_against_the_cap_while_its_turn_is_still_running(monkeypatch):
    """A process killed mid-turn (no exception handler runs) has still spent the wake."""
    from awareness import pipeline
    from hermes_cli.config import load_config, save_config

    config = load_config()
    # No quiet hours: "an hour from now" falls in the default 22:00-07:00 late in the (UTC) day.
    config.setdefault("awareness", {})["quiet_hours"] = {"start": "00:00", "end": "00:00"}
    save_config(config)

    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: _reply(["needs_now"]))
    counted_during_turn: list[int] = []

    def dies_mid_turn(store, session_id, items):
        counted_during_turn.append(pipeline._wakes_today(later))
        raise SystemExit(1)

    monkeypatch.setattr("awareness.wake.run_wake", dies_mid_turn)
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "call me"})], "1")
    later = datetime.now(UTC) + timedelta(hours=1)
    with pytest.raises(SystemExit):
        pipeline.run_awareness_tick(now=later)
    assert counted_during_turn == [1]


def test_a_failed_wake_keeps_its_items_under_needs_you(monkeypatch):
    """Triage said the item needs the user now; the wake turn then failed (a provider error, or the run
    was stopped). The digest still lists it as needing them, never as something that can wait."""
    from awareness import pipeline
    from awareness.digest import DigestInput, render_plain
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {})["quiet_hours"] = {"start": "00:00", "end": "00:00"}
    save_config(config)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: _reply(["needs_now"]))

    def provider_down(store, session_id, items):
        raise RuntimeError("provider answered 503")

    monkeypatch.setattr("awareness.wake.run_wake", provider_down)
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "call me"})], "1")
    with pytest.raises(RuntimeError):
        pipeline.run_awareness_tick(now=datetime.now(UTC) + timedelta(hours=1))
    rows = queue.list_in_states(ChangeState.digest)
    # Nothing new is stored (a rolled-back version reads the row as it always did): triage's verdict stays.
    assert [(r.held, r.verdict) for r in rows] == [(None, queue.Verdict.needs_now)]
    text = render_plain(DigestInput(items=tuple(rows), broken=(), proposals=()))
    assert "Needs you:" in text and "Can wait" not in text and "Daily limit" not in text


def test_a_zero_window_wakes_in_the_same_tick_that_triaged_the_item(monkeypatch, wakes):
    from awareness.pipeline import run_awareness_tick
    from hermes_cli.config import load_config, save_config

    config = load_config()
    # No quiet hours: run at 23:00 the default 22:00-07:00 would hold the wake, whatever the window.
    config.setdefault("awareness", {}).update({"window_minutes": 0, "quiet_hours": {"start": "00:00", "end": "00:00"}})
    save_config(config)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: _reply(["needs_now"]))
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "call me now"})], "1")
    run_awareness_tick(now=datetime.now(UTC))  # the tick's clock is read before triage stamps the item
    assert [[i.item_id for i in batch] for batch in wakes] == [["m1"]]


def test_the_tick_and_a_come_back_note_never_both_take_the_days_last_call(monkeypatch):
    """With two calls left, the tick takes one, a returning user's turn takes the last, and the
    tick's next batch is refused instead of buying a third from a budget it read at its start."""
    from awareness import pipeline
    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {}).update({"max_triage_calls_per_day": 2, "max_triage_calls_per_tick": 5})
    save_config(config)
    now = datetime.now(UTC)
    calls: list[int] = []

    def triage(batch, now=None):
        calls.append(len(batch))
        if len(calls) == 1:  # a user's first message after being away arrives meanwhile
            assert pipeline._reserve_call("comeback_call", (), "turn-1", now)
        from awareness.triage import TriageResult
        return TriageResult(verdicts={}, ok=False)

    monkeypatch.setattr("awareness.triage.triage_batch", triage)
    commit_tick("gmail", [Change(app="gmail", item_id=f"m{i}", kind="email", summary={"subject": "x"})
                          for i in range(pipeline._BATCH * 2)], "1")
    from awareness.session import ensure_session, open_store

    store = open_store()
    try:
        pipeline._triage_all(store, ensure_session(store), now)
    finally:
        store.close()
    assert calls == [pipeline._BATCH]
    assert pipeline._triage_calls_today(now) == 2


def test_status_names_the_model_triage_ran_on(monkeypatch, capsys):
    from awareness.pipeline import run_awareness_tick
    from awareness.status import status_report
    from awareness.consent import WatchAccount, set_watching
    from hermes_cli.awareness_cmd import _status

    set_watching(WatchAccount.parse("gmail"), True)
    reply = _reply(["digest"])
    reply.model = "google/gemini-3.6-flash"
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: reply)
    commit_tick("gmail", [Change(app="gmail", item_id="m1", kind="email", summary={"subject": "fyi"})], "1")
    run_awareness_tick(now=datetime.now(UTC) + timedelta(minutes=15))  # past the window triage waits for
    assert status_report().triage_model == "google/gemini-3.6-flash"
    _status(SimpleNamespace(json=False))
    assert "Sorted by google/gemini-3.6-flash" in capsys.readouterr().out


def test_status_names_the_triage_model_before_the_first_triage(monkeypatch):
    """The panel's "Sorted by" had nothing to show until a triage ran: with auxiliary.awareness on
    auto it is the main model, a pinned one is shown as pinned."""
    from awareness.status import status_report
    from awareness.consent import WatchAccount, set_watching

    set_watching(WatchAccount.parse("gmail"), True)
    config = {"model": {"provider": "custom", "default": "anthropic/claude-haiku-5.5"}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: config)
    assert status_report().triage_model == "anthropic/claude-haiku-5.5"
    config["auxiliary"] = {"awareness": {"provider": "openrouter", "model": "google/gemini-3.6-flash"}}
    assert status_report().triage_model == "google/gemini-3.6-flash"


def test_the_cap_is_named_only_once_it_held_something_back(capsys):
    """"0 of 12" asked the user to track a budget guard: status says how often Hermes stepped in,
    with no denominator, and names the limit in one line only once it sent items to the digest,
    as the digest does."""
    from awareness.consent import WatchAccount, set_watching
    from awareness.digest import DigestInput, render_plain
    from hermes_cli.awareness_cmd import _status

    set_watching(WatchAccount.parse("gmail"), True)
    queue.record_event("wake", account="gmail", items=1, ref="w1")
    _status(SimpleNamespace(json=False))
    out = capsys.readouterr().out
    assert "Hermes stepped in 1 time today." in out
    assert "12" not in out and "Daily limit" not in out

    queue.record_event("cap_hold", account="gmail", items=3)
    _status(SimpleNamespace(json=False))
    assert "Daily limit reached: Hermes saved 3 more for your digest." in capsys.readouterr().out

    held = tuple(QueuedChange(account="gmail", app="gmail", item_id=f"m{n}", kind="email",
                              summary={"subject": f"Ask {n}"}, received_at=datetime.now(UTC).isoformat(),
                              source=ChangeSource.pull, state=ChangeState.digest, held=Held.cap) for n in range(3))
    digest = render_plain(DigestInput(items=held, broken=(), proposals=()))
    assert digest.count("Daily limit reached: Hermes saved 3 more for your digest.") == 1
    assert "held back" not in digest


def test_a_completed_triage_is_recorded_after_the_call_with_the_model_that_answered(monkeypatch):
    """``triage`` is reserved before the call; ``triage_done`` is written after it, per account, with
    the verdicts the model actually gave (a partial answer counts only those; a failure 0) and the model
    that answered (never the configured one; "" when the call failed)."""
    from awareness.pipeline import EVENT_TRIAGE_DONE, run_awareness_tick
    from awareness.consent import WatchAccount, set_watching

    set_watching(WatchAccount.parse("gmail"), True)
    reply = _reply(["digest"])  # answers item 0 of 2
    reply.model = "google/gemini-3.6-flash"
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda task, **kw: reply)
    commit_tick("gmail", [Change(app="gmail", item_id=f"m{i}", kind="email", summary={"subject": "fyi"})
                          for i in range(2)], "1")
    later = datetime.now(UTC) + timedelta(minutes=15)
    run_awareness_tick(now=later)
    done = [e for e in queue.events_since("1970-01-01T00:00:00+00:00") if e["kind"] == EVENT_TRIAGE_DONE]
    assert [(e["account"], e["items"], e["model"]) for e in done] == [("gmail", 1, "google/gemini-3.6-flash")]

    def fail(task, **kw):
        raise RuntimeError("provider down")

    monkeypatch.setattr("agent.auxiliary_client.call_llm", fail)
    commit_tick("gmail", [Change(app="gmail", item_id="m9", kind="email", summary={"subject": "fyi"})], "2")
    run_awareness_tick(now=later + timedelta(minutes=30))
    done = [e for e in queue.events_since("1970-01-01T00:00:00+00:00") if e["kind"] == EVENT_TRIAGE_DONE]
    assert [(e["items"], e["model"]) for e in done][-1] == (0, "")
