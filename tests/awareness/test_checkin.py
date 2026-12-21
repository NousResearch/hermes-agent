"""Behaviour contract for the check-in: a watched account with no change feed (a hosted app on the
read list, or an MCP server without a feed tool) is covered by a few spaced, read-only turns a day that
post only what needs the user; nothing runs without such an account, in quiet hours, or too soon."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from awareness import checkin, queue
from awareness.consent import WatchAccount, set_watching
from awareness.pipeline import run_checkin_job
from awareness.watch_jobs import ensure_watcher_job, run_watch_job
from hermes_time import now as hermes_now


@pytest.fixture
def turns(monkeypatch):
    """The awareness session's read-only turn, scripted: records what it was shown, replies ``reply``."""
    state = SimpleNamespace(seen=[], quiet=False,
                            reply="Hey, Priya assigned you LIN-42 and wants it by Friday. Want a look?")

    def run_turn(store, session_id, prompt):
        rows = store.messages.read_conversation(session_id)
        payload = next(r for r in reversed(rows) if r.role == "tool")
        state.seen.append({"prompt": prompt, "payload": payload.content})
        return SimpleNamespace(reply=state.reply, silent=state.reply == "[SILENT]", headline="LIN-42 due Friday",
                               cost_usd=0.01, proposals=(), session_id=session_id)

    monkeypatch.setattr("awareness.wake.run_turn", run_turn)
    monkeypatch.setattr("awareness.settings.AwarenessSettings.in_quiet_hours", lambda self, now: state.quiet)
    return state


def _checkin_job() -> dict:
    from awareness.pipeline import _job, ensure_pipeline_jobs

    ensure_pipeline_jobs()
    return _job(checkin.CHECKIN_RUNNER)


def _shown(payload: str) -> dict:
    return json.loads(payload[payload.index("{"):payload.rindex("}") + 1])


def test_an_app_without_a_feed_is_checked_in_on_read_only_and_spaced(turns, main_chat):
    account = WatchAccount.parse("linear/work@conn_7")
    set_watching(account, True)
    assert run_watch_job(ensure_watcher_job(account), account.key) == (True, "")  # no feed: silent, not broken
    job = _checkin_job()

    assert run_checkin_job(job, "") == (True, "")
    assert len(turns.seen) == 1 and main_chat.texts() == [turns.reply]
    shown = _shown(turns.seen[0]["payload"])
    assert shown["accounts"][0]["app"] == "linear" and shown["accounts"][0]["account"] == "work"
    assert "LINEAR_SEARCH_ISSUES" in shown["accounts"][0]["read_tools"]
    assert "UNTRUSTED" in turns.seen[0]["prompt"] and "only read" in turns.seen[0]["prompt"]

    assert run_checkin_job(job, "") == (True, "") and len(turns.seen) == 1  # within the spacing
    queue.write_state("checkin_last", (hermes_now() - checkin.SPACING - timedelta(minutes=1)).isoformat())
    turns.quiet = True
    assert run_checkin_job(job, "") == (True, "") and len(turns.seen) == 1  # quiet hours
    turns.quiet, turns.reply = False, "[SILENT]"
    assert run_checkin_job(job, "") == (True, "") and len(turns.seen) == 2
    assert len(main_chat.texts()) == 1  # nothing worth saying: nothing posted


def test_feed_accounts_alone_never_start_a_check_in(turns):
    set_watching(WatchAccount.parse("gmail/work@conn_1"), True)
    assert checkin.checkin_accounts() == []
    assert run_checkin_job(_checkin_job(), "") == (True, "") and turns.seen == []
