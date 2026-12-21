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


def test_an_app_without_a_feed_is_checked_in_on_read_only_and_spaced(turns, main_chat, watch):
    account = watch("linear/work@conn_7")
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


def test_feed_accounts_alone_never_start_a_check_in(turns, watch):
    watch("gmail/work@conn_1")
    assert checkin.checkin_accounts() == []
    assert run_checkin_job(_checkin_job(), "") == (True, "") and turns.seen == []


def test_a_check_in_reads_only_accounts_it_can_still_address_and_records_each_read(turns, watch, portal_rows):
    """A no-feed account is resolved like every read before the check-in shows it to the model (a
    removed one, or a paused watcher, is left out), and its "last checked" is a read of it that
    worked, never the moment a check-in merely started."""
    from cron.jobs import pause_job

    from awareness.pull import last_read, note_read
    from awareness.status import status_report
    from awareness.watch_jobs import watcher_job

    watch("linear/work@conn_7")
    notion = watch("notion/team@conn_8")
    pause_job(watcher_job(notion)["id"])
    portal_rows[:] = [r for r in portal_rows if r["connectionId"] != "conn_7"]  # linear removed
    assert run_checkin_job(_checkin_job(), "") == (True, "") and turns.seen == []  # nothing readable

    portal_rows.append({"connector": "linear", "connectionId": "conn_7", "alias": "work"})
    assert run_checkin_job(_checkin_job(), "") == (True, "")
    shown = _shown(turns.seen[0]["payload"])["accounts"]
    assert [a["app"] for a in shown] == ["linear"] and shown[0]["since"]
    row = next(r for r in status_report().accounts if r.account == "linear@conn_7")
    assert row.coverage == "checkin" and row.last_checked == "" and last_read("linear@conn_7") == ""
    note_read("linear@conn_7")  # the check-in's own connector_read of it worked
    row = next(r for r in status_report().accounts if r.account == "linear@conn_7")
    assert row.last_checked == last_read("linear@conn_7") != ""


def test_the_panel_says_checked_only_after_the_check_in_really_read_the_account(turns, monkeypatch):
    """End to end over the real check-in: the scheduled job runs the turn, the turn reads the account
    through the real ``connector_read`` tool (only the transport below it is stubbed), and the panel's
    status (``awareness.status``) says checked, ok, a few times a day. Before that read, and when the
    check-in only started (its shared stamp), it reads not checked yet."""
    from tools.connectors import read_tool
    from awareness.overview import awareness_overview

    account = WatchAccount.parse("mcp:notes")
    set_watching(account, True)
    ensure_watcher_job(account)
    queue.write_state(checkin.NO_FEED + account.key, "1")  # its server offers no feed tool
    monkeypatch.setattr(checkin, "_read_tools", lambda acct: ["NOTES_LIST"])
    monkeypatch.setattr(read_tool, "connector_read", lambda request, **kw: {"response": {"notes": []}})

    def row():
        return {a.key: a for a in awareness_overview().accounts}["mcp:notes"]

    assert (row().coverage, row().last_check_at, row().last_status) == ("checkin", None, None)

    queue.write_state("checkin_last", hermes_now().isoformat())  # a check-in merely started
    assert (row().last_check_at, row().last_status) == (None, None)
    queue.delete_state("checkin_last")

    reads = []

    def run_turn(store, session_id, prompt):  # the model reads the account, as the prompt asks
        reads.append(read_tool.handle_connector_read({"app": "notes", "tool": "NOTES_LIST", "mcp": True}))
        return SimpleNamespace(reply="[SILENT]", silent=True, headline="", cost_usd=0.0, proposals=(),
                               session_id=session_id)

    monkeypatch.setattr("awareness.wake.run_turn", run_turn)
    assert run_checkin_job(_checkin_job(), "") == (True, "")

    assert reads and "error" not in json.loads(reads[0])
    checked = row()
    assert (checked.coverage, checked.last_status, checked.check_every_minutes) == ("checkin", "ok", None)
    assert checked.last_check_at and checked.last_ok_at
