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
    from tools.connectors import read_tool
    from tools.connectors.read_request import ConnectorReadError, Failure

    state = SimpleNamespace(seen=[], quiet=False, reads=[], ambient=[], failing=set(), failing_pages=set(),
                            workers=4, reply="Hey, Priya assigned you LIN-42 and wants it by Friday. Want a look?")

    def connector_read(request, **_kw):
        if request.account in state.failing or request.arguments.get("page") in state.failing_pages:
            raise ConnectorReadError(Failure.failed, "the app answered 500")
        return {"response": {"issues": []}}

    monkeypatch.setattr(read_tool, "connector_read", connector_read)

    def run_turn(store, session_id, prompt):
        import threading

        rows = store.messages.read_conversation(session_id)
        payload = next(r for r in reversed(rows) if r.role == "tool")
        state.seen.append({"prompt": prompt, "payload": payload.content})
        # The turn's own connector_read calls, in parallel, the way the agent runs a tool batch (a daemon
        # pool, each call carrying the turn's context), through the real registry entry. Meanwhile the
        # user's own turn in the same Awareness session reads too, on its own thread: never this
        # check-in's coverage, though it shares the session id.
        from agent.daemon_pool import DaemonThreadPoolExecutor
        from tools.context import propagate_context_to_thread
        from tools.registry import registry

        # Registers connector_read.
        import tools.connectors.tool

        others = [threading.Thread(target=registry.dispatch, args=("connector_read", args),
                                   kwargs={"session_id": session_id}) for args in state.ambient]
        for other in others:
            other.start()
        with DaemonThreadPoolExecutor(max_workers=state.workers) as pool:
            for future in [pool.submit(propagate_context_to_thread(registry.dispatch), "connector_read", args,
                                       session_id=session_id) for args in state.reads]:
                future.result(timeout=30)
        for other in others:
            other.join(30)
        from awareness.wake import WakeResult

        return WakeResult(reply=state.reply, silent=state.reply == "[SILENT]", headline="LIN-42 due Friday",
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



def test_watching_an_account_without_a_feed_promises_the_check_in_and_logs_no_traceback(monkeypatch, capsys, caplog):
    """``hermes connectors watch`` describes the cadence the account actually gets: an MCP server with
    no feed tool is checked in on at most four times a day, three hours apart, outside quiet hours (never
    "every 5m"). Rebuilding who matters skips it quietly (no feed is not a failure), while an account that
    fails to read is still logged with its traceback."""
    import logging

    from awareness import people_signals, pull
    from hermes_cli import connectors_cmd

    def no_feed(server):
        raise pull.NoFeed(f"MCP server {server!r} has none of the change-feed tools Hermes watches.")

    monkeypatch.setattr(pull, "_mcp_definition", no_feed)
    # The CLI's own entry (`hermes connectors watch mcp:notes on`), the path the Desktop shares.
    assert connectors_cmd._watch(SimpleNamespace(account="mcp:notes", state="on")) == 0
    said = capsys.readouterr().out
    assert "at most 4 times a day, at least 3 hours apart, outside your quiet hours" in said and "5m" not in said

    def reader(account):
        if account.mcp_server:
            raise pull.NoFeed("no feed")
        raise pull.WatcherBroken(pull.Failure.failed, "the app answered 500")

    monkeypatch.setattr(pull, "account_reader", reader)
    monkeypatch.setattr(people_signals, "_sessions", lambda store, now, out: None)
    with caplog.at_level(logging.DEBUG, logger="awareness.people_signals"):
        _out, failed = people_signals.collect(None, hermes_now(),
                                              [WatchAccount.parse("mcp:notes"), WatchAccount.parse("linear/work@conn_7")])
    assert failed == 1
    traced = [r.getMessage() for r in caplog.records if r.exc_info]
    assert traced == ["awareness people: linear@conn_7 could not be read"]


def test_a_check_in_starts_where_the_last_finished_one_did_not_at_the_last_read(turns, main_chat, watch, monkeypatch):
    """A one-item lookup (or the first read of a check-in that then failed) records a read for status,
    but the next check-in still covers everything since the last check-in that finished."""
    from awareness.pull import last_read, note_read

    account = watch("linear/work@conn_7")
    assert run_watch_job(ensure_watcher_job(account), account.key) == (True, "")
    job = _checkin_job()
    turns.reads = [{"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", "account": "work"}]
    assert run_checkin_job(job, "") == (True, "")
    first_since = _shown(turns.seen[0]["payload"])["accounts"][0]["since"]
    covered = checkin.checked_through(account.key)
    assert covered and covered > first_since

    queue.write_state("checkin_last", (hermes_now() - timedelta(hours=4)).isoformat())  # due again
    note_read(account.key)  # the user's own lookup of one issue
    assert last_read(account.key) > covered
    turns.reply = "[SILENT]"
    assert run_checkin_job(job, "") == (True, "")
    assert _shown(turns.seen[1]["payload"])["accounts"][0]["since"] == covered

    queue.write_state("checkin_last", (hermes_now() - timedelta(hours=4)).isoformat())
    through = checkin.checked_through(account.key)

    def fails(*_a, **_k):
        raise RuntimeError("Awareness wake failed: provider down")

    monkeypatch.setattr("awareness.wake.run_turn", fails)
    try:
        run_checkin_job(job, "")
    except RuntimeError:
        pass
    assert checkin.checked_through(account.key) == through  # a failed check-in covers nothing


def test_a_check_in_advances_only_the_accounts_its_own_turn_read(turns, main_chat, watch):
    """Coverage is per account and per turn: one the turn read successfully moves on; one it never
    read, one whose reads failed, or one read only by the user's own turn meanwhile (even in the same
    Awareness session) is looked at again from where it was."""
    read, failed, untouched = (watch(entry) for entry in ("linear/work@conn_7", "linear/home@conn_8", "linear/ops@conn_9"))
    for account in (read, failed, untouched):
        assert run_watch_job(ensure_watcher_job(account), account.key) == (True, "")
    turns.reads = [{"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", "account": "work"},
                   {"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", "account": "home"}]
    turns.failing = {"home"}
    turns.ambient = [{"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", "account": "ops"}]  # during the turn
    assert run_checkin_job(_checkin_job(), "") == (True, "")
    assert checkin.checked_through(read.key)
    assert checkin.checked_through(failed.key) == "" and checkin.checked_through(untouched.key) == ""
    from awareness.pull import last_read

    assert last_read(untouched.key)  # the user's own read did succeed; it just is not this check-in's


@pytest.mark.parametrize("order, workers", [("ok first", 1), ("failed first", 1), ("ok first", 4), ("failed first", 4)])
def test_one_failed_page_keeps_the_accounts_window_whatever_the_order(turns, main_chat, watch, order, workers):
    """An account counts as covered only when every read of it in the turn worked: a successful page
    and a failed page of the same account leave its window where it was, in either order and in
    parallel. The page that worked is still evidence that the account was read (status)."""
    from awareness.pull import last_read

    account = watch("linear/work@conn_7")
    assert run_watch_job(ensure_watcher_job(account), account.key) == (True, "")
    pages = [{"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", "account": "work", "arguments": {"page": n}}
             for n in (1, 2)]
    turns.reads = pages if order == "ok first" else pages[::-1]
    turns.failing_pages, turns.workers = {2}, workers
    assert run_checkin_job(_checkin_job(), "") == (True, "")
    assert checkin.checked_through(account.key) == ""
    assert last_read(account.key)


@pytest.mark.parametrize("named", [True, False])
def test_a_page_whose_account_lookup_failed_keeps_the_accounts_window(turns, main_chat, watch, monkeypatch, named):
    """Page 1 reads, then the Portal's account list fails while page 2 resolves the account: page 2 was
    never read, so the account is not covered (its window stays) even though no account was resolved
    for the failed read."""
    from awareness.accounts import AccountGone
    from tools.connectors import read_tool
    from tools.connectors.read_request import Failure

    account = watch("linear/work@conn_7")
    other = watch("linear/home@conn_8")
    for each in (account, other):
        assert run_watch_job(ensure_watcher_job(each), each.key) == (True, "")
    real, calls = read_tool.readable, []

    def portal_down_on_page_2(watched):
        calls.append(watched.key)
        if len(calls) > 2:  # page 1 resolved both linear accounts; page 2's lookup fails
            raise AccountGone(Failure.failed, "Nous Portal did not list the accounts: 503")
        return real(watched)

    monkeypatch.setattr(read_tool, "readable", portal_down_on_page_2)
    page = {"app": "linear", "tool": "LINEAR_SEARCH_ISSUES", **({"account": "work"} if named else {})}
    turns.reads = [{**page, "account": "work", "arguments": {"page": 1}}, {**page, "arguments": {"page": 2}}]
    turns.workers = 1
    assert run_checkin_job(_checkin_job(), "") == (True, "")
    assert checkin.checked_through(account.key) == ""
