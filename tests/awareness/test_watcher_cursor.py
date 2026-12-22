"""Behaviour contract for watcher cursors: a tick that cannot read everything (more new items than
its detail budget, more pages than its page budget) never moves the cursor past an item it did not
commit, so a backlog arrives over the next ticks with nothing skipped."""

from __future__ import annotations

import pytest

from awareness import pull
from awareness.consent import WatchAccount, set_watching
from awareness.queue import list_changes, read_cursor
from tools.connectors.read_request import ReadRequest


@pytest.fixture(autouse=True)
def _watched():
    """The ticks here read accounts the user watches: a tick keeps what it read only for a watched one."""
    for entry in ("gmail", "slack", "googlecalendar"):
        set_watching(WatchAccount.parse(entry), True)


def _gmail_feed(total: int, page_size: int = 100):
    """A Gmail history feed holding one added inbox message per history id 1..total."""
    details: list[str] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        args = request.arguments
        if request.tool == "GMAIL_LIST_HISTORY":
            start = int(args["start_history_id"])
            offset = int(args.get("page_token") or 0)
            entries = [n for n in range(1, total + 1) if n > start][offset:offset + page_size]
            more = offset + page_size < len([n for n in range(1, total + 1) if n > start])
            return {"response": {"data": {
                "history": [{"id": str(n), "messagesAdded": [{"message": {"id": f"m{n}"}}]} for n in entries],
                "historyId": str(total), **({"nextPageToken": str(offset + page_size)} if more else {})}}}
        if request.tool == "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID":
            details.append(args["message_id"])
            return {"response": {"data": {"id": args["message_id"], "labelIds": ["INBOX"],
                                          "payload": {"headers": [{"name": "Subject", "value": "hi"}]}}}}
        raise AssertionError(request.tool)

    return read, details


@pytest.mark.parametrize("max_pages, page_size, ticks", [
    (5, 100, 3),  # the detail budget (50 new messages a tick) cuts the tick short
    (1, 20, 7),   # the page budget cuts it short
])
def test_a_backlog_arrives_over_ticks_with_nothing_skipped(monkeypatch, max_pages, page_size, ticks):
    read, details = _gmail_feed(130, page_size)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", max_pages)
    account = WatchAccount.parse("gmail")
    from awareness.queue import commit_tick
    commit_tick("gmail", [], "0")  # a watcher past its bootstrap, cursor at history id 0
    for _ in range(ticks):
        pull.run_watch_tick(account)
        assert int(read_cursor("gmail")) <= max(int(c.item_id[1:]) for c in list_changes(None, limit=1000))
    assert sorted(int(c.item_id[1:]) for c in list_changes(None, limit=1000)) == list(range(1, 131))
    assert len(details) == 130  # each message's detail read once, never again on a re-read
    assert read_cursor("gmail") == "130"


def _calendar_feed(total: int, page_size: int = 10):
    """Calendar events list: ``total`` updated events in pages; returns the queries it saw."""
    queries: list[dict] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        from datetime import datetime

        args = request.arguments
        queries.append(dict(args))
        offset = int(args.get("pageToken") or 0)
        # Every event starts (and ends) on 8 Dec: a listing bounded to end after a later time has none.
        ends_after = args.get("timeMin")
        none = bool(ends_after) and datetime.fromisoformat(ends_after) >= datetime.fromisoformat("2026-12-08T10:00:00+00:00")
        rows = [] if none else list(range(offset, min(offset + page_size, total)))
        more = not none and offset + page_size < total
        return {"response": {"data": {
            "items": [{"id": f"e{n}", "updated": "2026-12-07T10:00:00Z", "summary": f"Event {n}",
                       "status": "confirmed", "start": {"dateTime": "2026-12-08T10:00:00Z"},
                       "attendees": [{"self": True, "responseStatus": "needsAction"}]} for n in rows],
            **({"nextPageToken": str(offset + page_size)} if more else {})}}}

    return read, queries


def test_a_slack_backlog_bigger_than_a_tick_resumes_and_skips_nothing(monkeypatch):
    from awareness.queue import commit_tick

    read, state, ts = _dated_slack_feed(70)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 2)
    account = WatchAccount.parse("slack")
    commit_tick("slack", [], "0")
    pull.run_watch_tick(account)
    state["total"] = 75  # five new messages arrive while the backlog is read
    for _ in range(8):
        pull.run_watch_tick(account)
    seen = {round((float(c.item_id.split(":")[1]) - ts(0)) / ts.step) for c in list_changes(None, limit=1000)}
    assert seen == set(range(1, 76))
    assert float(read_cursor("slack")) == ts(75)


def test_a_calendar_backlog_resumes_with_its_own_query_and_ends_at_its_start(monkeypatch):
    from datetime import UTC, datetime, timedelta
    from awareness.queue import commit_tick

    read, queries = _calendar_feed(45)  # five pages: three ticks at two pages each
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 2)
    account = WatchAccount.parse("googlecalendar")
    commit_tick("googlecalendar", [], "2026-12-07T00:00:00+00:00")
    start = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
    for tick in range(2):
        pull.run_watch_tick(account, now=start + timedelta(minutes=5 * tick))
        assert read_cursor("googlecalendar") == "2026-12-07T00:00:00+00:00"  # not past an unread page
    pull.run_watch_tick(account, now=start + timedelta(minutes=10))
    assert sorted(int(c.item_id.split(":")[0][1:]) for c in list_changes(None, limit=1000)) == list(range(45))
    window = [q for q in queries if "updatedMin" in q and q.get("singleEvents") is True]  # the window's feed
    assert {q["timeMin"] for q in window} == {start.isoformat(timespec="seconds")}  # one query, resumed
    assert read_cursor("googlecalendar") == start.isoformat(timespec="seconds")  # the backlog's own start


class _Stamps:
    """Message ``n``'s Slack ts: one every six hours from 1 Dec 2026, so a backlog spans days."""

    step = 6 * 3600

    def __init__(self) -> None:
        from datetime import UTC, datetime

        self.base = datetime(2026, 12, 1, tzinfo=UTC).timestamp()

    def __call__(self, n: int) -> float:
        return self.base + n * self.step


def _dated_slack_feed(total: int, page_size: int = 10):
    """Slack search, newest first, over messages 1..total honouring the ``before:<date>`` modifier;
    new messages can arrive (``state["total"]``) and read ones be deleted between ticks."""
    from datetime import UTC, datetime

    ts = _Stamps()
    state: dict = {"deleted": set(), "queries": [], "total": total}

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        query = str(request.arguments["query"])
        state["queries"].append(query)
        before = query.partition("before:")[2]
        limit = datetime.fromisoformat(before).replace(tzinfo=UTC).timestamp() if before else float("inf")
        page = int(request.arguments.get("page") or 1)
        rows = [n for n in range(state["total"], 0, -1) if n not in state["deleted"] and ts(n) < limit]
        shown = rows[(page - 1) * page_size:page * page_size]
        return {"response": {"data": {"messages": {
            "matches": [{"ts": f"{ts(n):.6f}", "channel": {"id": "D1", "is_im": True}, "user": "U9",
                         "text": f"msg {n}"} for n in shown],
            "paging": {"page": page, "pages": -(-len(rows) // page_size)}}}}}

    return read, state, ts


def test_a_slack_backlog_survives_more_than_a_page_of_deletions_between_ticks(monkeypatch):
    from awareness.queue import commit_tick

    read, state, ts = _dated_slack_feed(200)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 3)
    account = WatchAccount.parse("slack")
    commit_tick("slack", [], "0")
    pull.run_watch_tick(account)  # reads 200..171
    state["deleted"] |= set(range(200, 140, -1))  # 60 deletions, already-read ones among them
    for _ in range(12):
        pull.run_watch_tick(account)
    seen = {round((float(c.item_id.split(":")[1]) - ts(0)) / ts.step) for c in list_changes(None, limit=1000)}
    assert set(range(1, 141)) | set(range(171, 201)) <= seen  # read before the deletions, or still there  # every message that still exists, or was read
    assert any("before:" in q for q in state["queries"])  # resumed by timestamp, not by page offset
    assert float(read_cursor("slack")) == ts(200)


def test_a_new_slack_watch_with_a_backlog_resumes_it_and_keeps_its_baseline(monkeypatch):
    """A first tick that runs out of pages saves its position with the cursor still unset; the next
    ticks continue from that position (never rereading the newest pages forever) and keep the first
    tick's catch-up cutoff, so the older pages of a new watch are never queued as new."""
    from datetime import UTC, datetime, timedelta

    read, state, ts = _dated_slack_feed(70)
    monkeypatch.setattr(pull, "connector_read", read)
    monkeypatch.setattr(pull, "_MAX_PAGES", 2)
    account = WatchAccount.parse("slack")
    turned_on = datetime.fromtimestamp(ts(70), UTC) + timedelta(minutes=1)
    for tick in range(8):
        pull.run_watch_tick(account, now=turned_on + timedelta(minutes=5 * tick))
    seen = {round((float(c.item_id.split(":")[1]) - ts(0)) / ts.step) for c in list_changes(None, limit=1000)}
    assert seen == {70}  # the last 2 hours of what existed; 69 pages of history are not news
    assert any("before:" in q for q in state["queries"])  # the backlog was walked, not reread
    assert float(read_cursor("slack")) == ts(70)  # and it ended at its newest message


def _pausing_feed(monkeypatch, pause_after: int):
    """A two-page Gmail feed whose watcher job the user pauses once ``pause_after`` reads returned."""
    from cron.jobs import pause_job

    from awareness.watch_jobs import ensure_watcher_job

    account = WatchAccount.parse("gmail")
    job = ensure_watcher_job(account)
    inner, _details = _gmail_feed(40, page_size=20)
    tools: list[str] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        tools.append(request.tool)
        response = inner(request, connect_mcp=connect_mcp)
        if len(tools) == pause_after:
            pause_job(job["id"])  # the user pauses while this read is in flight
        return response

    monkeypatch.setattr(pull, "connector_read", read)
    from awareness.queue import commit_tick
    commit_tick("gmail", [], "0")
    return account, job, tools


def test_a_pause_during_a_multi_page_pull_stops_its_reads_and_keeps_nothing(monkeypatch):
    """Pausing a watcher is the user's "stop reading this account": a run already reading takes no
    further page or detail, and commits nothing it read (rows, cursor) after the pause."""
    account, job, tools = _pausing_feed(monkeypatch, pause_after=1)
    result = pull.run_watch_tick(account)
    assert tools == ["GMAIL_LIST_HISTORY"]  # the page in flight finished; nothing after it was read
    assert list_changes(None, limit=1000) == [] and read_cursor("gmail") == "0"
    assert result.queued == 0 and result.cursor == "0"

    from cron.jobs import resume_job
    resume_job(job["id"])
    pull.run_watch_tick(account)  # resumed: the next tick reads what the paused one left
    assert len(list_changes(None, limit=1000)) == 40 and read_cursor("gmail") == "40"


def test_a_pause_after_the_last_read_commits_nothing(monkeypatch):
    """A pause landing after every read but before the commit keeps none of them either."""
    account, _job, tools = _pausing_feed(monkeypatch, pause_after=2 + 40)  # both pages, every detail
    pull.run_watch_tick(account)
    assert len(tools) == 42
    assert list_changes(None, limit=1000) == [] and read_cursor("gmail") == "0"


def test_a_watcher_run_paused_mid_read_is_a_silent_run_not_a_broken_one(monkeypatch):
    """The job's own run ends quietly (no incident): the pause is the user's choice, not a failure."""
    from awareness.watch_jobs import run_watch_job

    _account, job, tools = _pausing_feed(monkeypatch, pause_after=1)
    monkeypatch.setattr("awareness.watch_jobs._resolved", lambda _job, account: account)
    monkeypatch.setattr("awareness.watch_jobs.ingest_events", lambda running: None)
    monkeypatch.setattr("awareness.watch_jobs.retry_withdrawals", lambda: None)
    monkeypatch.setattr("awareness.watch_jobs.ensure_mirrored", lambda account: None)
    assert run_watch_job(job, "gmail") == (True, "")
    assert tools == ["GMAIL_LIST_HISTORY"] and read_cursor("gmail") == "0"


def test_a_paused_tick_resolves_the_account_once_and_looks_up_no_executions(monkeypatch):
    """Ending a paused tick never resolves the account again (an MCP connect, or an error, after the
    user said stop), and the per-read pause check reads the jobs alone, never their run history."""
    from cron import executions

    account, _job, tools = _pausing_feed(monkeypatch, pause_after=1)
    resolved: list[str] = []
    real = pull.definition_for
    monkeypatch.setattr(pull, "definition_for", lambda a: resolved.append(a.key) or real(a))
    looked_up: list[str] = []
    for name in ("latest_executions", "live_executions"):
        monkeypatch.setattr(executions, name, lambda ids, _n=name: looked_up.append(_n) or {})
    result = pull.run_watch_tick(account)
    assert tools == ["GMAIL_LIST_HISTORY"] and looked_up == []
    assert resolved == ["gmail"] and result.app == "gmail" and result.cursor == "0"


def test_the_pause_check_reads_only_this_accounts_job(monkeypatch):
    """Paused means this account's own watcher job is paused or disabled; no job (a direct call) or
    another account's paused job is not, and a manual run (re-enabled) reads."""
    from cron.jobs import pause_job, trigger_job, update_job

    from awareness.watch_jobs import ensure_watcher_job

    assert not pull.paused("gmail")  # no job: a direct call reads
    gmail = ensure_watcher_job(WatchAccount.parse("gmail"))
    slack = ensure_watcher_job(WatchAccount.parse("slack"))
    pause_job(slack["id"])
    assert not pull.paused("gmail") and pull.paused("slack")
    update_job(gmail["id"], {"enabled": False})
    assert pull.paused("gmail")
    trigger_job(gmail["id"])
    trigger_job(slack["id"])
    assert not pull.paused("gmail") and not pull.paused("slack")
