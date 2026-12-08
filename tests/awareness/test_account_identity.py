"""Behaviour contract for watched-account identity: a hosted account is watched by its stable Portal
connection id, so renaming it keeps it watched with its cursor, and an entry saved by name before
ids existed is re-keyed (consent, cursor, rows, job) on the watcher's next read."""

from __future__ import annotations

from awareness import accounts, pull
from awareness.consent import WatchAccount, set_watching, watched_accounts
from awareness.queue import commit_tick, read_cursor
from awareness.watch_jobs import ensure_watcher_job, run_watch_job, watcher_job
from tools.connectors.read_request import ReadRequest


def _portal(monkeypatch, rows: list[dict]) -> list[str]:
    """A Portal holding ``rows`` and a Gmail feed one history id ahead per tick; returns the account
    names the reads were addressed to."""
    monkeypatch.setattr(accounts, "_portal_accounts", lambda app: [r for r in rows if r["connector"] == app])
    addressed: list[str] = []

    def read(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        addressed.append(str(request.account))
        start = int(request.arguments["start_history_id"])
        return {"response": {"data": {"history": [], "historyId": str(start + 1)}}}

    monkeypatch.setattr(pull, "connector_read", read)
    return addressed


def test_a_renamed_account_keeps_being_watched_with_its_cursor(monkeypatch):
    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}]
    addressed = _portal(monkeypatch, rows)
    account = WatchAccount.parse("gmail/work").with_connection("conn_1", "work")
    set_watching(account, True)
    job = ensure_watcher_job(account)
    commit_tick(account.key, [], "10")

    assert run_watch_job(job, account.key) == (True, "")
    rows[0]["alias"] = "personal"  # renamed in the Portal
    assert run_watch_job(job, account.key) == (True, "")

    assert addressed == ["work", "personal"]
    assert read_cursor("gmail@conn_1") == "12"
    assert [(a.key, a.label) for a in watched_accounts()] == [("gmail@conn_1", "gmail/personal")]


def test_an_entry_saved_by_name_is_rekeyed_to_its_connection_on_read(monkeypatch):
    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}]
    _portal(monkeypatch, rows)
    legacy = WatchAccount.parse("gmail/work")
    set_watching(legacy, True)
    job = ensure_watcher_job(legacy)
    commit_tick(legacy.key, [], "10")

    assert run_watch_job(job, legacy.key) == (True, "")

    resolved = WatchAccount.parse("gmail/work@conn_1")
    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"]
    assert read_cursor("gmail/work") is None and read_cursor("gmail@conn_1") == "11"
    moved = watcher_job(resolved)
    assert moved is not None and moved["id"] == job["id"] and watcher_job(legacy) is None
    rows[0]["alias"] = "personal"
    assert run_watch_job(job, resolved.key) == (True, "")
    assert read_cursor("gmail@conn_1") == "12"


def test_a_removed_connection_is_a_broken_watcher_not_a_read_of_another_account(monkeypatch):
    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_2", "alias": "work"}])
    account = WatchAccount.parse("gmail/work@conn_1")
    set_watching(account, True)
    ok, output = run_watch_job(ensure_watcher_job(account), account.key)
    assert not ok and "no longer connected" in output and addressed == []
