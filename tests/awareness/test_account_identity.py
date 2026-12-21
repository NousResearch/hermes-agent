"""Behaviour contract for watched-account identity: a hosted account is watched by its stable Portal
connection id, so renaming it keeps it watched with its cursor, and an entry saved by name before
ids existed is re-keyed (consent, cursor, rows, job) on the watcher's next read."""

from __future__ import annotations

import pytest

from awareness import accounts, pull
from awareness.consent import WatchAccount, set_watching, watched_accounts
from awareness.queue import commit_tick, read_cursor
from awareness.watch_jobs import ensure_watcher_job, run_watch_job, start_watching, stop_watching, watcher_job
from tools.connectors.read_request import ReadRequest


def _portal(monkeypatch, rows: list[dict]) -> list[str]:
    """A Portal holding ``rows`` and a Gmail feed one history id ahead per tick; returns the account
    names the reads were addressed to."""
    monkeypatch.setattr(accounts, "_portal_accounts", lambda app, retired=False: [
        r for r in rows if r["connector"] == app and (retired or not r.get("disabled"))])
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


def test_a_reconnect_ends_the_watch_and_only_the_users_new_consent_starts_another(monkeypatch):
    """A reconnect retires the watched connection (the Portal ends its watch) and lists a new one under
    the same name, which may be another mailbox: nothing moves to it. The watcher says so and how to
    choose again; the user's explicit new watch on the new connection stops the gone one."""
    from awareness import watch_jobs

    offered: list[tuple[str, bool]] = []
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: offered.append((account.key, on)))
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work", "disabled": True},
            {"connector": "gmail", "connectionId": "conn_9", "alias": "work"}]
    addressed = _portal(monkeypatch, rows)
    account = WatchAccount.parse("gmail/work@conn_1")
    set_watching(account, True)
    job = ensure_watcher_job(account)
    commit_tick(account.key, [], "10")

    for _tick in range(2):
        ok, output = run_watch_job(job, account.key)
        assert not ok and "reconnected" in output and "watch gmail/work on" in output
    assert addressed == [] and offered == [] and [a.key for a in watched_accounts()] == ["gmail@conn_1"]

    start_watching(WatchAccount.parse("gmail/work@conn_9"))  # the user's explicit choice
    assert [a.key for a in watched_accounts()] == ["gmail@conn_9"] and offered == [("gmail@conn_9", True)]
    assert read_cursor("gmail@conn_9") is None  # its own baseline, never the old connection's cursor


def test_watching_again_after_sign_in_moves_the_name_keyed_watch_instead_of_doubling_it(monkeypatch):
    from cron.jobs import list_jobs

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    legacy = WatchAccount.parse("gmail/work")
    first, _ = start_watching(legacy)  # signed out: saved by name
    commit_tick(legacy.key, [], "10")
    second, _ = start_watching(WatchAccount.parse("gmail/work@conn_1"))  # signed in: by connection id
    watchers = [j for j in list_jobs(include_disabled=True) if j["name"].startswith("Watch ")]
    assert [j["id"] for j in watchers] == [first["id"]] == [second["id"]]
    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"] and read_cursor("gmail@conn_1") == "10"


def test_an_interrupted_move_is_finished_by_the_next_tick(monkeypatch):
    from awareness.consent import rekey

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    legacy = WatchAccount.parse("gmail/work")
    job, _ = start_watching(legacy)
    commit_tick(legacy.key, [], "10")
    rekey(legacy, WatchAccount.parse("gmail/work@conn_1"))  # consent moved, then the process died
    assert run_watch_job(job, legacy.key) == (True, "")  # the job still passes the old key
    assert read_cursor("gmail@conn_1") == "11" and watcher_job(WatchAccount.parse("gmail@conn_1")) is not None


def test_a_move_waits_while_a_triage_or_wake_holds_the_rows(monkeypatch):
    from awareness.queue import Change, ChangeState, StateChange, set_states

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    legacy = WatchAccount.parse("gmail/work")
    job, _ = start_watching(legacy)
    commit_tick(legacy.key, [Change(app="gmail", item_id="m1", kind="email")], "10")
    set_states([StateChange(legacy.key, "m1", ChangeState.drained)])  # a triage took it
    assert run_watch_job(job, legacy.key) == (True, "")
    assert [a.key for a in watched_accounts()] == ["gmail/work"] and addressed == ["work"]
    set_states([StateChange(legacy.key, "m1", ChangeState.digest)])  # the triage wrote back by key
    assert run_watch_job(job, legacy.key) == (True, "")
    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"]


def test_a_deferred_move_still_reads_only_the_resolved_connection(monkeypatch):
    """A name-keyed watch whose move waits for a triage or wake keeps its rows under the old key, but
    its reads are pinned to the connection the name resolved to, and confirmed after: a reconnect that
    moves the name mid-read keeps nothing. Nothing is offered to the Portal under the old key."""
    from awareness import watch_jobs
    from awareness.pull import last_read
    from awareness.queue import Change, ChangeState, StateChange, set_states
    from tools.connectors.read_request import ConnectorReadError, Failure

    offered: list[str] = []
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: offered.append(account.key))
    monkeypatch.setattr(watch_jobs, "ensure_mirrored",
                        lambda account: offered.append(account.key) if account.connection_id else None)
    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}]
    _portal(monkeypatch, rows)
    pinned: list[object] = []

    def read_then_reconnect(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        pinned.append(request.connection_id)
        live = [r for r in rows if not r.get("disabled")]
        if request.connection_id and not any(r["connectionId"] == request.connection_id for r in live):
            raise ConnectorReadError(Failure.not_signed_in, "ALIAS_UNKNOWN")
        rows[:] = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work", "disabled": True},
                   {"connector": "gmail", "connectionId": "conn_2", "alias": "work"}]
        return {"response": {"data": {"history": [], "historyId": "11"}}}

    monkeypatch.setattr(pull, "connector_read", read_then_reconnect)
    legacy = WatchAccount.parse("gmail/work")
    set_watching(legacy, True)
    job = ensure_watcher_job(legacy)
    commit_tick(legacy.key, [Change(app="gmail", item_id="m1", kind="email")], "10")
    set_states([StateChange(legacy.key, "m1", ChangeState.drained)])  # a triage holds the rows

    ok, output = run_watch_job(job, legacy.key)
    assert not ok and "no longer reaches" in output
    assert pinned == ["conn_1"]
    assert read_cursor(legacy.key) == "10" and last_read(legacy.key) == ""
    assert [a.key for a in watched_accounts()] == ["gmail/work"] and watcher_job(legacy) is not None
    assert [key for key in offered if key == legacy.key] == []


def test_stopping_by_app_name_stops_the_named_account_and_the_last_one_removes_the_shared_jobs(monkeypatch):
    from cron.jobs import list_jobs

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    start_watching(WatchAccount.parse("gmail/work@conn_1"))
    assert stop_watching(WatchAccount.parse("gmail")) is True
    assert watched_accounts() == [] and list_jobs(include_disabled=True) == []


def test_a_new_account_reusing_a_removed_ones_name_is_not_shown_as_watched():
    from hermes_cli.connectors_cmd import _is_watched, _watched_keys

    set_watching(WatchAccount.parse("gmail/work@conn_1"), True)
    watched = set(_watched_keys())
    assert _is_watched({"connector": "gmail", "connectionId": "conn_1", "alias": "work"}, watched)
    assert not _is_watched({"connector": "gmail", "connectionId": "conn_2", "alias": "work"}, watched)


def test_a_rename_and_a_new_watch_at_once_keep_both(monkeypatch):
    """A watcher re-keying its entry while the user turns on another account: whichever saves second
    reads the list after the first saved, so neither choice is lost."""
    import threading

    from awareness import consent
    from hermes_cli import config as hermes_config

    set_watching(WatchAccount.parse("gmail/work"), True)
    real, entered, release = hermes_config.read_raw_config, threading.Event(), threading.Event()

    def read_raw_config():
        cfg = real()
        if threading.current_thread().name == "rekey":
            entered.set()
            release.wait(10)
        return cfg

    monkeypatch.setattr(hermes_config, "read_raw_config", read_raw_config)
    rekey = threading.Thread(target=consent.rekey, name="rekey",
                             args=(WatchAccount.parse("gmail/work"), WatchAccount.parse("gmail/work@conn_1")))
    rekey.start()
    assert entered.wait(10)
    user = threading.Thread(target=set_watching, args=(WatchAccount.parse("slack"), True))
    user.start()
    user.join(2)  # unlocked, the user's save lands here, and the re-key then writes over it
    release.set()
    rekey.join(10)
    user.join(10)
    assert {a.key for a in watched_accounts()} == {"gmail@conn_1", "slack"}


def test_a_name_moved_to_another_connection_mid_read_keeps_nothing_from_it(monkeypatch):
    """A reconnect moves the account's name to a new connection while a tick (or a people rebuild, or a
    pushed Calendar read) is reading. Every read is pinned to the watched connection id, which the
    gateway resolves only to that account (a retired one is refused without a vendor call), so nothing
    is ever sent to the new connection; and a read whose name no longer reaches the watched connection
    afterwards keeps nothing (no cursor move, no read evidence)."""
    from awareness.pull import WatcherBroken, account_reader, last_read
    from tools.connectors.read_request import ConnectorReadError, Failure

    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}]
    _portal(monkeypatch, rows)
    executed: list[str] = []

    def gateway(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        """The gateway's account choice: a pinned id reaches only that live account, a name whoever holds it."""
        live = [r for r in rows if not r.get("disabled")]
        match = next((r for r in live if r["connectionId"] == request.connection_id), None) if request.connection_id \
            else next((r for r in live if r["alias"] == request.account), None)
        if match is None:
            raise ConnectorReadError(Failure.not_signed_in, "ALIAS_UNKNOWN")
        executed.append(match["connectionId"])
        return {"response": {"data": {"history": [], "historyId": "11"}}}

    def reconnect() -> None:
        rows[:] = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work", "disabled": True},
                   {"connector": "gmail", "connectionId": "conn_2", "alias": "work"}]

    def read_then_reconnect(request: ReadRequest, *, connect_mcp: bool = False) -> dict:
        answer = gateway(request)
        reconnect()
        return answer

    monkeypatch.setattr(pull, "connector_read", read_then_reconnect)
    account = WatchAccount.parse("gmail/work@conn_1")
    set_watching(account, True)
    job = ensure_watcher_job(account)
    commit_tick(account.key, [], "10")
    ok, output = run_watch_job(job, account.key)
    assert not ok and "no longer reaches" in output and executed == ["conn_1"]
    assert read_cursor(account.key) == "10" and last_read(account.key) == ""

    rows[:] = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}]
    monkeypatch.setattr(pull, "connector_read", gateway)
    _app, read = account_reader(account)  # resolved while the name still reached conn_1
    reconnect()  # then the name moved, before this reader's next call
    with pytest.raises(WatcherBroken):
        read("GMAIL_LIST_HISTORY", {"start_history_id": "1"})
    assert executed == ["conn_1"]  # nothing was sent to conn_2
