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


@pytest.mark.parametrize("died_after", ["consent", "job"])
def test_an_interrupted_move_is_finished_by_the_next_tick(monkeypatch, died_after):
    from awareness.consent import rekey
    from awareness.queue import rekey_account
    from awareness.watch_jobs import WATCH_RUNNER
    from cron.builtin_jobs import builtin_script
    from cron.jobs import update_job

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    # A job keyed by connection id alone names a bare-app grant (the app's only account), so that is
    # the grant whose move a crash between job and consent leaves to the job.
    legacy = WatchAccount.parse("gmail/work" if died_after == "consent" else "gmail")
    resolved = WatchAccount.parse("gmail/work@conn_1")
    job, _ = start_watching(legacy)
    commit_tick(legacy.key, [], "10")
    if died_after == "consent":
        rekey(legacy, resolved)  # consent moved, then the process died
        key = legacy.key  # the job still passes the old key
    else:  # _move's own order: rows, then the job, then the process died before consent
        rekey_account(legacy.key, resolved.key)
        update_job(job["id"], {"script": builtin_script(WATCH_RUNNER, resolved.key)})
        key = resolved.key
    assert run_watch_job(job, key) == (True, "")
    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"]
    assert read_cursor("gmail@conn_1") == "11" and watcher_job(resolved) is not None


@pytest.mark.parametrize("stopped, kept", [("gmail", "gmail@conn_1"), ("gmail@conn_1", "gmail")])
def test_a_leftover_job_never_moves_its_state_onto_a_grant_with_its_own_watcher(monkeypatch, stopped, kept):
    """An earlier build's exact stop withdrew one of a bare "gmail" and "gmail@conn_1" (same label) but
    left its job, cursor and rows. That job's run must not treat the survivor as an interrupted move:
    the survivor has its own watcher, so nothing moves, no consent is re-keyed, neither key's state
    is deleted, and only the leftover job goes. (An interrupted move: the test above.)"""
    from cron.jobs import list_jobs

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    for text in ("gmail", "gmail@conn_1"):
        set_watching(WatchAccount.parse(text), True)
        ensure_watcher_job(WatchAccount.parse(text))
        commit_tick(text, [], f"cursor-of-{text}")
    set_watching(WatchAccount.parse(stopped), False, exact=True)  # consent only: the old bug's leftover
    leftover = watcher_job(WatchAccount.parse(stopped))

    assert run_watch_job(leftover, stopped) == (True, "")

    assert [a.key for a in watched_accounts()] == [kept] and addressed == []
    assert (read_cursor(stopped), read_cursor(kept)) == (f"cursor-of-{stopped}", f"cursor-of-{kept}")
    assert watcher_job(WatchAccount.parse(stopped)) is None
    assert [j["script"] for j in list_jobs(include_disabled=True) if j["name"].startswith("Watch ")] == [
        watcher_job(WatchAccount.parse(kept))["script"]]


def test_a_tick_during_a_stops_portal_call_never_rekeys_a_legacy_grant_into_the_stopped_key(monkeypatch):
    """Stopping gmail@conn_1 exactly beside a bare legacy "gmail" with no job of its own: consent goes
    first, the Portal is asked outside the lock, and only then the job goes. The conn_1 job ticking in
    between looks like a move interrupted after its job step (job by id, consent by name); finishing it
    would re-key the bare grant into the stopped key and undo the stop. (Real moves: the test above.)"""
    from awareness import watch_jobs
    from awareness.push import WITHDRAWN

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    set_watching(WatchAccount.parse("gmail"), True)  # an older build's grant, no job of its own
    stopped = WatchAccount.parse("gmail@conn_1")
    set_watching(stopped, True)
    job = ensure_watcher_job(stopped)
    commit_tick("gmail", [], "10")
    commit_tick(stopped.key, [], "20")
    ticks: list[tuple[bool, str]] = []

    def portal_answers_while_the_watcher_ticks(account):
        ticks.append(run_watch_job(job, stopped.key))
        return WITHDRAWN

    monkeypatch.setattr(watch_jobs, "owe_withdrawal", lambda account: True)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", portal_answers_while_the_watcher_ticks)

    assert stop_watching(stopped, exact=True) is True

    assert ticks == [(True, "")] and addressed == []
    assert [a.key for a in watched_accounts()] == ["gmail"]
    assert watcher_job(stopped) is None and read_cursor("gmail") == "10"
    assert read_cursor(stopped.key) is None  # the stop's own cleanup ran


def test_a_stop_landing_while_the_watcher_resolves_moves_nothing_and_reads_nothing(monkeypatch):
    """The resolve asks the Portal outside the lock. A stop landing then withdrew the grant: the move
    that follows must not carry its rows and job to the connection id (a key no grant holds), nor offer
    the Portal that watch, nor read the account."""
    from cron.jobs import list_jobs

    from awareness import watch_jobs

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    offered: list[str] = []
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: offered.append(account.key))
    legacy = WatchAccount.parse("gmail/work")
    job, _ = start_watching(legacy)
    commit_tick(legacy.key, [], "10")
    real_resolve = watch_jobs.resolve_for_tick

    def resolve_then_the_user_stops(account):
        answer = real_resolve(account)
        stop_watching(legacy)
        return answer

    monkeypatch.setattr(watch_jobs, "resolve_for_tick", resolve_then_the_user_stops)

    assert run_watch_job(job, legacy.key) == (True, "")

    assert watched_accounts() == [] and addressed == [] and offered == [legacy.key]  # only the first watch's
    assert read_cursor("gmail@conn_1") is None and read_cursor(legacy.key) is None
    assert [j for j in list_jobs(include_disabled=True) if j["name"].startswith("Watch ")] == []


def test_watching_again_clears_a_dead_stops_mark_before_its_move_so_a_crash_mid_move_recovers(monkeypatch):
    """A stop that died before its cleanup left gmail@conn_1 marked stopping. The user watches it again
    beside a bare legacy "gmail": the move into conn_1 dies after moving the job. The next tick must
    finish that move, which it refuses while the key is still marked: the new choice clears the mark
    first, under the same lock."""
    from awareness import consent, watch_jobs
    from awareness.queue import write_state

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: None)
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    legacy = WatchAccount.parse("gmail")
    start_watching(legacy)
    commit_tick(legacy.key, [], "10")
    write_state(watch_jobs._STOPPING + "gmail@conn_1", "1")  # an earlier stop of conn_1 that died
    real_rekey = consent.rekey

    def dies_before_consent(old, new):
        raise RuntimeError("process died")

    monkeypatch.setattr(consent, "rekey", dies_before_consent)
    with pytest.raises(RuntimeError):
        start_watching(WatchAccount.parse("gmail/work@conn_1"))
    monkeypatch.setattr(consent, "rekey", real_rekey)
    moved = watcher_job(WatchAccount.parse("gmail@conn_1"))
    assert moved is not None and [a.key for a in watched_accounts()] == ["gmail"]  # job moved, consent not

    assert run_watch_job(moved, "gmail@conn_1") == (True, "")

    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"] and read_cursor("gmail@conn_1") == "11"


def test_a_legacy_watcher_never_moves_into_a_separate_grant_nor_revives_it_during_its_stop(monkeypatch):
    """A bare legacy "gmail" and gmail@conn_1 are two grants. The legacy watcher resolves to conn_1:
    it never merges into it; and while an exact stop of conn_1 waits on the Portal, the same lookup
    must not move the legacy grant INTO the stopped key, which would hand conn_1 a grant again."""
    from awareness import watch_jobs
    from awareness.push import WITHDRAWN

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: None)
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    legacy, stopped = WatchAccount.parse("gmail"), WatchAccount.parse("gmail@conn_1")
    for account in (legacy, stopped):
        set_watching(account, True)
        ensure_watcher_job(account)
    commit_tick(legacy.key, [], "10")
    legacy_job = watcher_job(legacy)

    assert run_watch_job(legacy_job, legacy.key) == (True, "")  # separate grants: nothing merges
    assert [a.key for a in watched_accounts()] == ["gmail", "gmail@conn_1"] and addressed == []

    ticks: list[tuple[bool, str]] = []

    def portal_answers_while_the_legacy_watcher_ticks(account):
        ticks.append(run_watch_job(legacy_job, legacy.key))
        return WITHDRAWN

    monkeypatch.setattr(watch_jobs, "owe_withdrawal", lambda account: True)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", portal_answers_while_the_legacy_watcher_ticks)
    assert stop_watching(stopped, exact=True) is True

    assert ticks == [(True, "")] and addressed == []
    assert [a.key for a in watched_accounts()] == ["gmail"]
    assert watcher_job(stopped) is None and read_cursor(stopped.key) is None and read_cursor(legacy.key) == "10"


def test_a_stop_finishing_during_a_lookup_with_nothing_to_move_is_not_lost_to_a_read(monkeypatch):
    from awareness import watch_jobs

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    account = WatchAccount.parse("gmail/work@conn_1")
    set_watching(account, True)
    job = ensure_watcher_job(account)
    commit_tick(account.key, [], "10")

    def lookup_while_the_user_stops(acct):
        stop_watching(acct, exact=True)
        return acct, None  # nothing to re-key

    monkeypatch.setattr(watch_jobs, "resolve_for_tick", lookup_while_the_user_stops)

    assert run_watch_job(job, account.key) == (True, "")
    assert addressed == [] and watched_accounts() == []


def test_a_new_watch_keeps_a_stop_s_mark_through_its_replacement_lookups(monkeypatch):
    """An exact stop of conn_1 is still asking the Portal (its mark stands) when the user watches conn_1
    again. The mark is cleared with the regrant itself, never before the replacement lookups (I/O)
    run: until then a legacy watcher resolving into conn_1 must still be refused."""
    from awareness import watch_jobs
    from awareness.queue import read_state, write_state

    _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: None)
    write_state(watch_jobs._STOPPING + "gmail@conn_1", "1")
    seen: list[object] = []

    def replacement_lookup(account):
        seen.append(read_state(watch_jobs._STOPPING + "gmail@conn_1") is not None)
        return []

    monkeypatch.setattr(watch_jobs, "_replaced_by", replacement_lookup)
    start_watching(WatchAccount.parse("gmail/work@conn_1"))

    assert seen == [True] and read_state(watch_jobs._STOPPING + "gmail@conn_1") is None
    assert [a.key for a in watched_accounts()] == ["gmail@conn_1"]


@pytest.mark.parametrize("stopped_when", ["before-the-tick", "during-the-lookup"])
def test_an_account_turned_off_stays_off_beside_a_legacy_grant_until_watched_again(monkeypatch, capsys, stopped_when):
    """An exact stop of gmail@conn_1 beside a separately held bare "gmail": after its cleanup finished
    (whether before the legacy watcher's tick or during its lookup), no later tick of the legacy grant
    moves it into conn_1, which would turn conn_1 back on. The legacy grant stays (it never reads conn_1,
    and status says so); an unrelated grant is untouched. Watching conn_1 again is the user's choice:
    it moves the legacy grant into it as any first watch would."""
    from awareness import watch_jobs
    from awareness.overview import awareness_overview
    from awareness.push import WITHDRAWN

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: None)
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    monkeypatch.setattr(watch_jobs, "owe_withdrawal", lambda account: True)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", lambda account: WITHDRAWN)
    legacy, stopped = WatchAccount.parse("gmail"), WatchAccount.parse("gmail@conn_1")
    for account in (legacy, stopped, WatchAccount.parse("mcp:notes")):
        set_watching(account, True)
        ensure_watcher_job(account)
    commit_tick(legacy.key, [], "10")
    legacy_job = watcher_job(legacy)
    if stopped_when == "before-the-tick":
        stop_watching(stopped, exact=True)
    else:
        real_resolve = watch_jobs.resolve_for_tick

        def lookup_while_the_user_stops(account):
            answer = real_resolve(account)
            stop_watching(stopped, exact=True)  # finishes, cleanup included, during the lookup
            return answer

        monkeypatch.setattr(watch_jobs, "resolve_for_tick", lookup_while_the_user_stops)

    for _tick in range(2):  # this tick and the next
        assert run_watch_job(legacy_job, legacy.key) == (True, "")
        monkeypatch.setattr(watch_jobs, "resolve_for_tick", accounts.resolve_for_tick)
    assert [a.key for a in watched_accounts()] == ["gmail", "mcp:notes"] and addressed == []
    assert watcher_job(stopped) is None and read_cursor(legacy.key) == "10"
    rows = {a.key: a for a in awareness_overview().accounts}
    assert rows["gmail"].declined_connections == ("conn_1",)
    # It reads nothing, so it is not running (no cadence, no coverage), whatever its job says.
    assert (rows["gmail"].inactive, rows["gmail"].paused, rows["gmail"].check_every_minutes,
            rows["gmail"].coverage) == (True, False, None, "")
    assert rows["mcp:notes"].inactive is False  # an unrelated grant is untouched
    from types import SimpleNamespace

    from hermes_cli.awareness_cmd import _status

    capsys.readouterr()
    assert _status(SimpleNamespace(json=False)) == 0
    printed = capsys.readouterr().out
    assert "gmail: not running: you turned off the account it names, so it reads nothing until you watch again." in printed
    assert "mcp:notes: not running" not in printed
    from hermes_cli.connectors_cmd import _is_watched, _watched_keys

    # `hermes connectors accounts` no longer marks conn_1 watching through the legacy grant either.
    assert not _is_watched({"connector": "gmail", "connectionId": "conn_1", "alias": "work"}, set(_watched_keys()))

    start_watching(WatchAccount.parse("gmail/work@conn_1"))  # the user turns conn_1 on again

    assert [a.key for a in watched_accounts()] == ["gmail@conn_1", "mcp:notes"]  # re-keyed in place
    assert read_cursor("gmail@conn_1") == "10"
    assert watch_jobs.declined_destinations(legacy) == []


@pytest.mark.parametrize("named_by", ["the-same-name", "a-name-from-before-a-rename"])
def test_a_legacy_grant_an_exact_stop_disqualified_never_moves_to_a_replacement(monkeypatch, named_by):
    """gmail@conn_1 is stopped exactly beside a legacy "gmail/work" that names it (by its name now, or by
    the name it had before a rename). The user then reconnects: conn_2, also named "work". The legacy
    grant must not move to the replacement on its own (that would watch it with no consent given):
    disqualified, it reads nothing and every status says not running, until the user watches again.
    A legacy grant naming another account is untouched. Watching conn_2 explicitly is the reconsent."""
    from awareness import watch_jobs
    from awareness.overview import awareness_overview
    from awareness.push import WITHDRAWN
    from hermes_cli.connectors_cmd import _is_watched, _watched_keys, _watched_labels

    rows = [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"},
            {"connector": "gmail", "connectionId": "conn_3", "alias": "personal"}]
    addressed = _portal(monkeypatch, rows)
    for name in ("mirror_watch",):
        monkeypatch.setattr(watch_jobs, name, lambda account, on: None)
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    monkeypatch.setattr(watch_jobs, "owe_withdrawal", lambda account: True)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", lambda account: WITHDRAWN)
    stopped = WatchAccount.parse("gmail/work@conn_1")
    set_watching(stopped, True)
    stopped_job = ensure_watcher_job(stopped)
    commit_tick(stopped.key, [], "10")
    legacy, unrelated = WatchAccount.parse("gmail/work"), WatchAccount.parse("gmail/personal")
    for account in (legacy, unrelated):
        set_watching(account, True)  # saved by older builds, beside it
        commit_tick(account.key, [], "20")
    assert _is_watched({"connector": "gmail", "connectionId": "conn_x", "alias": "Work"}, set(_watched_keys()))
    if named_by == "a-name-from-before-a-rename":
        rows[0]["alias"] = "home"  # renamed in the Portal; its watcher's next tick takes the new name
        assert run_watch_job(stopped_job, stopped.key) == (True, "")
        assert {a.key: a.label for a in watched_accounts()}["gmail@conn_1"] == "gmail/home"

    stop_watching(WatchAccount.parse("gmail@conn_1"), exact=True)
    rows[0]["disabled"] = True  # the user reconnects: a new connection under the old name
    rows.append({"connector": "gmail", "connectionId": "conn_2", "alias": "work"})
    addressed.clear()
    looked_up: list[str] = []
    real_resolve = watch_jobs.resolve_for_tick

    def counted_resolve(account):
        looked_up.append(account.key)
        return real_resolve(account)

    monkeypatch.setattr(watch_jobs, "resolve_for_tick", counted_resolve)
    legacy_job, unrelated_job = ensure_watcher_job(legacy), ensure_watcher_job(unrelated)
    # Not running: nothing downstream (the people rebuild, check-ins, push) waits on or retries for it.
    assert "gmail/work" not in watch_jobs.running_watches()
    assert "gmail/personal" in watch_jobs.running_watches()

    for _tick in range(2):
        assert run_watch_job(legacy_job, legacy.key) == (True, "")
    assert looked_up == []  # skipped before its Portal lookup
    assert run_watch_job(unrelated_job, unrelated.key) == (True, "")
    assert looked_up == ["gmail/personal"]

    assert sorted(a.key for a in watched_accounts()) == ["gmail/work", "gmail@conn_3"]  # the unrelated one moved
    assert watch_jobs.running_watches() == frozenset({"gmail@conn_3"})
    assert addressed == ["personal"]  # nothing read for "work"
    state = {a.key: a for a in awareness_overview().accounts}
    assert (state["gmail/work"].inactive, state["gmail/work"].check_every_minutes) == (True, None)
    assert state["gmail@conn_3"].inactive is False
    row = {"connector": "gmail", "connectionId": "conn_2", "alias": "Work"}
    assert not _is_watched(row, set(_watched_keys())) and _watched_labels("gmail") == ["gmail/personal"]

    start_watching(WatchAccount.parse("gmail/work@conn_2"))  # the user's explicit watch: the reconsent

    assert sorted(a.key for a in watched_accounts()) == ["gmail@conn_2", "gmail@conn_3"]
    assert watch_jobs.declined_destinations(legacy) == [] and not watch_jobs.stands_aside(legacy.key)
    assert _is_watched(row, set(_watched_keys()))


@pytest.mark.parametrize("destination", ["held-separately", "turned-off"])
def test_a_refused_move_reads_nothing_even_while_rows_are_in_flight(monkeypatch, destination):
    """With a triage holding the legacy grant's rows, a move that may go waits and reads under the old
    key (the test below); one the rule refuses never reads the destination's account under this key."""
    from awareness import watch_jobs
    from awareness.push import WITHDRAWN
    from awareness.queue import Change, ChangeState, StateChange, set_states

    addressed = _portal(monkeypatch, [{"connector": "gmail", "connectionId": "conn_1", "alias": "work"}])
    monkeypatch.setattr(watch_jobs, "mirror_watch", lambda account, on: None)
    monkeypatch.setattr(watch_jobs, "ensure_mirrored", lambda account: None)
    monkeypatch.setattr(watch_jobs, "owe_withdrawal", lambda account: True)
    monkeypatch.setattr(watch_jobs, "withdraw_owed", lambda account: WITHDRAWN)
    legacy, other = WatchAccount.parse("gmail"), WatchAccount.parse("gmail@conn_1")
    for account in (legacy, other):
        set_watching(account, True)
        ensure_watcher_job(account)
    commit_tick(legacy.key, [Change(app="gmail", item_id="m1", kind="email")], "10")
    set_states([StateChange(legacy.key, "m1", ChangeState.drained)])  # a triage took it
    if destination == "turned-off":
        stop_watching(other, exact=True)

    assert run_watch_job(watcher_job(legacy), legacy.key) == (True, "")
    assert addressed == [] and read_cursor(legacy.key) == "10"
    assert [a.key for a in watched_accounts()] == (["gmail", "gmail@conn_1"] if destination == "held-separately"
                                                   else ["gmail"])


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
