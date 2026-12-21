"""The daily people rebuild reads every watched account over the network, outside any lock, and then
publishes people, rhythm and the agenda. A stop or a re-key (``watch_jobs._move``) that lands while it
reads makes what it read stale: it publishes nothing, keeps the state the change left (the re-keyed
agenda), and returns False so the existing retry runs it again. ``_move`` changes rows, job and consent
under ``watch_change_lock``, the lock the rebuild validates under, so a validation never sees half a move."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from awareness import pull, queue

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
PRIOR = [{"start": (NOW + timedelta(hours=1)).isoformat(), "title": "Design review", "account": "googlecalendar",
          "id": "evt0", "updated": "2026-12-06T08:00:00.000Z"}]


def _reads(monkeypatch, during) -> None:
    """Every account lists one event today; the first read runs ``during`` (the concurrent change)."""
    calls: list[str] = []

    def account_reader(account, *args):
        def read(tool, arguments):
            calls.append(account.key)
            if len(calls) == 1:
                during()
            return {"items": [{"id": "evt1", "start": {"dateTime": (NOW + timedelta(hours=3)).isoformat()},
                               "updated": "2026-12-07T08:00:00.000Z", "summary": "Fresh"}]}
        return "googlecalendar", read

    monkeypatch.setattr(pull, "account_reader", account_reader)


def _rebuild() -> bool:
    from awareness.people_signals import rebuild
    from awareness.session import open_store

    store = open_store()
    try:
        return rebuild(store, NOW)
    finally:
        store.close()


def _agenda() -> list:
    return json.loads(queue.read_state(queue.STATE_AGENDA)[0])


def test_a_stop_while_the_rebuild_reads_publishes_nothing(monkeypatch, watch):
    watch("googlecalendar")
    queue.write_state(queue.STATE_AGENDA, json.dumps(PRIOR))
    _reads(monkeypatch, lambda: queue.end_watch_generation("googlecalendar"))  # what a stop does first
    assert _rebuild() is False
    assert _agenda() == PRIOR and queue.read_state(queue.STATE_PEOPLE_BUILT) is None


def test_a_rekey_while_the_rebuild_reads_keeps_the_migrated_agenda(monkeypatch, watch):
    from awareness.consent import WatchAccount, watched_accounts
    from awareness.watch_jobs import _move

    old = watch("googlecalendar")
    new = WatchAccount.parse("googlecalendar@c_cal")
    queue.write_state(queue.STATE_AGENDA, json.dumps(PRIOR))
    _reads(monkeypatch, lambda: _move(old, new))
    assert _rebuild() is False
    assert [a.key for a in watched_accounts()] == [new.key]
    assert _agenda() == [{**PRIOR[0], "account": new.key}]  # never overwritten with the old key's read
    assert queue.read_state(queue.STATE_PEOPLE_BUILT) is None
    assert _rebuild() is True  # the retry, on the watch as it is now
    assert {e["account"] for e in _agenda()} == {new.key}


def test_an_unchanged_watch_publishes(monkeypatch, watch):
    watch("googlecalendar")
    _reads(monkeypatch, lambda: None)
    assert _rebuild() is True
    assert [(e["account"], e["id"]) for e in _agenda()] == [("googlecalendar", "evt1")]


def test_a_move_changes_rows_job_and_consent_under_the_watch_lock(monkeypatch, watch):
    from awareness import consent, watch_jobs

    held: list[bool] = []
    inside = [False]

    @contextmanager
    def lock():
        inside[0] = True
        try:
            yield
        finally:
            inside[0] = False

    real_rekey_account, real_rekey = queue.rekey_account, consent.rekey
    monkeypatch.setattr(watch_jobs, "watch_change_lock", lock)
    monkeypatch.setattr(queue, "rekey_account", lambda *a: (held.append(inside[0]), real_rekey_account(*a))[1])
    monkeypatch.setattr(consent, "rekey", lambda *a: (held.append(inside[0]), real_rekey(*a))[1])
    old = watch("googlecalendar")
    watch_jobs._move(old, consent.WatchAccount.parse("googlecalendar@c_cal"))
    assert held == [True, True]
