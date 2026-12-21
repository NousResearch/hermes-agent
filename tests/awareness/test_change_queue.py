"""Behaviour contracts for the awareness change queue: a re-read item is never queued twice, and a
watcher's cursor moves only once the tick's items are committed."""

from __future__ import annotations

import sqlite3

import pytest

from awareness import queue
from awareness.queue import Change, ChangeState, commit_tick, drain_changes, list_changes, read_cursor


def _mail(item_id: str) -> Change:
    return Change(app="gmail", item_id=item_id, kind="email", summary={"subject": f"hello {item_id}"})


@pytest.mark.parametrize("existing", [False, True])
def test_rekey_keeps_calendar_starts_and_series_together(existing):
    old, new = "googlecalendar/work", "googlecalendar@conn_1"
    starts, series = queue.event_starts_key, queue.event_series_key
    queue.write_state(starts(old), '{"slot":"2027-01-03"}')
    queue.write_state(series(old), '{"slot":["weekly","2027-01-03"]}')
    if existing:
        queue.write_state(starts(new), '{"slot":"2027-02-04"}')  # older format without series
    queue.rekey_account(old, new)
    queue.rekey_account(old, new)  # interrupted migration replay
    assert queue.read_state(starts(old)) is None and queue.read_state(series(old)) is None
    if existing:
        assert queue.read_state(starts(new))[0] == '{"slot":"2027-02-04"}'
        assert queue.read_state(series(new)) is None
    else:
        assert queue.read_state(starts(new))[0] == '{"slot":"2027-01-03"}'
        assert queue.read_state(series(new))[0] == '{"slot":["weekly","2027-01-03"]}'


def test_insert_is_idempotent_per_account_and_item():
    assert commit_tick("gmail/work", [_mail("m1"), _mail("m2")], "100") == 2
    # The next tick re-reads m2 (overlapping pages) and finds m3.
    assert commit_tick("gmail/work", [_mail("m2"), _mail("m3")], "120") == 1
    # The same item id under another account is its own change.
    assert commit_tick("gmail/home", [_mail("m1")], "7") == 1
    assert sorted((c.account, c.item_id) for c in list_changes()) == [
        ("gmail/home", "m1"), ("gmail/work", "m1"), ("gmail/work", "m2"), ("gmail/work", "m3")]
    drained = drain_changes(limit=10)
    assert len(drained) == 4 and drain_changes(limit=10) == []
    # A drained item seen again is still not news.
    assert commit_tick("gmail/work", [_mail("m1")], "130") == 0
    assert list_changes(ChangeState.new) == []


def test_cursor_advances_only_after_the_items_commit():
    assert commit_tick("slack", [_mail("a")], "1.0") == 1
    # The second insert of the next tick fails (a full disk, a constraint), after the first went in.
    conn = sqlite3.connect(queue._db_path())
    conn.execute("""CREATE TRIGGER fail_on_b BEFORE INSERT ON awareness_changes
                    WHEN NEW.item_id = 'b' BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
    conn.commit()
    conn.close()
    with pytest.raises(sqlite3.DatabaseError):
        commit_tick("slack", [_mail("x"), _mail("b")], "2.0")
    # Neither the cursor nor the half-written tick landed: the next tick reads the same changes again.
    assert read_cursor("slack") == "1.0"
    assert [c.item_id for c in list_changes()] == ["a"]


def test_watch_consent_round_trips_through_the_profile_config():
    from awareness.consent import WatchAccount, set_watching, watched_accounts
    from hermes_cli.config import read_raw_config, save_config

    assert watched_accounts() == []
    assert set_watching(WatchAccount.parse("gmail/work"), True) is True
    assert [a.key for a in watched_accounts()] == ["gmail/work"]
    # A hand-written spelling watched_accounts() accepts can also be turned off.
    cfg = read_raw_config()
    cfg["tools"]["connectors"]["watch"] = [" GMAIL/work "]
    save_config(cfg)
    assert [a.key for a in watched_accounts()] == ["gmail/work"]
    assert set_watching(WatchAccount.parse("gmail/work"), False) is True
    assert watched_accounts() == []


def test_awareness_settings_load_from_the_profile_config():
    from datetime import time

    from awareness.settings import awareness_settings
    from hermes_cli.config import read_raw_config, save_config

    cfg = read_raw_config()
    cfg["awareness"] = {"window_minutes": 3, "max_wakes_per_day": 2, "max_triage_calls_per_tick": 1,
                        "max_triage_calls_per_day": 5, "digest_at": "06:30",
                        "quiet_hours": {"start": "23:00", "end": "06:00"}, "important_senders": ["Boss@X.example"]}
    save_config(cfg)
    settings = awareness_settings()
    assert (settings.window_minutes, settings.max_wakes_per_day, settings.max_triage_calls_per_tick,
            settings.max_triage_calls_per_day) == (3, 2, 1, 5)
    assert (settings.digest_at, settings.quiet_start, settings.quiet_end) == (time(6, 30), time(23), time(6))
    assert settings.important_senders == ("boss@x.example",) and settings.digest_schedule() == "30 6 * * *"
    cfg["awareness"] = {"max_wakes_per_day": "lots", "digest_at": "25:99"}  # a typo never lifts a limit
    save_config(cfg)
    assert awareness_settings().max_wakes_per_day == 12 and awareness_settings().digest_at == time(8)


def test_stopping_an_account_retires_its_pending_work():
    from awareness.queue import retire_account

    commit_tick("gmail/work", [_mail("p1"), _mail("p2")], "5")
    commit_tick("slack", [_mail("s1")], "1")
    assert retire_account("gmail/work") == 2
    assert [(c.account, c.item_id) for c in list_changes()] == [("slack", "s1")]


def test_pending_rows_stay_bounded_when_nothing_consumes_them(monkeypatch):
    from awareness.queue import ChangeState, Held, hold_untriaged, list_in_states, prune
    from hermes_time import now

    monkeypatch.setattr(queue, "PENDING_ROWS_PER_ACCOUNT", 50)
    commit_tick("gmail", [_mail(f"u{i}") for i in range(3)], "1")
    take = queue.take_for_triage(limit=3)
    queue.set_states([queue.StateChange(c.account, c.item_id, ChangeState.wake) for c in take], triaged=True)
    commit_tick("gmail", [_mail(f"f{i}") for i in range(200)], "2")  # a flood the digest never consumes
    hold_untriaged(Held.triage_limit, "Not sorted")
    assert prune(now().isoformat()) == 153
    left = list_in_states(ChangeState.wake, ChangeState.digest)
    assert len(left) == 50 and sum(1 for c in left if c.state is ChangeState.wake) == 3  # the urgent rows stay


def test_the_queue_listing_never_prints_a_senders_control_characters(capsys):
    from argparse import Namespace

    from hermes_cli.awareness_cmd import _queue

    commit_tick("gmail", [Change(app="gmail", item_id="x1", kind="email",
                                 summary={"subject": "hi\x1b]52;c;ZXZpbA==\x07there", "from": "a\x1b[2Jb"})], "1")
    assert _queue(Namespace(limit=10, drain=False, all=True, json=False)) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out and "hi ]52;c;ZXZpbA== there" in out
