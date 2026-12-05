"""Kanban wakes that reach one local (Desktop/TUI/CLI) chat close together run as ONE turn.

Several cards finishing within seconds used to admit one wake turn each: N user bubbles, N agent
turns. The notifier now debounces local waking subscriptions per destination (without claiming,
so a restart loses nothing) and delivers what accumulated as one combined wake. Other platforms
and ``notify``-only subscriptions keep their per-card delivery and timing.
"""
import asyncio

import pytest

from agent.i18n import t
from gateway.config import Platform
from gateway.kanban_notify_batch import BatchPolicy
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tests.gateway.test_kanban_wake_scope import UnscopedAdapter, _one_notifier_tick
from tests.gateway.test_session_end_delegations import _local

GUIDANCE = t('gateway.kanban.wake.guidance')


async def _chat(tmp_path, monkeypatch, window=None):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    runner._kanban_dispatcher_lock_handle = object()
    runner._kanban_sub_fail_counts = {}
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'batch.db'))
    kb.init_db()
    if window is not None:
        (tmp_path / 'config.yaml').write_text(f'kanban:\n  local_notify_batch_seconds: {window}\n')
    return runner, authority, ref, authority.sessions[ref.session_id]


def _card(title, *, summary=None, block=None, platform='local', chat_id='', delivery_mode='wake', **sub):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title=title, assignee='worker')
        kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat_id,
                           delivery_mode=delivery_mode, **sub)
        if block:
            kb.block_task(conn, tid, reason=block)
        else:
            kb.complete_task(conn, tid, summary=summary)
        return tid
    finally:
        conn.close()


def _local_card(live, title, **kw):
    return _card(title, chat_id=live.source.chat_id, chat_type=live.source.chat_type,
                 user_id=live.source.user_id, **kw)


def _age_events(seconds, task_ids=None):
    conn = kbc.connect()
    try:
        with conn:
            if task_ids is None:
                conn.execute('UPDATE task_events SET created_at = created_at - ?', (seconds,))
            else:
                for tid in task_ids:
                    conn.execute('UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?',
                                 (seconds, tid))
    finally:
        conn.close()


def _cursors():
    conn = kbc.connect()
    try:
        return {row['task_id']: row['last_event_id'] for row in kbn.list_notify_subs(conn)}
    finally:
        conn.close()


async def _tick(runner):
    runner._running = True
    with pytest.MonkeyPatch.context() as mp:
        await _one_notifier_tick(mp, runner)


def _wakes(authority, ref):
    rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    return [row.payload for row in rows if '[kanban]' in str(row.payload.get('text'))]


def _receipt(payload):
    return payload['local_automation_v1'].get('display_text')


@pytest.mark.asyncio
async def test_cards_finishing_together_wake_a_local_chat_once(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    a = _local_card(live, 'Fix PR #112 per review', summary='Pushed 462da12 to PR #112\nmore detail')
    b = _local_card(live, 'Fix PR #112 round 2', summary='Pushed 4f97f68 to PR #112')
    c = _local_card(live, 'Review PR #112', block='Restart the gateway now?')
    before = _cursors()

    await _tick(runner)
    assert _wakes(authority, ref) == [], 'inside the window nothing is claimed'
    assert _cursors() == before

    _age_events(30)
    await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert wake['text'] == (
        '[kanban] 3 tasks updated.\n'
        f'- ✔ {a} · Fix PR #112 per review — Pushed 462da12 to PR #112 (default · @worker)\n'
        f'- ✔ {b} · Fix PR #112 round 2 — Pushed 4f97f68 to PR #112 (default · @worker)\n'
        f'- ⏸ {c} · Review PR #112 — blocked: Restart the gateway now? (default · @worker)\n'
        f'\n{GUIDANCE}')
    assert _receipt(wake) == f'[kanban] 3 tasks: ✔ {a}, ✔ {b}, ⏸ {c}'
    after = _cursors()
    assert all(after[tid] > before[tid] for tid in (a, b, c))

    await _tick(runner)
    assert len(_wakes(authority, ref)) == 1, 'claimed once'


@pytest.mark.asyncio
async def test_zero_window_keeps_one_wake_per_card(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch, window=0)
    tids = [_local_card(live, f'card {n}', summary=f'done {n}') for n in range(3)]
    await _tick(runner)
    wakes = _wakes(authority, ref)
    assert len(wakes) == 3
    assert sorted(w['text'].partition('\n')[0] for w in wakes) == sorted(
        f'[kanban] Task {tid} completed.' for tid in tids)


@pytest.mark.asyncio
async def test_a_non_local_subscription_is_delivered_on_the_first_tick(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    telegram = UnscopedAdapter()
    runner.adapters[Platform.TELEGRAM] = telegram
    _local_card(live, 'local one', summary='x')
    _local_card(live, 'local two', summary='y')
    remote = _card('remote', summary='z', platform='telegram', chat_id='4242', chat_type='dm', user_id='u1')

    await _tick(runner)
    assert [event.text.partition('\n')[0] for event in telegram.handled] == [f'[kanban] Task {remote} completed.']
    assert _wakes(authority, ref) == []


@pytest.mark.asyncio
async def test_a_steady_trickle_cannot_starve_the_batch(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    old = _local_card(live, 'first', summary='a')
    _age_events(BatchPolicy(20).hard_cap + 5, [old])
    _local_card(live, 'just now', summary='b')  # newest event is inside the window

    await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert wake['text'].startswith('[kanban] 2 tasks updated.\n')


@pytest.mark.asyncio
async def test_a_busy_chat_collects_its_cards_until_the_turn_ends(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    turn = asyncio.get_running_loop().create_future()
    live.task = turn
    tids = [_local_card(live, f'card {n}', summary=f'done {n}') for n in range(2)]
    _age_events(60)

    await _tick(runner)
    assert _wakes(authority, ref) == [], 'past the window, but the chat is running a turn'

    turn.set_result(None)
    await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert _receipt(wake) == f'[kanban] 2 tasks: ✔ {tids[0]}, ✔ {tids[1]}'


@pytest.mark.asyncio
async def test_a_long_busy_turn_does_not_hold_cards_past_the_busy_cap(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    live.task = asyncio.get_running_loop().create_future()
    _local_card(live, 'one', summary='a')
    _local_card(live, 'two', summary='b')
    _age_events(BatchPolicy(20).busy_cap + 5)

    await _tick(runner)
    assert len(_wakes(authority, ref)) == 1
    live.task.cancel()


@pytest.mark.asyncio
async def test_a_refused_batch_wake_rewinds_every_member(tmp_path, monkeypatch):
    from gateway import wake as wake_mod
    runner, _authority, _ref, live = await _chat(tmp_path, monkeypatch)
    tids = [_local_card(live, f'card {n}', summary=f'done {n}') for n in range(3)]
    _age_events(30)
    before = _cursors()
    calls = []

    async def refuse(*_a, **kw):
        calls.append(kw['text'])
        raise wake_mod.WakeNotAccepted(reason='queue_full')
    monkeypatch.setattr(wake_mod, 'deliver_wake', refuse)

    await _tick(runner)
    assert len(calls) == 1 and calls[0].startswith('[kanban] 3 tasks updated.')
    assert _cursors() == before and set(before) == set(tids)
    assert runner._kanban_sub_fail_counts == {}


@pytest.mark.asyncio
async def test_a_single_local_card_keeps_its_exact_wake_text(tmp_path, monkeypatch):
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    tid = _local_card(live, 'only card', summary='all good')
    _age_events(30)
    await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert wake['text'] == (
        f'[kanban] Task {tid} completed.\nTitle: only card\nAssignee: @worker\nBoard: default\n\n'
        f'Check the result or decide the next step.\nResult: all good\n\n{GUIDANCE}')
    assert _receipt(wake) == f'[kanban] Task {tid} completed.'


@pytest.mark.asyncio
async def test_a_failure_building_the_shared_wake_rewinds_every_member(tmp_path, monkeypatch):
    """Members are claimed before the combined text is built: a failure there must not strand them."""
    from gateway import kanban_notify_batch
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    tids = [_local_card(live, f'card {n}', summary=f'done {n}') for n in range(3)]
    _age_events(30)
    before = _cursors()

    def broken(_ready):
        raise RuntimeError('cannot compose')
    with monkeypatch.context() as mp:
        mp.setattr(kanban_notify_batch, '_combined_wakes', broken)
        await _tick(runner)
    assert _wakes(authority, ref) == []
    assert _cursors() == before, 'every claimed member is rewound'
    assert sorted(key[0] for key, fails in runner._kanban_sub_fail_counts.items() if fails == 1) == sorted(tids)

    await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert wake['text'].startswith('[kanban] 3 tasks updated.\n')
    assert runner._kanban_sub_fail_counts == {}


@pytest.mark.asyncio
async def test_an_unserved_profile_at_the_shared_wake_rewinds_without_counting(tmp_path, monkeypatch):
    from gateway.kanban_watchers_notifier import _KanbanNotification
    from gateway.profile_routing import ProfileRouteRejected
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    for n in range(2):
        _local_card(live, f'card {n}', summary=f'done {n}')
    _age_events(30)
    before = _cursors()
    original = _KanbanNotification._owner_scope
    scopes = []

    def parked_on_second_entry(self):
        scopes.append(self.task_id)
        if len(scopes) > 2:  # each member's prepare() passes; the shared wake's entry is refused
            raise ProfileRouteRejected('worker', 'worker')
        return original(self)
    with monkeypatch.context() as mp:
        mp.setattr(_KanbanNotification, '_owner_scope', parked_on_second_entry)
        mp.setattr('hermes_cli.profiles.profile_exists', lambda _name: True)
        await _tick(runner)
    assert _wakes(authority, ref) == []
    assert _cursors() == before
    assert runner._kanban_sub_fail_counts == {}, 'a parked profile is transient, not a failure'


@pytest.mark.asyncio
async def test_an_event_landing_after_the_hold_decision_waits_its_own_window(tmp_path, monkeypatch):
    """The claim stops at the peeked cursor, so a fresh event cannot ride an old batch out."""
    from gateway.kanban_notify_batch import BatchGate
    runner, authority, ref, live = await _chat(tmp_path, monkeypatch)
    a = _local_card(live, 'one', summary='a')
    _local_card(live, 'two', summary='b')
    _age_events(30)
    original = BatchGate.released

    def released_then_event(self):
        out = original(self)
        conn = kbc.connect()
        try:
            with conn:
                kb._append_event(conn, a, 'blocked', {'reason': 'late'})
        finally:
            conn.close()
        return out
    with monkeypatch.context() as mp:
        mp.setattr(BatchGate, 'released', released_then_event)
        await _tick(runner)
    [wake] = _wakes(authority, ref)
    assert wake['text'].startswith('[kanban] 2 tasks updated.\n') and 'blocked' not in wake['text']

    await _tick(runner)
    assert len(_wakes(authority, ref)) == 1, 'the late event is still inside its window'
    _age_events(30)
    await _tick(runner)
    wakes = _wakes(authority, ref)
    assert len(wakes) == 2 and wakes[1]['text'].startswith(f'[kanban] Task {a} blocked')


@pytest.mark.parametrize('raw', ['.inf', '-.inf', '.nan', 'soon', '[]'])
def test_a_non_finite_or_bad_window_falls_back_to_the_default(raw):
    from gateway.kanban_notify_batch import DEFAULT_WINDOW_SECONDS, batch_window
    from hermes_yaml import safe_load
    cfg = safe_load(f'local_notify_batch_seconds: {raw}\n')
    assert batch_window(cfg) == DEFAULT_WINDOW_SECONDS


@pytest.mark.parametrize(('newest', 'oldest', 'busy', 'held'), [
    (5, 5, False, True),        # still inside the window
    (25, 25, False, False),     # the window elapsed
    (5, 125, False, False),     # a trickle past the hard cap
    (25, 25, True, True),       # the chat runs a turn
    (25, 605, True, False),     # ... but not past the busy cap
])
def test_hold_policy(newest, oldest, busy, held):
    now = 10_000
    assert BatchPolicy(20).hold([now - oldest, now - newest], busy=busy, now=now) is held
