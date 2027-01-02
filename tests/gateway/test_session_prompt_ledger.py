"""The prompt ledger's rules over a real SQLite ``state_meta`` (``gateway/session_prompt_ledger.py``).

The boot case reopens the store, so what it reads is what the next owner reads; the others model a
later owner as a later epoch on the same handle.
"""
from __future__ import annotations

import pytest

from gateway import session_prompt_ledger as ledger
from persistence.core.errors import AuthorityRefusal, FenceStale
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

SID = 'chat'
T0 = 1_000_000.0
LOST = frozenset({7})  # the asking turn recovered ``unknown``


@pytest.fixture()
def meta(tmp_path):
    return storage_handle(tmp_path).state_meta


def _clarify(meta, prompt_id='q', *, epoch=1, generation=7, deadline=T0 + 600):
    ledger.record_open(meta, session_id=SID, kind='clarify', prompt_id=prompt_id, generation=generation,
                       epoch=epoch, choices=['staging', 'prod'], created_at=T0, deadline_at=deadline,
                       question='Deploy where?', multi_select=False)


def _approval(meta, prompt_id='p', *, epoch=1, generation=7, deadline=T0 + 600):
    ledger.record_open(meta, session_id=SID, kind='approval', prompt_id=prompt_id, generation=generation,
                       epoch=epoch, choices=['once', 'deny'], created_at=T0, deadline_at=deadline)


def _answer(meta, prompt_id='q', *, kind='clarify', generation=7, epoch=2, now=T0 + 1, principal='owner',
            lost=LOST):
    return ledger.answer(meta, SID, prompt_id, kind=kind, generation=generation, epoch=epoch, now=now,
                         principal=principal, lost_generations=lost)


def _record(meta, prompt_id):
    return ledger._find(ledger._decode(meta.get(ledger.KEY_PREFIX + SID)), prompt_id)


def test_a_restored_question_takes_one_answer_and_keeps_no_answer_text(meta):
    _clarify(meta)
    verdict, record = _answer(meta)
    assert verdict == 'accepted' and record['state'] == ledger.ANSWERED
    assert (record['delivery'], record['principal_id']) == (ledger.RESTORED, 'owner')
    assert 'staging' not in str({k: v for k, v in record.items() if k != 'choices'}), 'no answer value is kept'
    again, record = _answer(meta, principal='operator')
    assert again == 'already_resolved' and record['principal_id'] == 'owner', 'the first person owns the answer'


def test_this_owners_own_prompt_is_left_to_its_live_waiter(meta):
    _clarify(meta, epoch=2)
    assert _answer(meta)[0] == 'untracked'
    assert _record(meta, 'q')['state'] == ledger.OPEN, 'only the waiter decides a prompt this owner holds'


def test_a_question_whose_turn_was_resolved_is_neither_restored_nor_answered(meta):
    _clarify(meta)
    assert ledger.restorable(meta, SID, epoch=2, now=T0 + 1, lost_generations=frozenset()) == ()
    with pytest.raises(AuthorityRefusal) as resolved:
        _answer(meta, lost=frozenset({8}))
    assert (resolved.value.reason, resolved.value.field) == ('stale_generation', 'execution_generation')
    assert _record(meta, 'q')['state'] == ledger.OPEN


def test_a_released_answer_reopens_the_question_for_its_owner_only(meta):
    _clarify(meta)
    _answer(meta)
    ledger.release(meta, SID, 'q', principal='operator')
    assert _record(meta, 'q')['state'] == ledger.ANSWERED, "another person's release changes nothing"
    ledger.release(meta, SID, 'q', principal='owner')
    assert ledger.restorable(meta, SID, epoch=2, now=T0 + 2, lost_generations=LOST)[0]['prompt_id'] == 'q'
    assert _answer(meta, principal='operator')[0] == 'accepted'


def test_a_live_answer_is_checked_without_a_write_and_noted_once_taken(meta):
    _clarify(meta, epoch=2, deadline=T0 + 5)
    with pytest.raises(AuthorityRefusal) as stale:
        ledger.check_live_answer(meta, SID, 'q', kind='clarify', generation=8, epoch=2, now=T0 + 1)
    assert (stale.value.reason, stale.value.field) == ('stale_generation', 'execution_generation')
    with pytest.raises(AuthorityRefusal) as late:
        ledger.check_live_answer(meta, SID, 'q', kind='clarify', generation=7, epoch=2, now=T0 + 5)
    assert (late.value.reason, late.value.field) == ('stale_generation', 'deadline_at')
    ledger.check_live_answer(meta, SID, 'q', kind='clarify', generation=7, epoch=2, now=T0 + 1)
    assert _record(meta, 'q')['state'] == ledger.OPEN, 'a check never consumes the prompt'
    ledger.record_live_answer(meta, SID, 'q', now=T0 + 2)
    assert (_record(meta, 'q')['state'], _record(meta, 'q')['delivery']) == (ledger.ANSWERED, ledger.LIVE)
    verdict, record = _answer(meta, epoch=3, now=T0 + 3)
    assert verdict == 'already_resolved' and record['delivery'] == ledger.LIVE, 'a later owner never admits it'


def test_a_stale_generation_and_a_late_answer_are_refused_without_consuming_it(meta):
    _clarify(meta)
    with pytest.raises(AuthorityRefusal) as stale:
        _answer(meta, generation=8)
    assert (stale.value.reason, stale.value.field) == ('stale_generation', 'execution_generation')
    assert _answer(meta)[0] == 'accepted', 'a refused stale answer consumed nothing'
    _clarify(meta, 'late', deadline=T0 + 5)
    with pytest.raises(AuthorityRefusal) as late:
        _answer(meta, 'late', now=T0 + 5)
    assert (late.value.reason, late.value.field) == ('stale_generation', 'deadline_at')
    with pytest.raises(AuthorityRefusal):
        _answer(meta, 'late', now=T0 + 1)  # expiry is recorded: an earlier clock cannot reopen it


def test_an_unrecorded_prompt_is_untracked_and_a_late_open_cannot_reopen_a_live_answer(meta):
    assert _answer(meta, 'ghost') == ('untracked', None)
    assert meta.get(ledger.KEY_PREFIX + SID) is None, 'an answer to an unknown prompt writes nothing'
    ledger.record_live_answer(meta, SID, 'ghost', now=T0)
    assert ledger.record_open(meta, session_id=SID, kind='clarify', prompt_id='ghost', generation=7, epoch=1,
                              choices=[], created_at=T0) is False
    assert ledger.restorable(meta, SID, epoch=2, now=T0, lost_generations=LOST) == ()


def test_an_approval_never_outlives_its_owner(meta):
    _approval(meta)
    with pytest.raises(FenceStale) as stale:
        _answer(meta, 'p', kind='approval', epoch=2)
    assert stale.value.reason == 'stale_epoch'
    with pytest.raises(FenceStale):
        _answer(meta, 'p', kind='approval', epoch=1)  # invalidated for good, even for its own epoch


def test_boot_reconcile_invalidates_earlier_approvals_and_expires_missed_deadlines(tmp_path):
    first = storage_handle(tmp_path).state_meta
    _approval(first)
    _clarify(first, 'open')
    _clarify(first, 'missed', deadline=T0 + 5)
    second = storage_handle(tmp_path).state_meta  # the next owner's handle on the same state.db
    assert ledger.reconcile_at_boot(second, epoch=2, now=T0 + 10) == 1
    assert ledger.reconcile_at_boot(second, epoch=2, now=T0 + 10) == 0, 'a second boot changes nothing'
    with pytest.raises(FenceStale):
        _answer(second, 'p', kind='approval', epoch=2)
    [restored] = ledger.restorable(second, SID, epoch=2, now=T0 + 10, lost_generations=LOST)
    assert restored['prompt_id'] == 'open' and restored['restored'] is True
    assert restored['choices'] == ['staging', 'prod'] and restored['question'] == 'Deploy where?'


def test_a_restored_question_keeps_its_original_deadline(meta):
    _clarify(meta)
    assert ledger.restorable(meta, SID, epoch=1, now=T0 + 1, lost_generations=LOST) == (), \
        'the live owner shows its own prompt'
    first = ledger.restorable(meta, SID, epoch=2, now=T0 + 100, lost_generations=LOST)[0]
    later = ledger.restorable(meta, SID, epoch=3, now=T0 + 400, lost_generations=LOST)[0]
    assert first['deadline_at'] == later['deadline_at'] == T0 + 600
    assert (first['remaining_s'], later['remaining_s']) == (500.0, 200.0)
    assert ledger.restorable(meta, SID, epoch=3, now=T0 + 600, lost_generations=LOST) == ()
    assert _answer(meta, epoch=3, now=T0 + 400)[0] == 'accepted', 'a later owner accepts the one answer'
    assert ledger.restorable(meta, SID, epoch=4, now=T0 + 401, lost_generations=LOST) == ()


def test_settled_history_is_bounded_and_open_prompts_are_never_evicted(meta):
    _clarify(meta, 'keep')
    for index in range(ledger.RETAINED_SETTLED + 5):
        _clarify(meta, f'done-{index}')
        ledger.settle(meta, SID, f'done-{index}')
    raw = meta.get(ledger.KEY_PREFIX + SID)
    ids = [record['prompt_id'] for record in ledger._decode(raw)]
    assert 'keep' in ids and len(ids) == ledger.RETAINED_SETTLED + 1
    assert ids[-1] == f'done-{ledger.RETAINED_SETTLED + 4}', 'the oldest settled records go first'


def test_a_writer_that_read_an_older_value_loses_and_retries(meta, monkeypatch):
    import json
    _clarify(meta, 'a')
    key, real_replace, raced = ledger.KEY_PREFIX + SID, meta.replace, []

    def replace(k, expected, value):
        if not raced:  # another writer commits between this writer's read and its compare-and-set
            raced.append(True)
            other = {'prompt_id': 'b', 'session_id': SID, 'kind': 'clarify', 'state': ledger.OPEN}
            meta.set(key, json.dumps([*ledger._decode(meta.get(key)), other]))
        return real_replace(k, expected, value)
    monkeypatch.setattr(meta, 'replace', replace)
    assert _answer(meta, 'a')[0] == 'accepted'
    states = {r['prompt_id']: r['state'] for r in ledger._decode(meta.get(key))}
    assert raced and states == {'a': ledger.ANSWERED, 'b': ledger.OPEN}, 'neither write was lost'
