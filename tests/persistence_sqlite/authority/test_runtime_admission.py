"""Transactional contracts against exclusively owned temporary profile databases."""
import json
import sqlite3

import pytest

from persistence.conversation.sessions import NewSession
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._admission_store import (
    admit_session_input, cancel_session_input, claim_session_input, get_session_admission, list_session_admissions,
    recover_session_inputs, rehome_queued_inputs, resolve_unknown_session_input, settle_session_input,
)
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.sessions import get_session


def _holder(store):
    store.sessions.create(NewSession(session_id='s', source='test'))
    holder = store.holder()
    # This is the baseline behavior assertion, before importing the new API.
    assert holder._conn.execute("SELECT name FROM sqlite_master WHERE name='runtime_epoch'").fetchone(), 'canonical runtime schema missing'
    return holder


def test_admission_retry_claim_and_restart_are_fenced(backend, store):
    holder = _holder(store)
    from persistence.authority.vocabulary import admission_fingerprint
    assert admission_fingerprint(canonical_target='s', payload={'a': 1, 'b': 2}) == admission_fingerprint(canonical_target='s', payload={'b': 2, 'a': 1})
    with pytest.raises(ValueError):
        admission_fingerprint(canonical_target='s', payload={'a': float('nan')})
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    args = dict(epoch=epoch, principal_id='human', session_id='s', request_id='one', payload={'text': 'hello'})
    first, _ = admit_session_input(holder, **args)
    assert admit_session_input(holder, **args)[0] == first
    for change in ({'payload': {'text': 'changed'}}, {'intent': 'steer'}):
        with pytest.raises(AuthorityRefusal) as exc:
            admit_session_input(holder, **(args | change))
        assert exc.value.reason == 'admission_conflict'
    second, _ = admit_session_input(holder, **(args | {'request_id': 'two'}))
    third, _ = admit_session_input(holder, **(args | {'principal_id': 'other'}))
    assert first['seq'] < second['seq'] < third['seq']
    claimed = claim_session_input(holder, epoch=epoch, session_id='s')
    assert claimed['admission_id'] == first['admission_id'] and claimed['status'] == 'started'
    assert claim_session_input(holder, epoch=epoch, session_id='s') is None
    with pytest.raises(AuthorityRefusal) as exc:
        settle_session_input(holder, epoch=epoch, admission_id=claimed['admission_id'], generation=claimed['generation'] + 1, outcome='completed')
    assert exc.value.reason == 'stale_generation'
    settle_session_input(holder, epoch=epoch, admission_id=claimed['admission_id'], generation=claimed['generation'], outcome='completed')
    running = claim_session_input(holder, epoch=epoch, session_id='s')
    assert running['admission_id'] == second['admission_id'] and running['generation'] > claimed['generation']
    backend.reopen()
    holder = store.holder()
    new_epoch = begin_runtime_epoch(holder, instance_id='replacement')
    assert new_epoch > epoch
    assert recover_session_inputs(holder, epoch=new_epoch) == 1
    assert recover_session_inputs(holder, epoch=new_epoch) == 0
    assert get_session_admission(holder, admission_id=second['admission_id'])['status'] == 'unknown'
    with pytest.raises(AuthorityRefusal) as exc:
        claim_session_input(holder, epoch=new_epoch, session_id='s')
    assert exc.value.reason == 'unknown_execution'
    with pytest.raises(AuthorityRefusal) as exc:
        settle_session_input(holder, epoch=epoch, admission_id=running['admission_id'], generation=running['generation'], outcome='completed')
    assert exc.value.reason == 'stale_epoch'
    assert cancel_session_input(holder, epoch=new_epoch, admission_id=third['admission_id'])['outcome'] == 'cancelled'
    assert [r['admission_id'] for r in list_session_admissions(holder, session_id='s')] == [second['admission_id']]
    assert holder._conn.execute('PRAGMA foreign_keys').fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        holder._execute_write(lambda conn: conn.execute("DELETE FROM sessions WHERE id='s'"))


def test_sqlite_failure_never_acknowledges_or_partially_claims(store):
    holder = _holder(store)
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    args = dict(epoch=epoch, principal_id='human', session_id='s', request_id='one', payload={'text': 'hello'})
    holder._conn.execute("CREATE TRIGGER refuse_admission BEFORE INSERT ON session_admissions BEGIN SELECT RAISE(ABORT, 'full fixture'); END")
    with pytest.raises(sqlite3.IntegrityError, match='full fixture'):
        admit_session_input(holder, **args)
    assert list_session_admissions(holder, session_id='s') == []
    holder._conn.execute('DROP TRIGGER refuse_admission')
    row, _ = admit_session_input(holder, **args)
    holder._conn.execute("CREATE TRIGGER refuse_claim BEFORE UPDATE ON session_admissions BEGIN SELECT RAISE(ABORT, 'claim fixture'); END")
    with pytest.raises(sqlite3.IntegrityError, match='claim fixture'):
        claim_session_input(holder, epoch=epoch, session_id='s')
    assert get_session(holder, 's')['runtime_generation'] == 0
    assert get_session_admission(holder, admission_id=row['admission_id'])['status'] == 'queued'
    holder._conn.execute('DROP TRIGGER refuse_claim')
    with sqlite3.connect(store.store_path, timeout=0) as peer:
        assert peer.execute('SELECT admission_id FROM session_admissions').fetchone()[0] == row['admission_id']
        peer.execute('BEGIN IMMEDIATE')
        holder._WRITE_PATIENCE_S = 0
        with pytest.raises(sqlite3.OperationalError, match='locked'):
            admit_session_input(holder, **(args | {'request_id': 'busy'}))
        peer.rollback()
    assert len(list_session_admissions(holder, session_id='s')) == 1


_SURROGATE_TEXT = 'truncated byte \udcc3; explicit pair \ud83c\udfae'
_NORMALIZED_TEXT = 'truncated byte \udcc3; explicit pair 🎮'


def test_a_lone_surrogate_in_an_admission_payload_survives_rehome_and_compaction(store):
    holder = _holder(store)
    store.sessions.create(NewSession(session_id='s2', source='test'))
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    args = dict(epoch=epoch, principal_id='human', session_id='s', request_id='surrogate',
                payload={'text': _SURROGATE_TEXT})
    first, created = admit_session_input(holder, **args)
    assert created

    assert rehome_queued_inputs(holder, epoch=epoch, old_session_id='s', new_session_id='s2',
                                principal_prefix='human') == [first['admission_id']]
    replay, created = admit_session_input(holder, **(args | {'session_id': 's2'}))
    assert not created and replay['admission_id'] == first['admission_id']
    # A valid pair and its scalar representation have the same retry identity.
    replay, created = admit_session_input(holder, **(args | {'session_id': 's2',
        'payload': {'text': _NORMALIZED_TEXT}}))
    assert not created and replay['admission_id'] == first['admission_id']
    with pytest.raises(AuthorityRefusal) as exc:
        admit_session_input(holder, **(args | {'session_id': 's2',
            'payload': {'text': 'truncated byte ' + chr(0xFFFD) + '; explicit pair 🎮'}}))
    assert exc.value.reason == 'admission_conflict'

    raw = holder._conn.execute('SELECT payload_json FROM session_admissions WHERE admission_id=?',
                                (first['admission_id'],)).fetchone()[0]
    raw.encode('utf-8')
    assert json.loads(raw)['text'] == _NORMALIZED_TEXT

    # Compaction rewrites a stored payload that keeps its surrogate.
    from persistence.sqlite.authority._admission_owner import compact_api_payloads
    store.sessions.create(NewSession(session_id='a', source='api_server'))
    api, _ = admit_session_input(holder, epoch=epoch, principal_id='api', session_id='a', request_id='req', payload={
        'text': _SURROGATE_TEXT, 'api_turn_v1': {'media': [], 'history': [{'role': 'user', 'content': 'x'}]}})
    claimed = claim_session_input(holder, epoch=epoch, session_id='a')
    settle_session_input(holder, epoch=epoch, admission_id=api['admission_id'], generation=claimed['generation'],
                         outcome='completed')
    assert compact_api_payloads(holder, [api['admission_id']]) == 1
    compacted = json.loads(holder._conn.execute('SELECT payload_json FROM session_admissions WHERE admission_id=?',
                                                (api['admission_id'],)).fetchone()[0])
    assert compacted['text'] == _NORMALIZED_TEXT and compacted['api_turn_v1']['history'] is None


def test_settlement_and_captured_recovery_sanitize_only_unpaired_surrogates(store):
    from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX, load_result

    holder = _holder(store)
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    row, _ = admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s',
                                 request_id='settle', payload={'text': 'hello'})
    claimed = claim_session_input(holder, epoch=epoch, session_id='s')
    result = {'note': _SURROGATE_TEXT}
    settle_session_input(holder, epoch=epoch, admission_id=row['admission_id'],
                         generation=claimed['generation'], outcome='completed', result=result)
    raw = holder._conn.execute('SELECT value FROM state_meta WHERE key=?',
                               (RESULT_PREFIX + row['admission_id'],)).fetchone()[0]
    raw.encode('utf-8')
    stored = load_result(raw)['note']
    assert stored == 'truncated byte ' + chr(0xFFFD) + '; explicit pair 🎮'

    row2, _ = admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s',
                                  request_id='recover', payload={'text': 'hello again'})
    claimed2 = claim_session_input(holder, epoch=epoch, session_id='s')
    holder._conn.execute("UPDATE session_admissions SET status='unknown' WHERE admission_id=?",
                         (row2['admission_id'],))
    resolved = resolve_unknown_session_input(holder, epoch=epoch, admission_id=row2['admission_id'],
                                             generation=claimed2['generation'],
                                             _captured=('completed', {'note': _SURROGATE_TEXT}))
    assert resolved['status'] == 'terminal' and resolved['outcome'] == 'completed'
    raw2 = holder._conn.execute('SELECT value FROM state_meta WHERE key=?',
                                (RESULT_PREFIX + row2['admission_id'],)).fetchone()[0]
    raw2.encode('utf-8')
    assert load_result(raw2)['note'] == 'truncated byte ' + chr(0xFFFD) + '; explicit pair 🎮'


def test_a_compressed_result_keeps_the_surrogate_sanitisation_of_both_write_paths(store, monkeypatch):
    """A result large enough for the codec keeps #144413's guarantee on both producers.

    ``_sqlite_text`` normalises the text BEFORE it is compressed: a lone surrogate would fail
    ``store_result_text``'s own ``encode('utf-8')``, and wrapping the codec's output instead binds
    ``bytes`` to a helper that expects ``str``. The row is a BLOB here (the floor is 16 KiB), so
    this is the case the small-payload test above cannot see."""
    from persistence.sqlite.conversation._store import terminal
    from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX, load_result

    assert terminal.COMPRESS_MIN_BYTES <= 64 * 1024
    monkeypatch.setattr(terminal, 'compression_enabled', lambda: True)
    # The result codec normalises the lone surrogate to U+FFFD (a payload keeps its escape).
    expected = 'truncated byte ' + chr(0xFFFD) + '; explicit pair 🎮'
    pad = 'x' * (2 * terminal.COMPRESS_MIN_BYTES)
    holder = _holder(store)
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    row, _ = admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s',
                                 request_id='settle-big', payload={'text': 'hello'})
    claimed = claim_session_input(holder, epoch=epoch, session_id='s')
    settle_session_input(holder, epoch=epoch, admission_id=row['admission_id'],
                         generation=claimed['generation'], outcome='completed',
                         result={'note': _SURROGATE_TEXT, 'pad': pad})
    raw = holder._conn.execute('SELECT value FROM state_meta WHERE key=?',
                               (RESULT_PREFIX + row['admission_id'],)).fetchone()[0]
    assert isinstance(raw, bytes), 'the settlement row did not go through the codec'
    assert load_result(raw)['note'] == expected

    row2, _ = admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s',
                                  request_id='recover-big', payload={'text': 'hello again'})
    claimed2 = claim_session_input(holder, epoch=epoch, session_id='s')
    holder._conn.execute("UPDATE session_admissions SET status='unknown' WHERE admission_id=?",
                         (row2['admission_id'],))
    resolved = resolve_unknown_session_input(holder, epoch=epoch, admission_id=row2['admission_id'],
                                             generation=claimed2['generation'],
                                             _captured=('completed', {'note': _SURROGATE_TEXT, 'pad': pad}))
    assert resolved['status'] == 'terminal' and resolved['outcome'] == 'completed'
    raw2 = holder._conn.execute('SELECT value FROM state_meta WHERE key=?',
                                (RESULT_PREFIX + row2['admission_id'],)).fetchone()[0]
    assert isinstance(raw2, bytes), 'the captured-result row did not go through the codec'
    assert load_result(raw2)['note'] == expected


def test_a_stored_surrogate_payload_is_read_and_rewritten_by_every_later_step(store):
    from persistence.authority.runtime import DeferredPick
    holder = _holder(store)
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    # Media cleanup projects a live hosted prompt in SQL: json_extract decodes the stored escape.
    root = '/media/native-inputs'
    document = {'path': f"{root}/{'b' * 64}/report.pdf", 'sha256': 'b' * 64}
    admit_session_input(holder, epoch=epoch, principal_id='human', session_id='s', request_id='hosted:room:1',
                        payload={'text': f"{_SURROGATE_TEXT}\n[Shared attachment] file: {document['path']}\n"})
    assert store.admissions.unheld_media([document], after_id=0, retain_history=False,
                                         media_root=root).held == frozenset({document['path']})
    # A deferred pick slot is rewritten at the next turn boundary and when the user is asked.
    for operation, request_id, payload in (('model', 'pick \udcc3', {'model': 'm'}), ('reasoning', 'level', {'effort': 'high'})):
        store.runtime.defer_model_pick(epoch, key=f'receipt.{operation}', digest=operation, session_id='s',
                                       pick=DeferredPick(operation, 'human', request_id, payload))
    slot = store.runtime.deferred_pick('s')
    store.runtime.mark_deferred_pick_asked('s', stored=slot.stored, confirm='yes')
    asked = store.runtime.deferred_pick('s')
    rest = {k: v for k, v in asked.pick.items() if k != 'reasoning'}
    assert store.runtime.replace_deferred_pick('s', stored=asked.stored, pick=rest) == store.runtime.deferred_pick('s').stored
    assert store.runtime.deferred_pick('s').pick['request_id'] == 'pick \udcc3'


def test_a_stored_surrogate_document_path_does_not_abort_the_prune_sweep(store):
    from persistence.sqlite.authority._admission_media import retired_candidates
    from persistence.sqlite.conversation._store.retirement import retire_prunable
    holder = _holder(store)
    store.sessions.create(NewSession(session_id='s2', source='test'))
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    root = '/media/native-inputs'
    path = f"{root}/{'c' * 64}/report \udcc3.pdf"
    for session_id, request_id, text in (('s', 'hosted:room:1', f"see\n[Shared attachment] file: {path}\n"),
                                         ('s2', 'plain', 'fine')):
        row, _ = admit_session_input(holder, epoch=epoch, principal_id='human', session_id=session_id,
                                     request_id=request_id, payload={'text': text})
        claimed = claim_session_input(holder, epoch=epoch, session_id=session_id)
        settle_session_input(holder, epoch=epoch, admission_id=row['admission_id'],
                             generation=claimed['generation'], outcome='completed')

    swept = holder._execute_write(lambda conn: retire_prunable(conn, ['s', 's2'], media_root=root))
    assert swept == ['s', 's2']
    assert holder._conn.execute('SELECT COUNT(*) FROM session_admissions').fetchone()[0] == 0
    assert [reference['path'] for _key, reference in retired_candidates(holder, 'media')] == [path]
