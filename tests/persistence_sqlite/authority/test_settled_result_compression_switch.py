"""The compression opt-out through the operator's own setting, not a patched codec.

`sessions.compress_settled_results: false` has to reach storage: an install that turns it off before
upgrading is asking for rows its previous release can still read. This exercises the real config
file (no monkeypatched ``compression_enabled``), the real settlement verb, and reads the row back
with SQLite's own ``typeof`` plus the old release's reader body.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from hermes_constants import get_hermes_home
from persistence.authority.admissions import CapturedResult
from persistence.sqlite.conversation._store.sessions import delete_session, end_session
from tests.contracts._scopes import MEDIA_ROOT
from tests.fixtures.storage_holder import raw_holder
from tests.persistence_sqlite.authority._admission_support import EPOCH, admit, claim, settle

RESULT_PREFIX = 'gateway.admission.result.v1.'


def _set_switch(value: bool) -> None:
    """Write the operator's setting where the profile in scope reads it, and drop the config cache."""
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(
        'sessions:\n'
        f'  compress_settled_results: {"true" if value else "false"}\n', encoding='utf-8')
    from hermes_cli import config as hermes_config
    hermes_config._LOAD_CONFIG_CACHE.clear()
    hermes_config._RAW_CONFIG_CACHE.clear()


def _big_result():
    """Above the 16 KiB floor even after retirement strips the transcript: the reply alone is large."""
    text = 'the same reply text, repeated so it compresses like a real turn does. ' * 800
    return {'result': {'final_response': text,
                       'messages': [{'role': 'user', 'content': 'hi'},
                                    {'role': 'assistant', 'content': text}]},
            'usage': {'input_tokens': 10, 'output_tokens': 2}}


def _stored_value(path, admission_id):
    conn = sqlite3.connect(path)
    try:
        return conn.execute('SELECT value, typeof(value) FROM state_meta WHERE key=?',
                            (RESULT_PREFIX + admission_id,)).fetchone()
    finally:
        conn.close()


@pytest.mark.parametrize('enabled', [False, True])
def test_settlement_honours_the_operator_switch(seeded, enabled):
    _set_switch(enabled)
    result = _big_result()

    def scenario(db, epoch):
        db.create_session('s1', source='cli')
        admit(db, 's1', 'r1')
        claimed = claim(db, 's1')
        settle(db, claimed, result=result)
        return claimed['admission_id']

    path, _store, admission_id = seeded(scenario)
    value, kind = _stored_value(path, admission_id)

    if enabled:
        assert kind == 'blob', 'switch on → the row is stored compressed'
    else:
        assert kind == 'text', 'switch off → the operator gets rows an older release can read'
        assert json.loads(value)['result']['final_response'] == result['result']['final_response']


def _settle_large(db, request_id='r1'):
    db.create_session('s1', source='cli')
    admit(db, 's1', request_id)
    claimed = claim(db, 's1')
    settle(db, claimed, result=_big_result())
    return claimed


def test_retirement_keeps_the_compacted_receipt_text(seeded):
    """Retiring a session rewrites the row (messages stripped) — with the switch off it stays TEXT."""
    _set_switch(False)

    def scenario(db, epoch):
        return _settle_large(db)['admission_id']

    path, store, admission_id = seeded(scenario)
    holder = raw_holder(store)
    end_session(holder, 's1', 'test')
    delete_session(holder, 's1', media_root=MEDIA_ROOT)

    value, kind = _stored_value(path, admission_id)
    assert kind == 'text', 'the retired receipt must stay readable by an older release'
    parsed = json.loads(value)
    assert parsed['result']['messages'] == [], 'retirement must actually have rewritten the row'
    assert parsed['result']['final_response'] == _big_result()['result']['final_response']


def test_captured_result_resolution_keeps_text(seeded):
    """The captured-result path is a separate write entry point; the operator setting reaches it too."""
    _set_switch(False)

    def scenario(db, epoch):
        db.create_session('s1', source='cli')
        admit(db, 's1', 'r1')
        claimed = claim(db, 's1')
        admissions = db.store.admissions
        admissions.mark_unknown(epoch=EPOCH, admission_id=claimed['admission_id'],
                                generation=claimed['generation'])
        admissions.resolve_unknown(epoch=EPOCH, admission_id=claimed['admission_id'],
                                   generation=claimed['generation'],
                                   captured=CapturedResult(outcome='completed', result=_big_result()))
        return claimed['admission_id']

    path, _store, admission_id = seeded(scenario)
    value, kind = _stored_value(path, admission_id)
    assert kind == 'text'
    assert json.loads(value)['result']['final_response'] == _big_result()['result']['final_response']


def test_the_maintenance_door_walks_past_rows_the_codec_keeps_as_text(seeded, monkeypatch):
    """`store.maintenance` is the door the housekeeping tick uses, and it must finish a scan.

    A batch that rewrote nothing (every row in it is one the codec leaves as text) still means there
    may be rows behind it: judging exhaustion by rewrites leaves those rows unreachable forever,
    because they never leave the candidate set.
    """
    _set_switch(True)
    from persistence.sqlite.conversation._store import terminal
    real = terminal.store_result_text
    monkeypatch.setattr(terminal, 'store_result_text',
                        lambda text, *, compress=None: (text if 'keep-as-text' in text
                                                        else real(text, compress=compress)))
    path, store, _ = seeded(lambda db, epoch: db.create_session('s1', source='cli'))
    holder = raw_holder(store)

    def seed_rows(conn):
        for i in range(3):
            conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                         (f'{RESULT_PREFIX}a_nopack{i}', json.dumps(
                             {'result': {'final_response': 'keep-as-text ' + 'x' * 20_000,
                                         'messages': []}},
                             sort_keys=True, separators=(',', ':'))))
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                     (f'{RESULT_PREFIX}z_big',
                      json.dumps(_big_result(), sort_keys=True, separators=(',', ':'))))
    holder._execute_write(seed_rows)

    assert store.maintenance.compress_settled_results(batch=3) == 1
    conn = sqlite3.connect(path)
    try:
        kind = conn.execute('SELECT typeof(value) FROM state_meta WHERE key=?',
                            (f'{RESULT_PREFIX}z_big',)).fetchone()[0]
    finally:
        conn.close()
    assert kind == 'blob', 'the row behind the batch window was never reached'
