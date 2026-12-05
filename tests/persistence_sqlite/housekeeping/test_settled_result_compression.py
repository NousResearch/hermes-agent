"""Lossless shrinkage of settled result rows: same bytes to every reader, fewer bytes on disk."""

import json
import sqlite3

import pytest

from persistence.sqlite.conversation._store.terminal import (
    COMPRESS_MIN_BYTES,
    _PACKED_MAGIC,
    encode_result,
    load_result,
    result_text,
    store_result_text,
)
from persistence.sqlite.housekeeping._compression import (
    compress_settled_results,
    run_settled_result_compression,
    settled_result_bytes,
)

RESULT_PREFIX = 'gateway.admission.result.v1.'


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _big_result(chars=40_000):
    """A result whose transcript alone is well past the compression floor."""
    body = 'the same line of transcript, repeated so it compresses like a real turn does. ' * (chars // 72)
    return {'result': {'session_id': 's1', 'final_response': 'done',
                       'messages': [{'role': 'assistant', 'content': body}],
                       'usage': {'input_tokens': 10, 'output_tokens': 2}},
            'usage': {'input_tokens': 10, 'output_tokens': 2}, 'completed': True}


def _conn():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE state_meta(key TEXT PRIMARY KEY, value TEXT)')
    return conn


# ── the codec ────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _compression_on(monkeypatch):
    """Default every test to the shipped behaviour; the opt-out tests set it False themselves."""
    from persistence.sqlite.conversation._store import terminal
    monkeypatch.setattr(terminal, 'compression_enabled', lambda: True)


def test_large_row_is_stored_compressed_and_decodes_to_the_same_text():
    text = _canonical(_big_result())
    stored = store_result_text(text)
    assert isinstance(stored, bytes), 'a row this size must be stored compressed'
    assert stored.startswith(_PACKED_MAGIC)
    assert len(stored) < len(text.encode('utf-8'))
    assert result_text(stored) == text


def test_small_row_stays_text():
    text = _canonical({'result': {'final_response': 'ok', 'messages': []}})
    assert len(text) < COMPRESS_MIN_BYTES
    assert store_result_text(text) == text


def test_incompressible_row_stays_text(monkeypatch):
    # Defensive branch: when compressing would not be smaller, the row is stored as text. Text
    # almost always compresses, so the branch is exercised by stubbing the compressor.
    from persistence.sqlite.conversation._store import terminal
    monkeypatch.setattr(terminal.zlib, 'compress', lambda raw, level=9: b'x' * (len(raw) + 1))
    text = _canonical({'result': {'final_response': 'x', 'messages': [], 'pad': 'a' * COMPRESS_MIN_BYTES}})
    assert store_result_text(text) == text


def test_compressed_row_loads_identically_through_load_result():
    """The reader-facing contract: a compressed row and its text form decode to the same dict.

    This is the test that bites: with ``load_result`` parsing the stored value directly
    (``json.loads(value)``), a compressed row raises instead of decoding.
    """
    original = _big_result()
    value = encode_result(original)
    text = _canonical(value)
    stored = store_result_text(text)
    assert isinstance(stored, bytes)
    assert load_result(stored) == load_result(text)
    assert load_result(stored) == value
    assert load_result(stored)['result']['messages'][-1]['content'] == \
        original['result']['messages'][-1]['content']


def test_reply_once_envelope_survives_compression():
    """``encode_result``'s reply-once envelope must decode back to the original reply."""
    reply = 'the same reply text, long enough to matter. ' * 600
    original = {'result': {'final_response': reply,
                           'messages': [{'role': 'user', 'content': 'hi'},
                                        {'role': 'assistant', 'content': reply}]},
                'usage': {'input_tokens': 5}}
    stored = store_result_text(_canonical(encode_result(original)))
    assert isinstance(stored, bytes)
    decoded = load_result(stored)
    assert '_stored' not in decoded
    assert decoded['result']['messages'][-1]['content'] == reply



# ── the backfill pass ────────────────────────────────────────────────────────

def test_backfill_compresses_only_rows_at_or_above_the_floor():
    conn = _conn()
    big, small = _canonical(_big_result()), _canonical({'result': {'final_response': 'ok', 'messages': []}})
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'big', big))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'small', small))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', ('other.key', big))

    assert compress_settled_results(conn) == 1

    rows = {r['key']: r['value'] for r in conn.execute('SELECT key, value FROM state_meta')}
    assert isinstance(rows[RESULT_PREFIX + 'big'], bytes)
    assert rows[RESULT_PREFIX + 'small'] == small, 'a small row must stay byte-identical'
    assert rows['other.key'] == big, 'only the settled-result family is touched'
    assert load_result(rows[RESULT_PREFIX + 'big']) == load_result(big)


def test_backfill_is_idempotent_and_preserves_bytes():
    conn = _conn()
    text = _canonical(_big_result())
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'a', text))
    assert compress_settled_results(conn) == 1
    rows, stored_bytes = settled_result_bytes(conn)
    assert (rows, stored_bytes < len(text.encode('utf-8'))) == (1, True)
    assert compress_settled_results(conn) == 0, 'a second pass rewrites nothing'
    stored = conn.execute('SELECT value FROM state_meta WHERE key=?', (RESULT_PREFIX + 'a',)).fetchone()[0]
    assert result_text(stored) == text


def test_housekeeping_entry_point_stamps_its_run():
    conn = _conn()
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'a', _canonical(_big_result())))
    assert run_settled_result_compression(conn, now=1_700_000_000) == 1
    stamp = conn.execute("SELECT value FROM state_meta WHERE key='last_settled_result_compression'").fetchone()[0]
    assert stamp == '1700000000'


def test_backfill_is_chunked_by_limit():
    """The caller bounds each transaction; a pass stops when it comes back short."""
    conn = _conn()
    for i in range(3):
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                     (f'{RESULT_PREFIX}b{i}', _canonical(_big_result())))
    first = compress_settled_results(conn, limit=2)
    second = compress_settled_results(conn, limit=2)
    third = compress_settled_results(conn, limit=2)
    assert (first, second, third) == (2, 1, 0)
    assert settled_result_bytes(conn)[1] < 3 * len(_canonical(_big_result()).encode('utf-8'))


def test_unreadable_row_does_not_abort_the_pass():
    conn = _conn()
    bad = '{not json' + 'x' * COMPRESS_MIN_BYTES
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'bad', bad))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'good', _canonical(_big_result())))
    # Both rows are text; the malformed one still compresses byte-for-byte (we never parse it here),
    # which is the point: the pass does not need to understand a row to shrink it losslessly.
    assert compress_settled_results(conn) == 2


def test_backfill_keeps_going_past_small_rows():
    """Small text rows must not end the loop early: they are filtered in SQL, not skipped in Python.

    A batch of 100 scanned rows that rewrote only a few (the rest under the floor) used to look
    exhausted, leaving candidates behind.
    """
    conn = _conn()
    tiny = _canonical({'result': {'final_response': 'ok', 'messages': []}})
    for i in range(150):
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (f'{RESULT_PREFIX}a_tiny{i}', tiny))
    for i in range(150):
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                     (f'{RESULT_PREFIX}z_big{i}', _canonical(_big_result())))
    assert run_settled_result_compression(conn, now=1_700_000_000, batch=100) == 150
    assert settled_result_bytes(conn)[0] == 300


def test_a_row_the_codec_cannot_shrink_does_not_end_the_pass(monkeypatch):
    """A full batch that rewrote nothing must still advance: exhaustion is rows SCANNED.

    A row the codec leaves as text (its compressed form is not smaller) stays a candidate forever,
    so deciding exhaustion by rewrites makes it a permanent occupant of the batch window: every
    later pass re-scans the same prefix and the rows behind it are never reached.
    """
    from persistence.sqlite.conversation._store import terminal
    real = terminal.store_result_text
    monkeypatch.setattr(terminal, 'store_result_text',
                        lambda text, *, compress=None: (text if 'keep-as-text' in text
                                                        else real(text, compress=compress)))
    conn = _conn()
    for i in range(3):
        row = _canonical({'result': {'final_response': 'keep-as-text ' + 'x' * COMPRESS_MIN_BYTES,
                                     'messages': []}})
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                     (f'{RESULT_PREFIX}a_nopack{i}', row))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                 (f'{RESULT_PREFIX}z_big', _canonical(_big_result())))
    assert run_settled_result_compression(conn, now=1_700_000_000, batch=3) == 1
    stored = conn.execute('SELECT value FROM state_meta WHERE key=?',
                          (f'{RESULT_PREFIX}z_big',)).fetchone()[0]
    assert isinstance(stored, bytes), 'the row behind the batch window was never reached'


# ── the opt-out ──────────────────────────────────────────────────────────────

def test_switch_off_writes_plain_text(monkeypatch):
    """`compress_settled_results: false` must reach the producers, not just the backfill.

    An operator who turns it off before upgrading is asking for rows their previous release can
    still read; a codec that compresses anyway silently breaks that promise.
    """
    import json
    from persistence.sqlite.conversation._store import terminal
    monkeypatch.setattr(terminal, 'compression_enabled', lambda: False)
    text = _canonical(_big_result())
    stored = store_result_text(text)
    assert stored == text, 'switch off → the row must be stored as text'
    json.loads(stored)  # what an older release does with it


def test_switch_off_stops_the_backfill(monkeypatch):
    import json
    from persistence.sqlite.conversation._store import terminal
    monkeypatch.setattr(terminal, 'compression_enabled', lambda: False)
    conn = _conn()
    text = _canonical(_big_result())
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (RESULT_PREFIX + 'a', text))
    assert run_settled_result_compression(conn, now=1_700_000_000) == 0
    stored = conn.execute('SELECT value FROM state_meta WHERE key=?', (RESULT_PREFIX + 'a',)).fetchone()[0]
    assert stored == text
    json.loads(stored)
