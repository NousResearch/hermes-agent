"""Corrupt state_meta payloads in replacement checks and mutation receipts refuse as storage_unavailable."""
import sqlite3

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority._runtime import check_replaced_input, replay_mutation_receipt


def _state_meta_conn():
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)')
    return conn


def test_check_replaced_input_corrupt_json_refuses_storage_unavailable():
    conn = _state_meta_conn()
    conn.execute('INSERT INTO state_meta(key, value) VALUES (?, ?)', ('binding-1', '{bad json'))
    with pytest.raises(AuthorityRefusal) as exc_info:
        check_replaced_input(conn, 'adm-1', 'binding-1')
    assert exc_info.value.reason == 'storage_unavailable'


def test_check_replaced_input_missing_row_refuses_admission_conflict():
    conn = _state_meta_conn()
    with pytest.raises(AuthorityRefusal) as exc_info:
        check_replaced_input(conn, 'adm-1', 'missing-binding')
    assert exc_info.value.reason == 'admission_conflict'


@pytest.mark.parametrize('raw_value', ['{bad json', '["not", "a", "dict"]', '123', 'null'])
def test_replay_mutation_receipt_corrupt_or_non_dict_refuses_storage_unavailable(raw_value):
    conn = _state_meta_conn()
    conn.execute('INSERT INTO state_meta(key, value) VALUES (?, ?)', ('receipt-1', raw_value))
    with pytest.raises(AuthorityRefusal) as exc_info:
        replay_mutation_receipt(conn, 'receipt-1', 'digest-1')
    assert exc_info.value.reason == 'storage_unavailable'
