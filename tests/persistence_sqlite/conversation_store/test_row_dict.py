"""``row_dict``: the one-pass ``dict(row)`` every session and transcript row goes through."""

import sqlite3

from persistence.sqlite.conversation._store.core import row_dict


def _row(sql: str) -> sqlite3.Row:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql).fetchone()
    finally:
        conn.close()


def test_matches_dict_row_keys_values_and_order():
    row = _row("SELECT 1 AS id, 'a' AS Title, NULL AS cwd, x'00ff' AS blob, 2.5 AS cost")

    assert row_dict(row) == dict(row)
    assert list(row_dict(row)) == list(dict(row))


def test_a_repeated_column_keeps_its_first_value_like_dict_row():
    row = _row("SELECT 1 AS id, 'first' AS name, 'second' AS name")

    assert row_dict(row) == dict(row) == {"id": 1, "name": "first"}


def test_names_differing_only_in_case_match_dict_row():
    row = _row("SELECT 1 AS id, 2 AS ID")

    assert row_dict(row) == dict(row) == {"id": 1, "ID": 1}


def test_a_mapping_is_copied():
    source = {"id": "s1"}

    copied = row_dict(source)

    assert copied == source and copied is not source
