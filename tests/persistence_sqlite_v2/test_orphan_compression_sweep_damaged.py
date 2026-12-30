"""The orphan sweep on a damaged store, a named behaviour difference.

The base sweep read every session through ``Graph(conn, min_messages=1)``, so one undecodable text cell in any
session's node columns, or a JSON integer in a linked non-tool session's config past Python's integer-string limit,
aborted the whole sweep and ended no orphan. The head reads only the sessions the sweep could act on: it ends the real
orphan and leaves the damaged session's row byte for byte as it was. Both sides are pinned here, the base by the
verbatim base body kept in ``test_orphan_compression_sweep._base_finalize``.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from persistence import SessionId
from persistence.core.errors import PermanentStoreError
from tests.persistence_sqlite_v2 import test_orphan_compression_sweep as c3
from tests.persistence_sqlite_v2.test_orphan_compression_sweep import DAY, NOW

# The fixture of ``test_orphan_compression_sweep``, bound here so this module's tests resolve it.
pinned = c3.pinned

_HUGE = '{"n":' + "9" * 5000 + "}"         # past Python's default integer-string limit, pinned below


@pytest.fixture(autouse=True)
def _default_int_digit_limit() -> Iterator[None]:
    """``_HUGE`` is over-long only under the default limit (4300 digits); PYTHONINTMAXSTRDIGITS could move it."""
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


def _raw(home: Path, sql: str, params: tuple = ()) -> list[tuple]:
    """Rows as raw bytes (no text decode), so an undecodable cell compares byte for byte."""
    conn = sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)
    conn.text_factory = bytes
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _damaged_rows(home: Path, damaged: str) -> list[tuple]:
    return (_raw(home, "SELECT * FROM sessions WHERE id = ?1", (damaged,))
            + _raw(home, "SELECT p.* FROM prefixes p JOIN messages m ON m.prefix_sha256 = p.sha256 "
                         "WHERE m.session_id = ?1 AND m.kind = 'prefix' ORDER BY m.seq", (damaged,)))


def _seed(home: Path, case: str) -> str:
    """One real orphan ``kid`` of a compressed ``p``, and one damaged session the sweep does not act on."""
    backend, h = c3._open(home)
    try:
        c3._compressed(h, "p")
        c3._session(h, "kid", parent="p")
        c3._session(h, "live")
        c3._session(h, "other", parent="live")              # a child of a live parent: never an orphan
        if case == "title":
            c3._sql(h, "UPDATE sessions SET title = CAST(x'80' AS TEXT) WHERE id = 'live'")
            return "live"
        h.sessions.patch_model_config(SessionId("other"), {"n": 1})
        c3._sql(h, "UPDATE prefixes SET model_config_json = ?1 WHERE sha256 = (SELECT prefix_sha256 FROM messages "
                   "WHERE session_id = 'other' AND kind = 'prefix' ORDER BY seq DESC LIMIT 1)", (_HUGE,))
        return "other"
    finally:
        c3._close(backend)


@pytest.mark.parametrize(("case", "base_error"), [("title", PermanentStoreError), ("config", ValueError)])
def test_the_sweep_ends_the_real_orphan_where_the_base_aborted_on_an_unrelated_damaged_session(
        tmp_path: Path, pinned: Callable[[float], None], case: str, base_error: type[Exception]):
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    pinned(NOW - 30 * DAY)
    damaged = _seed(seeded, case)
    base, head = tmp_path / "base", tmp_path / "head"
    shutil.copytree(seeded, base)
    shutil.copytree(seeded, head)
    before = _damaged_rows(head, damaged)
    assert before, "the damaged rows exist"
    pinned(NOW)

    backend, h = c3._open(base)                             # the base: the whole sweep aborts, nothing ends
    try:
        with pytest.raises(base_error):
            c3._base_finalize(h.lineage)
    finally:
        c3._close(backend)
    assert _raw(base, "SELECT ended_at, end_reason FROM sessions WHERE id = 'kid'") == [(None, None)]

    backend, h = c3._open(head)                             # the head: the real orphan ends, the damage is untouched
    try:
        assert h.lineage.finalize_orphaned_compression_children() == 1
    finally:
        c3._close(backend)
    assert _raw(head, "SELECT ended_at, end_reason FROM sessions WHERE id = 'kid'") == [
        (NOW, b"orphaned_compression")]
    assert _raw(head, "SELECT id FROM sessions WHERE end_reason = 'orphaned_compression'") == [(b"kid",)]
    assert _damaged_rows(head, damaged) == before


_TITLE_UNDECODABLE = r"Could not decode to UTF-8 column 'title'"


@pytest.mark.parametrize("damaged", ["kid", "p"])
def test_an_undecodable_title_on_the_orphan_or_its_compressed_parent_no_longer_aborts_the_sweep(
        tmp_path: Path, pinned: Callable[[float], None], damaged: str):
    """Ruled (pack question Q1, accepted under O1's reason): the sweep never reads ``title``, so an undecodable title on
    the orphan ``kid`` itself or on its compressed parent ``p`` gives it nothing to raise on. The base read every
    session's node columns, raised ``PermanentStoreError`` and ended nothing; the head ends the orphan and returns 1.
    The title cell reads back byte for byte, and ``sessions.get``, a verb that reads the title, still reports the damage
    by raising ``PermanentStoreError`` as it does at the base (this item does not touch it)."""
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    pinned(NOW - 30 * DAY)
    backend, h = c3._open(seeded)
    try:
        c3._compressed(h, "p")
        c3._session(h, "kid", parent="p")
        c3._sql(h, "UPDATE sessions SET title = CAST(x'80' AS TEXT) WHERE id = ?1", (damaged,))
    finally:
        c3._close(backend)
    title = "SELECT title FROM sessions WHERE id = ?1"
    assert _raw(seeded, title, (damaged,)) == [(b"\x80",)]
    base, head = tmp_path / "base", tmp_path / "head"
    shutil.copytree(seeded, base)
    shutil.copytree(seeded, head)
    pinned(NOW)

    backend, h = c3._open(base)                             # the base: the whole sweep aborts, nothing ends
    try:
        with pytest.raises(PermanentStoreError, match=_TITLE_UNDECODABLE):
            c3._base_finalize(h.lineage)
    finally:
        c3._close(backend)
    assert _raw(base, "SELECT ended_at, end_reason FROM sessions WHERE id = 'kid'") == [(None, None)]

    backend, h = c3._open(head)                             # the head: the orphan ends, the title is never read
    try:
        assert h.lineage.finalize_orphaned_compression_children() == 1
    finally:
        c3._close(backend)
    assert _raw(head, "SELECT ended_at, end_reason FROM sessions WHERE id = 'kid'") == [
        (NOW, b"orphaned_compression")]
    assert _raw(head, "SELECT id FROM sessions WHERE end_reason = 'orphaned_compression'") == [(b"kid",)]
    assert _raw(head, title, (damaged,)) == [(b"\x80",)]

    backend, h = c3._open(head)                             # a verb that reads the title still reports the damage
    try:
        with pytest.raises(PermanentStoreError, match=_TITLE_UNDECODABLE):
            h.sessions.get(SessionId(damaged))
    finally:
        c3._close(backend)


_KID_CONFIG = ("UPDATE prefixes SET model_config_json = {value} WHERE sha256 = (SELECT prefix_sha256 FROM messages "
               "WHERE session_id = 'kid' AND kind = 'prefix' ORDER BY seq DESC LIMIT 1)")


def _ends(home: Path) -> list[tuple]:
    return _raw(home, "SELECT id, ended_at, end_reason FROM sessions ORDER BY id")


@pytest.mark.parametrize(("case", "error"), [("over-long", ValueError), ("undecodable", PermanentStoreError)])
def test_a_damaged_cell_the_sweep_decodes_in_the_orphan_itself_still_raises_as_the_base_did(
        tmp_path: Path, pinned: Callable[[float], None], case: str, error: type[Exception]):
    """The damage sits in the newest prefix config of an orphan the sweep would end, a cell the head's candidate read
    decodes and parses for fork markers: a JSON integer past the digit limit, or a JSON string holding a byte that is
    not UTF-8 (valid JSON to SQLite's json_valid, so the prefixes CHECK admits it). Both commits raise the same error
    and end nothing, not even the healthy orphan ``a-kid`` that sorts before the damaged one."""
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    pinned(NOW - 30 * DAY)
    backend, h = c3._open(seeded)
    try:
        c3._compressed(h, "p")
        c3._session(h, "a-kid", parent="p")                 # a healthy orphan, first in id order
        c3._session(h, "kid", parent="p")
        h.sessions.patch_model_config(SessionId("kid"), {"n": 2})
        if case == "over-long":
            c3._sql(h, _KID_CONFIG.format(value="?1"), (_HUGE,))
        else:
            c3._sql(h, _KID_CONFIG.format(value="CAST(x'7b2278223a2280227d' AS TEXT)"))     # {"x":"<0x80>"}
    finally:
        c3._close(backend)
    before = _ends(seeded)
    base, head = tmp_path / "base", tmp_path / "head"
    shutil.copytree(seeded, base)
    shutil.copytree(seeded, head)
    pinned(NOW)
    for home, sweep in ((base, lambda h: c3._base_finalize(h.lineage)),
                        (head, lambda h: h.lineage.finalize_orphaned_compression_children())):
        backend, h = c3._open(home)
        try:
            with pytest.raises(error):
                sweep(h)
        finally:
            c3._close(backend)
        assert _ends(home) == before
