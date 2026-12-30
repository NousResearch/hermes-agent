"""036 pp-m10: the search check M10 meets C7's twins.

C7 (pp-j) makes the search feeder write a document for each pre-prune original (a twin) under its ``prune_rewrite``
edit's id, so a search can return a twin hit with that id. M10 compared hit sets by uid through
``messages.legacy_uid``, which the migration leaves NULL on every ``prune_rewrite`` edit: each sampled word that hit a
twin showed one sqlite-v2-only hit and the migration was refused (13 of 20 words on the real store). M10 now resolves a
twin hit through the entry its edit rewrote (``(session_id, to_seq)``) to that entry's uid, which the migration's twin
selection (``_TWINS_SQL``) makes equal to the legacy twin's uid; a hit with no legacy counterpart still fails, and the
sample always probes words of legacy's own twin rows so a store holding twins cannot pass M10 without a twin hit.

Each store is the migrate-store fixture plus one pruned tool turn written through legacy's public writes
(``rewrite_pruned_rows`` leaves the archived twin), migrated by the real stages, checked in both directions.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Any

import persistence_assembly
import pytest

from persistence import SessionId
from persistence.conversation.messages import HeldMessage, NewMessage, PrunedRowChange
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2.migrate import _checks, _reverse
from persistence.sqlite_v2.migrate._check_sides import Api

from .migrate import conftest
from .migrate.conftest import NOW

S = "pp-m10"
WORD = "zebracorn"
_ORIGINAL = f"{WORD} long output of the terminal"
_CALL = {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}


def _home(base: Path, *, user_word: bool) -> Path:
    """The fixture store plus a tool result a prune rewrote in place; with ``user_word``, a later user message
    holding the original's word (so the plain sample compares it, as on the real store)."""
    home = conftest.legacy_home(base)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        sid = SessionId(S)
        h.sessions.create(NewSession(session_id=sid, source="cli"))
        h.messages.append(sid, NewMessage(role="user", content="run it"))
        h.messages.append(sid, NewMessage(role="assistant", content="", tool_calls=(_CALL,)))
        result = h.messages.append(sid, NewMessage(role="tool", content=_ORIGINAL, tool_call_id="call-1",
                                                   tool_name="terminal"))
        held = HeldMessage(role="tool", content=_ORIGINAL, tool_call_id="call-1", row_id=result, persisted=True)
        stub = NewMessage(role="tool", content="[pruned]", tool_call_id="call-1", tool_name="terminal")
        written = NewMessage(role="tool", content=_ORIGINAL, tool_call_id="call-1", tool_name="terminal")
        assert h.messages.rewrite_pruned_rows(sid, [PrunedRowChange(held, stub, written)]).rewritten == 1
        if user_word:
            h.messages.append(sid, NewMessage(role="user", content=f"what did {WORD} print"))
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return home


def _staged(base: Path, *, user_word: bool) -> tuple[Path, Any]:
    return conftest.stage(_home(base, user_word=user_word))


def _reversed(layout: Any, root: Path) -> tuple[Path, Path]:
    v2_dir = root / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    target = root / "rollback" / "work" / "state.db"
    target.parent.mkdir(parents=True)
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    return v2_dir, target


def _m10(report: dict) -> dict:
    return next(c for c in report["checks"] if c["name"] == "M10")


def _twin_hit(legacy: Path, v2_state: Path) -> tuple[list[str], list[tuple]]:
    """The roles of legacy's hits for ``WORD`` and, per sqlite-v2 hit, its stored (kind, edit_op, legacy_uid)."""
    with ExitStack() as stack:
        api = Api(legacy, v2_state, stack)
        old = api.legacy.search.search_messages(WORD, include_inactive=True, limit=100)
        new = api.v2.search.search_messages(WORD, include_inactive=True, limit=100)
    with closing(sqlite3.connect(v2_state)) as conn:
        kinds = [conn.execute("SELECT kind, edit_op, legacy_uid FROM messages WHERE id = ?",
                              (int(h.message_id),)).fetchone() for h in new]
    return sorted(h.role for h in old), sorted(kinds, key=repr)


@pytest.fixture(scope="module")
def with_user_word(tmp_path_factory):
    root = tmp_path_factory.mktemp("m10-user-word")
    backup, layout = _staged(root, user_word=True)
    return backup, layout, _reversed(layout, root / "reverse")


@pytest.fixture(scope="module")
def twin_only(tmp_path_factory):
    root = tmp_path_factory.mktemp("m10-twin-only")
    backup, layout = _staged(root, user_word=False)
    return backup, layout, _reversed(layout, root / "reverse")


def test_the_shape_a_sampled_word_hits_a_twin_on_both_sides(with_user_word):
    """The data shape the refusal needs: the word hits legacy's user row and archived twin, and sqlite-v2's user
    entry and the twin document under its ``prune_rewrite`` edit's id (``legacy_uid`` NULL)."""
    backup, layout, _rev = with_user_word
    roles, kinds = _twin_hit(backup, layout.staged("state.db"))
    assert roles == ["tool", "user"]
    assert ("edit", "prune_rewrite", None) in kinds and len(kinds) == 2


def test_a_sampled_uncapped_word_hitting_a_twin_passes_m10_forward(with_user_word, monkeypatch):
    """Every legacy word compared (the plain sample, uncapped), the twin's word among them. Base: M10 failed with
    ``zebracorn:0/1`` (the twin hit's NULL uid), refusing the migration."""
    monkeypatch.setattr(_checks, "_SEARCH_WORDS", 10_000)
    backup, layout, _rev = with_user_word
    report = _checks.run_checks(backup, layout.staged_dir)
    m10 = _m10(report)
    assert m10["pass"], m10
    assert m10["counts"]["capped"] == 0 and m10["counts"]["twin_hits"] >= 1
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]


def test_a_sampled_uncapped_word_hitting_a_twin_passes_m10_reverse(with_user_word, monkeypatch):
    """The same in the reverse direction (the rebuilt legacy file against the sqlite-v2 source)."""
    monkeypatch.setattr(_checks, "_SEARCH_WORDS", 10_000)
    _backup, _layout, (v2_dir, target) = with_user_word
    report = _checks.run_reverse_checks(v2_dir, target)
    m10 = _m10(report)
    assert m10["pass"], m10
    assert m10["counts"]["capped"] == 0 and m10["counts"]["twin_hits"] >= 1
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_the_default_sample_always_compares_a_word_that_hits_a_twin(twin_only, direction):
    """No user message holds the twin's word, and the sample is the default 20: M10 still compares a word of legacy's
    twin row first and counts the twin hit. Base: the twin's word was never sampled and M10 passed without it."""
    backup, layout, (v2_dir, target) = twin_only
    report = (_checks.run_checks(backup, layout.staged_dir) if direction == "forward"
              else _checks.run_reverse_checks(v2_dir, target))
    m10 = _m10(report)
    assert m10["pass"], m10
    assert m10["counts"]["twin_hits"] >= 1 and m10["counts"]["twin_words"] >= 1


def _sole_twin_home(base: Path, original: str) -> Path:
    """A store holding one session whose only twin is a pruned tool result with ``original`` as its pre-prune body
    (no fixture twin to hit first, review F4)."""
    home = base / "home"
    home.mkdir(parents=True)
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as h:
        sid = SessionId(S)
        h.sessions.create(NewSession(session_id=sid, source="cli"))
        h.messages.append(sid, NewMessage(role="user", content="please run the command now"))
        h.messages.append(sid, NewMessage(role="assistant", content="running command", tool_calls=(_CALL,)))
        result = h.messages.append(sid, NewMessage(role="tool", content=original, tool_call_id="call-1",
                                                   tool_name="terminal"))
        held = HeldMessage(role="tool", content=original, tool_call_id="call-1", row_id=result, persisted=True)
        stub = NewMessage(role="tool", content="[pruned]", tool_call_id="call-1", tool_name="terminal")
        written = NewMessage(role="tool", content=original, tool_call_id="call-1", tool_name="terminal")
        assert h.messages.rewrite_pruned_rows(sid, [PrunedRowChange(held, stub, written)]).rewritten == 1
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    return home


@pytest.mark.parametrize("original", [
    "output ok: build20261218artifactname done",       # a letters-and-digits token (its letters are no token)
    "token: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 ok",   # a base64 token
    "status: \u00fcberlongwordhere ok",                 # a token with a non-ASCII letter
    "short\x00superlongwordafternul",                   # text past a NUL (neither side indexes it)
], ids=["alnum", "base64", "non-ascii", "nul"])
def test_the_twin_probe_compares_a_whole_indexed_token(tmp_path, original):
    """The probe word is a whole word-index token of the twin's indexed head, so a store whose only
    twin holds such text passes M10 with a twin hit in both directions. Red at 9905aa0e3d8: the probe took
    ``artifactname``, ``eyjhbgcioijiuzi``, ``berlongwordhere`` or ``superlongwordafternul``, which no index holds, and
    M10 refused with ``twins:1 probed, 1 compared, none hit a twin``."""
    backup, layout = conftest.stage(_sole_twin_home(tmp_path / "store", original))
    v2_dir, target = _reversed(layout, tmp_path / "reverse")
    for report in (_checks.run_checks(backup, layout.staged_dir), _checks.run_reverse_checks(v2_dir, target)):
        m10 = _m10(report)
        assert m10["pass"] and m10["counts"]["twin_hits"] == 1, m10


def _without(backup: Path, tmp: Path, sql: str) -> Path:
    """A copy of the legacy store with the rows ``sql`` names deleted (its FTS follows through legacy's triggers)."""
    copy = tmp / "legacy-without" / "state.db"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(backup, copy)
    with closing(sqlite3.connect(copy)) as conn:
        assert conn.execute(sql).rowcount >= 1
        conn.commit()
    return copy


def test_a_v2_hit_legacy_lacks_still_fails_m10(with_user_word, tmp_path, monkeypatch):
    """A genuinely extra sqlite-v2 result: legacy's user row holding the word stays (so the word is sampled) but its
    index entry is gone, so legacy's search no longer finds it; sqlite-v2 still finds its entry. M10 fails with the
    one v2-only hit."""
    monkeypatch.setattr(_checks, "_SEARCH_WORDS", 10_000)
    backup, layout, _rev = with_user_word
    legacy = _without(backup, tmp_path, "INSERT INTO messages_fts(messages_fts, rowid, content, tool_name, tool_calls)"
                                        " SELECT 'delete', id, content, tool_name, tool_calls FROM messages_fts_src"
                                        f" WHERE id IN (SELECT id FROM messages WHERE session_id = '{S}'"
                                        f" AND role = 'user' AND content LIKE '%{WORD}%')")
    with ExitStack() as stack:
        hits = Api(legacy, layout.staged("state.db"), stack).legacy.search.search_messages(
            WORD, include_inactive=True, limit=100)
    assert sorted(h.role for h in hits) == ["tool"]
    m10 = _m10(_checks.run_checks(backup, layout.staged_dir, legacy=legacy))
    assert not m10["pass"] and f"{WORD}:0/1" in m10["examples"], m10


def test_a_twin_hit_legacy_lacks_still_fails_m10(with_user_word, tmp_path, monkeypatch):
    """A twin hit is not exempt: legacy's archived twin is gone, so no legacy hit carries the uid the twin resolves
    to (the live row holds the stub). M10 fails with the twin's v2-only hit."""
    monkeypatch.setattr(_checks, "_SEARCH_WORDS", 10_000)
    backup, layout, _rev = with_user_word
    legacy = _without(backup, tmp_path, f"DELETE FROM messages WHERE session_id = '{S}' AND role = 'tool'"
                                        " AND active = 0 AND compacted = 1")
    m10 = _m10(_checks.run_checks(backup, layout.staged_dir, legacy=legacy))
    assert not m10["pass"] and f"{WORD}:0/1" in m10["examples"], m10
