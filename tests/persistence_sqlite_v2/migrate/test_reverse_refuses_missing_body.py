"""Refusals before any write, by key (guide R6).

Item 2: the reverse migration refuses a store whose prefix names a body hash its body table lacks (the forward's C0
body check), naming the store, the prefix, the session and the table, before it writes anything; a healthy store's
reverse is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate import _engine
from persistence.sqlite_v2.migrate._layout import Layout
from persistence.sqlite_v2.migrate.errors import MigrationRefused
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

REVERSE = ["sessions", "migrate-store", "--rollback", "reverse", "--yes"]


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("f2refusals") / "template" / "home")


@pytest.fixture(scope="module")
def migrated(template, tmp_path_factory) -> Path:
    home = kw.copy_home(template, tmp_path_factory.mktemp("f2migrated") / "home")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    return home


STORE_FILES = ("state.db", "projections.db", "payloads.db")
MISSING = "e" * 64


def _store(home: Path) -> dict[str, str]:
    """sha256 of the store's three files and of config.yaml, and each -wal's size: a read-only open may create an
    empty -wal and an -shm, and no frame may be written."""
    out = {name: kw.sha(home / name) for name in (*STORE_FILES, "config.yaml") if (home / name).exists()}
    out.update({f"{name}-wal:size": str((home / f"{name}-wal").stat().st_size if (home / f"{name}-wal").exists()
                                        else 0) for name in STORE_FILES})
    return out


def masked_sha(path: Path) -> str:
    """sha256 of a SQLite file with its header's application_id (bytes 68 to 71) zeroed: main's legacy holder stamps
    a new one on each rebuild, so two reverses of one store at one commit differ there and nowhere else."""
    data = bytearray(path.read_bytes())
    data[68:72] = bytes(4)
    return hashlib.sha256(data).hexdigest()


def _reverse(home: Path) -> dict:
    return _engine.rollback_reverse(home, write_provider=lambda name: kw.write_config(home, name),
                                    reserve=lambda _home: nullcontext(), provider_of=kw.provider)


def _plant(home: Path, table: str, cell: str, how: str) -> tuple[str, str, list[str]]:
    """With foreign keys off, make a prefix that a session's rows name point at a body ``table`` lacks: ``delete``
    removes the body row it names, ``repoint`` sets its cell to a hash no body has. Returns the first prefix (in key
    order) naming a missing body, that body hash and the sessions whose rows name that prefix. The store is
    checkpointed so its main file holds the change."""
    with closing(sqlite3.connect(home / "state.db", isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        used = "EXISTS (SELECT 1 FROM messages m WHERE m.prefix_sha256 = x.sha256)"
        if how == "delete":
            [body] = conn.execute(f"SELECT x.{cell} FROM prefixes x WHERE x.{cell} IS NOT NULL AND {used}"
                                  " ORDER BY x.sha256 LIMIT 1").fetchone()
            assert conn.execute(f"DELETE FROM {table} WHERE sha256 = ?", (body,)).rowcount == 1
        else:
            body = MISSING
            [target] = conn.execute(f"SELECT x.sha256 FROM prefixes x WHERE {used} ORDER BY x.sha256 LIMIT 1").fetchone()
            conn.execute(f"UPDATE prefixes SET {cell} = ? WHERE sha256 = ?", (body, target))
        [prefix] = conn.execute(f"SELECT MIN(sha256) FROM prefixes WHERE {cell} = ?", (body,)).fetchone()
        sessions = [r[0] for r in conn.execute(
            "SELECT DISTINCT session_id FROM messages WHERE prefix_sha256 = ? ORDER BY session_id", (prefix,))]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return prefix, body, sessions


@pytest.mark.parametrize("table, cell, how", [
    ("prefix_prompts", "system_prompt_sha256", "delete"),
    ("prefix_prompts", "system_prompt_sha256", "repoint"),
    ("prefix_tools", "tools_sha256", "repoint"),
])
def test_the_reverse_refuses_a_prefix_naming_a_missing_body_before_writing_anything(migrated, tmp_path, table, cell,
                                                                                    how):
    home = kw.copy_home(migrated, tmp_path / "case" / "home")
    prefix, body, sessions = _plant(home, table, cell, how)
    assert sessions
    before = _store(home)
    with pytest.raises(MigrationRefused) as refused:
        _reverse(home)
    detail = refused.value.detail
    assert refused.value.reason == "unsupported"
    assert str(home / "state.db") in detail and prefix in detail and body in detail and table in detail
    assert all(sid in detail for sid in sessions)
    assert "The store was not changed" in detail and "cannot reconstruct" in detail and "--rollback" not in detail
    assert "again" not in detail and "delete" not in detail.lower() and "remove" not in detail.lower()
    assert _store(home) == before
    assert not Layout(home).rollback.exists() and kw.provider(home) == "sqlite-v2"


def test_the_cli_reverse_refusal_exits_1_with_the_text_and_changes_no_file(migrated, tmp_path):
    home = kw.copy_home(migrated, tmp_path / "case" / "home")
    prefix, _body, sessions = _plant(home, "prefix_prompts", "system_prompt_sha256", "delete")
    before = _store(home)
    done = kw.run(home, {"argv": REVERSE})
    assert done.returncode == 1, done.stdout + done.stderr
    assert prefix in done.stdout + done.stderr and sessions[0] in done.stdout + done.stderr
    assert _store(home) == before and not Layout(home).rollback.exists()


def test_a_healthy_reverse_passes_its_checks_and_its_output_does_not_depend_on_the_body_check(migrated, tmp_path,
                                                                                               monkeypatch):
    """The body check only reads: the reverse of the healthy fixture passes every reverse check (C0 and the 13
    M-checks), and its rebuilt store is byte-identical, but for the header's application_id, to the one built with
    the check stubbed out."""
    from persistence.sqlite_v2.migrate import _reverse as reverse_module

    outputs = []
    for stub in (False, True):
        home = kw.copy_home(migrated, tmp_path / f"stub{int(stub)}" / "home")
        if stub:
            monkeypatch.setattr(reverse_module, "missing_body", lambda _v2: None)
        monkeypatch.setattr(_engine, "_clock", lambda: 1_790_000_000.0)
        done = _reverse(home)
        assert done["status"] == "reversed" and done["pass"] is True
        checks = json.loads((Layout(home).rollback / "CHECKS.json").read_text())
        assert checks["all_pass"] is True and len(checks["checks"]) == 14
        outputs.append(masked_sha(home / "state.db"))
    assert outputs[0] == outputs[1]
