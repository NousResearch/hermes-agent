"""Saved-state compatibility preflight (HACORE-893 D7a Slice 1)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import main as hermes_main
from hermes_cli import (
    update_cmd,
    update_cmd_commit,
    update_cmd_zip,
    update_downgrade_guard,
    update_receipt,
    update_state_compat as compat,
    venv_sync,
)
from persistence import STORE_FAILURES, CorruptStoreError
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.authority.state_compat import running_release
from persistence_assembly import open_persistence, profile_scope
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX,
    STATE_FEATURES,
    WRITER_KEY,
    CompatStatus,
    release_for,
)
from tests.fixtures.child_env import hermes_child_env

REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPAT_REL = Path("session_rules/state_compat.py")
_DDL_REL = Path("persistence/sqlite/_schema_ddl.py")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "T")
    _git(root, "config", "commit.gpgsign", "false")
    return root


def _write_compat_tree(
    root: Path,
    *,
    schema_version: int = 35,
    features: set[str] | frozenset[str] = STATE_FEATURES,
) -> None:
    compat_path = root / _COMPAT_REL
    ddl_path = root / _DDL_REL
    compat_path.parent.mkdir(parents=True, exist_ok=True)
    ddl_path.parent.mkdir(parents=True, exist_ok=True)
    items = ", ".join(repr(item) for item in sorted(features))
    compat_path.write_text(f"STATE_FEATURES = frozenset({{{items}}})\n", encoding="utf-8")
    ddl_path.write_text(f"SCHEMA_VERSION = {schema_version}\n", encoding="utf-8")


def _seed_store(
    home: Path,
    *,
    markers: tuple[str, ...] = (),
    writer_raw: str | None = None,
    writer_sql: str | None = None,
    epochs: int = 0,
    journal_mode: str | None = None,
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True) as store:
        for idx in range(epochs):
            store.runtime.begin_epoch(instance_id=f"owner-{idx}")
    db = home / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        for name in markers:
            conn.execute(
                "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')",
                (FEATURE_MARKER_PREFIX + name,),
            )
        if writer_sql is not None:
            conn.execute(f"INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, {writer_sql})", (WRITER_KEY,))
        elif writer_raw is not None:
            conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)", (WRITER_KEY, writer_raw))
        if journal_mode is not None:
            conn.execute(f"PRAGMA journal_mode={journal_mode}")
        conn.commit()
    return db


def _stamp(schema_version: int, features: set[str] | frozenset[str] = STATE_FEATURES) -> str:
    return json.dumps(release_for(schema_version, frozenset(features)).to_record())


def _file_fingerprint(path: Path) -> tuple[bytes, int]:
    st = path.stat()
    return hashlib.sha256(path.read_bytes()).digest(), st.st_mtime_ns


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    fake_home = tmp_path / "userhome"
    hermes_home = tmp_path / "hermes-home"
    fake_home.mkdir()
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    return SimpleNamespace(user_home=fake_home, hermes_home=hermes_home)


def test_parse_target_release_matches_live_tree_and_running_release():
    release, err = compat.parse_target_release(
        (REPO_ROOT / _COMPAT_REL).read_bytes(),
        (REPO_ROOT / _DDL_REL).read_bytes(),
    )
    assert err is None
    assert release == running_release()


@pytest.mark.parametrize(
    ("compat_src", "ddl_src", "expected_features", "expected_schema"),
    [
        (b"STATE_FEATURES = frozenset({'a', 'b'})\n", b"SCHEMA_VERSION = 35\n", frozenset({"a", "b"}), 35),
        (b"STATE_FEATURES = frozenset(['a'])\n", b"SCHEMA_VERSION = 1\n", frozenset({"a"}), 1),
        (b"STATE_FEATURES = frozenset(('a',))\n", b"SCHEMA_VERSION = 2\n", frozenset({"a"}), 2),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = 3\n", frozenset(), 3),
        (b"STATE_FEATURES = set({'x'})\n", b"SCHEMA_VERSION = 4\n", frozenset({"x"}), 4),
        (b"STATE_FEATURES = set()\n", b"SCHEMA_VERSION = 5\n", frozenset(), 5),
        (b"STATE_FEATURES = {'k', 'm'}\n", b"SCHEMA_VERSION = 6\n", frozenset({"k", "m"}), 6),
        (
            b"STATE_FEATURES: frozenset[str]\nSTATE_FEATURES: frozenset[str] = frozenset({'z'})\n",
            b"SCHEMA_VERSION: int = 36\n",
            frozenset({"z"}),
            36,
        ),
        (
            b"STATE_FEATURES = frozenset({'safe'})\ndef f():\n    STATE_FEATURES = 123\n    return STATE_FEATURES\n",
            b"SCHEMA_VERSION = 8\nclass C:\n    SCHEMA_VERSION = 999\n",
            frozenset({"safe"}),
            8,
        ),
        (
            b"raise SystemExit(99)\nSTATE_FEATURES = frozenset({'safe'})\n",
            b"__import__('os')._exit(99)\nSCHEMA_VERSION = 7\n",
            frozenset({"safe"}),
            7,
        ),
    ],
)
def test_parse_target_release_accepts_literal_forms_without_executing(
    compat_src, ddl_src, expected_features, expected_schema
):
    release, err = compat.parse_target_release(compat_src, ddl_src)
    assert err is None
    assert release == release_for(expected_schema, expected_features)


@pytest.mark.parametrize(
    ("compat_src", "ddl_src"),
    [
        (None, b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset()\n", None),
        (b"def broken(:\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset()\n", b"def broken(:\n"),
        (b"STATE_FEATURES = frozenset()\x00\n", b"SCHEMA_VERSION = 35\n"),
        (b"OTHER = frozenset()\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset()\n", b"OTHER = 35\n"),
        (b"def f():\n    STATE_FEATURES = frozenset({'a'})\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES: frozenset[str]\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'}) | {'b'}\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset('abc')\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset(x for x in ['a'])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\nSTATE_FEATURES |= {'b'}\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\ndel STATE_FEATURES\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset([1])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset([b'a'])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset([True])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset([None])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = True\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = False\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = 35.0\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = '35'\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = None\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = 30 + 5\n"),
        (b"STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = 35\nSCHEMA_VERSION += 1\n"),
        (b"STATE_FEATURES = frozenset({'a'})\nif True:\n    STATE_FEATURES = frozenset({'b'})\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = {'a'}\nSTATE_FEATURES.add('b')\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = {'a'}\nSTATE_FEATURES.update(['b'])\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\nSTATE_FEATURES, X = frozenset({'b'}), 1\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\n(STATE_FEATURES := frozenset({'b'}))\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\nimport os as STATE_FEATURES\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\ndef mutate():\n    global STATE_FEATURES\n    STATE_FEATURES = frozenset()\n", b"SCHEMA_VERSION = 35\n"),
        (b"STATE_FEATURES = frozenset({'a'})\n", b"SCHEMA_VERSION = 35\ntry:\n    SCHEMA_VERSION = 36\nexcept Exception:\n    pass\n"),
    ],
)
def test_parse_target_release_rejects_malformed_and_non_literal_inputs(compat_src, ddl_src):
    release, err = compat.parse_target_release(compat_src, ddl_src)
    assert release is None and err is not None


def test_read_only_immutability_and_absent_non_creation(profile_env, tmp_path):
    missing_home = tmp_path / "does-not-exist"
    report = compat.check_state_compat_for_running_build(home=missing_home)
    assert report.compatible is True
    assert report.status is CompatStatus.COMPATIBLE
    assert report.stop_class is None
    assert not missing_home.exists()
    assert not (profile_env.hermes_home / "state.db").exists()
    assert report.profiles[0].source_version == "absent"

    db_delete = _seed_store(tmp_path / "delete-home", epochs=3, journal_mode="DELETE")
    wal_del = db_delete.with_name("state.db-wal")
    shm_del = db_delete.with_name("state.db-shm")
    for sidecar in (wal_del, shm_del):
        sidecar.unlink(missing_ok=True)
    before_del = _file_fingerprint(db_delete)
    del_report = compat.check_state_compat_for_running_build(home=db_delete.parent)
    assert del_report.compatible is True
    assert del_report.profiles[0].runtime_epoch == 3
    assert _file_fingerprint(db_delete) == before_del
    assert not wal_del.exists() and not shm_del.exists()

    db_wal = _seed_store(tmp_path / "wal-home", epochs=2, journal_mode="WAL")
    wal_file = db_wal.with_name("state.db-wal")
    before_wal_db = _file_fingerprint(db_wal)
    before_wal_side = _file_fingerprint(wal_file) if wal_file.exists() else None
    wal_report = compat.check_state_compat_for_running_build(home=db_wal.parent)
    assert wal_report.compatible is True
    assert wal_report.profiles[0].runtime_epoch == 2
    assert _file_fingerprint(db_wal) == before_wal_db
    if before_wal_side is not None:
        assert _file_fingerprint(wal_file) == before_wal_side
    elif wal_file.exists():
        # SQLite mode=ro may initialize an empty 0-byte -wal (and -shm index) for a closed WAL store (never immutable=1).
        assert wal_file.read_bytes() == b""

    # Live WAL with uncheckpointed marker: read-only check sees it without changing db or -wal bytes/mtime.
    live_wal_home = tmp_path / "live-wal-home"
    live_db = _seed_store(live_wal_home, epochs=1, journal_mode="WAL")
    with closing(sqlite3.connect(live_db)) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')",
            (FEATURE_MARKER_PREFIX + "wal_only_feature",),
        )
        writer.commit()
        live_wal = live_db.with_name("state.db-wal")
        assert live_wal.exists() and live_wal.stat().st_size > 0
        before_live_db = _file_fingerprint(live_db)
        before_live_wal = _file_fingerprint(live_wal)
        live_report = compat.check_state_compat_for_running_build(home=live_wal_home)
        assert live_report.compatible is False
        assert live_report.profiles[0].blocking_features == ("wal_only_feature",)
        assert _file_fingerprint(live_db) == before_live_db
        assert _file_fingerprint(live_wal) == before_live_wal


def test_store_admin_state_compat_facts_legacy_and_errors(tmp_path):
    legacy = tmp_path / "legacy.db"
    with closing(sqlite3.connect(legacy)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
        conn.commit()
    before = _file_fingerprint(legacy)
    facts = SQLiteStoreAdmin.state_compat_facts(legacy)
    assert facts == {"declared": frozenset(), "schema_version": None, "writer_raw": None, "runtime_epoch": None}
    assert _file_fingerprint(legacy) == before

    bad_schema = tmp_path / "bad_schema.db"
    with closing(sqlite3.connect(bad_schema)) as conn:
        conn.execute("CREATE TABLE schema_version (version TEXT)")
        conn.execute("INSERT INTO schema_version VALUES ('seven')")
        conn.execute("CREATE TABLE runtime_epoch (singleton INTEGER PRIMARY KEY, epoch INTEGER)")
        conn.commit()
    assert SQLiteStoreAdmin.state_compat_facts(bad_schema)["schema_version"] is None
    assert SQLiteStoreAdmin.state_compat_facts(bad_schema)["runtime_epoch"] is None

    with pytest.raises(STORE_FAILURES):
        SQLiteStoreAdmin.state_compat_facts(tmp_path / "missing.db")

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a sqlite database at all")
    with pytest.raises(CorruptStoreError):
        SQLiteStoreAdmin.state_compat_facts(corrupt)


@pytest.mark.parametrize(
    ("writer_raw", "writer_sql"),
    [
        ("{torn", None),
        (None, "NULL"),
        (None, "CAST(X'FF' AS TEXT)"),
        ("[]", None),
        ("42", None),
        (json.dumps({"version": "v1"}), None),
        (json.dumps({"version": "v1", "schema_version": True, "features": []}), None),
        (json.dumps({"version": "v1", "schema_version": 35, "features": "nope"}), None),
        (json.dumps({"version": "v1", "schema_version": 35, "features": [123]}), None),
        (json.dumps({"version": 1, "schema_version": 35, "features": []}), None),
    ],
)
def test_unreadable_writer_key_is_always_unverified(profile_env, tmp_path, writer_raw, writer_sql):
    _seed_store(profile_env.hermes_home, writer_raw=writer_raw, writer_sql=writer_sql, epochs=1)
    running = compat.check_state_compat_for_running_build()
    assert running.compatible is False
    assert running.status is CompatStatus.UNVERIFIED
    assert running.stop_class == "state_compat_unverified"
    assert running.profiles[0].source_version == "unreadable"
    assert WRITER_KEY in running.profiles[0].reason

    pre_tree = tmp_path / "pre-d7b"
    pre_tree.mkdir()
    pre = compat.check_state_compat_for_tree(pre_tree)
    assert pre.compatible is False and pre.status is CompatStatus.UNVERIFIED


@pytest.mark.parametrize(
    ("source_schema", "target_schema", "expected_status", "expected_stop"),
    [
        (36, 35, CompatStatus.INCOMPATIBLE_DOWNGRADE, "incompatible_saved_state"),
        (34, 35, CompatStatus.INCOMPATIBLE_UPGRADE, "incompatible_saved_state"),
        (35, 35, CompatStatus.UNVERIFIED, "state_compat_unverified"),
    ],
)
def test_unknown_feature_marker_direction(profile_env, tmp_path, source_schema, target_schema, expected_status, expected_stop):
    tree = tmp_path / "target"
    _write_compat_tree(tree, schema_version=target_schema, features=STATE_FEATURES)
    _seed_store(
        profile_env.hermes_home,
        markers=("worker_receipt", "detached_worker_hold"),
        writer_raw=_stamp(source_schema, STATE_FEATURES | {"detached_worker_hold"}),
        epochs=1,
    )
    report = compat.check_state_compat_for_tree(tree)
    assert report.compatible is False
    assert report.status is expected_status
    assert report.stop_class == expected_stop
    assert report.profiles[0].blocking_features == ("detached_worker_hold",)
    assert set(report.to_dict()) == {"schema", "compatible", "status", "stop_class", "target", "profiles", "reason"}


def test_corrupt_symlink_directory_fifo_and_backend_failures(profile_env, tmp_path, monkeypatch):
    def _assert_unverified(home: Path):
        rep = compat.check_state_compat_for_running_build(home=home)
        assert rep.compatible is False
        assert rep.status is CompatStatus.UNVERIFIED
        assert rep.stop_class == "state_compat_unverified"
        return rep

    corrupt_home = tmp_path / "corrupt"
    corrupt_home.mkdir()
    (corrupt_home / "state.db").write_bytes(b"corrupt")
    _assert_unverified(corrupt_home)

    real_db = _seed_store(tmp_path / "real")
    sym_home = tmp_path / "symlink"
    sym_home.mkdir()
    (sym_home / "state.db").symlink_to(real_db)
    assert "symlink" in _assert_unverified(sym_home).profiles[0].reason

    dangling_home = tmp_path / "dangling"
    dangling_home.mkdir()
    (dangling_home / "state.db").symlink_to(tmp_path / "nowhere.db")
    assert "symlink" in _assert_unverified(dangling_home).profiles[0].reason

    dir_home = tmp_path / "dir-db"
    (dir_home / "state.db").mkdir(parents=True)
    assert "regular file" in _assert_unverified(dir_home).profiles[0].reason

    if hasattr(os, "mkfifo"):
        fifo_home = tmp_path / "fifo-db"
        fifo_home.mkdir()
        os.mkfifo(fifo_home / "state.db")
        assert "regular file" in _assert_unverified(fifo_home).profiles[0].reason

    bad_provider_home = tmp_path / "bad-provider"
    _seed_store(bad_provider_home)
    (bad_provider_home / "config.yaml").write_text("persistence:\n  provider: imaginary\n", encoding="utf-8")
    _assert_unverified(bad_provider_home)

    monkeypatch.setattr("persistence_assembly.open_store_admin", lambda *a, **k: AdminUnsupported(PHYSICAL_ADMIN, "mem"))
    _assert_unverified(real_db.parent)

    monkeypatch.setattr("persistence_assembly.store_location", lambda _scope: None)
    _assert_unverified(real_db.parent)


def test_git_target_reader_errors_partial_clone_and_pre_d7b(profile_env, tmp_path, monkeypatch):
    repo = _init_repo(tmp_path / "repo")
    (repo / "README.md").write_text("pre d7b\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "pre d7b")
    pre_ref = _git(repo, "rev-parse", "HEAD")

    _write_compat_tree(repo, schema_version=35, features=STATE_FEATURES)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "d7b")
    d7b_ref = _git(repo, "rev-parse", "HEAD")

    assert compat.read_target_release_from_git(["git"], repo, "nonexistent-ref").state == "error"
    assert compat.read_target_release_from_git(["git"], repo, "--all").state == "error"
    assert compat.read_target_release_from_git(["git"], repo, f"{d7b_ref}\nHEAD").state == "error"

    absent_err = compat.check_state_compat_for_git_ref(["git"], repo, "nonexistent-ref")
    assert absent_err.compatible is False
    assert absent_err.status is CompatStatus.UNVERIFIED
    assert absent_err.stop_class == "state_compat_unverified"
    refused = compat.state_compat_refusal(absent_err, target_label="nonexistent-ref")
    assert refused is not None and refused[0] == "state_compat_unverified" and "target:" in refused[1]

    # Partial clone: ls-tree sees both paths, cat-file returns None for one blob.
    monkeypatch.setattr(
        update_cmd_commit,
        "read_target_files",
        lambda *_a, **_k: {str(_COMPAT_REL): b"STATE_FEATURES = frozenset()\n", str(_DDL_REL): None},
    )
    partial = compat.read_target_release_from_git(["git"], repo, d7b_ref)
    assert partial.state == "error" and "missing blob" in (partial.error or "")

    monkeypatch.setattr(
        "hermes_cli.update_custody.run_git",
        lambda *_a, **_k: (_ for _ in ()).throw(subprocess.TimeoutExpired(["git"], 60)),
    )
    assert compat.read_target_release_from_git(["git"], repo, d7b_ref).state == "error"
    monkeypatch.undo()
    monkeypatch.setattr(Path, "home", lambda: profile_env.user_home)
    monkeypatch.setenv("HOME", str(profile_env.user_home))
    monkeypatch.setenv("HERMES_HOME", str(profile_env.hermes_home))

    # Git symlink entry for state_compat.py is rejected.
    sym_repo = _init_repo(tmp_path / "sym-repo")
    (sym_repo / "real.py").write_text("STATE_FEATURES = frozenset()\n", encoding="utf-8")
    (sym_repo / _COMPAT_REL).parent.mkdir(parents=True)
    (sym_repo / _COMPAT_REL).symlink_to("../real.py")
    (sym_repo / _DDL_REL).parent.mkdir(parents=True)
    (sym_repo / _DDL_REL).write_text("SCHEMA_VERSION = 35\n", encoding="utf-8")
    _git(sym_repo, "add", ".")
    _git(sym_repo, "commit", "-m", "symlink")
    sym_read = compat.read_target_release_from_git(["git"], sym_repo, "HEAD")
    assert sym_read.state == "error" and "120000" in (sym_read.error or "")

    # Pre-D7b commit: allowed without markers, refused with an active marker.
    plain_home = tmp_path / "plain"
    _seed_store(plain_home, epochs=1)
    ok_pre = compat.check_state_compat_for_git_ref(["git"], repo, pre_ref, home=plain_home)
    assert ok_pre.compatible is True and ok_pre.profiles[0].target_version == "pre-state-compat"

    marked_home = tmp_path / "marked"
    _seed_store(marked_home, markers=("viewer_close",), epochs=1)
    blocked_pre = compat.check_state_compat_for_git_ref(["git"], repo, pre_ref, home=marked_home)
    assert blocked_pre.compatible is False
    assert blocked_pre.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert blocked_pre.profiles[0].blocking_features == ("viewer_close",)


def test_tree_target_reader_rejects_symlinks_and_missing_ddl(tmp_path):
    assert compat.read_target_release_from_tree(tmp_path / "missing").state == "error"

    pre = tmp_path / "pre"
    pre.mkdir()
    assert compat.read_target_release_from_tree(pre).state == "pre_state_compat"

    missing_ddl = tmp_path / "missing-ddl"
    (missing_ddl / _COMPAT_REL).parent.mkdir(parents=True)
    (missing_ddl / _COMPAT_REL).write_text("STATE_FEATURES = frozenset()\n", encoding="utf-8")
    assert compat.read_target_release_from_tree(missing_ddl).state == "error"

    outside = tmp_path / "outside.py"
    outside.write_text("STATE_FEATURES = frozenset()\n", encoding="utf-8")
    sym_file = tmp_path / "sym-file"
    (sym_file / _COMPAT_REL).parent.mkdir(parents=True)
    (sym_file / _COMPAT_REL).symlink_to(outside)
    (sym_file / _DDL_REL).parent.mkdir(parents=True)
    (sym_file / _DDL_REL).write_text("SCHEMA_VERSION = 35\n", encoding="utf-8")
    assert compat.read_target_release_from_tree(sym_file).state == "error"

    sym_dir = tmp_path / "sym-dir"
    sym_dir.mkdir()
    real_dir = tmp_path / "real-rules"
    real_dir.mkdir()
    (real_dir / "state_compat.py").write_text("STATE_FEATURES = frozenset()\n", encoding="utf-8")
    (sym_dir / "session_rules").symlink_to(real_dir)
    (sym_dir / _DDL_REL).parent.mkdir(parents=True)
    (sym_dir / _DDL_REL).write_text("SCHEMA_VERSION = 35\n", encoding="utf-8")
    assert compat.read_target_release_from_tree(sym_dir).state == "error"


def test_unlistable_profiles_are_not_an_empty_inventory(profile_env, monkeypatch):
    from hermes_cli import backup

    root = profile_env.hermes_home / "profiles"
    assert compat.check_state_compat_for_running_build().compatible is True

    _seed_store(root / "work", markers=("future_feature",))
    assert not compat.check_state_compat_for_running_build().compatible

    iterdir = Path.iterdir

    def denied(path):
        if path == root:
            raise PermissionError("cannot list profiles")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", denied)
    report = compat.check_state_compat_for_running_build()
    assert report.compatible is False
    assert report.status is CompatStatus.UNVERIFIED
    assert report.stop_class == "state_compat_unverified"
    assert report.profiles == ()
    assert "cannot list profiles" in report.reason
    # Best-effort default remains non-raising for snapshot callers.
    assert backup._sibling_profile_homes(profile_env.hermes_home) == []

    def _boom(_h, *, strict):
        assert strict is True
        raise RuntimeError("symlink loop")

    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", _boom)
    rt_report = compat.check_state_compat_for_running_build()
    assert rt_report.compatible is False
    assert rt_report.stop_class == "state_compat_unverified"
    assert "symlink loop" in rt_report.reason


def test_strict_profile_scan_rejects_broken_symlink_and_nondir_root(profile_env):
    from hermes_cli import backup

    root = profile_env.hermes_home / "profiles"
    root.write_text("not a directory\n", encoding="utf-8")
    file_report = compat.check_state_compat_for_running_build()
    assert file_report.compatible is False
    assert file_report.stop_class == "state_compat_unverified"
    assert backup._sibling_profile_homes(profile_env.hermes_home) == []

    root.unlink()
    root.symlink_to(profile_env.hermes_home / "missing-profiles-target")
    broken_root = compat.check_state_compat_for_running_build()
    assert broken_root.compatible is False
    assert broken_root.stop_class == "state_compat_unverified"
    assert backup._sibling_profile_homes(profile_env.hermes_home) == []

    root.unlink()
    root.mkdir()
    (root / "notes").write_text("stray file\n", encoding="utf-8")
    assert compat.check_state_compat_for_running_build().compatible is True

    (root / "work").symlink_to(profile_env.hermes_home / "missing-work-target")
    broken_entry = compat.check_state_compat_for_running_build()
    assert broken_entry.compatible is False
    assert broken_entry.stop_class == "state_compat_unverified"
    assert backup._sibling_profile_homes(profile_env.hermes_home) == []

    (root / "work").unlink()
    real_work = profile_env.user_home / "linked-work"
    _seed_store(
        real_work,
        markers=("future_feature",),
        writer_raw=_stamp(running_release().schema_version + 1, STATE_FEATURES | {"future_feature"}),
    )
    (root / "work").symlink_to(real_work)
    linked_report = compat.check_state_compat_for_running_build()
    assert linked_report.compatible is False
    assert linked_report.stop_class == "incompatible_saved_state"
    assert [p.profile for p in linked_report.profiles if not p.compatible] == ["work"]


def test_multi_profile_aggregation_precedence_and_deduplication(profile_env, tmp_path, monkeypatch):
    target = tmp_path / "target"
    _write_compat_tree(target, schema_version=35, features=STATE_FEATURES)

    default_home = profile_env.hermes_home
    p_unverified = default_home / "profiles" / "alpha"
    p_upgrade = default_home / "profiles" / "beta"
    p_downgrade = default_home / "profiles" / "gamma"

    _seed_store(default_home, epochs=1)
    _seed_store(p_unverified, writer_raw="{bad")
    _seed_store(p_upgrade, markers=("old_only",), writer_raw=_stamp(34, STATE_FEATURES | {"old_only"}))
    _seed_store(p_downgrade, markers=("new_only",), writer_raw=_stamp(36, STATE_FEATURES | {"new_only"}))

    # Inject duplicate sibling path to prove resolved-path deduplication preserves order.
    strict_calls: list[bool] = []
    monkeypatch.setattr(
        "hermes_cli.backup._sibling_profile_homes",
        lambda _h, *, strict: (
            strict_calls.append(strict),
            [
                ("dup-default", default_home),
                ("alpha", p_unverified),
                ("beta", p_upgrade),
                ("beta-dup", p_upgrade),
            ],
        )[1],
    )
    up_report = compat.check_state_compat_for_tree(target)
    assert [p.profile for p in up_report.profiles] == ["default", "alpha", "beta"]
    assert up_report.status is CompatStatus.INCOMPATIBLE_UPGRADE
    assert up_report.stop_class == "incompatible_saved_state"

    monkeypatch.setattr(
        "hermes_cli.backup._sibling_profile_homes",
        lambda _h, *, strict: (
            strict_calls.append(strict),
            [("alpha", p_unverified), ("beta", p_upgrade), ("gamma", p_downgrade)],
        )[1],
    )
    down_report = compat.check_state_compat_for_tree(target)
    assert strict_calls == [True, True]
    assert down_report.status is CompatStatus.INCOMPATIBLE_DOWNGRADE
    assert down_report.stop_class == "incompatible_saved_state"
    refused = compat.state_compat_refusal(down_report, target_label="abc123")
    assert refused is not None
    stop_class, message = refused
    assert stop_class == "incompatible_saved_state"
    for needle in ("alpha", "beta", "gamma", "old_only", "new_only", update_downgrade_guard.ROLLBACK_DOCS_URL, "No change"):
        assert needle in message


def test_running_build_fails_closed_when_schema_version_unavailable(profile_env, monkeypatch):
    monkeypatch.setattr("persistence_assembly.store_schema_version", lambda: None)
    report = compat.check_state_compat_for_running_build()
    assert report.compatible is False
    assert report.status is CompatStatus.UNVERIFIED
    assert report.stop_class == "state_compat_unverified"


def test_refuse_before_commit_point_blocks_incompatible_git_target(profile_env, tmp_path, monkeypatch, capsys):
    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "older release")
    target = _git(repo, "rev-parse", "HEAD")

    _write_compat_tree(repo, schema_version=35, features=STATE_FEATURES)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "current release")
    head = _git(repo, "rev-parse", "HEAD")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(update_cmd._commit, "preflight_refusal", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.update_downgrade_guard.downgrade_refusal", lambda *a, **k: None)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    resumed = []
    token = {"resume_needed": True}
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda tok, req: resumed.append((tok, req)))

    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        with pytest.raises(SystemExit) as stopped:
            update_cmd._refuse_before_commit_point(["git"], target, token)
        receipt_path = update_receipt.finalize_pending_update_receipt(1, "sys.exit(1)")

    assert stopped.value.code == 1
    assert _git(repo, "rev-parse", "HEAD") == head
    assert resumed == [(token, None)]
    assert receipt_path is not None
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["stop_class"] == "incompatible_saved_state"
    out = capsys.readouterr().out
    assert "viewer_close" in out
    assert update_downgrade_guard.ROLLBACK_DOCS_URL in out


def test_zip_stage_refuses_incompatible_tree_and_discards_staging(profile_env, tmp_path, monkeypatch):
    live = tmp_path / "live"
    extracted = tmp_path / "extracted"
    live.mkdir()
    extracted.mkdir()
    (live / "payload.txt").write_text("old\n", encoding="utf-8")
    (extracted / "payload.txt").write_text("new\n", encoding="utf-8")
    _write_compat_tree(extracted, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)

    armed = []
    monkeypatch.setattr(update_cmd_commit, "arm_commit_obligations", lambda *a, **k: armed.append(a))
    stops = []
    monkeypatch.setattr(update_cmd_zip, "_record_stop", lambda reason, **k: stops.append(reason))

    with pytest.raises(SystemExit) as stopped:
        update_cmd_zip._journaled_stage_and_swap(
            str(extracted), ["payload.txt", "session_rules", "persistence"], live, "a" * 40
        )

    assert stopped.value.code == 1
    assert stops == ["incompatible_saved_state"]
    assert armed == []
    assert (live / "payload.txt").read_text(encoding="utf-8") == "old\n"
    assert not (live / update_cmd_zip.ZIP_SWAP_JOURNAL).exists()
    leftovers = [p for p in live.glob("*.hermes-update-*") if p.name != ".hermes-update-zip-swap.lock"]
    assert leftovers == []


def test_managed_install_still_runs_diagnostic_and_rejects_metadata_conflict(profile_env, tmp_path, monkeypatch, capsys):
    stops = []
    managed_msgs = []
    metadata_calls = []
    monkeypatch.setattr("hermes_cli.update_channel.handle_metadata_args", lambda *a, **k: metadata_calls.append(a) or True)
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    monkeypatch.setattr("hermes_cli.config.managed_error", lambda *a, **k: managed_msgs.append(a))
    monkeypatch.setattr("hermes_cli.update_cmd_common._record_stop", lambda *a, **k: stops.append((a, k)))

    for bad_args in (
        SimpleNamespace(check_state_compat=True, set_channel="stable", install_id=False),
        SimpleNamespace(check_state_compat=True, set_channel=None, install_id=True),
    ):
        with pytest.raises(SystemExit) as conflict:
            hermes_main._update_preflight_handled(bad_args)
        assert conflict.value.code == 2
        assert "cannot be combined" in capsys.readouterr().err
    assert metadata_calls == []

    assert hermes_main._update_preflight_handled(SimpleNamespace(check_state_compat=True)) is True
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["compatible"] is True and ok_payload["status"] == "compatible"

    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    _seed_store(
        profile_env.hermes_home,
        markers=("future_only",),
        writer_raw=_stamp(running_release().schema_version + 1, STATE_FEATURES | {"future_only"}),
        epochs=1,
    )
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    with pytest.raises(SystemExit) as blocked:
        hermes_main._update_preflight_handled(SimpleNamespace(check_state_compat=True))
    assert blocked.value.code == compat.STATE_COMPAT_BLOCKED_EXIT == 4
    blocked_payload = json.loads(capsys.readouterr().out)
    assert blocked_payload["compatible"] is False
    assert blocked_payload["profiles"][0]["blocking_features"] == ["future_only"]
    assert stops == [] and managed_msgs == [] and metadata_calls == []
    assert "--check-state-compat" in venv_sync._REPORT_ONLY_UPDATE_FLAGS


def test_local_main_ahead_of_checked_origin_is_verified_before_switch(profile_env, tmp_path, monkeypatch, capsys):
    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo)
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "compatible origin")
    origin = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", origin)
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(repo, "commit", "-am", "local main drops viewer_close")
    _git(repo, "checkout", "--detach", origin)
    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    assert compat.check_state_compat_for_git_ref(["git"], repo, origin).compatible
    assert not compat.check_state_compat_for_git_ref(["git"], repo, "main").compatible

    armed = []
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)
    with monkeypatch.context() as mp:
        stops = []
        mp.setattr(update_cmd, "_record_stop", stops.append)
        with pytest.raises(SystemExit) as stopped:
            update_cmd._prepare_checkout_for_update(
                ["git"], "main", "HEAD", is_fork=False, assume_yes=True, gateway_mode=False,
                gw_input_fn=None, switch_branch=False, expected_sha=origin, _windows_gateway_resume=None,
            )
    assert stopped.value.code == 1
    assert stops == ["incompatible_saved_state"]
    assert armed == []
    assert _git(repo, "rev-parse", "HEAD") == origin
    assert "viewer_close" in capsys.readouterr().out

    # Stash-restore failure/exit still prints the refusal and preserves the compat stop class in finally.
    def _reject_restore(*_a, **_k):
        update_receipt.record_stop_reason("stash_restore_rejected")
        raise SystemExit(1)

    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *a, **k: "stash@{0}")
        mp.setattr(hermes_main, "_restore_stashed_changes", _reject_restore)
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            with pytest.raises(SystemExit) as stash_exit:
                update_cmd._prepare_checkout_for_update(
                    ["git"], "main", "HEAD", is_fork=False, assume_yes=True, gateway_mode=False,
                    gw_input_fn=None, switch_branch=False, expected_sha=origin, _windows_gateway_resume=None,
                )
            rpath = update_receipt.finalize_pending_update_receipt(1, "sys.exit(1)")
    assert stash_exit.value.code == 1 and rpath is not None
    assert json.loads(rpath.read_text(encoding="utf-8"))["stop_class"] == "incompatible_saved_state"
    assert "viewer_close" in capsys.readouterr().out
    assert _git(repo, "rev-parse", "HEAD") == origin

    # If a tracked file changed before refusal cleanup, park the autostash instead of running reset --hard.
    (repo / "tracked.txt").write_text("stashed-version\n", encoding="utf-8")
    _git(repo, "stash", "push", "-m", "pre-switch-compat")
    stash_ref = _git(repo, "rev-parse", "stash@{0}")

    def _stash_then_dirty(*_a, **_k):
        (repo / "tracked.txt").write_text("intervening-edit\n", encoding="utf-8")
        return stash_ref

    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", _stash_then_dirty)
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            with pytest.raises(SystemExit) as dirty_exit:
                update_cmd._prepare_checkout_for_update(
                    ["git"], "main", "HEAD", is_fork=False, assume_yes=True, gateway_mode=False,
                    gw_input_fn=None, switch_branch=False, expected_sha=origin, _windows_gateway_resume=None,
                )
            dirty_rpath = update_receipt.finalize_pending_update_receipt(1, "sys.exit(1)")
    assert dirty_exit.value.code == 1 and dirty_rpath is not None
    assert json.loads(dirty_rpath.read_text(encoding="utf-8"))["stop_class"] == "incompatible_saved_state"
    assert (repo / "tracked.txt").read_text(encoding="utf-8") == "intervening-edit\n"
    assert "pre-switch-compat" in _git(repo, "stash", "list")
    _git(repo, "checkout", "--", "tracked.txt")
    _git(repo, "stash", "drop", "-q")

    # A compatible local main ahead of origin/main is still allowed to switch.
    _git(repo, "checkout", "-q", "main")
    _write_compat_tree(repo)
    _git(repo, "commit", "-am", "restore viewer_close")
    good_local = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", origin)
    monkeypatch.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *a, **k: None)
    update_cmd._prepare_checkout_for_update(
        ["git"], "main", "HEAD", is_fork=False, assume_yes=True, gateway_mode=False,
        gw_input_fn=None, switch_branch=False, expected_sha=origin, _windows_gateway_resume=None,
    )
    assert _git(repo, "rev-parse", "HEAD") == good_local
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_local_landing_refusal_fails_closed_on_ancestry_and_subprocess_errors(tmp_path, monkeypatch, capsys):
    from hermes_cli import update_cmd_git

    local_sha, pinned_sha = "a" * 40, "b" * 40
    git_calls = []
    compat_calls = []
    monkeypatch.setattr(update_cmd_git, "_git_run", lambda *a, **k: git_calls.append((a, k)))
    monkeypatch.setattr(compat, "state_compat_refusal_for_git_ref", lambda *a, **k: compat_calls.append((a, k)))

    for loc, pin in (("", pinned_sha), (local_sha, local_sha)):
        assert update_cmd_git._local_landing_refusal(["git"], tmp_path, loc, pin) == (loc, None)
    assert git_calls == [] and compat_calls == []

    # Compatible distinct local commit is accepted without calling merge-base.
    monkeypatch.setattr(compat, "state_compat_refusal_for_git_ref", lambda *a, **k: None)
    assert update_cmd_git._local_landing_refusal(["git"], tmp_path, local_sha, pinned_sha) == (local_sha, None)
    assert git_calls == []

    # Empty pinned with distinct incompatible local still refuses.
    monkeypatch.setattr(
        compat, "state_compat_refusal_for_git_ref",
        lambda *a, **k: ("incompatible_saved_state", "missing viewer_close"),
    )
    chosen, empty_pin_err = update_cmd_git._local_landing_refusal(["git"], tmp_path, local_sha, "")
    assert chosen == local_sha and empty_pin_err is not None and empty_pin_err.args == ["incompatible_saved_state"]

    # Incompatible local strictly behind pinned (merge-base rc=0) returns (pinned, None) for CAS update-ref.
    monkeypatch.setattr(
        update_cmd_git, "_git_run",
        lambda *a, **k: subprocess.CompletedProcess(a[1], 0, "", ""),
    )
    assert update_cmd_git._local_landing_refusal(["git"], tmp_path, local_sha, pinned_sha) == (pinned_sha, None)

    # Incompatible local NOT behind pinned (rc=1) or unverifiable ancestry (rc=128 / OSError / TimeoutExpired) refuses.
    for ancestry_outcome in (
        subprocess.CompletedProcess(["merge-base"], 1, "", ""),
        subprocess.CompletedProcess(["merge-base"], 128, "", "fatal: bad object\n"),
        OSError("git vanished"),
        subprocess.TimeoutExpired(["git"], 5),
    ):
        def _fake_git(*a, _out=ancestry_outcome, **k):
            if isinstance(_out, BaseException):
                raise _out
            return _out

        monkeypatch.setattr(update_cmd_git, "_git_run", _fake_git)
        chosen, err = update_cmd_git._local_landing_refusal(["git"], tmp_path, local_sha, pinned_sha)
        assert chosen == local_sha and err is not None and err.returncode == 1
        assert err.args == ["incompatible_saved_state"]

    # OSError / SubprocessError from state_compat_refusal_for_git_ref fails closed as state_compat_unverified.
    for exc in (OSError("stat boom"), subprocess.SubprocessError("proc boom")):
        monkeypatch.setattr(compat, "state_compat_refusal_for_git_ref", lambda *a, _e=exc, **k: (_ for _ in ()).throw(_e))
        chosen, res = update_cmd_git._local_landing_refusal(["git"], tmp_path, local_sha, pinned_sha)
        assert chosen == local_sha and res is not None and res.returncode == 1 and res.args == ["state_compat_unverified"]

    # Runtime exception from stash restore still records state_compat_unverified in finally.
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(update_cmd_git, "_git_stdout", lambda *a, **k: "")
    stops = []
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    monkeypatch.setattr(hermes_main, "_restore_stashed_changes", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("restore boom")))
    with pytest.raises(RuntimeError, match="restore boom"):
        update_cmd._exit_after_failed_branch_switch(
            ["git"], "main", subprocess.CompletedProcess(["state_compat_unverified"], 1, "", "cannot verify"),
            "stash@{0}", None, None,
        )
    assert stops == ["state_compat_unverified"]
    assert "cannot verify" in capsys.readouterr().out


def test_in_place_merge_verifies_prospective_merge_tree_before_arming(profile_env, tmp_path, monkeypatch, capsys):
    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo)
    (repo / "note.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "custom")
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(repo, "commit", "-am", "custom drops viewer_close")
    custom_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "note.txt").write_text("origin change\n", encoding="utf-8")
    _git(repo, "commit", "-am", "origin compatible")
    origin_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", origin_sha)
    _git(repo, "checkout", "-q", "custom")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    assert compat.check_state_compat_for_git_ref(["git"], repo, origin_sha).compatible

    armed = []
    stops = []
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    with pytest.raises(SystemExit) as stopped:
        update_cmd._pull_updates(
            ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False, target_ref="origin/main",
            in_place_update=True, expected_sha=origin_sha,
        )
    assert stopped.value.code == 1
    assert stops == ["incompatible_saved_state"]
    assert armed == []
    assert _git(repo, "rev-parse", "HEAD") == custom_sha
    assert "viewer_close" in capsys.readouterr().out

    # Conflict touching session_rules/state_compat.py fails closed as state_compat_unverified before arming.
    _git(repo, "checkout", "-q", "main")
    _write_compat_tree(repo, schema_version=35, features=STATE_FEATURES | {"extra_feat"})
    _git(repo, "commit", "-am", "origin edits state_compat")
    origin_conflict = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", origin_conflict)
    _git(repo, "checkout", "-q", "custom")
    stops.clear()
    with pytest.raises(SystemExit) as conflict_exit:
        update_cmd._pull_updates(
            ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False, target_ref="origin/main",
            in_place_update=True, expected_sha=origin_conflict,
        )
    assert conflict_exit.value.code == 1
    assert stops == ["state_compat_unverified"]
    assert armed == []
    assert _git(repo, "rev-parse", "HEAD") == custom_sha

    # merge-tree error (e.g. rc=128 / unsupported git or corrupt object) also fails closed before arming.
    from hermes_cli import update_cmd_git
    real_git_run = update_cmd_git._git_run

    def _fail_merge_tree(git_cmd, args, cwd=None, **kw):
        if args and args[0] == "merge-tree":
            return subprocess.CompletedProcess(args, 128, "", "fatal: corrupt object\n")
        return real_git_run(git_cmd, args, cwd, **kw)

    stops.clear()
    with monkeypatch.context() as mp:
        mp.setattr(update_cmd_git, "_git_run", _fail_merge_tree)
        with pytest.raises(SystemExit) as err_exit:
            update_cmd._pull_updates(
                ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
                discard_local_changes=False, keep_stash=False, target_ref="origin/main",
                in_place_update=True, expected_sha=origin_conflict,
            )
    assert err_exit.value.code == 1
    assert stops == ["state_compat_unverified"]
    assert armed == []


def test_in_place_merge_refuses_configured_merge_options_before_merge(profile_env, tmp_path, monkeypatch, capsys):
    from hermes_cli import update_cmd_git

    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    (repo / "note.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base without viewer_close")
    base_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "custom")
    (repo / "custom.txt").write_text("local\n", encoding="utf-8")
    _git(repo, "add", "custom.txt")
    _git(repo, "commit", "-m", "custom diverges without viewer_close")
    custom_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _write_compat_tree(repo)
    _git(repo, "commit", "-am", "origin adds viewer_close")
    origin_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", origin_sha)
    _git(repo, "checkout", "-q", "custom")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    assert compat.check_state_compat_for_git_ref(["git"], repo, origin_sha).compatible

    armed, stops, merge_calls = [], [], []
    real_cmd_git_run = update_cmd._git_run
    real_git_run = update_cmd_git._git_run

    def _spy_cmd_git_run(git_cmd, args, cwd=None, **kw):
        if args and args[0] == "merge":
            merge_calls.append(list(args))
            return subprocess.CompletedProcess(args, 1, "", "blocked by test")
        return real_cmd_git_run(git_cmd, args, cwd=cwd, **kw)

    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    monkeypatch.setattr(update_cmd, "_git_run", _spy_cmd_git_run)

    def _run_pull():
        armed.clear()
        stops.clear()
        merge_calls.clear()
        capsys.readouterr()
        with pytest.raises(SystemExit) as exc:
            update_cmd._pull_updates(
                ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
                discard_local_changes=False, keep_stash=False, target_ref="origin/main",
                in_place_update=True, expected_sha=origin_sha,
            )
        return exc.value.code, capsys.readouterr().out

    # Diverged custom branch with branch.<name>.mergeOptions="-s ours" (incl. blank first entry).
    _git(repo, "config", "branch.custom.mergeOptions", "")
    _git(repo, "config", "--add", "branch.custom.mergeOptions", "-s ours")
    code, out = _run_pull()
    assert code == 1 and stops == ["state_compat_unverified"] and armed == [] and merge_calls == []
    assert "branch.custom.mergeOptions" in out and _git(repo, "rev-parse", "HEAD") == custom_sha

    # Strictly-behind custom branch also refuses before the fast-forward early return (-s ours bypasses --ff-only).
    _git(repo, "checkout", "-q", "-b", "behind", base_sha)
    _git(repo, "config", "branch.behind.mergeOptions", "-s ours")
    code, out = _run_pull()
    assert code == 1 and stops == ["state_compat_unverified"] and armed == [] and merge_calls == []
    assert "branch.behind.mergeOptions" in out and _git(repo, "rev-parse", "HEAD") == base_sha
    _git(repo, "checkout", "-q", "custom")

    # pull.twohead strategy override also refuses before arming or merging.
    _git(repo, "config", "--unset-all", "branch.custom.mergeOptions")
    _git(repo, "config", "pull.twohead", "ours")
    code, out = _run_pull()
    assert code == 1 and stops == ["state_compat_unverified"] and armed == [] and merge_calls == []
    assert "pull.twohead" in out and _git(repo, "rev-parse", "HEAD") == custom_sha
    _git(repo, "config", "--unset-all", "pull.twohead")

    # Empty/whitespace mergeOptions is treated as unset and proceeds to arming on the compatible merge tree.
    _git(repo, "config", "branch.custom.mergeOptions", "   ")
    with monkeypatch.context() as mp:
        mp.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or "stop-after-preflight")
        code, _ = _run_pull()
    assert code == 1 and stops == ["commit_point_refused"] and len(armed) == 1 and merge_calls == []
    _git(repo, "config", "--unset-all", "branch.custom.mergeOptions")

    # git config exit codes outside (0, 1) and SubprocessError/OSError fail closed.
    for failure in (
        subprocess.CompletedProcess(["config"], 128, "", "fatal: bad config line 1\n"),
        OSError("git vanished"),
        subprocess.TimeoutExpired(["git", "config"], 5),
    ):
        def _fail_cfg(git_cmd, args, cwd=None, _failure=failure, **kw):
            if args and args[0] == "config":
                if isinstance(_failure, BaseException):
                    raise _failure
                return _failure
            return real_git_run(git_cmd, args, cwd, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(update_cmd_git, "_git_run", _fail_cfg)
            code, _ = _run_pull()
        assert code == 1 and stops == ["state_compat_unverified"] and armed == [] and merge_calls == []


@pytest.mark.parametrize(("key", "value"), [("branch.main.mergeOptions", "-s ours"), ("pull.twohead", "ours")])
def test_same_branch_merge_checks_strategy_before_arming(profile_env, tmp_path, monkeypatch, key, value):
    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "old main")
    old = _git(repo, "rev-parse", "HEAD")
    _write_compat_tree(repo)
    _git(repo, "commit", "-am", "support viewer_close")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", target)
    _git(repo, "reset", "--hard", old)
    _git(repo, "config", key, value)
    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    assert compat.check_state_compat_for_git_ref(["git"], repo, target).compatible
    armed, stops = [], []
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)
    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)

    def pull():
        update_cmd._pull_updates(
            ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False, expected_sha=target,
        )

    with pytest.raises(SystemExit) as stopped:
        pull()
    assert stopped.value.code == 1 and not armed and stops == ["state_compat_unverified"]
    assert _git(repo, "rev-parse", "HEAD") == old

    # Tree-neutral fast-forward mode flags in branch.<name>.mergeOptions stay allowed; pull.twohead still rejects them.
    _git(repo, "config", "--unset-all", key)
    if key == "pull.twohead":
        _git(repo, "config", "pull.twohead", "--ff-only")
        stops.clear()
        with pytest.raises(SystemExit) as bad_twohead:
            pull()
        assert bad_twohead.value.code == 1 and not armed and stops == ["state_compat_unverified"]
        _git(repo, "config", "--unset-all", "pull.twohead")
    else:
        _git(repo, "config", key, "--ff-only")
    pull()
    assert _git(repo, "rev-parse", "HEAD") == target


def test_merge_config_checked_on_branch_switch_detached_and_fork_sync(profile_env, tmp_path, monkeypatch):
    from hermes_cli.update_cmd_git import UpstreamTargetBroken, _sync_with_upstream_if_needed

    origin = _init_repo(tmp_path / "origin")
    _write_compat_tree(origin)
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "base")
    upstream = tmp_path / "upstream"
    _git(tmp_path, "clone", str(origin), str(upstream))
    _git(upstream, "config", "user.email", "t@example.invalid")
    _git(upstream, "config", "user.name", "T")
    _git(upstream, "config", "commit.gpgsign", "false")
    (upstream / "note.txt").write_text("up\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "upstream compatible")

    repo = tmp_path / "repo"
    _git(tmp_path, "clone", str(origin), str(repo))
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "T")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "remote", "add", "upstream", str(upstream))
    base = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    monkeypatch.setattr(update_cmd_commit, "target_syntax_error", lambda *a, **k: None)

    armed = []
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)

    # Branch switch refuses before CP0 when target branch has unverifiable mergeOptions.
    _git(repo, "checkout", "-q", "-b", "feature")
    _git(repo, "config", "branch.main.mergeOptions", "-s ours")
    res = update_cmd._switch_branch_at_commit_point(["git"], "main", base, pre=base, stash=None)
    assert res.returncode == 1 and res.args == ["state_compat_unverified"]
    assert not armed and _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "feature"
    _git(repo, "config", "--unset-all", "branch.main.mergeOptions")

    # Missing target branch preserves the normal missing-branch outcome even when pull.twohead is set.
    _git(repo, "config", "pull.twohead", "ours")
    missing = update_cmd._switch_branch_at_commit_point(["git"], "no-such-branch", "origin/no-such-branch", pre=base, stash=None)
    assert missing.returncode != 0 and missing.args != ["state_compat_unverified"]

    # Detached HEAD branch merge checks pull.twohead (without querying branch..mergeOptions) and refuses before arming.
    from hermes_cli import update_cmd_git
    _git(repo, "checkout", "-q", "--detach", base)
    stops, cfg_args = [], []
    real_git_run = update_cmd_git._git_run

    def _spy_cfg(gc, args, cwd=None, **kw):
        if args and args[0] == "config":
            cfg_args.append(list(args))
        return real_git_run(gc, args, cwd, **kw)

    monkeypatch.setattr(update_cmd, "_record_stop", stops.append)
    with monkeypatch.context() as mp:
        mp.setattr(update_cmd_git, "_git_run", _spy_cfg)
        with pytest.raises(SystemExit) as detached_exit:
            update_cmd._pull_updates(
                ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
                discard_local_changes=False, keep_stash=False, expected_sha=base,
            )
    assert detached_exit.value.code == 1 and stops == ["state_compat_unverified"] and not armed
    assert all("branch..mergeOptions" not in a for a in cfg_args)

    # Fork upstream sync refuses before arming when pull.twohead is set (and when current branch cannot be read).
    _git(repo, "checkout", "-q", "main")
    with pytest.raises(UpstreamTargetBroken) as up_exc:
        _sync_with_upstream_if_needed(["git"], repo, assume_yes=True)
    assert up_exc.value.stop_class == "state_compat_unverified" and not armed
    assert _git(repo, "rev-parse", "HEAD") == base

    _git(repo, "config", "--unset-all", "pull.twohead")
    real_git_stdout = update_cmd_git._git_stdout
    with monkeypatch.context() as mp:
        mp.setattr(update_cmd_git, "_git_stdout", lambda gc, args, cwd, **kw: None if args[:2] == ["branch", "--show-current"] else real_git_stdout(gc, args, cwd, **kw))
        with pytest.raises(UpstreamTargetBroken) as branch_err:
            _sync_with_upstream_if_needed(["git"], repo, assume_yes=True)
    assert branch_err.value.stop_class == "state_compat_unverified" and not armed


def test_switch_skips_behind_incompatible_local_and_refuses_diverged_incompatible(profile_env, tmp_path, monkeypatch):
    origin = _init_repo(tmp_path / "origin")
    _write_compat_tree(origin, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "v1 old without viewer_close")
    v1 = _git(origin, "rev-parse", "HEAD")
    _write_compat_tree(origin)
    _git(origin, "commit", "-am", "v2 compatible")
    v2 = _git(origin, "rev-parse", "HEAD")
    (origin / "note.txt").write_text("v3\n", encoding="utf-8")
    _git(origin, "add", "note.txt")
    _git(origin, "commit", "-m", "v3 compatible")
    v3 = _git(origin, "rev-parse", "HEAD")

    repo = tmp_path / "repo"
    _git(tmp_path, "clone", str(origin), str(repo))
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "T")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "checkout", "-q", "--detach", v2)
    _git(repo, "branch", "-f", "main", v1)
    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)

    # 1) Behind, incompatible local main: CP0 must never arm or check out v1; it jumps straight to v3
    #    and preserves branch.main tracking config.
    armed_targets = []
    real_arm = update_cmd._commit.arm_commit_point
    monkeypatch.setattr(
        update_cmd._commit, "arm_commit_point",
        lambda gc, r, tgt, **kw: armed_targets.append(tgt) or real_arm(gc, r, tgt, **kw),
    )
    res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 0 and armed_targets == [v3]
    assert _git(repo, "rev-parse", "HEAD") == v3 and _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert _git(repo, "config", "branch.main.remote") == "origin"
    assert _git(repo, "config", "branch.main.merge") == "refs/heads/main"

    # 2) Diverged, incompatible local main: CP0 refuses before arming so neither v1-derived commit is
    #    checked out nor its local commit overwritten.
    _git(repo, "checkout", "-q", "-B", "main", v1)
    (repo / "local.txt").write_text("keep me\n", encoding="utf-8")
    _git(repo, "add", "local.txt")
    _git(repo, "commit", "-m", "diverged incompatible")
    diverged = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", v2)
    armed_targets.clear()
    div_res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert div_res.returncode == 1 and div_res.args == ["incompatible_saved_state"]
    assert armed_targets == [] and _git(repo, "rev-parse", "HEAD") == v2
    assert _git(repo, "rev-parse", "refs/heads/main") == diverged

    # 3) Behind local main that returns state_compat_unverified still refuses before arming (never skipped).
    _git(repo, "branch", "-f", "main", v1)
    with monkeypatch.context() as mp:
        mp.setattr(compat, "state_compat_refusal_for_git_ref", lambda *_a, **_k: ("state_compat_unverified", "unreadable"))
        unv_res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert unv_res.returncode == 1 and unv_res.args == ["state_compat_unverified"]
    assert armed_targets == [] and _git(repo, "rev-parse", "HEAD") == v2


def test_switch_behind_incompatible_branch_uses_cas_and_recovers(profile_env, tmp_path, monkeypatch):
    from hermes_cli._early_recovery import interrupted_pull_marker

    origin = _init_repo(tmp_path / "origin")
    _write_compat_tree(origin, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "v1 incompatible")
    v1 = _git(origin, "rev-parse", "HEAD")
    _write_compat_tree(origin)
    _git(origin, "commit", "-am", "v2 compatible")
    v2 = _git(origin, "rev-parse", "HEAD")
    (origin / "note.txt").write_text("v3\n", encoding="utf-8")
    _git(origin, "add", "note.txt")
    _git(origin, "commit", "-m", "v3 compatible")
    v3 = _git(origin, "rev-parse", "HEAD")

    repo = tmp_path / "repo"
    _git(tmp_path, "clone", str(origin), str(repo))
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "T")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "checkout", "-q", "-b", "tmp-concurrent", v2)
    (repo / "keep.txt").write_text("concurrent commit\n", encoding="utf-8")
    _git(repo, "add", "keep.txt")
    _git(repo, "commit", "-m", "concurrent")
    concurrent = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", v2)
    _git(repo, "branch", "-D", "tmp-concurrent")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: False)
    monkeypatch.setattr(update_cmd_commit, "_armed_snapshot", None)
    monkeypatch.setattr(update_cmd_commit, "_armed_bytes", {})
    monkeypatch.setattr(update_cmd_commit, "_run_start", None)
    monkeypatch.setattr(update_cmd_commit, "_obligation_root", None)
    monkeypatch.setattr(update_cmd_commit, "_owner", "")
    marker = interrupted_pull_marker(repo)
    pending = venv_sync.completion_pending_path(repo)

    def _reset_repo() -> None:
        if marker.is_dir():
            marker.rmdir()
        marker.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
        _git(repo, "checkout", "-q", "--detach", v2)
        _git(repo, "branch", "-f", "main", v1)
        update_cmd_commit.begin_update_attempt()
        update_cmd_commit.record_run_start(["git"], repo)

    # 1) Concurrent advance between verification/arm and checkout: CAS refuses with _REF_MOVED
    #    without wiping the concurrent commit or running checkout, and disarms marker/obligations.
    _reset_repo()
    real_arm = update_cmd_commit.arm_commit_point
    real_git_run = update_cmd._git_run
    seen_args: list[list[str]] = []
    with monkeypatch.context() as mp:
        def _arm_then_advance(gc, r, tgt, **kw):
            out = real_arm(gc, r, tgt, **kw)
            _git(repo, "update-ref", "refs/heads/main", concurrent)
            return out
        mp.setattr(update_cmd_commit, "arm_commit_point", _arm_then_advance)
        mp.setattr(update_cmd, "_git_run", lambda gc, a, *r, **k: seen_args.append(list(a)) or real_git_run(gc, a, *r, **k))
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
    assert _git(repo, "rev-parse", "refs/heads/main") == concurrent
    assert _git(repo, "rev-parse", "HEAD") == v2
    assert not marker.exists() and not pending.exists()
    assert not any(a[:1] == ["checkout"] for a in seen_args)

    # 2) Concurrent advance right after verification (before arm_commit_point) also refuses safely.
    _reset_repo()
    real_refusal = update_cmd._local_landing_refusal
    with monkeypatch.context() as mp:
        def _verify_then_advance(*a, **k):
            out = real_refusal(*a, **k)
            _git(repo, "update-ref", "refs/heads/main", concurrent)
            return out
        mp.setattr(update_cmd, "_local_landing_refusal", _verify_then_advance)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
    assert _git(repo, "rev-parse", "refs/heads/main") == concurrent
    assert _git(repo, "rev-parse", "HEAD") == v2
    assert not marker.exists() and not pending.exists()

    # 3) Concurrent deletion between verification and update-ref refuses without recreating main.
    _reset_repo()
    with monkeypatch.context() as mp:
        def _arm_then_delete(gc, r, tgt, **kw):
            out = real_arm(gc, r, tgt, **kw)
            _git(repo, "branch", "-D", "main")
            return out
        mp.setattr(update_cmd_commit, "arm_commit_point", _arm_then_delete)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
    assert subprocess.run(
        ["git", "rev-parse", "-q", "--verify", "refs/heads/main"], cwd=repo, capture_output=True, check=False
    ).returncode != 0
    assert not marker.exists() and not pending.exists()

    # 4) arm_commit_point refusal never mutates refs/heads/main.
    _reset_repo()
    marker.mkdir()
    res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._ARM_REFUSED
    assert _git(repo, "rev-parse", "refs/heads/main") == v1
    assert _git(repo, "rev-parse", "HEAD") == v2

    # 5) Failed checkout --no-guess after CAS update-ref CAS-reverts main to v1 and never runs checkout -B.
    _reset_repo()
    seen_args.clear()
    with monkeypatch.context() as mp:
        def _fail_checkout(gc, a, *r, **k):
            seen_args.append(list(a))
            if a[:2] == ["checkout", "--no-guess"]:
                assert _git(repo, "rev-parse", "refs/heads/main") == v3
                return subprocess.CompletedProcess(a, 1, "", "error: untracked file would be overwritten")
            return real_git_run(gc, a, *r, **k)
        mp.setattr(update_cmd, "_git_run", _fail_checkout)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1
    assert _git(repo, "rev-parse", "refs/heads/main") == v1
    assert _git(repo, "rev-parse", "HEAD") == v2
    assert not marker.exists() and not pending.exists()
    assert not any(a[:2] == ["checkout", "-B"] for a in seen_args)

    # 6) Failed checkout --no-guess when main concurrently moved to concurrent keeps concurrent intact.
    _reset_repo()
    seen_args.clear()
    with monkeypatch.context() as mp:
        def _move_and_fail_checkout(gc, a, *r, **k):
            seen_args.append(list(a))
            if a[:2] == ["checkout", "--no-guess"]:
                _git(repo, "update-ref", "refs/heads/main", concurrent)
                return subprocess.CompletedProcess(a, 1, "", "error: checkout failed")
            return real_git_run(gc, a, *r, **k)
        mp.setattr(update_cmd, "_git_run", _move_and_fail_checkout)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1
    assert _git(repo, "rev-parse", "refs/heads/main") == concurrent
    assert not any(a[:2] == ["checkout", "-B"] for a in seen_args)

    # 7) Concurrent advance between update-ref and checkout --no-guess keeps concurrent and returns _REF_MOVED.
    _reset_repo()
    with monkeypatch.context() as mp:
        def _advance_after_update_ref(gc, a, *r, **k):
            out = real_git_run(gc, a, *r, **k)
            if a[:1] == ["update-ref"] and out.returncode == 0:
                _git(repo, "update-ref", "refs/heads/main", concurrent)
            return out
        mp.setattr(update_cmd, "_git_run", _advance_after_update_ref)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
    assert _git(repo, "rev-parse", "refs/heads/main") == concurrent
    assert not marker.exists()

    # 8) Branch concurrently checked out as HEAD before update-ref refuses without moving refs/heads/main.
    _reset_repo()
    with monkeypatch.context() as mp:
        def _arm_then_attach_main(gc, r, tgt, **kw):
            out = real_arm(gc, r, tgt, **kw)
            _git(repo, "checkout", "-q", "main")
            return out
        mp.setattr(update_cmd_commit, "arm_commit_point", _arm_then_attach_main)
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
    assert _git(repo, "rev-parse", "refs/heads/main") == v1
    assert not marker.exists()

    # 9) OSError from update-ref propagates while cleanly disarming marker and obligations.
    _reset_repo()
    with monkeypatch.context() as mp:
        def _boom_update_ref(gc, a, *r, **k):
            if a[:1] == ["update-ref"]:
                raise OSError("custody refused")
            return real_git_run(gc, a, *r, **k)
        mp.setattr(update_cmd, "_git_run", _boom_update_ref)
        with pytest.raises(OSError, match="custody refused"):
            update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert _git(repo, "rev-parse", "refs/heads/main") == v1
    assert _git(repo, "rev-parse", "HEAD") == v2
    assert not marker.exists() and not pending.exists()

    # 10) OSError from checkout --no-guess after CAS update-ref CAS-reverts main to v1 and disarms.
    _reset_repo()
    with monkeypatch.context() as mp:
        def _boom_checkout(gc, a, *r, **k):
            if a[:2] == ["checkout", "--no-guess"]:
                assert _git(repo, "rev-parse", "refs/heads/main") == v3
                raise OSError("checkout boom")
            return real_git_run(gc, a, *r, **k)
        mp.setattr(update_cmd, "_git_run", _boom_checkout)
        with pytest.raises(OSError, match="checkout boom"):
            update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert _git(repo, "rev-parse", "refs/heads/main") == v1
    assert _git(repo, "rev-parse", "HEAD") == v2
    assert not marker.exists() and not pending.exists()

    # 11) Linked worktree holding main (plain, locked, prunable) refuses without update-ref or checkout.
    wt_main = tmp_path / "wt-main"
    _reset_repo()
    _git(repo, "worktree", "add", "-q", str(wt_main), "main")
    for mode in ("plain", "locked", "prunable"):
        if mode == "locked":
            _git(repo, "worktree", "lock", str(wt_main))
        elif mode == "prunable":
            _git(repo, "worktree", "unlock", str(wt_main))
            shutil.rmtree(wt_main)
        seen_args.clear()
        with monkeypatch.context() as mp:
            mp.setattr(update_cmd, "_git_run", lambda gc, a, *r, **k: seen_args.append(list(a)) or real_git_run(gc, a, *r, **k))
            res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
        assert res.returncode == 1 and res.args is update_cmd._REF_MOVED, mode
        assert _git(repo, "rev-parse", "refs/heads/main") == v1 and _git(repo, "rev-parse", "HEAD") == v2
        assert not marker.exists() and not pending.exists()
        assert not any(a[:1] in (["update-ref"], ["checkout"]) for a in seen_args), (mode, seen_args)
        assert mode == "prunable" or _git(wt_main, "rev-parse", "HEAD") == v1
    _git(repo, "worktree", "prune")

    # 12) worktree list rc!=0 / OSError / SubprocessError fails closed with _REF_MOVED and disarms.
    for wt_out in (
        subprocess.CompletedProcess(["worktree"], 128, "", "fatal: broken\n"),
        OSError("worktree boom"), subprocess.TimeoutExpired(["git"], 5),
    ):
        _reset_repo()
        seen_args.clear()
        def _bad_wt(gc, a, *r, _out=wt_out, **k):
            seen_args.append(list(a))
            if a[:2] != ["worktree", "list"]:
                return real_git_run(gc, a, *r, **k)
            if isinstance(_out, BaseException):
                raise _out
            return _out
        with monkeypatch.context() as mp:
            mp.setattr(update_cmd, "_git_run", _bad_wt)
            res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
        assert res.returncode == 1 and res.args is update_cmd._REF_MOVED
        assert _git(repo, "rev-parse", "refs/heads/main") == v1 and not marker.exists() and not pending.exists()
        assert not any(a[:1] in (["update-ref"], ["checkout"]) for a in seen_args)

    # 13) Exact NUL-line match: main-2, detached, and lock reason with newline branch text do not block.
    wt_sib, wt_det = tmp_path / "wt-sib", tmp_path / "wt-det"
    _reset_repo()
    _git(repo, "worktree", "add", "-q", "-b", "main-2", str(wt_sib), v2)
    _git(repo, "worktree", "add", "-q", "--detach", str(wt_det), v2)
    _git(repo, "worktree", "lock", "--reason", "hold\nbranch refs/heads/main", str(wt_det))
    res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 0 and _git(repo, "rev-parse", "HEAD") == v3

    # 14) Failed checkout after CAS advance skips rollback when main is now checked out in a worktree.
    wt_race = tmp_path / "wt-race"
    _reset_repo()
    with monkeypatch.context() as mp:
        mp.setattr(
            update_cmd, "_git_run",
            lambda gc, a, *r, **k: (
                _git(repo, "worktree", "add", "-q", str(wt_race), "main"),
                subprocess.CompletedProcess(a, 1, "", "fatal: already used"),
            )[1] if a[:2] == ["checkout", "--no-guess"] else real_git_run(gc, a, *r, **k),
        )
        res = update_cmd._switch_branch_at_commit_point(["git"], "main", v3, pre=v2, stash=None)
    assert res.returncode == 1 and _git(repo, "rev-parse", "refs/heads/main") == v3 == _git(wt_race, "rev-parse", "HEAD")


@pytest.mark.parametrize("argv", [
    ["update", "--check-state-compat"],
    ["update", "--check-state"],
    ["update", "--check-"],
    ["-p", "work", "update", "--check-state-compat"],
    ["update", "--branch", "main", "--check-state-compat"],
])
@pytest.mark.parametrize(("current", "has_pending"), [(True, True), (False, False), (False, True)])
def test_check_state_compat_skips_launch_completion_and_lazy_sync(tmp_path, monkeypatch, argv, current, has_pending):
    import pm

    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='example'\n", encoding="utf-8")
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.delenv("HERMES_SUPERVISED_CHILD", raising=False)
    monkeypatch.delenv("HERMES_S6_SUPERVISED_CHILD", raising=False)
    pending = venv_sync.arm_completion(root) if has_pending else venv_sync.completion_pending_path(root)

    monkeypatch.setattr(venv_sync, "_launch_venv_is_current", lambda _r: pytest.fail("probed venv currency"))
    monkeypatch.setattr(venv_sync, "_finish_source_update", lambda *a, **k: pytest.fail("ran _finish_source_update"))
    monkeypatch.setattr(pm, "venv_is_current", lambda **_kw: current)
    monkeypatch.setattr(pm, "sync_venv", lambda *a, **k: pytest.fail("ran sync_venv"))

    assert venv_sync.prepare_launch(root, argv) is None
    assert pending.is_file() is has_pending


def test_check_state_compat_escape_is_narrow_and_skips_adoption(tmp_path, monkeypatch):
    from hermes_cli import post_update

    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='example'\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)

    adopted, probed = [], []
    monkeypatch.setattr(post_update, "step_adopt_blessed_checkout", lambda r: adopted.append(r))
    monkeypatch.setattr(venv_sync, "_launch_venv_is_current", lambda r: probed.append(r) or True)
    monkeypatch.setattr(venv_sync, "_finish_source_update", lambda *a, **k: None)

    assert venv_sync.prepare_launch(root, ["update", "--check-state-compat"]) is None
    assert venv_sync.prepare_launch(root, ["update", "--check-state"]) is None
    assert adopted == [] and probed == []

    # `--check`, ambiguous `--chec`, tokens after `--`, `=` forms, and other subcommands still enter prepare_launch.
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")
    monkeypatch.setattr("hermes_cli._launchers.resolve_store_python", lambda *_a, **_k: Path(sys.executable))
    for non_probe in (
        ["update", "--check"],
        ["update", "--chec"],
        ["update", "--", "--check-state-compat"],
        ["update", "--", "--check-state"],
        ["update", "--check-state-compat=1"],
        ["chat", "--check-state-compat"],
    ):
        probed.clear()
        venv_sync.prepare_launch(root, non_probe)
        assert len(probed) == 1, non_probe


def test_no_move_update_refuses_incompatible_local_head_before_completion(profile_env, tmp_path, monkeypatch, capsys):
    repo = _init_repo(tmp_path / "repo")
    _write_compat_tree(repo)
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "compatible origin")
    origin_sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", origin_sha)
    _write_compat_tree(repo, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(repo, "commit", "-am", "local main drops viewer_close")
    local_bad = _git(repo, "rev-parse", "HEAD")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    assert compat.check_state_compat_for_git_ref(["git"], repo, origin_sha).compatible
    assert not compat.check_state_compat_for_git_ref(["git"], repo, local_bad).compatible

    token = {"resume_needed": True}
    claimed, completed, resumed, checked_refs = [], [], [], []
    real_refusal = compat.state_compat_refusal_for_git_ref
    monkeypatch.setattr(
        compat, "state_compat_refusal_for_git_ref",
        lambda gc, r, ref, **k: (checked_refs.append(ref), real_refusal(gc, r, ref, **k))[1],
    )
    monkeypatch.setattr(update_cmd, "_begin_update_receipt_and_plan", lambda _a: None)
    monkeypatch.setattr(hermes_main, "_run_pre_update_backup", lambda _a: None)
    monkeypatch.setattr(update_cmd, "_record_pre_update_backup_outcome", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_record_snapshot_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_pause_gateways_for_update", lambda _o: token)
    monkeypatch.setattr(hermes_main, "_resume_windows_gateways_after_update", lambda _t: None)
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda tok, req: resumed.append((tok, req)))
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_k: (False, ["git"], False))
    monkeypatch.setattr(hermes_main, "_resolve_update_branch", lambda _a: "main")
    monkeypatch.setattr(update_cmd._check, "select_apply_target", lambda *_a, **_k: ("origin/main", None, False, None))
    monkeypatch.setattr(update_cmd._check, "report_pack_tidy", lambda _r: None)
    monkeypatch.setattr(update_cmd._check, "clear_git_debris", lambda _r: None)
    monkeypatch.setattr(update_cmd._check, "fetch_release_tag", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_heal_stale_shallow_checkout", lambda *_a, **_k: None)
    monkeypatch.setattr(hermes_main, "_warn_orphaned_update_autostashes", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd._commit, "preflight_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(update_downgrade_guard, "downgrade_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd._commit, "claim_no_move_commit_or_refuse", lambda: claimed.append(1) or None)
    monkeypatch.setattr(update_cmd, "_complete_source_update", completed.append)
    monkeypatch.setattr("hermes_cli.gitlock.fetch_with_partial_clone_recovery", lambda *_a, **_k: subprocess.CompletedProcess([], 0))

    def _run_impl():
        claimed.clear()
        completed.clear()
        resumed.clear()
        checked_refs.clear()
        capsys.readouterr()
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            code = 0
            try:
                update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=False)
            except SystemExit as exc:
                code = exc.code
            rpath = update_receipt.finalize_pending_update_receipt(code, f"exit {code}")
        return code, json.loads(rpath.read_text(encoding="utf-8")) if rpath else {}, capsys.readouterr().out

    # Locally-ahead incompatible main refuses before no-move completion, resumes gateways, and preserves dirty autostash.
    (repo / "tracked.txt").write_text("stashed\n", encoding="utf-8")
    _git(repo, "stash", "push", "-m", "no-move-stash")
    stash_ref = _git(repo, "rev-parse", "stash@{0}")

    def _stash_then_dirty(*_a, **_k):
        (repo / "tracked.txt").write_text("intervening\n", encoding="utf-8")
        return stash_ref

    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", _stash_then_dirty)
        code, receipt, out = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert not claimed and not completed and resumed == [(token, None)]
    assert "viewer_close" in out and _git(repo, "rev-parse", "HEAD") == local_bad
    assert (repo / "tracked.txt").read_text(encoding="utf-8") == "intervening\n"
    _git(repo, "checkout", "--", "tracked.txt")
    _git(repo, "stash", "drop", "-q")

    # Stash-restore exit still preserves incompatible_saved_state in finally and resumes gateways.
    def _reject_restore(*_a, **_k):
        update_receipt.record_stop_reason("stash_restore_rejected")
        raise SystemExit(1)

    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: "stash@{0}")
        mp.setattr(hermes_main, "_restore_stashed_changes", _reject_restore)
        code, receipt, _ = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert not claimed and not completed and resumed == [(token, None)]

    # Custom branch updated in place and ahead of origin/main is also checked before no-move completion.
    _git(repo, "checkout", "-q", "-b", "custom", local_bad)
    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: None)
        mp.setattr(update_cmd, "_apply_parked_branch_guard", lambda *_a, **_k: (False, True, "unmerged:1"))
        code, receipt, _ = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert not claimed and not completed

    # Compatible locally-ahead main passes through to completion with local_good.
    _git(repo, "checkout", "-q", "main")
    _write_compat_tree(repo)
    _git(repo, "commit", "-am", "restore viewer_close")
    local_good = _git(repo, "rev-parse", "HEAD")
    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: None)
        code, _, _ = _run_impl()
    assert code == 0 and len(claimed) == 1 and len(completed) == 1
    assert completed[0]["expected_sha"] == local_good
    assert checked_refs == [origin_sha, local_good]

    # When HEAD == checked_sha (origin/main), compatibility is not re-evaluated a second time.
    _git(repo, "reset", "--hard", origin_sha)
    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: None)
        code, _, _ = _run_impl()
    assert code == 0 and checked_refs == [origin_sha]

    # Unreadable HEAD or compat-check OSError/SubprocessError fails closed as state_compat_unverified.
    from hermes_cli import update_cmd_git
    _git(repo, "reset", "--hard", local_good)
    real_stdout = update_cmd_git._git_stdout
    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: None)
        mp.setattr(update_cmd_git, "_git_stdout", lambda gc, args, cwd, **kw: None if args[:3] == ["rev-parse", "-q", "--verify"] and args[3:] == ["HEAD^{commit}"] else real_stdout(gc, args, cwd, **kw))
        code, receipt, _ = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "state_compat_unverified" and not claimed and not completed

    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: None)
        mp.setattr(compat, "state_compat_refusal_for_git_ref", lambda gc, r, ref, **k: (_ for _ in ()).throw(OSError("boom")) if ref == local_good else real_refusal(gc, r, ref, **k))
        code, receipt, _ = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "state_compat_unverified" and not claimed and not completed

    # Clean tracked tree autostash is restored on no-move compat refusal.
    _git(repo, "reset", "--hard", local_bad)
    (repo / "tracked.txt").write_text("clean-stash\n", encoding="utf-8")
    _git(repo, "stash", "push", "-m", "clean-no-move")
    clean_ref = _git(repo, "rev-parse", "stash@{0}")
    with monkeypatch.context() as mp:
        mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: clean_ref)
        code, receipt, _ = _run_impl()
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert (repo / "tracked.txt").read_text(encoding="utf-8") == "clean-stash\n"
    assert _git(repo, "stash", "list") == ""


def test_branch_update_pins_checked_commit_against_concurrent_ref_move(profile_env, tmp_path, monkeypatch):
    origin = _init_repo(tmp_path / "origin")
    _write_compat_tree(origin, schema_version=35, features=STATE_FEATURES)
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "v1")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", str(origin), str(clone))
    base_sha = _git(clone, "rev-parse", "HEAD")

    (origin / "note.txt").write_text("v2\n", encoding="utf-8")
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "v2 compatible")
    v2_sha = _git(origin, "rev-parse", "HEAD")
    _git(clone, "fetch", "origin", "main")

    _write_compat_tree(origin, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "v3 incompatible")
    v3_sha = _git(origin, "rev-parse", "HEAD")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", clone)
    monkeypatch.setattr(update_cmd._commit, "preflight_refusal", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.update_downgrade_guard.downgrade_refusal", lambda *a, **k: None)

    checked_sha = update_cmd._refuse_before_commit_point(["git"], "origin/main", None)
    assert checked_sha == v2_sha

    _git(clone, "fetch", "origin", "main")
    assert _git(clone, "rev-parse", "origin/main") == v3_sha

    armed = []
    stops = []
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)
    monkeypatch.setattr(update_cmd, "_record_stop", lambda reason, **k: stops.append(reason))
    with pytest.raises(SystemExit) as stopped:
        update_cmd._pull_updates(
            ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False, target_ref="origin/main",
            expected_sha=checked_sha,
        )
    assert stopped.value.code == 1
    assert stops == ["head_moved"]
    assert armed == []
    assert _git(clone, "rev-parse", "HEAD") == base_sha

    # _switch_branch_at_commit_point also refuses before checkout when origin/<branch> moved,
    # both when a local branch already exists and when no local branch exists.
    _git(clone, "checkout", "-q", "-b", "feature", base_sha)
    res_existing = update_cmd._switch_branch_at_commit_point(["git"], "main", checked_sha, pre=base_sha, stash=None)
    assert res_existing.args is update_cmd._REF_MOVED
    assert _git(clone, "rev-parse", "--abbrev-ref", "HEAD") == "feature"
    assert _git(clone, "rev-parse", "HEAD") == base_sha

    _git(clone, "checkout", "-q", "--detach", base_sha)
    _git(clone, "branch", "-D", "main")
    res_missing = update_cmd._switch_branch_at_commit_point(["git"], "main", checked_sha, pre=base_sha, stash=None)
    assert res_missing.args is update_cmd._REF_MOVED
    assert _git(clone, "rev-parse", "HEAD") == base_sha


def test_fork_upstream_sync_blocks_incompatible_commit_and_propagates_stop_class(
    profile_env, tmp_path, monkeypatch, capsys
):
    from hermes_cli.update_cmd_git import UpstreamTargetBroken, _sync_with_upstream_if_needed

    origin = _init_repo(tmp_path / "origin")
    _write_compat_tree(origin, schema_version=35, features=STATE_FEATURES)
    (origin / "tracked.txt").write_text("original\n", encoding="utf-8")
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "base")
    upstream = tmp_path / "upstream"
    _git(tmp_path, "clone", str(origin), str(upstream))
    _git(upstream, "config", "user.email", "t@example.invalid")
    _git(upstream, "config", "user.name", "T")
    _git(upstream, "config", "commit.gpgsign", "false")
    _write_compat_tree(upstream, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "upstream drops viewer_close")
    bad_upstream = _git(upstream, "rev-parse", "HEAD")

    clone = tmp_path / "clone"
    _git(tmp_path, "clone", str(origin), str(clone))
    _git(clone, "config", "user.email", "t@example.invalid")
    _git(clone, "config", "user.name", "T")
    _git(clone, "config", "commit.gpgsign", "false")
    _git(clone, "remote", "add", "upstream", str(upstream))
    head = _git(clone, "rev-parse", "HEAD")

    _seed_store(profile_env.hermes_home, markers=("viewer_close",), epochs=1)
    armed = []
    monkeypatch.setattr(update_cmd_commit, "target_syntax_error", lambda *a, **k: None)
    monkeypatch.setattr(update_cmd_commit, "arm_commit_point", lambda *a, **k: armed.append(a) or None)

    with pytest.raises(UpstreamTargetBroken) as exc:
        _sync_with_upstream_if_needed(["git"], clone, assume_yes=True)
    assert exc.value.sha == bad_upstream
    assert exc.value.stop_class == "incompatible_saved_state"
    assert "viewer_close" in exc.value.error
    assert armed == []
    assert _git(clone, "rev-parse", "HEAD") == head

    # Already-current fork (_prepare_checkout_for_update): real refusal path + real autostash
    # (no mock on _roll_back_broken_update or _restore_stashed_changes).
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", clone)
    (clone / "tracked.txt").write_text("stashed-version\n", encoding="utf-8")
    _git(clone, "stash", "push", "-m", "pre-update-compat")
    stash_ref = _git(clone, "rev-parse", "stash@{0}")
    monkeypatch.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *a, **k: stash_ref)
    resumed = []
    token = {"resume_needed": True}
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda tok, req: resumed.append((tok, req)))

    def _run_early(sync_fn):
        monkeypatch.setattr(hermes_main, "_sync_with_upstream_if_needed", sync_fn)
        capsys.readouterr()
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            with pytest.raises(SystemExit) as early_exit:
                update_cmd._prepare_checkout_for_update(
                    ["git"], "main", "main", is_fork=True, assume_yes=True, gateway_mode=False,
                    gw_input_fn=None, switch_branch=False, target_ref="origin/main", _windows_gateway_resume=token,
                )
            rpath = update_receipt.finalize_pending_update_receipt(1, "sys.exit(1)")
        assert early_exit.value.code == 1 and rpath is not None
        return json.loads(rpath.read_text(encoding="utf-8")), capsys.readouterr().out

    # 1) Conflicting tracked edit during sync: leave stash parked and preserve the edit (no reset --hard).
    def _sync_that_edits_then_refuses(*_a, **_k):
        (clone / "tracked.txt").write_text("edited-during-sync\n", encoding="utf-8")
        raise exc.value

    dirty_receipt, dirty_out = _run_early(_sync_that_edits_then_refuses)
    assert (clone / "tracked.txt").read_text(encoding="utf-8") == "edited-during-sync\n"
    assert _git(clone, "show", f"{stash_ref}:tracked.txt") == "stashed-version"
    assert "pre-update-compat" in _git(clone, "stash", "list")
    assert dirty_receipt["stop_class"] == "incompatible_saved_state"
    assert "viewer_close" in dirty_out
    assert resumed == [(token, None)]
    assert _git(clone, "rev-parse", "HEAD") == head

    # 2) Clean tracked tree: real _restore_stashed_changes restores and drops the autostash.
    _git(clone, "checkout", "--", "tracked.txt")
    resumed.clear()
    clean_receipt, _ = _run_early(lambda *_a, **_k: (_ for _ in ()).throw(exc.value))
    assert (clone / "tracked.txt").read_text(encoding="utf-8") == "stashed-version\n"
    assert _git(clone, "stash", "list") == ""
    assert clean_receipt["stop_class"] == "incompatible_saved_state"
    assert resumed == [(token, None)]
    _git(clone, "checkout", "--", "tracked.txt")

    # 3) If stash restoration itself rejects and exits with stash_restore_rejected, the compatibility
    # stop class is still recorded and paused gateways are still resumed.
    resumed.clear()

    def _reject_restore(*_a, **_k):
        update_receipt.record_stop_reason("stash_restore_rejected")
        raise SystemExit(1)

    monkeypatch.setattr(hermes_main, "_restore_stashed_changes", _reject_restore)
    reject_receipt, _ = _run_early(lambda *_a, **_k: (_ for _ in ()).throw(exc.value))
    assert reject_receipt["stop_class"] == "incompatible_saved_state"
    assert resumed == [(token, None)]

    # Late fork sync (_pull_updates): propagates broken.stop_class into _roll_back_broken_update.
    rolled = []
    monkeypatch.setattr(
        update_cmd,
        "_roll_back_broken_update",
        lambda *a, **k: (rolled.append((a, k)), (_ for _ in ()).throw(SystemExit(1))),
    )
    monkeypatch.setattr(hermes_main, "_sync_with_upstream_if_needed", lambda *a, **k: (_ for _ in ()).throw(exc.value))
    monkeypatch.setattr(update_cmd._commit, "arm_commit_point", lambda *a, **k: None)
    monkeypatch.setattr(update_cmd, "_verify_head_after_pull", lambda *a, **k: None)
    with pytest.raises(SystemExit) as late_exit:
        update_cmd._pull_updates(
            ["git"], "main", None, prompt_for_restore=False, gw_input_fn=None,
            discard_local_changes=False, keep_stash=False, target_ref="origin/main",
            sync_upstream=True, assume_yes=True,
        )
    assert late_exit.value.code == 1
    assert len(rolled) == 1
    assert rolled[0][1]["stop_class"] == "incompatible_saved_state"
    assert "viewer_close" in rolled[0][1]["header"]


@pytest.mark.live_system_guard_bypass  # read-only --check-state-compat against isolated temp HERMES_HOME
def test_cli_check_state_compat_subprocess_exit_codes(tmp_path):
    fake_home = tmp_path / "userhome"
    hermes_home = tmp_path / "hermes-home"
    fake_home.mkdir()
    hermes_home.mkdir()
    env = hermes_child_env(
        ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR", "USER", "LOGNAME", "SYSTEMROOT", "COMSPEC"),
        HOME=str(fake_home),
        HERMES_HOME=str(hermes_home),
        PYTHONPATH=str(REPO_ROOT),
    )
    ok = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "update", "--check-state-compat"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["schema"] == 1 and payload["compatible"] is True and payload["status"] == "compatible"
    assert not (hermes_home / "state.db").exists()

    _seed_store(
        hermes_home,
        markers=("future_unknown_feature",),
        writer_raw=_stamp(running_release().schema_version + 1, STATE_FEATURES | {"future_unknown_feature"}),
        epochs=2,
    )
    blocked = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "update", "--check-state-compat"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert blocked.returncode == compat.STATE_COMPAT_BLOCKED_EXIT == 4, blocked.stderr
    blocked_payload = json.loads(blocked.stdout)
    assert blocked_payload["compatible"] is False
    assert blocked_payload["status"] == "incompatible_downgrade"
    assert blocked_payload["stop_class"] == "incompatible_saved_state"
    assert blocked_payload["profiles"][0]["blocking_features"] == ["future_unknown_feature"]
    assert blocked_payload["profiles"][0]["runtime_epoch"] == 2
