"""0.23.1 → 0.23.2 writable open, isolated from other startup writers."""

import dataclasses
import os
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from sqlite3 import connect
from unittest.mock import Mock

import harness
import pytest
from harness import CATALOGUE
from test_damage import apply
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, MIGRATION, assert_created, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes import registry as published
from hermes_upgrade.passes.api import PassState, Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, HOLDS, VARIANTS
from hermes_upgrade.passes.state_open_memory import Memory
from hermes_upgrade.routines.sessions_reset_delegate_heal.since_0_23_2 import run as heal

SOURCE = "0.23.1"
TARGET = "0.23.2"


def migration(**machine_overrides) -> Migration:
    machine = replace(Machine.current(), **machine_overrides) if machine_overrides else None
    registry = Registry(
        plan.PLANS,
        plan.PASSES,
        {"state-open": replace(BINDING, machine=machine)},
        VARIANTS,
        **CATALOGUE,
    )
    return Migration(SOURCE, TARGET, registry.steps(TARGET), holds=HOLDS[TARGET])


# v0.23.2:hermes_state_common.py:534,758-771, hermes_state_schema.py:849-885.
OWNED = [
    harness.Owned(CACHE),
    harness.Owned(
        "state.db",
        objects=["sessions", "resumable_subagents", "sqlite_autoindex_resumable_subagents_1"],
        tables=["resumable_subagents"],
        columns={"sessions": ["model_config", "prompt_cache_clock"]},
    ),
]


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", TARGET))
def test_golden_0_23_2(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration()
    count = len(discover(root).homes)
    assert execute(root, move) == [False] * count
    owned = list(OWNED)
    if lineage == "0.23.1":  # COVERAGE.md:189 reset fixture; v0.23.2:hermes_state_schema.py:873-886.
        owned.append(
            harness.Owned(
                "state.db",
                tables=[
                    "messages_fts_trigram",
                    "messages_fts_trigram_data",
                    "messages_fts_trigram_idx",
                    "messages_fts_trigram_docsize",
                ],
            )
        )
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    assert execute(root, move) == [True] * count


def test_created_0_23_2(tmp_path: Path) -> None:
    assert_created(tmp_path, SOURCE, TARGET, migration())


@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
def test_later_0_23_2(tmp_path: Path, release: str) -> None:
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name))


def _image(path: Path) -> tuple[bytes, int, int]:
    info = path.stat()
    return path.read_bytes(), info.st_ino, info.st_mtime_ns


def _assert_later(root: Path, move: Migration | None = None) -> None:
    paths = [*root.rglob("state.db"), *root.rglob("schema_columns.json")]
    before = [_image(p) for p in paths]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [move or migration()], reporter=reporter, evidence=detect(installation))
    assert [_image(p) for p in paths] == before
    assert not result.owed
    assert [call.kwargs["skipped"] for call in reporter.step_finished.call_args_list] == [True] * len(
        installation.homes
    )


def test_dormant_store_beside_later_cache(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.1", SOURCE, tmp_path / "old")
    newer = harness.stage("fresh-0.23.3", "0.23.3", tmp_path / "new")
    cache = root / CACHE
    cache.write_bytes((newer / CACHE).read_bytes())
    before = _image(cache)
    assert execute(root, migration()) == [False]
    assert Store(root / "state.db").execute("SELECT prompt_cache_clock FROM sessions") == []
    assert _image(cache) == before
    _assert_later(root)


@pytest.mark.parametrize("journal,expected", [(None, "delete"), ("wal", "wal"), ("delete", "delete")])
def test_new_network_store_policy(tmp_path: Path, journal, expected) -> None:
    if journal:
        (tmp_path / "config.yaml").write_text(f"database:\n  journal_mode: {journal}\n", encoding="utf-8")
    move = migration(mount_type=lambda _: "nfs", sqlite_version=(3, 54, 1))
    execute(tmp_path, move)
    assert Store(tmp_path / "state.db").execute("PRAGMA journal_mode") == [(expected,)]


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
def test_owned_main_link_keeps_target_mode(tmp_path: Path) -> None:
    execute(tmp_path, MIGRATION)
    target = tmp_path / "moved.db"
    (tmp_path / "state.db").rename(target)
    target.chmod(0o640)
    (tmp_path / "state.db").symlink_to(target.name)
    sidecar = tmp_path / "state.db-shm"
    sidecar.touch(mode=0o644)
    assert execute(tmp_path, migration()) == [False]
    assert (tmp_path / "state.db").is_symlink()
    assert target.stat().st_mode & 0o777 == 0o640
    assert Store(target).execute("SELECT prompt_cache_clock FROM sessions") == []


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX links")
@pytest.mark.parametrize("name", ["state.db", "state.db-wal", "state.db-shm"])
def test_refused_link_holds_profile_without_writing(tmp_path: Path, name: str) -> None:
    profile = tmp_path / "profiles" / "blocked"
    profile.mkdir(parents=True)
    link = profile / name
    link.symlink_to("missing")
    result = apply(tmp_path, published.migration(SOURCE, TARGET))
    assert any(o.home != "root" and name in o.message for o in result.owed)
    assert list(profile.iterdir()) == [link]
    assert link.readlink() == Path("missing")


def test_reset_heal_keeps_real_delegates_and_indexes_only_admitted_rows(tmp_path: Path) -> None:
    execute(tmp_path, MIGRATION)
    store = Store(tmp_path / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at,session_key,model_config) VALUES
            ('reset','cli',0,'route','{"_delegate_from":"a","_reset_from":"b","extra":1}'),
            ('delegate','cli',0,'route2','{"_delegate_from":"a"}'),
            ('unkeyed','cli',0,'','{"_delegate_from":"a","_reset_from":"b"}'),
            ('cron','cron',0,'job','{"_delegate_from":"a","_reset_from":"b"}'),
            ('bad','cli',0,'bad','{broken');
        INSERT INTO messages(session_id,role,content,timestamp) VALUES
            ('reset','user','uniqueneedle',0),('delegate','user','uniqueneedle',0),
            ('unkeyed','user','uniqueneedle',0),('cron','user','uniqueneedle',0),
            ('reset','tool','uniqueneedle',0);
        """)
    absent = "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle'"
    assert store.execute(absent) == []
    assert execute(tmp_path, migration()) == [False]
    assert store.execute("SELECT id,model_config FROM sessions ORDER BY id") == [
        ("bad", "{broken"),
        ("cron", '{"_reset_from":"b"}'),
        ("delegate", '{"_delegate_from":"a"}'),
        ("reset", '{"_reset_from":"b","extra":1}'),
        ("unkeyed", '{"_delegate_from":"a","_reset_from":"b"}'),
    ]
    assert store.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle'"
    ) == [(1,)]
    assert execute(tmp_path, migration()) == [True]


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
def test_state_mode_is_explicit_even_with_container_facts_and_restrictive_umask(tmp_path: Path) -> None:
    move = migration(
        umask=0o777,
        host_file=lambda name: b"" if name == "docker-marker" else b"docker",
        hermes_env=lambda _: "1",
    )
    # Umask 0777: the release's mkdir leaves a 000 cache/ its mkstemp cannot write into, so no leaf
    # is lost to the pair and no notice is given (owner ruling S7R-03 = B); the directory is Q08.
    assert execute_noticed(tmp_path, move, []) == [False]
    # v0.23.2:hermes_state.py:268,281,300-315: OS check only, final explicit chmod.
    assert (tmp_path / "state.db").stat().st_mode & 0o777 == 0o600
    assert not (tmp_path / "cache").exists()


PAIRS = (("0.22.5", "0.22.6"), ("0.23.1", "0.23.2"), ("1.0.1", "1.0.2"))


def _only(source: str, target: str, mask: int = 0o022) -> Migration:
    machine = replace(Machine.current(), umask=mask)
    only = Registry(
        plan.PLANS, plan.PASSES, {"state-open": replace(BINDING, machine=machine)}, VARIANTS, **CATALOGUE,
    )
    return Migration(source, target, only.steps(target), holds=HOLDS[target])


# Owner ruling S7R-01/S7R-03 = B: a umask removing owner read gives one notice per kept difference.
STORE_MODE_NOTICE = plan.NOTICES["state-schema-umask-store-mode"][5]
CACHE_NOTICE = plan.NOTICES["state-schema-umask-cache"][5]
_STORE_MODE_TARGETS = (
    "0.20.1", "0.20.2", "0.20.3", "0.20.4", "0.20.5", "0.20.6", "0.21.0", "0.21.1", "0.21.2",
)


def umask_notices(target: str, mask: int, *, fresh: bool, cache: str | None = "new") -> list[str]:
    """``cache``: "new" (the release's mkdir creates cache/ under the umask), "writable" (an
    existing cache/ with owner write and search) or None (no cache write reached)."""
    notices = []
    if fresh and target in _STORE_MODE_TARGETS and not 0o644 & ~mask & 0o400:
        notices.append(STORE_MODE_NOTICE)
    # S7R-03: only where the release's mkstemp writes a leaf (owner write and search on cache/)
    # does the umask keep one from the pair; a new 000 directory (umask 0777) gets none.
    reached = cache == "writable" or (cache == "new" and not mask & 0o300)
    if reached and not 0o600 & ~mask & 0o400:
        notices.append(CACHE_NOTICE)
    return sorted(notices)


def execute_noticed(root: Path, move: Migration, notices: list[str]) -> list[bool]:
    reporter = Mock(spec=Reporter)
    install = discover(root)
    result = run(install, [move], reporter=reporter, evidence=detect(install))
    assert sorted(o.message for o in result.owed) == notices
    assert all(o.kind == "(a)" for o in result.owed)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _cache_state(cache: Path) -> tuple[int, list[str]] | None:
    # Read the directory as the test owner, then put the stored mode back.
    if not cache.is_dir():
        return None
    mode = cache.stat().st_mode & 0o777
    cache.chmod(0o700)
    try:
        return mode, sorted(p.name for p in cache.iterdir())
    finally:
        cache.chmod(mode)


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
@pytest.mark.parametrize(("source", "target"), PAIRS)
def test_cache_mkdir_without_search_bit_is_published_empty(tmp_path: Path, source: str, target: str) -> None:
    # v0.22.6 hermes_state_schema.py:763-769, v0.23.2 :723-729, v1.0.2 _schema.py:833-840: mkdir
    # under the umask, then mkstemp fails without search permission and the failure is suppressed.
    cache = tmp_path / "cache"
    try:
        assert execute(tmp_path, _only(source, target, 0o177)) == [False]
        assert _cache_state(cache) == (0o600, [])
        before = cache.stat()
        assert execute(tmp_path, _only(source, target, 0o177)) == [True]
        assert (cache.stat().st_ino, cache.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    finally:
        if cache.is_dir():
            cache.chmod(0o700)


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
@pytest.mark.parametrize(("source", "target"), PAIRS)
@pytest.mark.parametrize("existing", (0o500, 0o400, 0o000), ids=("mode-500", "mode-400", "mode-000"))
def test_existing_cache_dir_without_owner_write_is_left_as_found(
    tmp_path: Path, source: str, target: str, existing: int
) -> None:
    # The same suppressed mkstemp failure in an existing directory: the open goes on, nothing is
    # written into the directory and its mode is kept; never recovery or a rolled-back pair.
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(existing)
    try:
        assert execute(tmp_path, _only(source, target)) == [False]
        assert _cache_state(cache) == (existing, [])
        assert (tmp_path / "state.db").is_file()
        assert execute(tmp_path, _only(source, target)) == [True]
    finally:
        cache.chmod(0o700)


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
@pytest.mark.parametrize(("source", "target"), PAIRS)
@pytest.mark.parametrize(
    "mask", (0o277, 0o377, 0o777, 0o477), ids=("new-500", "new-400", "new-000", "new-300")
)
def test_cache_dir_without_owner_read_or_write_is_not_published(
    tmp_path: Path, source: str, target: str, mask: int
) -> None:
    # Declared deviation Q08 (state-schema.md §3 state-declared-schema). The release's mkdir would
    # leave a NEW 0500/0400/000 directory, or a 0300 one holding the file; mkstemp writes only with
    # owner write and search. The tool creates no such directory, commits the open and never needs
    # recovery; Hermes re-derives the reference in memory and persists it only when permissions
    # allow (LEFT-TO-HERMES Q03). A rerun is skipped and changes nothing. An EXISTING 0300
    # directory receives the leaf (S7R-04, below).
    cache = tmp_path / "cache"
    try:
        notices = umask_notices(target, mask, fresh=True)
        assert execute_noticed(tmp_path, _only(source, target, mask), notices) == [False]
        assert (tmp_path / "state.db").is_file()
        assert _cache_state(cache) is None
        assert execute(tmp_path, _only(source, target, mask)) == [True]
        assert _cache_state(cache) is None
    finally:
        if cache.is_dir():
            cache.chmod(0o700)


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
@pytest.mark.parametrize(("source", "target"), (("0.20.0", "0.20.1"), *PAIRS))
@pytest.mark.parametrize(("mask", "leaf"), ((0o022, 0o600), (0o200, 0o400)), ids=("mask-022", "mask-200"))
def test_existing_unlistable_cache_dir_receives_the_leaf(
    tmp_path: Path, source: str, target: str, mask: int, leaf: int
) -> None:
    # Owner ruling S7R-04 = A. In an EXISTING writable and searchable directory without owner read
    # (0300) the release's mkstemp and replace succeed: the 0600 leaf under the umask is written and
    # the directory keeps its mode. Only a NEW such directory stays omitted (Q08). The engine syncs
    # the rename under a journaled temporary owner-read grant on the directory (sync_grant).
    reference = tmp_path / "reference"
    (reference / "cache").mkdir(parents=True)
    assert execute(reference, _only(source, target, mask)) == [False]
    root = tmp_path / "home"
    cache = root / "cache"
    cache.mkdir(parents=True)
    cache.chmod(0o300)
    try:
        assert execute(root, _only(source, target, mask)) == [False]
        assert _cache_state(cache) == (0o300, ["schema_columns.json"])
        written = root / CACHE
        assert written.stat().st_mode & 0o777 == leaf
        assert written.read_bytes() == (reference / CACHE).read_bytes()
        before = written.stat().st_ino, written.stat().st_mtime_ns
        assert execute(root, _only(source, target, mask)) == [True]
        assert (written.stat().st_ino, written.stat().st_mtime_ns) == before
        assert _cache_state(cache) == (0o300, ["schema_columns.json"])
    finally:
        cache.chmod(0o700)


@pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")
@pytest.mark.parametrize(("source", "target"), (("0.20.0", "0.20.1"), *PAIRS))
def test_unlistable_cache_dir_of_another_user_is_left_as_found(
    tmp_path: Path, source: str, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Control for S7R-04 (Q08): the engine can grant itself read only on its own directory, so
    # another user's writable, searchable but unlistable directory (others 0o3) receives nothing.
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o303)
    info = View.info

    def foreign(view, rel="", **kwargs):
        entry = info(view, rel, **kwargs)
        if rel == "cache" and entry is not None:
            entry = dataclasses.replace(entry, uid=os.geteuid() + 1, owned_by_effective_user=False)
        return entry

    monkeypatch.setattr(View, "info", foreign)
    try:
        assert execute(tmp_path, _only(source, target)) == [False]
        assert (tmp_path / "state.db").is_file()
        assert _cache_state(cache) == (0o303, [])
        assert execute(tmp_path, _only(source, target)) == [True]
    finally:
        cache.chmod(0o700)


@pytest.mark.parametrize("case", ["waiting", "preindexed", "no-tokenizer", "inline", "update-error"])
def test_reset_heal_boundaries(tmp_path: Path, case: str) -> None:
    execute(tmp_path, MIGRATION)
    with closing(connect(tmp_path / "state.db", autocommit=True)) as db:
        db.executescript("""
            INSERT INTO sessions(id,source,started_at,session_key,model_config)
                VALUES ('s','cli',0,'route','{"_reset_from":"r","_delegate_from":"d"}');
            INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','needle',0);
            """)
        match = "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'needle'"
        if case == "waiting":
            db.execute(
                "INSERT INTO state_meta VALUES ('fts_rebuild_high_water','1'),('fts_rebuild_progress','0')"
            )
        if case == "preindexed":
            db.execute("INSERT INTO messages_fts_trigram(rowid,content) VALUES (1,'needle')")
        if case == "inline":
            db.executescript("DROP TABLE messages_fts; CREATE VIRTUAL TABLE messages_fts USING fts5(content)")
        if case == "update-error":
            db.execute("""CREATE TRIGGER broken BEFORE UPDATE OF model_config ON sessions
                         BEGIN SELECT unavailable(); END""")
        state = PassState(
            TARGET, Mock(), "state.db", Memory(33, trigram=case != "no-tokenizer"), Mock(), Machine.current()
        )
        heal(db, state)
        markers = db.execute("SELECT model_config FROM sessions WHERE id='s'").fetchone()
        assert markers == (
            '{"_reset_from":"r","_delegate_from":"d"}' if case == "update-error" else '{"_reset_from":"r"}',
        )
        assert db.execute(match).fetchall() == ([(1,)] if case == "preindexed" else [])


def test_implicit_network_policy_preserves_inherited_wal(tmp_path: Path) -> None:
    execute(tmp_path, MIGRATION)
    execute(tmp_path, migration(mount_type=lambda _: "nfs"))
    assert Store(tmp_path / "state.db").execute("PRAGMA journal_mode") == [("wal",)]


def test_unreadable_network_config_retains_wal_default(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_bytes(b"database: [unclosed")
    assert not apply(tmp_path, migration(mount_type=lambda _: "nfs", sqlite_version=(3, 54, 1))).owed
    assert Store(tmp_path / "state.db").execute("PRAGMA journal_mode") == [("wal",)]


def test_commit_recovery_0_23_2(tmp_path: Path) -> None:
    lineage = "fresh-0.23.1"
    root = harness.stage(lineage, SOURCE, tmp_path)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_0_23_2 import execute,migration,Path,sys; execute(Path(sys.argv[1]),migration())",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    outcome = recover(discover(root), reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == "completed"
    harness.assert_owned_matches(root, lineage, TARGET, owned=OWNED)
    harness.assert_rest_untouched(root, lineage, SOURCE, owned=[*OWNED, *ENGINE])
    assert execute(root, migration()) == [True]
