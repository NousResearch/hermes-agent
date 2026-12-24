"""Modes, permission repairs and holds and the UID cursor at the writable open (S7R-01..S7R-05)."""

import dataclasses
import errno
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from harness import CATALOGUE
from test_0_23_2 import CACHE_NOTICE, PAIRS, _cache_state, _only, execute_noticed, umask_notices
from test_state_open import CACHE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.runner import MigrationRolledBackError, finalize, recover, rollback, run, session
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open import BINDING, HOLDS, NOTICES, VARIANTS

posix = pytest.mark.skipif(not harness.compare_modes(), reason="requires POSIX modes")


def _source(target: str) -> str:
    return RELEASES[RELEASES.index(target) - 1]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _identity(path: Path) -> tuple:
    st = path.stat()
    return path.read_bytes(), st.st_mode, st.st_ino, st.st_mtime_ns


def _integrity(path: Path) -> list:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("PRAGMA integrity_check").fetchall()


# S7R-01. The floor holder lets sqlite3.connect create the main and never chmods it, so SQLite's
# 0644 under the release's umask is the stored mode (v2026.8.13:hermes_state.py:2983-3003). The
# engine reads every stage back, so a mode without owner read gains owner read only (Q09).
FLOOR = ("0.20.1", "0.20.6", "0.21.0", "0.21.1", "0.21.2")
FRESH_MODES = (
    (0o022, 0o644), (0o002, 0o644), (0o000, 0o644), (0o027, 0o640), (0o277, 0o400),
    (0o400, 0o644), (0o477, 0o600), (0o777, 0o400),
)


@posix
@pytest.mark.parametrize("target", FLOOR)
@pytest.mark.parametrize(("mask", "expected"), FRESH_MODES, ids=[oct(m) for m, _ in FRESH_MODES])
def test_fresh_floor_main_mode(tmp_path: Path, target: str, mask: int, expected: int) -> None:
    move = _only(_source(target), target, mask)
    main = tmp_path / "state.db"
    try:
        # 0400, 0477 and 0777 keep owner read (owner ruling S7R-01 = B, Q09) and give its notice.
        assert execute_noticed(tmp_path, move, umask_notices(target, mask, fresh=True)) == [False]
        assert _mode(main) == expected
        assert _integrity(main) == [("ok",)]
        before = _identity(main)
        assert execute(tmp_path, move) == [True]
        assert _identity(main) == before
    finally:
        for path in (tmp_path / "cache", main):
            if path.exists():
                path.chmod(0o700 if path.is_dir() else 0o600)


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.2"))
def test_fresh_floor_restrictive_umask_recovers_after_crash(tmp_path: Path, target: str) -> None:
    # The crash lands after the first commit rename (HERMES_UPGRADE_CRASH_IN_OP=0); recovery rolls the
    # fresh store forward with the published mode and a rerun has nothing left to do.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_open_modes import execute,_only,Path,sys; "
            "execute(Path(sys.argv[1]), _only(sys.argv[2], sys.argv[3], 0o477))",
            str(tmp_path),
            _source(target),
            target,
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
    outcome = recover(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert outcome and outcome.outcome == "completed"
    main = tmp_path / "state.db"
    assert _mode(main) == 0o600
    assert _integrity(main) == [("ok",)]
    assert execute(tmp_path, _only(_source(target), target, 0o477)) == [True]


def _held(root: Path, target: str) -> str:
    install = discover(root)
    move = _only(_source(target), target)
    with pytest.raises(MigrationRolledBackError) as caught:
        run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    return str(caught.value)


HEALTHY = ("0.20.1", "0.21.1", "0.21.3", "0.22.6", "0.23.2", "1.0.2")
STORED = (0o000, 0o200, 0o044)


def _baseline(root: Path, target: str) -> None:
    # A finalized fresh store: a later rollback undoes only the pair under test.
    assert execute(root, _only(_source(target), target)) == [False]
    finalize(discover(root))


def _repaired(target: str, stored: int) -> int:
    # v2026.8.13:hermes_state.py:1763-1805 (through 0.21.2): u+rw added; later tags: 0600.
    return stored | 0o600 if target in ("0.20.1", "0.21.1") else 0o600


# S7R-02. Every target restores owner read and write on its own regular store family before it
# connects (v0.23.2:hermes_state.py:291-315,834-842; v2026.9.14:hermes_state.py:218-274;
# v2026.8.13:hermes_state.py:1763-1805; v1.0.2:persistence/sqlite/_holder.py:187-202,571-579). The
# pair stages that repair before its Q01 holds, journals the live owner-read grant before the first
# read (READ_GRANT, before COMMIT_INTENT) and opens and settles the repaired store; rollback restores
# the stored mode.
@posix
@pytest.mark.parametrize("target", HEALTHY)
@pytest.mark.parametrize("stored", STORED, ids=("mode-000", "mode-200", "mode-044"))
@pytest.mark.parametrize("work", ("current", "cache-miss"))
def test_healthy_store_without_owner_read_is_repaired_and_opened(
    tmp_path: Path, target: str, stored: int, work: str
) -> None:
    move = _only(_source(target), target)
    _baseline(tmp_path, target)
    main = tmp_path / "state.db"
    content = main.read_bytes()
    if work == "cache-miss":
        (tmp_path / CACHE).unlink()
    main.chmod(stored)
    assert execute(tmp_path, move) == [work == "current"]
    assert _mode(main) == _repaired(target, stored)
    assert _integrity(main) == [("ok",)]
    if work == "current":
        assert main.read_bytes() == content
    else:
        assert (tmp_path / CACHE).is_file()
    assert not list(tmp_path.glob("state.db.*.bak"))
    log = [r["type"] for r in InstallationJournal(tmp_path).records]
    log = log[len(log) - log[::-1].index("TXN_BEGIN") - 1 :]  # this pair only
    assert log.count("READ_GRANT") == 1 and log.index("READ_GRANT") < log.index("COMMIT_INTENT")
    before = _identity(main)
    assert execute(tmp_path, move) == [True]
    assert _identity(main) == before
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert _mode(main) == stored
    main.chmod(0o600)
    assert _integrity(main) == [("ok",)]


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
def test_plan_of_a_store_the_release_repairs_first_is_needed(tmp_path: Path, target: str) -> None:
    # Outside a transaction nothing is repaired or read: the plan claims no hold, the step is needed.
    _baseline(tmp_path, target)
    main = tmp_path / "state.db"
    main.chmod(0)
    install = discover(tmp_path)
    with session(install, create=False) as current:
        (planned,) = current.plan([_only(_source(target), target)], evidence=detect(install))
    assert not planned.held and [u.reason for u in planned.units] == ["needed"]
    assert _mode(main) == 0


# S7R-02. The repair is the target's own and belongs to the store it opens (Hold.datum): a store
# the evidence shows newer than the target is skipped for level and the pair neither repairs nor
# grants read on it (DESIGN.md:56-63), so its original mode and bytes are unchanged.
@posix
@pytest.mark.parametrize(
    ("newer", "target"), (("1.0.2", "0.23.2"), ("1.0.2", "0.21.3"), ("0.23.2", "0.20.1"))
)
@pytest.mark.parametrize("stored", (0o000, 0o200), ids=("mode-000", "mode-200"))
def test_newer_store_without_owner_read_is_not_repaired(
    tmp_path: Path, newer: str, target: str, stored: int
) -> None:
    _baseline(tmp_path, newer)
    main = tmp_path / "state.db"
    content = main.read_bytes()
    install = discover(tmp_path)
    evidence = detect(install)
    assert evidence.later_than("root", "state.db", target)
    main.chmod(stored)
    try:
        start = len(InstallationJournal(tmp_path).records)
        reporter = Mock(spec=Reporter)
        run(install, [_only(_source(target), target)], reporter=reporter, evidence=evidence)
        assert [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list] == [True]
        assert _mode(main) == stored
        pair = InstallationJournal(tmp_path).records[start:]
        assert "READ_GRANT" not in [r["type"] for r in pair]
        (intent,) = [r["data"]["operations"] for r in pair if r["type"] == "COMMIT_INTENT"]
        assert intent == []
    finally:
        main.chmod(0o600)
    assert main.read_bytes() == content


def _with_wal(main: Path) -> None:
    # A committed row that lives only in a WAL the next opener must recover.
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES('wal-only','cli',0)")
        snapshot = {p: p.read_bytes() for p in (main, Path(f"{main}-wal"))}
    for path, data in snapshot.items():
        path.write_bytes(data)
        path.chmod(0o600)
    Path(f"{main}-shm").unlink(missing_ok=True)
    assert Path(f"{main}-wal").stat().st_size > 0


def _sessions(main: Path) -> list:
    with closing(sqlite3.connect(main.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT id FROM sessions WHERE id='wal-only'").fetchall()


# The sidecar control: a readable owned main with an owned WAL the user cannot read. The release
# repairs the WAL too, then SQLite recovers its frames.
@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
@pytest.mark.parametrize("main_mode", (0o600, 0o000), ids=("main-600", "main-000"))
def test_unreadable_wal_is_repaired_and_recovered(tmp_path: Path, target: str, main_mode: int) -> None:
    move = _only(_source(target), target)
    _baseline(tmp_path, target)
    main = tmp_path / "state.db"
    _with_wal(main)
    wal = Path(f"{main}-wal")
    wal.chmod(0)
    main.chmod(main_mode)
    execute(tmp_path, move)
    assert _mode(main) == _repaired(target, main_mode)
    assert _sessions(main) == [("wal-only",)]
    assert _integrity(main) == [("ok",)]
    assert not wal.exists() or _mode(wal) == _repaired(target, 0)
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert (_mode(main), _mode(wal)) == (main_mode, 0)
    main.chmod(0o600)
    wal.chmod(0o600)
    assert _sessions(main) == [("wal-only",)]


def _damage(main: Path) -> bytes:
    main.chmod(0o600)
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute("UPDATE schema_version SET version='x'")
    return main.read_bytes()


# A store the release cannot open even after its own repair stays Q01: untouched (the repair is
# undone) and reported; a damaged profile is held while the root proceeds.
@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
def test_damaged_store_without_owner_read_stays_q01_with_its_mode(tmp_path: Path, target: str) -> None:
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    data = _damage(main)
    main.chmod(0)
    message = _held(tmp_path, target)
    assert "Q01: state.db: invalid schema version row" in message
    assert _mode(main) == 0
    main.chmod(0o600)
    assert main.read_bytes() == data
    assert not list(tmp_path.glob("state.db.*.bak"))


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.23.2"))
def test_damaged_unreadable_profile_is_held_and_left_as_found(tmp_path: Path, target: str) -> None:
    move = _only(_source(target), target)
    profile = tmp_path / "profiles" / "p"
    profile.mkdir(parents=True)
    install = discover(tmp_path)
    run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    main = profile / "state.db"
    data = _damage(main)
    main.chmod(0)
    root_main = tmp_path / "state.db"
    root_main.chmod(0)
    install = discover(tmp_path)
    result = run(install, [move], evidence=detect(install), reporter=Mock(spec=Reporter))
    held = [o for o in result.owed if o.kind == "held"]
    assert [o.home for o in held] == ["profile:p"] and "invalid schema version row" in held[0].message
    assert _mode(main) == 0 and _mode(root_main) == _repaired(target, 0)
    main.chmod(0o600)
    assert main.read_bytes() == data


def _foreign(monkeypatch: pytest.MonkeyPatch, member: str) -> None:
    info = View.info

    def foreign(view, rel="", **kwargs):
        entry = info(view, rel, **kwargs)
        if rel == member and entry is not None:
            entry = dataclasses.replace(entry, uid=os.geteuid() + 1, owned_by_effective_user=False)
        return entry

    monkeypatch.setattr(View, "info", foreign)


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.23.2", "1.0.2"))
def test_unreadable_store_of_another_user_is_held_and_named(tmp_path: Path, target: str, monkeypatch) -> None:
    # Control: the release's chmod fails on a file it does not own, so its open fails too. Ownership is
    # a stored fact the view reports; present state.db as another user's. No repair is staged.
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    before = main.read_bytes()
    _foreign(monkeypatch, "state.db")
    main.chmod(0)
    try:
        message = _held(tmp_path, target)
        assert "Q01: Cannot establish a readable state.db schema; original family retained." in message
        assert "state.db belongs to another user and is not readable here (mode 000)" in message
        assert "chmod" not in message
        assert _mode(main) == 0
    finally:
        main.chmod(0o600)
    assert main.read_bytes() == before
    assert "READ_GRANT" not in [r["type"] for r in InstallationJournal(tmp_path).records]


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.23.2", "1.0.2"))
def test_unreadable_wal_of_another_user_names_the_wal(tmp_path: Path, target: str, monkeypatch) -> None:
    # The hint names the member whose stored mode establishes the failure, never the readable main.
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    _with_wal(main)
    wal = Path(f"{main}-wal")
    before = main.read_bytes(), wal.read_bytes()
    _foreign(monkeypatch, "state.db-wal")
    wal.chmod(0)
    try:
        message = _held(tmp_path, target)
        assert "state.db-wal belongs to another user and is not readable here (mode 000)" in message
        assert "chmod" not in message
        assert (_mode(main), _mode(wal)) == (0o600, 0)
    finally:
        wal.chmod(0o600)
    assert (main.read_bytes(), wal.read_bytes()) == before


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.23.2"))
@pytest.mark.parametrize("direction", ("forward", "abandon"))
def test_repaired_store_crash_after_the_grant(tmp_path: Path, target: str, direction: str) -> None:
    # The crash lands right after the journaled grant is applied as the first commit operation.
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    (tmp_path / CACHE).unlink()
    data = main.read_bytes()
    main.chmod(0)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_open_modes import execute,_only,Path,sys; "
            "execute(Path(sys.argv[1]), _only(sys.argv[2], sys.argv[3]))",
            str(tmp_path),
            _source(target),
            target,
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
    assert _mode(main) == _repaired(target, 0)
    outcome = recover(discover(tmp_path), rollback=direction == "abandon", reporter=Mock(spec=Reporter))
    assert outcome is not None
    if direction == "forward":
        assert outcome.outcome == "completed"
        assert _mode(main) == _repaired(target, 0) and (tmp_path / CACHE).is_file()
        assert execute(tmp_path, move) == [True]
    else:
        assert outcome.outcome == "rolled-back"
        assert _mode(main) == 0 and not (tmp_path / CACHE).exists()
        main.chmod(0o600)
        assert main.read_bytes() == data


# S7R-03. mkstemp creates the leaf 0600 under the umask and the release never chmods it
# (v2026.8.13:hermes_state_schema.py:516-530 .. v1.0.2:persistence/sqlite/_schema.py:833-840).
# A leaf without owner read cannot be staged; it is not written (Q08).
LEAF = ((0o022, 0o600), (0o066, 0o600), (0o200, 0o400), (0o100, 0o600), (0o400, None), (0o600, None))


@posix
@pytest.mark.parametrize(("source", "target"), (("0.20.0", "0.20.1"), *PAIRS))
@pytest.mark.parametrize(("mask", "leaf"), LEAF, ids=[oct(m) for m, _ in LEAF])
def test_cache_leaf_mode_follows_the_umask(
    tmp_path: Path, source: str, target: str, mask: int, leaf: int | None
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(0o700)
    move = _only(source, target, mask)
    try:
        # A leaf without owner read is not written (owner ruling S7R-03 = B, Q08), with its notice.
        notices = umask_notices(target, mask, fresh=True, cache="writable")
        assert (CACHE_NOTICE in notices) == (leaf is None)
        assert execute_noticed(tmp_path, move, notices) == [False]
        assert _cache_state(cache) == (0o700, [] if leaf is None else ["schema_columns.json"])
        if leaf is not None:
            assert _mode(tmp_path / CACHE) == leaf
        def seen() -> tuple:
            return _cache_state(cache), (tmp_path / CACHE).stat().st_mtime_ns if leaf is not None else None

        before = seen()
        assert execute(tmp_path, move) == [True]
        assert seen() == before
    finally:
        cache.chmod(0o700)
        if (tmp_path / CACHE).exists():
            (tmp_path / CACHE).chmod(0o600)
        (tmp_path / "state.db").chmod(0o600)


@posix
@pytest.mark.parametrize(("mask", "store"), ((0o477, True), (0o200, False), (0o022, False)))
def test_umask_notice_predicates(tmp_path: Path, mask: int, store: bool, monkeypatch) -> None:
    # The store-mode notice's plan-time predicate reads the process umask and stored facts. The
    # cache notice has none (trigger save-result): only the committed open that suppresses the
    # tagged leaf write gives it (S7R-03, below).
    machine = dataclasses.replace(Machine.current(), umask=mask)
    monkeypatch.setattr(Machine, "current", staticmethod(lambda: machine))
    assert "state-schema-umask-cache" not in NOTICES
    assert plan.NOTICE_TRIGGERS["state-schema-umask-cache"] == "save-result"
    with readonly_views(discover(tmp_path)) as (view,):
        assert NOTICES["state-schema-umask-store-mode"].applies(view) is store
    (tmp_path / "state.db").write_bytes(b"")
    with readonly_views(discover(tmp_path)) as (view,):
        assert not NOTICES["state-schema-umask-store-mode"].applies(view)


# S7R-03 (owner ruling B). The cache notice reports a leaf the committed open keeps from the release:
# its mkstemp writes only with owner write and search on cache/. Run under the real process umask,
# the one Machine.current() reads, with the registry's notices: a writable cache/ gives the notice
# once; the unchanged rerun is skipped and gives none; an unwritable 0500 cache/ gives none.
def _current_umask_pair(target: str) -> tuple[Migration, Machine]:
    machine = dataclasses.replace(
        Machine.current(), sqlite_version=(3, 54, 1), mount_type=lambda _: "ext4",
        hermes_env=lambda _: None, host_file=lambda _: None, managed_file=lambda _: None,
    )
    registry = Registry(
        plan.PLANS, plan.PASSES, {"state-open": dataclasses.replace(BINDING, machine=machine)}, VARIANTS,
        {"state-open": HOLDS}, notice_predicates=NOTICES, **CATALOGUE,
    )
    move = Migration(_source(target), target, registry.steps(target), notices=registry.notices(target),
                     holds=registry.holds(target))
    return move, machine


def _noticed(root: Path, move: Migration) -> tuple[list[bool], list[str]]:
    reporter = Mock(spec=Reporter)
    install = discover(root)
    result = run(install, [move], reporter=reporter, evidence=detect(install))
    skipped = [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]
    return skipped, sorted(o.message for o in result.owed)


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
@pytest.mark.parametrize(("directory", "notified"), ((0o700, True), (0o300, True), (0o500, False)))
def test_cache_notice_only_for_a_suppressed_leaf_write(
    tmp_path: Path, target: str, directory: int, notified: bool
) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    cache.chmod(directory)
    old = os.umask(0o400)
    try:
        move, machine = _current_umask_pair(target)
        assert machine.umask == 0o400
        expected = umask_notices(target, 0o400, fresh=True, cache="writable" if notified else None)
        assert (CACHE_NOTICE in expected) is notified
        assert _noticed(tmp_path, move) == ([False], expected)
        assert _cache_state(cache) == (directory, [])
        assert _noticed(tmp_path, move) == ([True], [])
        assert _cache_state(cache) == (directory, [])
    finally:
        os.umask(old)
        cache.chmod(0o700)
        (tmp_path / "state.db").chmod(0o600)


# S7R-03. The release's write ends with os.replace(tmp, cache/schema_columns.json)
# (v0.23.2:hermes_state_schema.py:723-729): where that rename cannot replace the entry at the leaf,
# the release publishes no leaf whatever the umask, so the umask is not the cause and no notice is
# owed. rename(2) of a file onto a directory fails (EISDIR); in a sticky cache/ an unprivileged
# process may not replace another user's entry in a directory it does not own (EPERM). A symlink
# (dangling here) or a stale regular file is replaced, so those keep the notice. The entry found is
# preserved in every case, and the unchanged rerun is skipped without a notice.
DESTINATIONS = {
    # name: (cache/ mode, leaf kind, cache/ foreign, leaf foreign, notified)
    "absent": (0o700, None, False, False, True),
    "directory": (0o700, "dir", False, False, False),
    "symlink": (0o700, "symlink", False, False, True),
    "stale-file": (0o700, "file", False, False, True),
    "sticky-foreign": (0o1777, "file", True, True, False),
    "sticky-foreign-directory": (0o1777, "dir", True, True, False),
    "sticky-own-leaf": (0o1777, "file", True, False, True),
    "sticky-own-directory": (0o1777, "file", False, True, True),
    "foreign-not-sticky": (0o777, "file", True, True, True),
}


def _leaf_state(leaf: Path) -> tuple:
    if leaf.is_symlink():
        return "symlink", str(leaf.readlink())
    if leaf.is_dir():
        return "dir", stat.S_IMODE(leaf.stat().st_mode), sorted(p.name for p in leaf.iterdir())
    if leaf.is_file():
        return "file", stat.S_IMODE(leaf.stat().st_mode), leaf.read_bytes()
    return None


@posix
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root replaces entries in a sticky directory"
)
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
@pytest.mark.parametrize("case", list(DESTINATIONS))
def test_cache_notice_only_where_the_release_can_replace_the_leaf(
    tmp_path: Path, target: str, case: str, monkeypatch
) -> None:
    directory, kind, cache_foreign, leaf_foreign, notified = DESTINATIONS[case]
    cache = tmp_path / "cache"
    cache.mkdir()
    leaf = tmp_path / CACHE
    if kind == "dir":
        leaf.mkdir(mode=0o700)
    elif kind == "symlink":
        leaf.symlink_to("elsewhere.json")
    elif kind == "file":
        leaf.write_bytes(b"{}")
        leaf.chmod(0o600)
    cache.chmod(directory)
    info = View.info

    def owner(view, rel="", **kwargs):
        # Ownership is a stored fact the view reports (as in _foreign above).
        entry = info(view, rel, **kwargs)
        if entry is not None and ((rel == "cache" and cache_foreign) or (rel == CACHE and leaf_foreign)):
            entry = dataclasses.replace(entry, uid=os.geteuid() + 1, owned_by_effective_user=False)
        return entry

    monkeypatch.setattr(View, "info", owner)
    before = _leaf_state(leaf)
    old = os.umask(0o400)
    try:
        move, machine = _current_umask_pair(target)
        assert machine.umask == 0o400
        expected = umask_notices(target, 0o400, fresh=True, cache="writable" if notified else None)
        assert (CACHE_NOTICE in expected) is notified
        assert _noticed(tmp_path, move) == ([False], expected)
        assert stat.S_IMODE(cache.stat().st_mode) == directory and _leaf_state(leaf) == before
        assert _noticed(tmp_path, move) == ([True], [])
        assert stat.S_IMODE(cache.stat().st_mode) == directory and _leaf_state(leaf) == before
    finally:
        os.umask(old)
        cache.chmod(0o700)
        (tmp_path / "state.db").chmod(0o600)


# S7R-03a. The destination probe serves only the notice: the release treats the cache read and
# publication as best-effort (v0.23.2:hermes_state_schema.py:691-700,723-730), so an error
# inspecting cache/schema_columns.json (EACCES, EIO, injected into exactly that lstat) leaves the
# destination unproven: the migration still commits, without Q08, and the leaf is preserved.
# Controls under the same harness: a directory at the leaf (no notice), a writable cache/ under
# 0400 (one notice) and a missing cache/ under 0777 (no notice, the release's mkdir gives 000).
PROBE_CASES = {
    # name: (umask, cache/ exists, leaf kind, injected errno, notified)
    "EACCES": (0o400, True, "file", errno.EACCES, False),
    "EIO": (0o400, True, "file", errno.EIO, False),
    "directory": (0o400, True, "dir", None, False),
    "writable-0400": (0o400, True, None, None, True),
    "missing-cache-0777": (0o777, False, None, None, False),
}


@posix
@pytest.mark.parametrize("target", ("0.20.1", "0.21.3", "0.23.2", "1.0.2"))
@pytest.mark.parametrize("case", list(PROBE_CASES))
def test_cache_destination_probe_error_is_unproven_not_a_failure(
    tmp_path: Path, target: str, case: str, monkeypatch
) -> None:
    mask, cache_exists, kind, fault, notified = PROBE_CASES[case]
    cache = tmp_path / "cache"
    leaf = tmp_path / CACHE
    if cache_exists:
        cache.mkdir(mode=0o700)
    if kind == "dir":
        leaf.mkdir(mode=0o700)
    elif kind == "file":
        leaf.write_bytes(b"{}")
        leaf.chmod(0o600)
    before = _leaf_state(leaf)
    lstat, failed = Path.lstat, []

    def faulty(path, *args, **kwargs):
        if fault is not None and path == leaf:
            failed.append(path)
            raise OSError(fault, os.strerror(fault), str(path))
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", faulty)
    old = os.umask(mask)
    try:
        move, machine = _current_umask_pair(target)
        assert machine.umask == mask
        expected = umask_notices(target, mask, fresh=True, cache="writable" if notified else None)
        assert (CACHE_NOTICE in expected) is notified
        assert _noticed(tmp_path, move) == ([False], expected)
        assert (tmp_path / "state.db").is_file()
        assert bool(failed) is (fault is not None)
        if kind is not None:
            assert _leaf_state(leaf) == before
        assert _noticed(tmp_path, move) == ([True], [])
        if kind is not None:
            assert _leaf_state(leaf) == before
    finally:
        os.umask(old)
        monkeypatch.undo()
        if cache.is_dir():
            cache.chmod(0o700)
        if (tmp_path / "state.db").exists():
            (tmp_path / "state.db").chmod(0o600)


# S7R-05. The tags start an absent UID cursor at the implicit 0 and save it only after a processed
# window (v0.21.6/v0.22.1:hermes_state_schema.py:1121-1137, v0.22.3:1152-1168,
# v1.0.2:persistence/sqlite/_schema.py:1364-1380): absent and a stored '0' are different states.
UID_TARGETS = ("0.21.6", "0.22.1", "0.22.3", "1.0.2")
CURSOR = "message_uid_backfill_id"
DONE = "message_uid_backfill"
FAR = (2**63 - 1) // 2000 * 2000 + 5


@pytest.mark.parametrize("target", UID_TARGETS)
@pytest.mark.parametrize("stored", (None, "0"), ids=("absent", "stored-zero"))
def test_unbindable_only_window_keeps_the_cursor_state(
    tmp_path: Path, target: str, stored: str | None
) -> None:
    move = _only(_source(target), target)
    assert execute(tmp_path, move) == [False]
    main = tmp_path / "state.db"
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        stamp = db.execute("SELECT version FROM schema_version").fetchone()[0]
        db.execute("UPDATE schema_version SET version=?", (stamp - 1,))
        db.execute("DELETE FROM state_meta WHERE key IN (?,?)", (DONE, CURSOR))
        if stored is not None:
            db.execute("INSERT INTO state_meta(key,value) VALUES(?,?)", (CURSOR, stored))
        db.execute("INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0)")
        db.execute(
            "INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(?,'s','user','x',0)", (FAR,)
        )
        db.execute("UPDATE messages SET message_uid=NULL")
    assert execute(tmp_path, move) == [False]
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        assert db.execute("SELECT version FROM schema_version").fetchall() == [(stamp,)]
        assert db.execute("SELECT message_uid FROM messages").fetchall() == [(None,)]
        markers = db.execute("SELECT key,value FROM state_meta WHERE key IN (?,?)", (DONE, CURSOR)).fetchall()
    assert markers == ([] if stored is None else [(CURSOR, stored)])
    before = _identity(main)
    assert execute(tmp_path, move) == [True]
    assert _identity(main) == before
