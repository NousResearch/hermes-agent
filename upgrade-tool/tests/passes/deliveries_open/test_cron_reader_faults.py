"""Fail every system call of a cron store's planning reader once: on the original, then on the tool's copy.

An original that cannot be looked at or read is that store's one report and the pair goes on. Any failure
of the tool's private copy, SQLite's own errors included, rolls the pair back with its cause.
"""

import errno
import io
import os
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import pytest
from test_cron_store_integrity import declared, envelope, image, lane_pair, migrate, wal_family

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import home
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError
from hermes_upgrade.passes import mail_drain

# Every cron opener plans through ``planning_reader``; the notepad stands for the three.
STORES = ["clean", "wal", "wal-finished-journal", "rollback-finished-journal"]
# Looks whose failure the callers may absorb without a guess: the entry is then judged by a later look.
LOOKS = {"stat", "lstat", "access", "readlink"}


class Stream:
    """An opened file whose reads, writes and flushes are calls too."""

    def __init__(self, calls, stream, path):
        self.calls, self.stream, self.path = calls, stream, path

    def __getattr__(self, name):
        value = getattr(self.stream, name)
        if name not in ("read", "readinto", "write", "flush"):
            return value

        def call(*args):
            self.calls.made("read" if name == "readinto" else name, self.path, named=False)
            return value(*args)

        return call

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()


class Calls:
    """Count the calls on one side of the reader of ``store``; fail number ``fail`` with ``code``.

    Side ``stage``: the pair's own stage of the store, anywhere in the mail notice (``during_notice``).
    """

    def __init__(self, patched, store, side, fail=None, code=errno.EIO):
        self.store, self.side, self.fail, self.code = store, side, fail, code
        self.log, self.fds, self.depth, self.failed = [], {}, 0, None
        self.first = None  # how many calls the first reader made
        self.family = {f"{store}{suffix}" for suffix in ("", "-wal", "-shm", "-journal")}
        for name in ("stat", "lstat", "open", "readlink", "statvfs", "chmod", "mkdir", "fchmod", "fsync"):
            if hasattr(os, name):
                patched.setattr(os, name, self.wrapped(name, getattr(os, name)))
        patched.setattr(os, "access", self.access(os.access))
        patched.setattr(os, "fdopen", self.fdopen(os.fdopen))
        patched.setattr(io, "open", self.opened(io.open))
        patched.setattr(sqlite3, "connect", self.connect(sqlite3.connect))
        reader = View.store_reader

        def store_reader(view, rel, **options):
            mine = view.location(rel) == str(store)
            self.depth += mine
            try:
                return reader(view, rel, **options)
            finally:
                self.depth -= mine
                if mine and self.first is None:
                    self.first = len(self.log)

        patched.setattr(View, "store_reader", store_reader)

    def during_notice(self, patched):
        notice = mail_drain.NOTICES["cron-missing-outcome"]

        def entries(ctx):
            self.depth += 1
            try:
                return iter(list(notice.entries(ctx)))
            finally:
                self.depth -= 1

        patched.setitem(mail_drain.NOTICES, "cron-missing-outcome", replace(notice, entries=entries))

    def path(self, target):
        target = self.fds.get(target) if isinstance(target, int) else target
        return os.fspath(target) if isinstance(target, str | os.PathLike) else ""

    def mine(self, path):
        if self.side == "original":
            return path in self.family
        if self.side == "stage":
            return "stage" in Path(path).parts and any(path.endswith(Path(p).name) for p in self.family)
        return "hermes-upgrade-probe-" in path

    def made(self, name, target, *, named=True, always=False):
        path = self.path(target)
        if not (self.depth or always) or not self.mine(path):
            return
        self.log.append((name, path))
        if len(self.log) - 1 == self.fail:
            self.failed = name
            if name in ("connect", "execute"):
                exc = sqlite3.OperationalError("injected")
                exc.sqlite_errorcode = sqlite3.SQLITE_IOERR
                raise exc
            raise OSError(self.code, os.strerror(self.code), *([path] if named else []))

    def wrapped(self, name, original):
        def call(target, *args, **kwargs):
            self.made(name, target, named=not isinstance(target, int))
            result = original(target, *args, **kwargs)
            if name == "open":
                self.fds[result] = target
            return result

        return call

    def access(self, original):
        def call(target, *args, **kwargs):
            try:
                self.made("access", target)
            except OSError:
                return False
            return original(target, *args, **kwargs)

        return call

    def fdopen(self, original):
        def call(fd, *args, **kwargs):
            stream = original(fd, *args, **kwargs)
            return Stream(self, stream, self.path(fd)) if self.depth and self.mine(self.path(fd)) else stream

        return call

    def opened(self, original):
        def call(target, *args, **kwargs):
            if isinstance(target, int):  # os.fdopen: opens no file, and wraps its stream itself
                return original(target, *args, **kwargs)
            self.made("open", target)
            stream = original(target, *args, **kwargs)
            return Stream(self, stream, target) if self.depth and self.mine(self.path(target)) else stream

        return call

    def connect(self, original):
        def call(target, *args, factory=sqlite3.Connection, **kwargs):
            if "hermes-upgrade-probe-" not in os.fspath(target) or not self.depth:
                return original(target, *args, factory=factory, **kwargs)
            self.made("connect", target)

            class Connection(factory):
                def execute(this, *args):
                    self.made("execute", target, always=True)
                    return super().execute(*args)

            return original(target, *args, factory=Connection, **kwargs)

        return call


def scene(root, reads, kind):
    """The store, its peer and the passes; ``notice``: the ledger as the mail notice reads it."""
    root.mkdir()
    store, peer, names = lane_pair(root, "executions" if reads == "notice" else reads)
    if reads == "notice":
        envelope(root, "settled")
        names = ("mail-drain", names[1])
    if kind.startswith("wal"):
        wal_family(store, ledger=reads == "notice")
    if kind.endswith("journal"):
        Path(f"{store}-journal").write_bytes(bytes(16384))
    return store, peer, names, detect(discover(root))


def family(store):
    return {p.name: image(p) for p in store.parent.glob(f"{store.name}*")}


def attempt(root, reads, kind, side, fail=None, code=errno.EIO):
    store, peer, names, evidence = scene(root, reads, kind)
    before, other = family(store), image(peer)
    with pytest.MonkeyPatch.context() as patched:
        calls = Calls(patched, store, side, fail, code)
        try:
            owed, cause = migrate(root, *names, notices=reads == "notice", evidence=evidence), None
        except MigrationRolledBackError as exc:
            owed, cause = None, exc.__cause__
    assert (fail is None) == (calls.failed is None)
    if cause is not None:
        assert family(store) == before and image(peer) == other
    else:
        assert declared(peer)
    return calls, owed, cause, family(store) == before


@pytest.mark.parametrize("code", [errno.EIO, errno.EACCES], ids=errno.errorcode.get)
@pytest.mark.parametrize("kind", STORES)
@pytest.mark.parametrize("reads", ["notepad", "notice"])
def test_each_failed_call_on_the_original_is_the_stores_own(tmp_path, reads, kind, code):
    control, owed, cause, _ = attempt(tmp_path / "control", reads, kind, "original")
    assert owed == [] and cause is None
    assert Counter(name for name, _ in control.log).keys() >= {"lstat", "open", "read"}
    report = [("damaged", f"{reads}-open: cron/{reads}.db: stored file could not be read")]
    reported = 0
    for i, (name, path) in enumerate(control.log):
        calls, owed, cause, same = attempt(tmp_path / f"{i}", reads, kind, "original", i, code)
        where = i, name, path, calls.failed
        assert cause is None, where
        if reads == "notice":
            assert owed == [] and same, where
            continue
        # A failed look can be made up for by the next one; then the store is upgraded as usual.
        assert owed in ([], report) and same == (owed == report), where
        assert owed == report or code == errno.EACCES or name in LOOKS, where
        reported += owed == report
    assert reported or reads == "notice"


@pytest.mark.parametrize("code", [errno.EIO, errno.EACCES], ids=errno.errorcode.get)
@pytest.mark.parametrize("kind", STORES)
@pytest.mark.parametrize("reads", ["notepad", "notice"])
def test_each_failed_call_on_the_private_copy_rolls_back(tmp_path, reads, kind, code):
    control, owed, cause, _ = attempt(tmp_path / "control", reads, kind, "private")
    assert owed == [] and cause is None
    made = Counter(name for name, _ in control.log)
    assert made.keys() >= {"mkdir", "open", "write" if "write" in made else "fsync", "connect", "execute"}
    # An unused companion is not copied: a clean store is its main alone, a WAL store has no journal.
    copied = {Path(path).name for name, path in control.log[: control.first] if name == "open"} & {
        "db", "db-wal", "db-shm", "db-journal"}
    assert copied == {"clean": {"db"}, "rollback-finished-journal": {"db", "db-journal"}}.get(
        kind, {"db", "db-wal"})
    for i, (name, path) in enumerate(control.log):
        calls, owed, cause, _ = attempt(tmp_path / f"{i}", reads, kind, "private", i, code)
        where = i, name, path, calls.failed
        if cause is None:  # mkdir(exist_ok) looks again; Windows' mkdtemp takes another name
            assert name in LOOKS or (os.name == "nt" and name == "mkdir" and code == errno.EACCES), where
            assert owed == [], where
        elif name in ("connect", "execute"):
            assert cause.sqlite_errorcode == sqlite3.SQLITE_IOERR, where
        else:
            assert cause.errno == code, where


def test_unused_journal_never_excuses_the_private_copy(tmp_path, monkeypatch):
    # The rest of a finished journal can be unreadable: a WAL-mode store does not use it.
    journal = tmp_path / "home/cron/notepad.db-journal"
    original = os.open

    def unreadable(path, *args, **kwargs):
        if path == journal:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return original(path, *args, **kwargs)

    kind = "wal-finished-journal"
    control = attempt(tmp_path / "control", "notepad", kind, "private")[0]
    first = next(i for i, (name, _) in enumerate(control.log) if name == "connect")
    monkeypatch.setattr(os, "open", unreadable)
    _, owed, cause, same = attempt(tmp_path / "home", "notepad", kind, "private", first)
    assert owed is None and cause.sqlite_errorcode == sqlite3.SQLITE_IOERR and same


def test_unreadable_identity_is_the_stores_own(tmp_path, monkeypatch):
    # Where SQLite does not resolve links, the engine refuses a store whose identity it cannot read.
    monkeypatch.setattr(home, "RESOLVES_LINKS", False)
    control, owed, cause, _ = attempt(tmp_path / "control", "notepad", "clean", "original")
    assert owed == [] and cause is None
    report = [("damaged", "notepad-open: cron/notepad.db: stored file could not be read")]
    looks = [i for i, (name, _) in enumerate(control.log[: control.first]) if name == "stat"]
    results = [attempt(tmp_path / f"{i}", "notepad", "clean", "original", i)[1:] for i in looks]
    assert all(cause is None for _, cause, _ in results) and (report, None, True) in results


def staged_scene(root, owned):
    """The pair rewrites the ledger or the queue, then the mail notice reads both.

    The execution is still queued. Without a receipt it is the one J16 entry; the queue holds one.
    """
    seed, name = root / "seed", "executions" if owned == "ledger" else "deliveries"
    (seed / "cron").mkdir(parents=True)
    for lane in ("executions", "deliveries"):
        (seed / f"cron/{lane}.db").touch()
    migrate(seed, "executions-open", "deliveries-open")
    top = root / "home"
    mail = envelope(top, "settled")
    ledger, queue, peer = (top / f"cron/{lane}.db" for lane in ("executions", "deliveries", "notepad"))
    copyfile(seed / "cron/executions.db", ledger)
    with closing(sqlite3.connect(ledger, autocommit=True)) as db:
        db.execute(
            "INSERT INTO executions(id,job_id,source,process_id,pid,status,claimed_at,delivery_outcome)"
            " VALUES ('e','j','source','process',1,'completed','earlier','queued')"
        )
        if owned == "ledger":
            db.execute("DROP INDEX idx_executions_job_claimed")
    if owned == "queue":
        copyfile(seed / "cron/deliveries.db", queue)
        with closing(sqlite3.connect(queue, autocommit=True)) as db:
            db.execute("INSERT INTO deliveries(execution_id,job_json,content,status,created_at)"
                       " VALUES ('e','{}','text','delivered','earlier')")
            db.execute("DROP TABLE delivery_tombstones")
    peer.touch()
    store = ledger if owned == "ledger" else queue
    return top, store, (ledger, *([queue] if owned == "queue" else []), peer, mail), (
        f"{name}-open", "notepad-open", "mail-drain")


def staged_attempt(root, owned, side, fail=None, code=errno.EIO):
    top, store, files, names = staged_scene(root, owned)
    before, evidence = [image(p) for p in files], detect(discover(top))
    with pytest.MonkeyPatch.context() as patched:
        calls = Calls(patched, store, side, fail, code)
        if side == "stage":
            calls.during_notice(patched)
        try:
            owed, error = migrate(top, *names, notices=True, evidence=evidence), None
        except MigrationRolledBackError as exc:
            owed, error = None, exc.__cause__
    assert (fail is None) == (calls.failed is None)
    if error is None:
        assert image(store) != before[files.index(store)] and declared(top / "cron/notepad.db")
    else:
        assert [image(p) for p in files] == before
    return calls, owed, error


def codes(exc):
    while exc is not None:
        yield getattr(exc, "sqlite_errorcode", None) or getattr(exc, "errno", None)
        exc = exc.__cause__


@pytest.mark.parametrize(
    ("side", "code"), [("stage", errno.EIO), ("stage", errno.EACCES), ("private", errno.EIO)],
    ids=["stage-EIO", "stage-EACCES", "private-EIO"],
)
@pytest.mark.parametrize("owned", ["ledger", "queue"])
def test_notice_never_takes_the_pairs_own_stage_for_an_unreadable_original(tmp_path, owned, side, code):
    # EM-06-CRON-NOTICE-STAGE-IO: the store the notice reads is the tool's own copy by then.
    control, expected, error = staged_attempt(tmp_path / "control", owned, side)
    assert error is None and len(expected) == (owned == "ledger")
    assert all("destination and run history" in text for _, text in expected)
    made = [name for name, _ in control.log]
    assert {"lstat", "open", "read"} <= set(made) if side == "stage" else {"connect", "execute"} <= set(made)
    fatal = 0
    for i, (name, path) in enumerate(control.log):
        calls, owed, error = staged_attempt(tmp_path / f"{i}", owned, side, i, code)
        where = i, name, path, calls.failed, owed, error
        if error is None:  # made up for by the next look: then the answer is the right one
            assert owed == expected, where
            assert name in LOOKS or (os.name == "nt" and name == "mkdir" and code == errno.EACCES), where
        else:
            assert (sqlite3.SQLITE_IOERR if name in ("connect", "execute") else code) in codes(error), where
            fatal += 1
    assert fatal


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR], ids=errno.errorcode.get)
@pytest.mark.parametrize("owned", ["ledger", "queue"])
def test_notice_never_takes_a_missing_stage_for_an_absent_original(tmp_path, monkeypatch, owned, code):
    root, store, files, names = staged_scene(tmp_path, owned)
    evidence, before = detect(discover(root)), [image(p) for p in files]
    key, stages, error = store.relative_to(root).as_posix(), set(), OSError(code, "stage is gone")
    opened, present, lstat, asking = View.store, mail_drain._present, Path.lstat, []

    def store_of(view, rel, **options):
        db = opened(view, rel, **options)
        if rel == key:
            stages.add(Path(db.execute("PRAGMA database_list").fetchone()[2]))
        return db

    def asked(view, rel):
        asking.append(rel)
        try:
            return present(view, rel)
        finally:
            asking.pop()

    def look(path, *args, **kwargs):
        if path in stages and asking == [key]:
            raise error
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(View, "store", store_of)
    monkeypatch.setattr(mail_drain, "_present", asked)
    monkeypatch.setattr(Path, "lstat", look)
    with pytest.raises(MigrationRolledBackError) as caught:
        migrate(root, *names, notices=True, evidence=evidence)
    assert caught.value.__cause__ is error
    monkeypatch.undo()
    assert [image(p) for p in files] == before


def test_unreadable_queue_is_no_receipt(tmp_path):
    # The original's failure stays local: the outcome is reported as missing, the pair goes on.
    top, queue, _, names = staged_scene(tmp_path / "control", "queue")
    evidence = detect(discover(top))
    assert migrate(top, *names[1:], notices=True, evidence=evidence) == []
    with pytest.MonkeyPatch.context() as patched:
        control = Calls(patched, queue, "original")
        assert migrate(top, *names[1:], notices=True, evidence=evidence) == []
    reported = 0
    for i, (name, path) in enumerate(control.log):
        top, queue, _, names = staged_scene(tmp_path / f"{i}", "queue")
        before, evidence = image(queue), detect(discover(top))
        with pytest.MonkeyPatch.context() as patched:
            calls = Calls(patched, queue, "original", i)
            owed = migrate(top, *names[1:], notices=True, evidence=evidence)
        assert calls.failed and image(queue) == before and declared(top / "cron/notepad.db")
        assert len(owed) == 1 or (owed == [] and name in LOOKS), (i, name, path)
        reported += len(owed)
    assert reported


@pytest.mark.parametrize("shape", ["no-table", "no-column", "text", "notadb"])
def test_queue_without_a_usable_receipt_is_no_receipt(tmp_path, shape):
    top, queue, _, names = staged_scene(tmp_path, "queue")
    queue.unlink()
    if shape == "notadb":
        queue.write_bytes(b"Not a database. Only fixture text.")
    else:
        with closing(sqlite3.connect(queue, autocommit=True)) as db:
            db.execute("CREATE TABLE other(x)" if shape == "no-table" else
                       f"CREATE TABLE deliveries(execution_id, status{', error' if shape == 'text' else ''})")
            if shape == "text":
                db.execute("INSERT INTO deliveries VALUES ('e', CAST(x'ff' AS TEXT), NULL)")
    before = image(queue)
    assert len(migrate(top, *names[1:], notices=True)) == 1
    assert image(queue) == before
