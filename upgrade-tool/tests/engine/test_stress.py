"""Coordinator acceptance test: randomized, model-checked crash consistency of the engine.

For each seed a random tree and a random chain of migrations are generated. The test checks that

* a step reads its own writes through the overlay exactly as a plain in-memory model predicts;
* the committed tree equals the model;
* after a crash at a random journal record or inside a random commit operation, recovery leaves
  the tree byte-identical to the state before or after the interrupted migration, never between;
* the interrupted run can be resumed to the same final state as an uninterrupted one;
* rollback, also when interrupted, restores the original tree byte for byte, sidecars included.

``HERMES_UPGRADE_STRESS_SEEDS`` raises the number of seeds (default 2).
"""

import hashlib
import os
import random
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import finalize, recover, rollback, run, status

MIGRATIONS = 3
PROTECTED = {"", "profiles", "profiles/p1"}
SIDECARS = ("-wal", "-shm", "-journal")


class Quiet:
    def __getattr__(self, name):
        return lambda *a, **kw: None


class Model:
    """What the tree must look like; paths are POSIX strings relative to the root home."""

    def __init__(self):
        self.dirs: set[str] = {""}
        self.files: dict[str, bytes] = {}
        self.stores: dict[str, list[int]] = {}
        self.counter = 0

    def nodes(self) -> set[str]:
        return self.dirs | set(self.files) | set(self.stores)

    def children(self, d: str) -> list[str]:
        prefix = d + "/" if d else ""
        return sorted(p for p in self.nodes() if p and p.startswith(prefix) and "/" not in p[len(prefix):])

    def add_parents(self, p: str) -> None:
        while "/" in p:
            p = p.rsplit("/", 1)[0]
            self.dirs.add(p)

    def fresh(self, rng: random.Random, *, avoid: str | None = None) -> str:
        """A path that does not exist, under an existing directory or under new directories."""
        # Not directly under ``profiles``: every directory there is a profile home to the engine.
        dirs = sorted(d for d in self.dirs - {"profiles"}
                      if avoid is None or not (d == avoid or d.startswith(avoid + "/")))
        parent = rng.choice(dirs)
        for _ in range(rng.choice((0, 0, 1, 2))):
            self.counter += 1
            parent = f"{parent}/d{self.counter}" if parent else f"d{self.counter}"
        self.counter += 1
        return f"{parent}/n{self.counter}" if parent else f"n{self.counter}"

    def subtree(self, p: str) -> list[str]:
        return [q for q in self.nodes() if q == p or q.startswith(p + "/")]

    def remove(self, p: str) -> None:
        for q in self.subtree(p):
            self.dirs.discard(q)
            self.files.pop(q, None)
            self.stores.pop(q, None)

    def move(self, a: str, b: str) -> None:
        self.add_parents(b)
        for q in self.subtree(a):
            new = b + q[len(a):]
            if q in self.dirs:
                self.dirs.remove(q)
                self.dirs.add(new)
            elif q in self.files:
                self.files[new] = self.files.pop(q)
            else:
                self.stores[new] = self.stores.pop(q)


def initial(rng: random.Random) -> Model:
    m = Model()
    m.dirs |= {"a", "a/b", "c", "profiles", "profiles/p1", "empty"}
    for p in ("top.txt", "a/one", "a/b/two", "a/b/three", "c/four", "profiles/p1/five", "config.yaml",
              "state.json"):
        m.files[p] = rng.randbytes(rng.randint(0, 48))
    m.files["config.yaml"] = b"key: value\n"
    m.files["state.json"] = b'{"k": 1}\n'
    m.stores["wal.db"] = [1, 2]
    m.stores["a/journal.db"] = [7]
    m.stores["a/b/moved.db"] = [9]
    return m


def build(root: Path, m: Model, scratch: Path) -> None:
    for d in sorted(m.dirs):
        (root / d).mkdir(parents=True, exist_ok=True)
    for p, data in m.files.items():
        (root / p).write_bytes(data)
    for n, (p, rows) in enumerate(sorted(m.stores.items())):
        wal = "journal" not in p
        tmp = scratch / f"seed{n}.db"
        # Kept open while copying, so a WAL store keeps a non-empty -wal like a killed Hermes leaves.
        with closing(sqlite3.connect(tmp, autocommit=True)) as c:
            if wal:
                c.execute("pragma journal_mode=wal")
                c.execute("pragma wal_autocheckpoint=0")
            c.execute("create table t(x)")
            c.executemany("insert into t values(?)", [(r,) for r in rows])
            for suffix in ("", "-wal", "-shm"):
                if Path(f"{tmp}{suffix}").exists():
                    shutil.copyfile(f"{tmp}{suffix}", f"{root / p}{suffix}")
        if wal:
            assert Path(f"{root / p}-wal").stat().st_size > 0


def script(rng: random.Random, m: Model) -> list[tuple]:
    """Random valid operations for one migration; ``m`` is advanced to the expected result."""
    ops: list[tuple] = []
    for _ in range(rng.randint(3, 12)):
        kind = rng.choice(("write", "write", "create", "create", "remove", "move", "move", "store", "store"))
        if kind == "write" and m.files:
            p = rng.choice(sorted(m.files))
            if not p.endswith((".yaml", ".json")):
                m.files[p] = rng.randbytes(rng.randint(0, 48))
            ops.append(("write", p, m.files[p].hex()))
        elif kind == "create":
            p = m.fresh(rng)
            m.add_parents(p)
            m.files[p] = rng.randbytes(rng.randint(0, 48))
            ops.append(("create", p, m.files[p].hex()))
        elif kind == "remove":
            candidates = sorted(p for p in (m.dirs | set(m.files)) - PROTECTED
                                if not any(s == p or s.startswith(p + "/") for s in ("profiles/p1",)))
            if candidates:
                p = rng.choice(candidates)
                m.remove(p)
                ops.append(("remove", p))
        elif kind == "move":
            candidates = sorted(p for p in (m.dirs | set(m.files)) - PROTECTED)
            if candidates:
                a = rng.choice(candidates)
                b = m.fresh(rng, avoid=a)
                m.move(a, b)
                ops.append(("move", a, b))
        elif kind == "store":
            if m.stores and rng.random() < 0.8:
                p = rng.choice(sorted(m.stores))
            else:
                p = m.fresh(rng) + ".db"
                m.add_parents(p)
                m.stores[p] = []
            value = rng.randint(0, 10**6)
            m.stores[p].append(value)
            ops.append(("store", p, value))
    return ops


def plan(seed: int) -> tuple[Model, list[list[tuple]], list[Model]]:
    """The initial model, one op script per migration, and the model after each migration."""
    import copy

    rng = random.Random(seed)
    m = initial(rng)
    start = copy.deepcopy(m)
    scripts, after = [], []
    for k in range(MIGRATIONS):
        scripts.append(script(rng, m))
        for home in ("", "profiles/p1/"):
            m.files[home + "stamp"] = f"m{k}".encode()
        after.append(copy.deepcopy(m))
    return start, scripts, after


def store_rows(conn: sqlite3.Connection) -> list[int]:
    return [r[0] for r in conn.execute("select x from t order by rowid")]


def check_view(h, m: Model, rng: random.Random) -> None:
    """The overlay must answer reads exactly like the model."""
    for p in rng.sample(sorted(m.files), k=min(4, len(m.files))):
        assert h.is_file(p) and h.exists(p) and not h.is_dir(p), p
        assert h.read_bytes(p) == m.files[p], p
    for d in rng.sample(sorted(m.dirs), k=min(4, len(m.dirs))):
        if d:
            assert h.is_dir(d) and h.exists(d) and not h.is_file(d), d
        listed = [c for c in h.iterdir(d) if not c.endswith(SIDECARS)]
        assert listed == m.children(d), (d, listed, m.children(d))
    for p in sorted(m.stores):
        assert h.store_exists(p), p


def migrations(seed: int) -> list[Migration]:
    import copy

    start, scripts, after = plan(seed)
    result = []
    for k, ops in enumerate(scripts):
        before = after[k - 1] if k else start

        def apply(ctx, ops=ops, before=before, k=k):
            m = copy.deepcopy(before)
            rng = random.Random(seed * 1000 + k)
            h = ctx.home
            for op in ops:
                match op:
                    case ("write", p, data):
                        h.write_bytes(p, bytes.fromhex(data))
                        m.files[p] = bytes.fromhex(data)
                    case ("create", p, data):
                        h.create(p).write_bytes(bytes.fromhex(data))
                        m.add_parents(p)
                        m.files[p] = bytes.fromhex(data)
                    case ("remove", p):
                        h.remove(p)
                        m.remove(p)
                    case ("move", a, b):
                        h.move(a, b)
                        m.move(a, b)
                    case ("store", p, value):
                        db = h.store(p)
                        db.execute("create table if not exists t(x)")
                        db.execute("insert into t values(?)", (value,))
                        m.add_parents(p)
                        m.stores.setdefault(p, []).append(value)
                        assert store_rows(db) == m.stores[p], p
                check_view(h, m, rng)

        def stamp(ctx, k=k):
            ctx.home.write_bytes("stamp", f"m{k}".encode())

        result.append(Migration(f"r{k}", f"r{k + 1}", (
            Step("ops", "random operations", "root", lambda c: True, apply),
            Step("stamp", "stamp every home", "each-home", lambda c: True, stamp),
        )))
    return result


def digest(root: Path) -> tuple[dict, frozenset]:
    files, dirs = {}, set()
    for directory, children, names in root.walk():
        children[:] = [c for c in children if c != ".upgrade"]
        assert not any(c.startswith(".hermes-upgrade-") for c in children), directory
        dirs.add(directory.relative_to(root).as_posix())
        for n in names:
            p = directory / n
            files[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files, frozenset(dirs)


def assert_matches_model(root: Path, m: Model) -> None:
    files, dirs = digest(root)
    assert dirs == {d or "." for d in m.dirs}, (sorted(dirs), sorted(m.dirs))
    plain = {p for p in files if not p.endswith(SIDECARS)}
    assert plain == set(m.files) | set(m.stores)
    for p, data in m.files.items():
        assert (root / p).read_bytes() == data, p
    for n, (p, rows) in enumerate(m.stores.items()):
        # Read through a private copy: an untouched store still has its data in the -wal sidecar,
        # which immutable=1 would ignore and which any ordinary open of the original would modify.
        probe = root / ".upgrade" / "test-probe" / str(n)
        probe.mkdir(parents=True)
        for suffix in ("", *SIDECARS):
            if Path(f"{root / p}{suffix}").exists():
                shutil.copyfile(f"{root / p}{suffix}", probe / f"db{suffix}")
        with closing(sqlite3.connect(probe / "db", autocommit=True)) as c:
            assert store_rows(c) == rows, p
    shutil.rmtree(root / ".upgrade" / "test-probe")


def remaining(root: Path, seed: int) -> list[Migration]:
    installation = discover(root)
    recover(installation, reporter=Quiet())
    return migrations(seed)[len(status(installation).committed):]


def child(root: Path, seed: int, command: str, **hooks: int) -> int:
    env = os.environ | {"HERMES_UPGRADE_" + k: str(v) for k, v in hooks.items()}
    return subprocess.run([sys.executable, __file__, str(root), str(seed), command], env=env, timeout=60,
                          capture_output=True, text=True).returncode


def journal(root: Path) -> list[dict]:
    return Journal(root / ".upgrade" / "journal.jsonl").records


SEEDS = range(int(os.environ.get("HERMES_UPGRADE_STRESS_SEEDS", "2")))


@pytest.mark.parametrize("seed", SEEDS)
def test_random_chain_is_crash_consistent(seed: int, tmp_path: Path) -> None:
    start, _, after = plan(seed)
    original = tmp_path / "original"
    original.mkdir()
    build(original, start, tmp_path)
    states = [digest(original)]

    gold = tmp_path / "gold"
    shutil.copytree(original, gold)
    installation = discover(gold)
    for k, migration in enumerate(migrations(seed)):
        run(installation, [migration], reporter=Quiet(), evidence=None)
        states.append(digest(gold))
        assert_matches_model(gold, after[k])
    records = journal(gold)
    op_counts = [len(r["data"]["operations"]) for r in records if r["type"] == "COMMIT_INTENT"]

    rng = random.Random(seed)
    trials: list[dict[str, int]] = [{"CRASH_AFTER": s} for s in rng.sample(range(1, len(records) + 1),
                                                                             k=min(10, len(records)))]
    trials += [{"CRASH_IN_OP": n} for n in rng.sample(range(max(op_counts)), k=min(6, max(op_counts)))]
    for index, hook in enumerate(trials):
        root = tmp_path / f"trial{index}"
        shutil.copytree(original, root)
        code = child(root, seed, "run", **hook)
        assert code in (0, 70), (hook, code)
        installation = discover(root)
        recover(installation, reporter=Quiet())
        intents = sum(r["type"] == "COMMIT_INTENT" for r in journal(root))
        assert digest(root) == states[intents], (seed, hook, "recovered state is neither before nor after")

        run(installation, remaining(root, seed), reporter=Quiet(), evidence=None)
        assert digest(root) == states[-1], (seed, hook, "resumed run differs from uninterrupted run")
        assert_matches_model(root, after[-1])

        if index % 2:
            code = child(root, seed, "rollback", CRASH_AFTER=len(journal(root)) + rng.randint(1, 8))
            assert code in (0, 70), (hook, code)
            recover(installation, reporter=Quiet())
            if status(installation).committed:
                rollback(installation, reporter=Quiet())
        else:
            rollback(installation, reporter=Quiet())
        assert digest(root) == states[0], (seed, hook, "rollback did not restore the original bytes")

        if index == 0:
            run(installation, migrations(seed), reporter=Quiet(), evidence=None)
            assert digest(root) == states[-1]
            finalize(installation)
            assert not list((root / ".upgrade").glob("txn-*"))
            rollback(installation, reporter=Quiet())
            assert digest(root) == states[-1]
        shutil.rmtree(root)


@pytest.mark.parametrize("seed", SEEDS)
def test_rollback_from_every_intermediate_state(seed: int, tmp_path: Path) -> None:
    start, _, _ = plan(seed)
    original = tmp_path / "original"
    original.mkdir()
    build(original, start, tmp_path)
    pre = digest(original)
    for count in range(1, MIGRATIONS + 1):
        root = tmp_path / f"upto{count}"
        shutil.copytree(original, root)
        installation = discover(root)
        run(installation, migrations(seed)[:count], reporter=Quiet(), evidence=None)
        rollback(installation, reporter=Quiet())
        assert digest(root) == pre, (seed, count)


if __name__ == "__main__":
    root_arg, seed_arg, command = sys.argv[1:]
    target = discover(Path(root_arg))
    if command == "rollback":
        rollback(target, reporter=Quiet())
    else:
        run(target, remaining(Path(root_arg), int(seed_arg)), reporter=Quiet(), evidence=None)
