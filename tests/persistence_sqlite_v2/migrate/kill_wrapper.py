"""Test-only wrapper around the real ``hermes`` CLI entry for the migrate-store kill matrix, plus
the helpers the engine tests share (canonical row digests, the invariant checker, a switched home).

Run as a script: ``python kill_wrapper.py '<case json>'`` with ``HERMES_HOME`` set to a temporary home. It restores
``signal.default_int_handler`` (a nohup'd parent leaves SIGINT ignored), fixes the run clock, sets a small chunk, then
patches exactly one seam for the case and calls ``hermes_cli.main.main`` with ``case["argv"]``. When the seam fires it
writes ``case["marker"]`` and sends itself SIGKILL (exit -9) or SIGINT (the command exits 130). Nothing here ships:
the product has no flag or environment hook for any of it.

Case kinds: ``none``; ``point`` (``_engine.point(target)``); ``step`` (``_runner.step_hook(target, "entry")``);
``chunk`` (the ``n``-th chunk hook of step ``target``); ``vm`` (a progress handler on the migration connection, set at
step ``target``'s entry, firing after ``n`` VM steps); ``ddl_vm`` (the same inside ``_ddl.initialize`` of P2);
``backup_copy`` (inside the backup API copy of P1); ``checks_vm`` (a progress handler on every connection the P6 checks
open); ``func`` (entry of ``module:function``); ``config_replace`` (after the config temp file, before its replace);
``corrupt``, ``touch`` and ``write_live`` (seams at ``_engine.point(target)`` that change a staged file, or write the
live store, without killing); ``raise`` (``module:function`` raises).
``measure`` writes the VM-step count of every P3 step to ``case["measure"]``. ``inspect`` opens the store as a
gateway start would and prints what happened as JSON.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Optional
from unittest import mock

REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- shared helpers (importable, light)


def provider(home: Path) -> str:
    """``persistence.provider`` as written in ``home/config.yaml`` (``sqlite`` when absent)."""
    from utils import fast_safe_load

    path = home / "config.yaml"
    data = fast_safe_load(path.read_text()) if path.exists() else None
    section = (data or {}).get("persistence") if isinstance(data, dict) else None
    return str(section.get("provider")) if isinstance(section, dict) and section.get("provider") else "sqlite"


def write_config(home: Path, name: str) -> None:
    """The CLI's config writer, aimed at ``home`` explicitly (in-process tests run under another HERMES_HOME)."""
    from hermes_cli.config import atomic_config_write, require_readable_config_before_write

    path = home / "config.yaml"
    data = require_readable_config_before_write(path)
    if not isinstance(data.get("persistence"), dict):
        data["persistence"] = {}
    data["persistence"]["provider"] = name
    atomic_config_write(path, data)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def app_id(path: Path) -> Optional[int]:
    try:
        head = path.read_bytes()[:100]
    except FileNotFoundError:
        return None
    return int.from_bytes(head[68:72], "big") if head.startswith(b"SQLite format 3\x00") else None


def store_kind(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    from persistence.sqlite_v2 import _ddl

    if app_id(path) == _ddl.STAMPS["state.db"].application_id:
        return "v2"
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        if conn.execute("PRAGMA application_id").fetchone()[0] == _ddl.STAMPS["state.db"].application_id:
            return "v2"     # a young store holds its stamp only in its WAL
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    return "legacy" if "schema_version" in names else "unknown"


def canonical(path: Path) -> str:
    """sha256 over every row of a legacy store's ``sessions`` and ``messages``, in id order."""
    digest = hashlib.sha256()
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        for table in ("sessions", "messages"):
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
            for row in conn.execute(f"SELECT {', '.join(cols)} FROM {table} ORDER BY id"):
                digest.update(json.dumps([table, *row], default=repr).encode())
    return digest.hexdigest()


def read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def quick_check(state_db: Path) -> list[tuple]:
    """The invariant's integrity check of a case's state.db, independent of the code under test: ``PRAGMA quick_check``
    on a read-write connection to a scratch copy this helper makes of the file and of the ``-wal`` or ``-journal``
    beside it, so the case's own files are never opened. Read-write because SQLite 3.44.6 checks an FTS5 inverted index
    by writing to it and answers every FTS5 table of a sound file as unverifiable on a read-only connection."""
    with tempfile.TemporaryDirectory(prefix="kill-matrix-check-") as scratch:
        copy = Path(scratch) / state_db.name
        shutil.copyfile(state_db, copy)  # a missing state.db raises, never a fresh empty file that passes
        for suffix in ("-wal", "-journal"):
            if Path(f"{state_db}{suffix}").exists():
                shutil.copyfile(f"{state_db}{suffix}", f"{copy}{suffix}")
        with closing(sqlite3.connect(str(copy), isolation_level=None)) as conn:
            return conn.execute("PRAGMA quick_check").fetchall()


def invariant(home: Path) -> list[str]:
    """The kill-matrix invariant: the violations found, [] when it holds.

    ``persistence.provider == 'sqlite-v2'`` implies ``CHECKS.json.all_pass`` and a staged fingerprint equal to the
    sha256 of the sqlite-v2 files now in the home; ``home/state.db`` always exists and is a complete store of the kind
    the config names, or of the other kind only while ``SWITCH.json`` or ``ROLLBACK.json`` is at ``replaced``, or at
    ``linked`` once the staged file has taken the name (the window the sqlite-v2 store's refusal of an older Hermes
    covers)."""
    from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout

    out = []
    work = home / "state.db.v2-migration"
    configured = provider(home)
    state_db = home / "state.db"
    kind = store_kind(state_db)
    switch = (read_json(work / "SWITCH.json") or {}).get("state")
    rollback = (read_json(home / "state.db.v2-rollback" / "ROLLBACK.json") or {}).get("state")
    layout = Layout(home)
    if switch == "linked" and not layout.staged("state.db").exists():
        switch = "replaced"
    if rollback == "linked" and not (layout.rollback_staging.exists() or (layout.rollback_work / "state.db").exists()):
        rollback = "replaced"
    if kind is None:
        return [f"{state_db} is missing"]
    if kind == "unknown":
        out.append(f"{state_db} is neither a legacy nor a sqlite-v2 store")
    check = quick_check(state_db)
    if check != [("ok",)]:
        out.append(f"{state_db} fails quick_check: {check[:3]}")
    if configured == "sqlite-v2":
        if kind == "v2":
            checks = read_json(work / "CHECKS.json")
            if not checks or not checks.get("all_pass"):
                out.append("config names sqlite-v2 without a passing CHECKS.json")
            else:
                live = {name: sha(home / name) for name in V2_FILES if (home / name).exists()}
                if live != checks.get("staged_fingerprint"):
                    out.append("config names sqlite-v2 but the sqlite-v2 files differ from CHECKS.staged_fingerprint")
        elif rollback != "replaced":
            out.append(f"config names sqlite-v2 over a {kind} state.db outside the rollback's replaced window")
    elif configured == "sqlite":
        if kind == "v2" and switch != "replaced":
            out.append(f"config names sqlite over a sqlite-v2 state.db outside the switch's replaced window ({switch})")
    else:
        out.append(f"unknown provider {configured!r}")
    return out


def make_switched(home: Path, writer=write_config) -> dict[str, Any]:
    """Turn a legacy fixture home into a switched one without the forward steps: backup, blank staged sqlite-v2 files
    (P2), P5, a CHECKS.json over them, the real switch. For tests of the switch and the restore mechanics."""
    from persistence.sqlite_v2.migrate import _backup, _engine, _ledger, _preflight, _stage, _switch
    from persistence.sqlite_v2.migrate._layout import Layout

    layout = Layout(home)
    source = _preflight.identity(layout.state_db)
    backup_dir = layout.backup_dir(1_760_000_000.0)
    manifest = _backup.take(layout.state_db, backup_dir, source)
    _stage.create_files(layout, backup_dir / "state.db", now=1_760_000_000.0)
    fingerprint = _engine._finalize(layout)
    checks = {"all_pass": True, "checks": [], "staged_fingerprint": fingerprint}
    _ledger.write(layout.checks_json, checks)
    led = {"run_id": "synthetic", "started_at": 1_760_000_000.0, "source": source, "phase": "P8",
           "backup": {"dir": backup_dir.name, "sha256": manifest["sha256"]}, "phases": {}, "previous_backups": []}
    _ledger.write(layout.migration_json, led)
    # Setup, not the subject: the holder scan of a pytest process walks every host process's open files and the
    # suite's live-home guard fails it closed when one has a file under the real Hermes home.
    with mock.patch.object(_switch, "check_holders", lambda _paths: None), \
            mock.patch.object(_switch, "check_v2_holders", lambda _path: None):
        _switch.forward(layout, checks=checks, source=source, identity_of=_preflight.identity,
                        write_provider=lambda name: writer(home, name))
    led["phase"] = "done"
    _ledger.write(layout.migration_json, led)
    return {"backup": backup_dir, "manifest": manifest, "fingerprint": fingerprint}


def build_template(home: Path) -> Path:
    """The legacy fixture at ``home``, closed and checkpointed so a byte copy of the directory is a quiet store."""
    import persistence_assembly

    from tests.persistence_sqlite_v2.migrate import legacy_fixture

    legacy_fixture.build(home)
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home


def copy_home(template: Path, home: Path) -> Path:
    import shutil

    shutil.copytree(template, home)
    return home


def run(home: Path, case: dict[str, Any], *, stdin: Optional[str] = None, timeout: float = 180):
    """Run this wrapper in a subprocess on ``home``: ``case`` as above (``argv`` defaults to a plain
    ``sessions migrate-store --yes``). Returns the CompletedProcess with ``seconds`` set."""
    import subprocess
    import time

    case = {"kind": "none", "argv": ["sessions", "migrate-store", "--yes"], "clock": 1_790_000_000.0, "chunk": 3,
            **case}
    env = {**os.environ, "HERMES_HOME": str(home), "HOME": str(home.parent / "userhome")}
    env.pop("PYTHONSTARTUP", None)
    started = time.monotonic()
    done = subprocess.run([sys.executable, str(Path(__file__)), json.dumps(case)], env=env, cwd=str(REPO),
                          input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout, check=False)
    if os.name == "nt" and done.returncode == 9:
        done.returncode = -9  # Windows: a TerminateProcess kill exits 9; the tests name a killed process -9
    done.seconds = round(time.monotonic() - started, 2)  # type: ignore[attr-defined]
    return done


# ---------------------------------------------------------------- the subprocess side


class _Case:
    def __init__(self, case: dict[str, Any]) -> None:
        self.case = case
        self.current_step: Optional[str] = None
        self.fired = False

    def fire(self, where: str) -> None:
        if self.fired:
            return
        self.fired = True
        marker = self.case.get("marker")
        if marker:
            Path(marker).write_text(json.dumps({"where": where, "step": self.current_step}))
        if os.name == "nt":  # Windows has no SIGKILL: TerminateProcess (exit 9) for a kill, the Ctrl-C handler for an interrupt
            signal.raise_signal(signal.SIGINT) if self.case.get("signal") == "INT" else os.kill(os.getpid(), 9)
            return
        os.kill(os.getpid(), signal.SIGINT if self.case.get("signal") == "INT" else signal.SIGKILL)

    def after_vm_steps(self, conn: sqlite3.Connection, n: int, where: str) -> None:
        """Fire after ``n`` VM steps on ``conn`` counted across statements (SQLite's own progress counter restarts
        with every statement, so a handler with period ``n`` never fires inside a step made of short ones)."""
        seen = [0]

        def tick() -> int:
            seen[0] += 1
            if seen[0] >= n:
                self.fire(where)
            return 0

        conn.set_progress_handler(tick, 1)


def _install(case: dict[str, Any]) -> None:
    from persistence.sqlite_v2.migrate import _engine, _reverse, _runner, _stage

    state = _Case(case)
    kind, target, n = case.get("kind", "none"), case.get("target"), int(case.get("n") or 1)
    chunk = int(case.get("chunk", 3))
    _engine._clock = lambda: float(case.get("clock", 1_790_000_000.0))
    original_migrate = _stage.migrate
    _stage.migrate = lambda layout, source, **kw: original_migrate(layout, source, **{**kw, "chunk": chunk})
    original_reverse = _reverse.reverse_build
    _reverse.reverse_build = lambda v2_dir, target, **kw: original_reverse(v2_dir, target, **{**kw, "chunk": chunk})
    conns: list[sqlite3.Connection] = []
    original_open = _stage.open_attached

    def open_attached(*args, **kwargs):
        conn = original_open(*args, **kwargs)
        conns.append(conn)
        return conn

    _stage.open_attached = open_attached
    original_hook = _runner.step_hook
    chunks: dict[str, int] = {}
    counts: dict[str, int] = {}

    def step_hook(name: str, where: str) -> None:
        state.current_step = name
        if kind == "step" and name == target and where == "entry":
            state.fire(f"{name}:{where}")
        if kind == "chunk" and name == target and where.startswith("chunk:"):
            chunks[name] = chunks.get(name, 0) + 1
            if chunks[name] == n:
                state.fire(f"{name}:{where}")
        if kind == "vm" and name == target and where == "entry" and conns:
            state.after_vm_steps(conns[-1], n, f"{name}:vm{n}")
        if kind == "measure" and conns and where == "entry":
            def tick() -> int:
                counts[name] = counts.get(name, 0) + 1
                return 0

            conns[-1].set_progress_handler(tick, 1)
        original_hook(name, where)

    _runner.step_hook = step_hook
    if kind == "measure":
        import atexit

        atexit.register(lambda: Path(case["measure"]).write_text(json.dumps(counts)))

    at_point = {
        "point": state.fire,
        "corrupt": lambda _name: _corrupt(Path(case["home"])),
        "touch": lambda _name: _touch(Path(case["home"])),
        "write_live": lambda _name: write_live(Path(case["home"])),
    }.get(kind)

    def point(name: str) -> None:
        if name == target and at_point is not None:
            at_point(name)

    _engine.point = point
    if kind == "ddl_vm":
        from persistence.sqlite_v2 import _ddl

        original_initialize = _ddl.initialize

        def initialize(conn, name, **kwargs):
            if name == target:
                state.after_vm_steps(conn, n, f"ddl:{name}:vm{n}")
            return original_initialize(conn, name, **kwargs)

        _ddl.initialize = initialize
    if kind == "backup_copy":
        from persistence.sqlite.admin import _backup as legacy_backup

        for attr in ("_wal_copy_until_deadline", "_stepped_rollback_journal_copy"):
            original = getattr(legacy_backup, attr)

            def copy(conn, backup_conn, progress, _original=original):
                result = _original(conn, backup_conn, lambda *a: (progress(*a), state.fire("backup:progress")))
                state.fire("backup:returned")
                return result

            setattr(legacy_backup, attr, copy)
    if kind == "checks_vm":
        from persistence.sqlite_v2.migrate import _checks

        original_checks = _checks.run_checks

        def run_checks(*args, **kwargs):
            real = sqlite3.connect

            def connect(*a, **k):
                conn = real(*a, **k)
                state.after_vm_steps(conn, n, f"checks:vm{n}")
                return conn

            sqlite3.connect = connect
            try:
                return original_checks(*args, **kwargs)
            finally:
                sqlite3.connect = real

        _checks.run_checks = run_checks
    if kind == "func":
        import importlib

        module_name, attr = str(target).split(":")
        module = importlib.import_module(module_name)
        original_func = getattr(module, attr)
        setattr(module, attr, lambda *a, **k: (state.fire(str(target)), original_func(*a, **k))[1])
    if kind == "raise":
        import importlib

        module_name, attr = str(target).split(":")

        def fail(*_a, **_k):
            raise RuntimeError(f"injected failure in {target}")

        setattr(importlib.import_module(module_name), attr, fail)
    if kind == "config_replace":
        from utils import files

        original_replace = files.atomic_replace

        def atomic_replace(tmp_path, dest):
            if str(dest).endswith("config.yaml"):
                state.fire("config:replace")
            return original_replace(tmp_path, dest)

        files.atomic_replace = atomic_replace


def _corrupt(home: Path) -> None:
    """Delete one migrated row from the staged state.db (the P6 negative control)."""
    staged = home / "state.db.v2-migration" / "staged" / "state.db"
    with closing(sqlite3.connect(str(staged), isolation_level=None)) as conn:
        for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'").fetchall():
            conn.execute(f'DROP TRIGGER "{name}"')
        (victim,) = conn.execute("SELECT MAX(id) FROM messages WHERE kind = 'message'").fetchone()
        for table, column in (("parts", "message_id"), ("reactions", "message_id"), ("messages", "id")):
            conn.execute(f"DELETE FROM {table} WHERE {column} = ?", (victim,))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def write_live(home: Path) -> None:
    """A write to the live legacy store after the backup (the stale-run rule's trigger)."""
    with closing(sqlite3.connect(str(home / "state.db"), isolation_level=None)) as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES ('kill-test-late-write', 'x')")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _touch(home: Path) -> None:
    """Change a staged file after the checks ran (P7 then refuses the changed file)."""
    staged = home / "state.db.v2-migration" / "staged" / "projections.db"
    with closing(sqlite3.connect(str(staged), isolation_level=None)) as conn:
        conn.execute("CREATE TABLE touched_after_checks(x)")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _inspect(home: Path) -> dict[str, Any]:
    """Open the store as a gateway start does and report what happened; a sqlite-v2 state.db under config sqlite must
    refuse without writing."""
    import persistence_assembly

    state_db = home / "state.db"
    before = None
    if store_kind(state_db) == "v2":
        with closing(sqlite3.connect(f"{state_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            before = sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master"))
    out: dict[str, Any] = {"kind": store_kind(state_db), "provider": provider(home)}
    try:
        with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True):
            out["opened"] = True
    except Exception as exc:  # the outcome is the result
        out["opened"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    persistence_assembly.close_all_stores()
    if before is not None:
        with closing(sqlite3.connect(f"{state_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            out["v2_objects_unchanged"] = before == sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master"))
    if out["kind"] == "legacy":
        out["canonical"] = canonical(state_db)
    return out


def main() -> int:
    case = json.loads(sys.argv[1])
    sys.path.insert(0, str(REPO))
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if case.get("kind") == "inspect":
        print(json.dumps(_inspect(Path(os.environ["HERMES_HOME"]))))
        return 0
    _install(case)
    sys.argv = ["hermes", *case["argv"]]
    from hermes_cli.main import main as hermes_main

    rc = hermes_main()
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
