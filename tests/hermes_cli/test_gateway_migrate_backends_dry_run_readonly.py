"""``hermes gateway migrate --backends --apply --dry-run [--json]`` run for real changes nothing on the host.

A scratch account (``HOME``, a ``HERMES_HOME`` inside it, optionally a hand-written systemd user unit file
under ``~/.config/systemd/user``) and a real old backend: ``hermes serve`` started by hand in that home. The
CLI runs as a child process, as a user types it. The snapshot is taken right before the first dry run, once
the backend is up and has answered ``GET /api/health`` without creating an install ID,
and main's report has run twice (a fresh
home's first two commands create its layout and then the install lock). The dry runs must leave every file
under the account (bytes, mode, mtime), every directory (existence, mode) and the backend's process and
install id as they were. Directory mtimes are not compared: the running backend creates and removes its
own temporary files in its home while it runs, dry run or not.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from gateway.status import get_process_start_time
from tests.hermes_cli.live_gateway import REPO_ROOT, free_port, home_env, write_config
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")  # a scratch POSIX account with a systemd user unit dir

_UNIT = """[Unit]
Description=Hermes backend (written by hand from the docs)

[Service]
ExecStart=%h/.local/bin/hermes serve --host 127.0.0.1 --port 9119
Restart=always

[Install]
WantedBy=default.target
"""


# Not compared: main's passive update-check cache (written asynchronously on serve startup) and
# SQLite WAL sidecars for ``shared-state.db`` (created and unlinked by the live serve process while
# reading the shared store; ``shared-state.db`` itself remains strictly compared).
_NOT_COMPARED = (
    Path("hermes-home", "source-checks"),
    Path("hermes-home", "shared-state.db-wal"),
    Path("hermes-home", "shared-state.db-shm"),
)


def _sqlite_logical_snapshot(path: Path) -> tuple:
    """Schema and every table's rows in *path*, read through SQLite (includes uncheckpointed WAL frames).
    ``rootpage`` is left out of the schema: SQLite may move b-trees without a logical change."""
    with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)) as conn:
        schema = sorted(conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master").fetchall(), key=repr)
        tables = sorted(name for kind, name, _tbl, _sql in schema if kind == "table")
        rows = tuple(
            (name, sorted(conn.execute(f'SELECT * FROM "{name}"').fetchall(), key=repr))
            for name in tables
        )
        return tuple(schema), rows


def _snapshot(root: Path) -> dict:
    """Every path under *root* except ``_NOT_COMPARED``: files (and links) by mode, size, mtime and content;
    directories by mode; ``shared-state.db`` also by its logical SQLite schema and rows so WAL writes cannot hide."""
    seen = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(rel == skip or skip in rel.parents for skip in _NOT_COMPARED):
            continue
        st = path.lstat()
        if path.is_dir() and not path.is_symlink():
            seen[str(rel)] = ("dir", st.st_mode)
        else:
            content = os.readlink(path) if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest()
            extra = _sqlite_logical_snapshot(path) if rel == Path("hermes-home", "shared-state.db") else None
            seen[str(rel)] = (st.st_mode, st.st_size, st.st_mtime_ns, content, extra)
    return seen


def _status(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as resp:
            return json.loads(resp.read())
    except OSError:
        return None


def _hermes(env, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", "gateway", "migrate", "--backends", *argv],
                          cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=180, check=False)


@pytest.fixture(params=[False, True], ids=["serve-by-hand", "plus-a-user-unit-file"])
def scratch(tmp_path, request):
    user = tmp_path / "user"
    # Not the account's default home: a host's own unpinned dashboard unit (one that sets no HERMES_HOME)
    # counts as a backend of the default home, and this test must see only its own scratch backend.
    home = user / "hermes-home"
    home.mkdir(parents=True, mode=0o700)
    # The old backend the migration is for runs its chats in its own process. Under the default
    # (``dashboard.sessions: gateway``) this serve would start the home's gateway, which keeps writing its
    # own state, log and cron files while the snapshots are compared: none of that is the dry run's doing.
    write_config(home, {"dashboard": {"sessions": "legacy"}})
    (home / ".env").write_text("HERMES_DASHBOARD_BASIC_AUTH_USERNAME=scratch-user\n", encoding="utf-8")
    os.chmod(home / ".env", 0o600)
    if request.param:  # a unit file copied from the docs; systemctl may list it from the scratch config dir
        units = user / ".config" / "systemd" / "user"
        units.mkdir(parents=True)
        (units / "hermes-dashboard.service").write_text(_UNIT, encoding="utf-8")
    env = home_env(home, user)
    env["XDG_CONFIG_HOME"] = str(user / ".config")
    port = free_port()
    log_path = tmp_path / "serve.log"
    with log_path.open("w") as log:
        old = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", "serve", "--host", "127.0.0.1",
                                "--port", str(port)], cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until(lambda: old.poll() is not None or _status(port) is not None, timeout=120,
                       what="the old backend answers /api/health")
            assert old.poll() is None, log_path.read_text()
            yield user, env, old, port, request.param
        finally:
            old.kill()
            old.wait(timeout=10)


def _settled(env) -> subprocess.CompletedProcess:
    """Run main's report twice (startup bookkeeping of a fresh home); the second run's result."""
    _hermes(env)
    return _hermes(env)


def test_the_dry_run_changes_no_file_unit_config_or_process(scratch):
    user, env, old, port, _with_unit = scratch
    report = _settled(env)
    assert report.returncode in (0, 3), report.stdout + report.stderr
    assert f"--port {port}" in report.stdout
    born, answer = get_process_start_time(old.pid), _status(port)
    assert born is not None and answer is not None and answer.get("ok")
    home = Path(env["HERMES_HOME"])
    # CLI startup can already have minted install_id. Preserve its observed state, not an assumed one.
    (home / "gateway.pid").write_text('{"pid":0}', encoding="utf-8")
    before = _snapshot(user)

    text = _hermes(env, "--apply", "--dry-run")
    as_json = _hermes(env, "--apply", "--dry-run", "--json")
    preview = _hermes(env)
    # Other processes on this machine can come and go between scans. Compare this home's move.
    assert "Serve/dashboard background services" in preview.stdout
    assert "Backend migration plan (dry run — nothing changed)" in preview.stdout
    assert f"a process started by hand, pid {old.pid} on 127.0.0.1:{port}" in preview.stdout
    assert f"the gateway's Webapp on 127.0.0.1:{port}" in preview.stdout

    assert _snapshot(user) == before
    assert old.poll() is None and get_process_start_time(old.pid) == born
    assert (_status(port) or {}).get("ok")
    assert text.stdout.startswith("Backend migration plan (dry run — nothing changed)"), text.stdout + text.stderr
    assert f"a process started by hand, pid {old.pid} on 127.0.0.1:{port}" in text.stdout
    plan = json.loads(as_json.stdout)
    assert plan["applied"] is False and plan["dry_run"] is True and plan["plan"]["old_backend"]["pid"] == old.pid
    # 0, or 3 where this host's own user systemd cannot be driven from a test child (a gateway preflight blocker)
    assert text.returncode == as_json.returncode and text.returncode in (0, 3)
    assert preview.returncode == text.returncode


@pytest.mark.parametrize("write", [
    "CREATE INDEX kv_v ON kv(v)",
    "INSERT INTO kv VALUES ('b', '2')",
], ids=["schema-only", "row"])
def test_snapshot_sees_a_write_still_in_the_wal(tmp_path, write):
    """The excluded WAL sidecar cannot hide a committed, uncheckpointed write to ``shared-state.db``."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    db = home / "shared-state.db"
    with contextlib.closing(sqlite3.connect(db, isolation_level=None)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
        writer.execute("INSERT INTO kv VALUES ('a', '1')")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before, main_bytes = _snapshot(tmp_path), db.read_bytes()

        writer.execute(write)  # the open writer keeps the frame in the WAL, out of the main file

        assert db.read_bytes() == main_bytes
        assert _snapshot(tmp_path) != before


@pytest.mark.parametrize("scratch", [False], indirect=True, ids=["serve-by-hand"])
def test_status_and_restore_without_a_migration_change_nothing(scratch):
    """The other entry points that never change a home without a migration. (A real ``--apply`` is not run
    here: on this machine it would install a gateway service; the engine's tests drive it on a fake host.)"""
    user, env, old, port, _with_unit = scratch
    assert _settled(env).returncode in (0, 3)
    before = _snapshot(user)

    status = _hermes(env, "--status", "--json")
    restore = _hermes(env, "--restore", "--yes")

    assert status.returncode == 0 and json.loads(status.stdout)["state"] == "none"
    assert restore.returncode == 3 and "Nothing to restore: no migration recorded" in restore.stdout
    assert _snapshot(user) == before and old.poll() is None and _status(port) is not None
