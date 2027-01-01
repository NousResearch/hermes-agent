"""Behavioral tests for the SQLite backend import and state.db access guard."""

from __future__ import annotations

import importlib.util
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci" / "check_backend_imports.py"
_SPEC = importlib.util.spec_from_file_location("check_backend_imports", SCRIPT)
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def _run(root: Path, paths=None) -> SimpleNamespace:
    returncode, stdout = guard.run_check(root, paths=paths)
    return SimpleNamespace(returncode=returncode, stdout=stdout)


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_clean_root_passes(tmp_path):
    _write(tmp_path, {"gateway/thing.py": "from persistence_assembly import open_persistence\n"})

    result = _run(tmp_path)

    assert result.returncode == 0, result.stdout
    assert "No persistence.sqlite imports" in result.stdout


@pytest.mark.parametrize("source", [
    "from persistence.sqlite.conversation.messages import SQLiteMessageRepository\n",
    "import persistence.sqlite\n",
    "import persistence.sqlite.gateway as backend\n",
    "from persistence import sqlite\n",
    "from persistence import core, sqlite\n",
    "from persistence import  sqlite\n",
    "from persistence import (\n    core,\n    sqlite,\n    conversation,\n)\n",
    "def load():\n    from persistence.sqlite.gateway import hosted_room_attachments\n",
    "import importlib\nbackend = importlib.import_module('persistence.sqlite.gateway')\n",
])
def test_backend_import_outside_the_storage_layer_fails(tmp_path, source):
    _write(tmp_path, {"evals/probe.py": source})

    result = _run(tmp_path)

    assert result.returncode == 1, result.stdout
    assert "evals/probe.py:" in result.stdout
    assert "persistence_assembly" in result.stdout


@pytest.mark.parametrize("rel", [
    "persistence/sqlite/conversation/messages.py",
    "persistence/assembly_helpers.py",
    "persistence_assembly.py",
    "tests/persistence_sqlite/test_store.py",
    "plugins/tests/test_plugin.py",
])
def test_the_storage_layer_and_tests_may_import_the_backend(tmp_path, rel):
    _write(tmp_path, {rel: "from persistence.sqlite import SQLiteBackend\n"})

    assert _run(tmp_path).returncode == 0


@pytest.mark.parametrize("source", [
    "# from persistence.sqlite import SQLiteBackend\n",
    "DOC = 'from persistence.sqlite import SQLiteBackend'\n",
    "from persistence import open_store\n",
    "import persistence.sqlite_helpers\n",
])
def test_mentions_and_neighbouring_names_pass(tmp_path, source):
    _write(tmp_path, {"hermes_cli/thing.py": source})

    assert _run(tmp_path).returncode == 0


def test_each_offending_line_is_named(tmp_path):
    _write(tmp_path, {
        "evals/a.py": "import os\nfrom persistence.sqlite import _holder\n",
        "tools/b.py": "import persistence.sqlite\n",
    })

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "evals/a.py:2" in result.stdout
    assert "tools/b.py:1" in result.stdout


@pytest.mark.parametrize("source", [
    "from hermes_constants import get_hermes_home\n",
    "import hermes_constants\n\ndef root():\n    return hermes_constants.get_default_hermes_root()\n",
    "def config():\n    from hermes_cli.config import load_config_readonly\n    return load_config_readonly()\n",
    "from hermes_state import SessionDB\n",
    "import hermes_state\n",
])
def test_a_backend_module_reading_the_process_home_or_the_stand_in_fails(tmp_path, source):
    _write(tmp_path, {"persistence/sqlite/conversation/_store/turns.py": source})

    result = _run(tmp_path)

    assert result.returncode == 1, result.stdout
    assert "persistence/sqlite/conversation/_store/turns.py:" in result.stdout
    assert "_HOME_READS" in result.stdout


def test_a_listed_home_read_passes_only_in_its_file_and_for_its_name(tmp_path):
    listed = "import hermes_constants\n\ndef root():\n    return hermes_constants.get_default_hermes_root()\n"
    _write(tmp_path, {"persistence/sqlite/admin/_reconcile.py": listed})
    assert _run(tmp_path).returncode == 0

    _write(tmp_path, {"persistence/sqlite/admin/_reconcile.py": listed + "HOME = hermes_constants.get_hermes_home()\n"})
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "persistence/sqlite/admin/_reconcile.py:5 get_hermes_home" in result.stdout

    _write(tmp_path, {"persistence/sqlite/admin/_reconcile.py": "\n", "persistence/sqlite/admin/_repair.py": listed})
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "persistence/sqlite/admin/_repair.py:4 get_default_hermes_root" in result.stdout


@pytest.mark.parametrize(("rel", "source"), [
    ("persistence/sqlite/conversation/_store/turns.py", "from hermes_constants import named_profile_home\n"),
    ("persistence/sqlite/conversation/_store/turns.py", "from session_rules import turns\n"),
    ("gateway/run_helpers.py", "from hermes_constants import get_hermes_home\n"),
    ("persistence/conversation/messages.py", "from hermes_constants import get_hermes_home\n"),
])
def test_profile_scoped_reads_and_home_reads_outside_the_backend_pass(tmp_path, rel, source):
    _write(tmp_path, {rel: source})

    assert _run(tmp_path).returncode == 0


# --- state.db access -------------------------------------------------------------------------------------------

_SESSIONS_ON_A_PASSED_CONNECTION = "def titles(conn):\n    return conn.execute('SELECT id, title FROM sessions').fetchall()\n"


@pytest.mark.parametrize(("source", "rule"), [
    pytest.param("import sqlite3\n\ndef read(home):\n    return sqlite3.connect(home / 'state.db')\n",
                 "hermes_cli/probe.py:4 state-db-connect", id="connect-to-a-state-db-path"),
    pytest.param("import sqlite3 as sq\n\ndef read(home):\n    return sq.connect(str(home / 'state.db'))\n",
                 "hermes_cli/probe.py:4 state-db-connect", id="sqlite3-under-another-name"),
    pytest.param("from hermes_cli.sqlite_safe_read import connect_tracked\n\ndef read(state_db_path):\n"
                 "    return connect_tracked(state_db_path, uri=True)\n",
                 "hermes_cli/probe.py:4 state-db-connect", id="connect-tracked-on-a-state-db-name"),
    pytest.param(_SESSIONS_ON_A_PASSED_CONNECTION, "hermes_cli/probe.py:2 state-db-sql (sessions)",
                 id="sessions-sql-on-a-passed-in-connection"),
    pytest.param("def rooms(conn):\n    return conn.execute('SELECT room_id FROM hosted_rooms').fetchall()\n",
                 "hermes_cli/probe.py:2 state-db-sql (hosted_rooms)", id="hosted-rooms-sql-on-a-passed-in-connection"),
    pytest.param("_TITLES = 'SELECT id, title FROM sessions'\n\ndef titles(conn):\n    return conn.execute(_TITLES)\n",
                 "hermes_cli/probe.py:1 state-db-sql (sessions)", id="sql-in-a-module-constant"),
    pytest.param("import os\nimport sqlite3\n\ndef read():\n"
                 "    conn = sqlite3.connect(os.environ.get('DB') or 'copy.db')\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n",
                 "hermes_cli/probe.py:6 state-db-sql (sessions)", id="a-path-chosen-at-run-time-counts-as-state-db"),
    pytest.param("def columns(conn):\n    return conn.execute('PRAGMA table_info(sessions)').fetchall()\n",
                 "hermes_cli/probe.py:2 state-db-sql (sessions)", id="pragma-table-info-on-a-state-db-table"),
    pytest.param("from persistence.housekeeping.maintenance import SESSION_CHANGE_JOURNAL\n\ndef ids(conn):\n"
                 "    return conn.execute(f'SELECT session_id FROM {SESSION_CHANGE_JOURNAL}').fetchall()\n",
                 "hermes_cli/probe.py:4 state-db-sql (sessions_change_journal)", id="table-named-by-a-persistence-constant"),
    pytest.param("import sqlite3\nfrom gateway.hosted_rooms import default_db_path\n\ndef rooms():\n"
                 "    conn = sqlite3.connect(default_db_path())\n"
                 "    return conn.execute('SELECT room_id FROM hosted_rooms').fetchall()\n",
                 "hermes_cli/probe.py:6 state-db-sql (hosted_rooms)", id="the-shared-store-path-maker-is-not-another-database"),
    pytest.param("import os\nimport sqlite3\n\ndef read():\n"
                 "    conn = sqlite3.connect(str(os.environ.get('DB') or 'copy.db'))\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n",
                 "hermes_cli/probe.py:6 state-db-sql (sessions)", id="a-run-time-choice-inside-a-call-counts-as-state-db"),
    pytest.param("import os\nimport sqlite3\n\ndef read():\n"
                 "    conn = sqlite3.connect(os.getenv('DB', 'copy.db'))\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n",
                 "hermes_cli/probe.py:6 state-db-sql (sessions)", id="an-env-lookup-with-a-default-counts-as-state-db"),
    pytest.param("HOME_DB = 'state.db'\n\ndef tables(conn):\n"
                 "    return conn.execute(\"SELECT name FROM sqlite_master WHERE type = 'table'\").fetchall()\n",
                 "hermes_cli/probe.py:4 state-db-schema-read", id="sqlite-master-in-a-file-naming-state-db"),
])
def test_raw_state_db_access_fails_with_its_rule(tmp_path, source, rule):
    _write(tmp_path, {"hermes_cli/probe.py": source})

    result = _run(tmp_path)

    assert result.returncode == 1, result.stdout
    assert rule in result.stdout
    assert guard._STORAGE_DOC in result.stdout


@pytest.mark.parametrize("source", [
    pytest.param("import sqlite3\n\ndef tasks(home):\n    conn = sqlite3.connect(home / 'kanban.db')\n"
                 "    return conn.execute('SELECT id FROM tasks').fetchall()\n", id="kanban-db"),
    pytest.param("import sqlite3\n\ndef tasks(home):\n    conn = sqlite3.connect(home / 'kanban.db')\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n", id="kanban-db-table-named-sessions"),
    pytest.param("import sqlite3\nfrom hermes_cli import kanban as kb\n\ndef tasks(slug):\n"
                 "    conn = sqlite3.connect(kb.kanban_db_path(slug))\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n", id="kanban-db-path-maker"),
    pytest.param("import sqlite3\n\ndef tasks(home):\n    note = 'reads kanban.db, not state.db'\n"
                 "    conn = sqlite3.connect(home / 'kanban.db')\n    return conn.execute('SELECT id FROM tasks').fetchall()\n",
                 id="kanban-db-in-a-function-that-mentions-state-db"),
    pytest.param("from sqlite_support import open_db\n\ndef tasks():\n"
                 "    conn = open_db(path='kanban.db', db_label='kanban')\n"
                 "    return conn.execute('SELECT id FROM sessions').fetchall()\n", id="kanban-db-path-by-keyword"),
    pytest.param("import sqlite3\n\ndef probe():\n    with sqlite3.connect(':memory:') as conn:\n"
                 "        return conn.execute('SELECT sqlite_version()').fetchone()\n", id="memory"),
    pytest.param("import sqlite3\n\ndef read(store):\n    try:\n        return store.list()\n"
                 "    except sqlite3.Error:\n        return []\n", id="sqlite3-for-except-only"),
    pytest.param("from persistence_assembly import open_persistence_reader\n\ndef read(home):\n"
                 "    with open_persistence_reader(home / 'state.db', patience_s=0.5) as store:\n"
                 "        return store.sessions.get('x')\n", id="open-persistence-reader"),
])
def test_other_databases_and_door_calls_pass(tmp_path, source):
    _write(tmp_path, {"hermes_cli/probe.py": source})

    result = _run(tmp_path)

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(("sql", "blocked"), [
    ("SELECT (SELECT seq FROM sqlite_sequence WHERE name = 'task_events')", False),
    ("SELECT (SELECT seq FROM sqlite_sequence WHERE name = 'sessions')", True),
    ("SELECT seq FROM sqlite_sequence", True),
    ("SELECT (SELECT seq FROM sqlite_sequence WHERE name = 'task_events' OR name = 'sessions')", True),
    ("SELECT (SELECT seq FROM sqlite_sequence WHERE name = 'task_events') FROM sessions", True),
    ("UPDATE sqlite_sequence SET seq = 1 WHERE name = 'task_events'", True),
])
def test_scoped_sequence_read_respects_storage_boundary(sql, blocked):
    source = f"def read(conn):\n    return conn.execute({sql!r})\n"
    findings = guard.state_db_access_lines(source, guard.state_db_tables(REPO))
    assert bool(findings) is blocked


def test_evidence_is_judged_per_function(tmp_path):
    _write(tmp_path, {"hermes_cli/probe.py": (
        "import sqlite3\n"
        "\n"
        "def tasks(home):\n"
        "    conn = sqlite3.connect(home / 'kanban.db')\n"
        "    return conn.execute('SELECT id FROM sessions').fetchall()\n"
        "\n"
        "def titles(home):\n"
        "    conn = sqlite3.connect(home / 'state.db')\n"
        "    return conn.execute('SELECT id FROM sessions').fetchall()\n"
    )})

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "hermes_cli/probe.py:8 state-db-connect" in result.stdout
    assert "hermes_cli/probe.py:5" not in result.stdout


@pytest.mark.parametrize("rel", ["evals/probe.py", "scripts/desktop_rig/scenarios/probe.py", "tests/test_probe.py",
                                 "persistence/conversation/probe.py", "persistence_assembly.py"])
def test_harnesses_tests_and_the_storage_layer_are_not_checked(tmp_path, rel):
    _write(tmp_path, {rel: _SESSIONS_ON_A_PASSED_CONNECTION})

    assert _run(tmp_path).returncode == 0


def test_an_allowlisted_file_passes(tmp_path):
    _write(tmp_path, {
        "hermes_cli/probe.py": _SESSIONS_ON_A_PASSED_CONNECTION,
        guard._STATE_ALLOWLIST: "# header\nhermes_cli/probe.py\tmoving to SessionRepository\n",
    })

    result = _run(tmp_path)

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(("allowlist", "message"), [
    ("hermes_cli/probe.py\t\n", "hermes_cli/probe.py: no reason after the tab"),
    ("\tsome reason\n", ":1: no path before the tab"),
    ("hermes_cli/probe.py\ta\nhermes_cli/probe.py\tb\n", "hermes_cli/probe.py: listed twice"),
    ("\ufeff# header\nhermes_cli/probe.py\n", ":2 hermes_cli/probe.py: no reason after the tab"),
])
def test_an_allowlist_line_it_cannot_use_fails(tmp_path, allowlist, message):
    _write(tmp_path, {"hermes_cli/probe.py": _SESSIONS_ON_A_PASSED_CONNECTION, guard._STATE_ALLOWLIST: allowlist})

    result = _run(tmp_path)

    assert result.returncode == 1
    assert message in result.stdout
    assert guard._STORAGE_DOC in result.stdout


@pytest.mark.parametrize("files", [
    pytest.param({"hermes_cli/probe.py": "def ok():\n    return 1\n"}, id="no-longer-offends"),
    pytest.param({}, id="gone"),
])
def test_a_listed_file_that_does_not_offend_fails_the_full_run(tmp_path, files):
    _write(tmp_path, {**files, guard._STATE_ALLOWLIST: "hermes_cli/probe.py\tmoving to SessionRepository\n"})

    result = _run(tmp_path)

    assert result.returncode == 1
    assert "lists files that no longer reach state.db" in result.stdout
    assert "  hermes_cli/probe.py" in result.stdout
    assert guard._STORAGE_DOC in result.stdout


def test_a_scoped_run_checks_only_the_named_files(tmp_path):
    _write(tmp_path, {
        "hermes_cli/named.py": _SESSIONS_ON_A_PASSED_CONNECTION,
        "hermes_cli/other.py": _SESSIONS_ON_A_PASSED_CONNECTION,
        guard._STATE_ALLOWLIST: "hermes_cli/gone.py\tmoving to SessionRepository\n",
    })

    result = _run(tmp_path, paths=iter(["hermes_cli/named.py"]))

    assert result.returncode == 1
    assert "hermes_cli/named.py:2 state-db-sql (sessions)" in result.stdout
    assert "hermes_cli/other.py" not in result.stdout
    assert "no longer reach state.db" not in result.stdout


def test_the_table_scan_reads_literals_constants_and_fts5_shadows(tmp_path):
    _write(tmp_path, {"persistence/sqlite/schema.py": (
        "JOURNAL = 'sessions_journal'\n"
        "SCHEMA = 'CREATE TABLE IF NOT EXISTS sessions (id TEXT)'\n"
        "\n"
        "def create(conn, table):\n"
        "    conn.execute(f'CREATE TABLE IF NOT EXISTS {JOURNAL} (x)')\n"
        "    conn.execute('CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(body)')\n"
        "    conn.execute('CREATE TEMP TABLE scratch (x)')\n"
        "    conn.execute(f'CREATE TABLE IF NOT EXISTS {table} (x)')\n"
    )})

    tables = guard.state_db_tables(tmp_path)

    assert {"sessions", "sessions_journal", "notes_fts", "notes_fts_data", "notes_fts_config"} <= tables
    assert guard._RUNTIME_TABLES <= tables
    assert "scratch" not in tables and "{}" not in tables


def test_a_tree_whose_backend_creates_no_tables_is_still_judged(tmp_path):
    _write(tmp_path, {
        "persistence/sqlite/__init__.py": "",
        "hermes_cli/probe.py": "import sqlite3\n\ndef read(home):\n    return sqlite3.connect(home / 'state.db')\n",
        "hermes_cli/clean.py": "def ok():\n    return 1\n",
    })

    result = _run(tmp_path)

    assert result.returncode == 1, result.stdout
    assert "hermes_cli/probe.py:4 state-db-connect" in result.stdout
    assert "could not run" not in result.stdout


def test_every_table_a_fresh_store_creates_is_in_the_scanned_set(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        store.hosted_rooms.list_rooms(placement="profile")
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        created = {name.lower() for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}

    missing = created - guard.state_db_tables(REPO)

    assert "hosted_rooms" in created
    assert missing == set(), f"add {sorted(missing)} to _RUNTIME_TABLES; see {guard._STORAGE_DOC}"


def test_the_repository_offenders_are_found_and_listed():
    found = {rel for rel, _, _ in guard.find_state_db_access(REPO)}
    listed, errors = guard.load_state_db_allowlist(REPO)

    assert found == set(listed)
    assert errors == []


def test_the_guard_runs_without_the_runtime_dependencies(tmp_path):
    _write(tmp_path, {"hermes_cli/probe.py": _SESSIONS_ON_A_PASSED_CONNECTION})

    result = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), "--root", str(tmp_path)],
                            capture_output=True, text=True, check=False)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "hermes_cli/probe.py:2 state-db-sql (sessions)" in result.stdout


def test_the_managed_runtime_tree_is_skipped_while_source_is_still_checked(tmp_path):
    runtime = ".hermes-runtime/python/generation-1/cpython-3.11.15-linux-x86_64-none/lib/python3.11"
    _write(tmp_path, {
        f"{runtime}/sqlite3/dump.py": (
            "def _iterdump(connection):\n"
            "    yield from connection.executescript('DELETE FROM sqlite_sequence;')\n"
        ),
        "hermes_cli/probe.py": _SESSIONS_ON_A_PASSED_CONNECTION,
    })

    result = _run(tmp_path)

    assert result.returncode == 1, result.stdout
    assert "hermes_cli/probe.py:2 state-db-sql (sessions)" in result.stdout
    assert ".hermes-runtime" not in result.stdout
