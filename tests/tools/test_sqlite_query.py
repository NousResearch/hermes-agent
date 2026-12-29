"""Tests for sqlite_query tool."""

import json
import os
import pytest
import sqlite3


def _approve_all(monkeypatch):
    """Patch the shared approval gate to approve every write; returns recorded calls."""
    import approval.gate as gate
    calls = []

    def fake_gate(**kwargs):
        calls.append(kwargs)
        return {"approved": True}

    monkeypatch.setattr(gate, "_run_approval_gate", fake_gate)
    return calls


def _deny_all(monkeypatch):
    import approval.gate as gate

    def fake_gate(**kwargs):
        return {"approved": False, "message": "denied by user"}

    monkeypatch.setattr(gate, "_run_approval_gate", fake_gate)


class TestSqliteQuery:
    @pytest.fixture
    def temp_db(self, tmp_path, monkeypatch):
        # Anchor the process cwd to the DB's directory: working_dir defaults to cwd and
        # db_path must resolve inside it.
        monkeypatch.chdir(tmp_path)
        db_path = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, name TEXT, value INTEGER)")
        conn.execute("INSERT INTO test VALUES (1, 'alpha', 100)")
        conn.execute("INSERT INTO test VALUES (2, 'beta', 200)")
        conn.execute("INSERT INTO test VALUES (3, 'gamma', 300)")
        conn.commit()
        conn.close()
        yield db_path

    @staticmethod
    def _count(db_path, monkeypatch):
        monkeypatch.chdir(os.path.dirname(db_path))
        from tools.sqlite_query import sqlite_query
        return json.loads(sqlite_query(db_path, "SELECT COUNT(*) AS n FROM test"))["rows"][0]["n"]

    def test_check_requirements(self):
        from tools.sqlite_query import check_sqlite_query_requirements
        assert check_sqlite_query_requirements() is True

    def test_select_all(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "SELECT * FROM test")
        data = json.loads(output)
        assert data["success"] is True
        assert data["read_only"] is True
        assert data["count"] == 3

    def test_select_one(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "SELECT * FROM test WHERE id = 1", fetch="one")
        data = json.loads(output)
        assert data["success"] is True
        assert data["row"]["name"] == "alpha"

    def test_select_fetch_none(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "SELECT * FROM test", fetch="none")
        data = json.loads(output)
        assert data["success"] is True
        assert data["count"] == 0

    def test_parameterized_query(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "SELECT * FROM test WHERE value > :min_val", params={"min_val": 150})
        data = json.loads(output)
        assert data["success"] is True
        assert data["count"] == 2

    def test_read_only_pragma_allowed(self, temp_db):
        from tools.sqlite_query import sqlite_query
        data = json.loads(sqlite_query(temp_db, "PRAGMA table_info(test)"))
        assert data["success"] is True
        assert data["read_only"] is True
        assert data["count"] == 3

    def test_insert_requires_approval_and_succeeds_when_approved(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        calls = _approve_all(monkeypatch)
        output = sqlite_query(temp_db, "INSERT INTO test (name, value) VALUES (:name, :value)",
                              params={"name": "delta", "value": 400})
        data = json.loads(output)
        assert data["success"] is True
        assert data["changes"] >= 1
        assert calls and calls[0]["pattern_key"] == "sqlite_query:write:insert"
        assert self._count(temp_db, monkeypatch) == 4

    def test_insert_denied_without_approval(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        _deny_all(monkeypatch)
        data = json.loads(sqlite_query(
            temp_db, "INSERT INTO test (name, value) VALUES ('x', 1)",
        ))
        assert data["success"] is False
        assert data["approval_required"] is True
        assert self._count(temp_db, monkeypatch) == 3

    def test_insert_fails_closed_without_human(self, temp_db, monkeypatch):
        """Unpatched non-interactive context has no approver: the write must not run."""
        from tools.sqlite_query import sqlite_query
        data = json.loads(sqlite_query(temp_db, "INSERT INTO test (name, value) VALUES ('x', 1)"))
        assert data["success"] is False
        assert data["approval_required"] is True
        assert self._count(temp_db, monkeypatch) == 3

    def test_update_requires_approval(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        calls = _approve_all(monkeypatch)
        data = json.loads(sqlite_query(temp_db, "UPDATE test SET value = 999 WHERE id = 1"))
        assert data["success"] is True
        assert calls and calls[0]["pattern_key"] == "sqlite_query:write:update"

    def test_delete_requires_approval(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        calls = _approve_all(monkeypatch)
        data = json.loads(sqlite_query(temp_db, "DELETE FROM test WHERE id = 3"))
        assert data["success"] is True
        assert calls and calls[0]["pattern_key"] == "sqlite_query:write:delete"
        assert self._count(temp_db, monkeypatch) == 2

    def test_delete_blocked_without_approval_leaves_rows(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        # Fail-closed default: no interactive user / gateway in pytest.
        data = json.loads(sqlite_query(temp_db, "DELETE FROM test"))
        assert data["success"] is False
        assert data["approval_required"] is True
        assert "approval" in data["error"].lower() or "blocked" in data["error"].lower()
        assert self._count(temp_db, monkeypatch) == 3

    def test_mutating_pragma_requires_approval_and_cannot_bypass(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        _deny_all(monkeypatch)
        for stmt in ("PRAGMA journal_mode=OFF", "PRAGMA journal_mode(OFF)"):
            data = json.loads(sqlite_query(temp_db, stmt))
            assert data["success"] is False, stmt
            assert data["approval_required"] is True, stmt
        # With approval the statement is routed through the gate (and recorded).
        calls = _approve_all(monkeypatch)
        data = json.loads(sqlite_query(temp_db, "PRAGMA journal_mode=OFF"))
        assert data["success"] is True
        assert calls and calls[0]["pattern_key"].startswith("sqlite_query:write")

    def test_db_not_found(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(str(tmp_path / "missing.sqlite"), "SELECT 1")
        data = json.loads(output)
        assert data["success"] is False

    def test_empty_query(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "")
        data = json.loads(output)
        assert data["success"] is False
        assert "empty" in data["error"].lower()

    def test_blocked_query(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "DROP TABLE test")
        data = json.loads(output)
        assert data["success"] is False
        assert "only" in data["error"].lower()

    def test_invalid_fetch(self, temp_db):
        from tools.sqlite_query import sqlite_query
        output = sqlite_query(temp_db, "SELECT 1", fetch="invalid")
        data = json.loads(output)
        assert data["success"] is False


class TestSqliteQueryContainmentAndTimeout:
    @pytest.fixture
    def db(self, tmp_path):
        db_path = tmp_path / "work" / "data.db"
        db_path.parent.mkdir(parents=True)
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        conn.execute("INSERT INTO t VALUES (1, 'one')")
        conn.commit()
        conn.close()
        return db_path

    def test_relative_path_resolves_against_working_dir_not_cwd(self, db, tmp_path, monkeypatch):
        from tools.sqlite_query import sqlite_query
        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)
        data = json.loads(sqlite_query("data.db", "SELECT * FROM t", working_dir=str(db.parent)))
        assert data["success"] is True
        assert data["count"] == 1

    def test_absolute_path_outside_working_dir_rejected(self, db, tmp_path, monkeypatch):
        from tools.sqlite_query import sqlite_query
        other_cwd = tmp_path / "elsewhere"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)
        # Absolute path inside working_dir works; outside is refused.
        ok = json.loads(sqlite_query(str(db), "SELECT * FROM t", working_dir=str(db.parent)))
        assert ok["success"] is True
        denied = json.loads(sqlite_query(str(db), "SELECT * FROM t", working_dir=str(other_cwd)))
        assert denied["success"] is False
        assert "outside the working directory" in denied["error"]

    def test_relative_traversal_escape_rejected(self, db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        sub = db.parent / "sub"
        sub.mkdir()
        monkeypatch.chdir(sub)
        denied = json.loads(sqlite_query(os.path.join("..", "..", "..", "..", db.name), "SELECT 1"))
        assert denied["success"] is False

    def test_blocked_credential_path_refused(self, tmp_path, monkeypatch):
        """A .env-named SQLite file (read-denied basename) is refused even inside working_dir."""
        from tools.sqlite_query import sqlite_query
        secret_db = tmp_path / ".env"
        conn = sqlite3.connect(secret_db)
        conn.execute("CREATE TABLE secrets (v TEXT)")
        conn.commit()
        conn.close()
        monkeypatch.chdir(tmp_path)
        denied = json.loads(sqlite_query(str(secret_db), "SELECT * FROM secrets"))
        assert denied["success"] is False
        assert "blocked" in denied["error"].lower()

    def test_recursive_query_interrupted_by_execution_timeout(self, db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        monkeypatch.chdir(db.parent)
        runaway = (
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt "
            "WHERE x < 100000000) SELECT count(*) FROM cnt"
        )
        data = json.loads(sqlite_query(str(db), runaway, timeout=0.05))
        assert data["success"] is False
        assert "timeout" in data["error"].lower() or "interrupted" in data["error"].lower()


class TestSqliteQuerySchema:
    def test_schema_has_required_fields(self):
        from tools.sqlite_query import SQLITE_QUERY_SCHEMA
        assert SQLITE_QUERY_SCHEMA["name"] == "sqlite_query"
        props = SQLITE_QUERY_SCHEMA["parameters"]["properties"]
        assert "db_path" in props
        assert "query" in props
        assert "params" in props
        assert "fetch" in props
        assert "working_dir" in props
        assert "approval" in SQLITE_QUERY_SCHEMA["description"].lower()
        assert "read-only" in SQLITE_QUERY_SCHEMA["description"].lower()


class TestDatabaseToolsetScope:
    """Opt-in `database` toolset, never in the core schema or platform bundles."""

    def test_database_tools_are_opt_in_not_core(self):
        import tools.database_schema  # noqa: F401  (registers database_schema)
        import tools.sqlite_query  # noqa: F401  (registers sqlite_query)
        from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, resolve_toolset

        for tool in ("sqlite_query", "database_schema"):
            assert tool not in _HERMES_CORE_TOOLS
            assert tool in TOOLSETS["database"]["tools"]
            assert tool in resolve_toolset("database")
            assert tool not in resolve_toolset("hermes-cli")
