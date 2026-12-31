"""Tests for sqlite_query tool."""

import json
import os
import pytest
import sqlite3


def _approve_all(monkeypatch):
    """Patch the shared approval gate to approve every write; returns recorded calls."""
    from approval import gate
    calls = []

    def fake_gate(**kwargs):
        calls.append(kwargs)
        return {"approved": True}

    monkeypatch.setattr(gate, "_run_approval_gate", fake_gate)
    return calls


def _deny_all(monkeypatch):
    from approval import gate

    def fake_gate(**kwargs):
        return {"approved": False, "message": "denied by user"}

    monkeypatch.setattr(gate, "_run_approval_gate", fake_gate)


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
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


class TestSqliteQuery:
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
        assert "never run silently" not in SQLITE_QUERY_SCHEMA["description"].lower()
        assert "approvals.mode" in SQLITE_QUERY_SCHEMA["description"]
        assert "truncated" in SQLITE_QUERY_SCHEMA["description"]


class TestSqliteQueryBoundsAndReturning:
    def test_row_budget_truncates_incrementally(self, temp_db):
        from tools.sqlite_query import MAX_RESULT_ROWS, sqlite_query
        conn = sqlite3.connect(temp_db)
        conn.executemany(
            "INSERT INTO test (name, value) VALUES (?, ?)",
            [(f"extra_{i}", i) for i in range(MAX_RESULT_ROWS + 5)],
        )
        conn.commit()
        conn.close()
        data = json.loads(sqlite_query(temp_db, "SELECT id, name, value FROM test"))
        assert data["success"] is True
        assert data["truncated"] is True
        assert data["truncation_reason"] == "row_limit"
        assert data["count"] == MAX_RESULT_ROWS
        assert len(data["rows"]) == MAX_RESULT_ROWS
        assert data["max_rows"] == MAX_RESULT_ROWS

    def test_byte_budget_truncates_result(self, temp_db):
        from tools.sqlite_query import MAX_RESULT_BYTES, sqlite_query
        conn = sqlite3.connect(temp_db)
        conn.execute("CREATE TABLE big (v TEXT)")
        payload = "x" * 600_000
        conn.executemany("INSERT INTO big (v) VALUES (?)", [(payload,), (payload,)])
        conn.commit()
        conn.close()
        data = json.loads(sqlite_query(temp_db, "SELECT v FROM big"))
        assert data["success"] is True
        assert data["truncated"] is True
        assert data["truncation_reason"] == "byte_limit"
        assert data["count"] == 1
        assert len(data["rows"]) == 1
        assert data["max_bytes"] == MAX_RESULT_BYTES
        assert len(json.dumps(data)) < MAX_RESULT_BYTES + 10_000

    def test_write_with_returning_consumes_rows_and_persists(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        _approve_all(monkeypatch)
        data = json.loads(sqlite_query(
            temp_db,
            "INSERT INTO test (name, value) VALUES ('returning', 500) RETURNING id, name, value",
        ))
        assert data["success"] is True
        assert data["read_only"] is False
        assert data["rows"] == [{"id": 4, "name": "returning", "value": 500}]
        assert data["count"] == 1
        assert data["truncated"] is False
        assert self_count(temp_db, monkeypatch) == 4

    def test_update_with_returning_consumes_rows_and_persists(self, temp_db, monkeypatch):
        from tools.sqlite_query import sqlite_query
        _approve_all(monkeypatch)
        data = json.loads(sqlite_query(
            temp_db, "UPDATE test SET value = value + 1 WHERE id = 1 RETURNING id, value",
        ))
        assert data["success"] is True
        assert data["rows"] == [{"id": 1, "value": 101}]
        row = json.loads(sqlite_query(temp_db, "SELECT value FROM test WHERE id = 1"))["rows"][0]
        assert row["value"] == 101


def self_count(db_path, monkeypatch):
    monkeypatch.chdir(os.path.dirname(db_path))
    from tools.sqlite_query import sqlite_query
    return json.loads(sqlite_query(db_path, "SELECT COUNT(*) AS n FROM test"))["rows"][0]["n"]


class TestApprovalGatePolicy:
    def test_write_follows_shared_gate_policy_mode_off(self, temp_db, monkeypatch):
        """Like every gated action, explicit approvals.mode: off lets the shared gate approve."""
        from approval import context as approval_context
        from tools.sqlite_query import sqlite_query
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
        data = json.loads(sqlite_query(
            temp_db, "INSERT INTO test (name, value) VALUES ('policy', 1)",
        ))
        assert data["success"] is True
        assert self_count(temp_db, monkeypatch) == 4

    def test_write_fails_closed_without_human_or_policy(self, temp_db, monkeypatch):
        """The actual shared gate blocks when no approver exists and no policy approves."""
        from tools.sqlite_query import sqlite_query
        data = json.loads(sqlite_query(
            temp_db, "INSERT INTO test (name, value) VALUES ('blocked', 1)",
        ))
        assert data["success"] is False
        assert data["approval_required"] is True
        assert self_count(temp_db, monkeypatch) == 3


class TestDatabaseToolsetScope:
    """Opt-in `database` toolset, never in the core schema or platform bundles."""

    def test_database_tools_are_opt_in_not_core(self, tmp_path):
        from tools.registry import discover_builtin_tools, registry
        from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, _get_platform_tools, resolve_toolset

        discover_builtin_tools()
        for tool in ("sqlite_query", "database_schema"):
            entry = registry.get_entry(tool)
            assert entry is not None and entry.toolset == "database"
            assert entry.schema["name"] == tool
            assert tool not in _HERMES_CORE_TOOLS
            assert tool in TOOLSETS["database"]["tools"]
            assert tool in resolve_toolset("database")
            assert tool not in resolve_toolset("hermes-cli")
        defs = registry.get_definitions({"sqlite_query", "database_schema"})
        names = {d.get("function", d).get("name") for d in defs}
        assert names == {"sqlite_query", "database_schema"}
        assert "database" not in _get_platform_tools({}, "cli")
        assert "database" in _get_platform_tools({"platform_toolsets": {"cli": ["database"]}}, "cli")

        db = tmp_path / "dispatch.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO t (name) VALUES ('alpha')")
        conn.commit()
        conn.close()
        schema = json.loads(registry.dispatch("database_schema", {
            "db_path": str(db), "operation": "list_tables", "working_dir": str(tmp_path),
        }))
        assert schema["success"] is True and schema["count"] == 1
        query = json.loads(registry.dispatch("sqlite_query", {
            "db_path": str(db), "query": "SELECT name FROM t", "working_dir": str(tmp_path),
        }))
        assert query["success"] is True and query["rows"] == [{"name": "alpha"}]
