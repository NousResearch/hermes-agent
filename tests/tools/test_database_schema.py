"""Tests for database_schema tool."""

import json
import os
import pytest
import tempfile
import sqlite3


class TestDatabaseSchema:
    @pytest.fixture
    def temp_db(self, tmp_path, monkeypatch):
        # db_path must resolve inside working_dir (default: process cwd).
        monkeypatch.chdir(tmp_path)
        db_path = str(tmp_path / "test.db")
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT)")
        conn.execute("CREATE INDEX idx_users_name ON users(name)")
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, total REAL)")
        conn.commit()
        conn.close()
        yield db_path

    def test_check_requirements(self):
        from tools.database_schema import check_database_schema_requirements
        assert check_database_schema_requirements() is True

    def test_list_tables(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="list_tables")
        data = json.loads(output)
        assert data["success"] is True
        assert data["operation"] == "list_tables"
        assert data["count"] == 2
        table_names = [t["table_name"] for t in data["tables"]]
        assert "users" in table_names
        assert "orders" in table_names

    def test_describe_table(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="describe_table", table_name="users")
        data = json.loads(output)
        assert data["success"] is True
        assert data["operation"] == "describe_table"
        assert data["table_name"] == "users"
        assert data["column_count"] >= 3

    def test_describe_nonexistent_table(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="describe_table", table_name="nonexistent")
        data = json.loads(output)
        assert data["success"] is True
        assert "warning" in data

    def test_list_indexes(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="list_indexes", table_name="users")
        data = json.loads(output)
        assert data["success"] is True
        assert data["operation"] == "list_indexes"
        assert data["count"] >= 1

    def test_list_indexes_no_table_name(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="list_indexes")
        data = json.loads(output)
        assert data["success"] is False
        assert "table_name required" in data["error"]

    def test_db_not_found(self):
        from tools.database_schema import database_schema
        output = database_schema("/nonexistent/db.sqlite", operation="list_tables")
        data = json.loads(output)
        assert data["success"] is False

    def test_invalid_operation(self, temp_db):
        from tools.database_schema import database_schema
        output = database_schema(temp_db, operation="invalid_op")
        data = json.loads(output)
        assert data["success"] is False

    def test_path_validation(self, tmp_path, monkeypatch):
        from tools.database_schema import database_schema
        monkeypatch.chdir(tmp_path)
        with tempfile.TemporaryDirectory(dir=tmp_path) as tmpdir:
            output = database_schema(tmpdir, operation="list_tables")
            data = json.loads(output)
            assert data["success"] is False
            assert "not a file" in data["error"].lower()

    def test_path_outside_working_dir_rejected(self, tmp_path, monkeypatch):
        from tools.database_schema import database_schema
        work = tmp_path / "work"
        work.mkdir()
        outside = tmp_path / "outside.db"
        conn = sqlite3.connect(outside)
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.commit()
        conn.close()
        monkeypatch.chdir(work)
        data = json.loads(database_schema(str(outside), operation="list_tables"))
        assert data["success"] is False
        assert "outside the working directory" in data["error"]

    def test_read_denied_env_path_rejected(self, tmp_path, monkeypatch):
        from tools.database_schema import database_schema
        secret = tmp_path / ".env"
        conn = sqlite3.connect(secret)
        conn.execute("CREATE TABLE t (id INTEGER)")
        conn.commit()
        conn.close()
        monkeypatch.chdir(tmp_path)
        data = json.loads(database_schema(str(secret), operation="list_tables"))
        assert data["success"] is False
        assert "blocked" in data["error"].lower()

    def test_special_table_names_list_describe_and_indexes(self, tmp_path, monkeypatch):
        from tools.database_schema import database_schema
        db = tmp_path / "special.db"
        names = ["user data", "таблица", "表 名", 'quote"table']
        conn = sqlite3.connect(db)
        for i, name in enumerate(names):
            quoted = '"' + name.replace('"', '""') + '"'
            conn.execute(f'CREATE TABLE {quoted} (id INTEGER PRIMARY KEY, "display name" TEXT)')
            conn.execute(f'CREATE INDEX idx_special_{i} ON {quoted}("display name")')
        conn.commit()
        conn.close()
        monkeypatch.chdir(tmp_path)

        listed = json.loads(database_schema(str(db), operation="list_tables"))
        assert listed["success"] is True
        assert {row["table_name"] for row in listed["tables"]} == set(names)
        for name in names:
            described = json.loads(database_schema(
                str(db), operation="describe_table", table_name=name,
            ))
            assert described["success"] is True, described
            assert described["table_name"] == name
            assert {col["name"] for col in described["columns"]} == {"id", "display name"}
            indexed = json.loads(database_schema(
                str(db), operation="list_indexes", table_name=name,
            ))
            assert indexed["success"] is True, indexed
            assert indexed["count"] >= 1


class TestDatabaseSchemaSchema:
    def test_schema_has_required_fields(self):
        from tools.database_schema import DATABASE_SCHEMA_SCHEMA
        assert DATABASE_SCHEMA_SCHEMA["name"] == "database_schema"
        props = DATABASE_SCHEMA_SCHEMA["parameters"]["properties"]
        assert "db_path" in props
        assert "operation" in props
        assert "table_name" in props
        assert "task_id" in props

    def test_schema_operation_enum(self):
        from tools.database_schema import DATABASE_SCHEMA_SCHEMA
        props = DATABASE_SCHEMA_SCHEMA["parameters"]["properties"]
        assert props["operation"]["enum"] == ["list_tables", "describe_table", "list_indexes"]