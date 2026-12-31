"""Tests for symbol_search tool."""

import json
import os
import tempfile

import pytest


class TestSymbolSearch:
    @pytest.fixture
    def indexed_project(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "src")
            os.makedirs(src)
            with open(os.path.join(src, "main.py"), "w") as f:
                f.write("class User:\n    def __init__(self, name):\n        self.name = name\n")
                f.write("\ndef hello():\n    return 'world'\n")
                f.write("\nimport os\nfrom pathlib import Path\n")
            with open(os.path.join(src, "utils.py"), "w") as f:
                f.write("def helper():\n    pass\n")
                f.write("\nclass Config:\n    pass\n")
            from tools.code_index import code_index
            code_index(tmpdir, operation="build")
            yield tmpdir

    def test_check_requirements(self):
        from tools.symbol_search import check_symbol_search_requirements
        assert check_symbol_search_requirements() is True

    def test_search_by_name(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("User", indexed_project)
        data = json.loads(output)
        assert data["success"] is True
        assert data["total"] >= 1
        assert any(r["name"] == "User" for r in data["results"])

    def test_search_partial(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("help", indexed_project)
        data = json.loads(output)
        assert data["success"] is True
        assert data["total"] >= 1

    def test_search_exact(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("nonexistent_symbol_xyz", indexed_project, exact=True)
        data = json.loads(output)
        assert data["success"] is True
        assert data["total"] == 0

    def test_search_by_type(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("", indexed_project, symbol_type="class")
        data = json.loads(output)
        assert data["success"] is True
        assert data["total"] >= 2
        types = [r["type"] for r in data["results"]]
        assert all(t == "class" for t in types)

    def test_search_by_language(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("", indexed_project, language="python")
        data = json.loads(output)
        assert data["success"] is True
        assert data["total"] >= 4

    def test_search_find_usages(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("User", indexed_project, find_usages=True)
        data = json.loads(output)
        assert data["success"] is True
        if data["total"] > 0:
            assert "usages" in data["results"][0]
            assert "usage_count" in data["results"][0]

    def test_project_root_not_found(self):
        from tools.symbol_search import symbol_search
        output = symbol_search("test", "/nonexistent/path")
        data = json.loads(output)
        assert data["success"] is False

    def test_no_index(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            from tools.symbol_search import symbol_search
            output = symbol_search("test", tmpdir)
            data = json.loads(output)
            assert data["success"] is False
            assert "Run 'code_index'" in data["error"]

    def test_limit(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("", indexed_project, limit=2)
        data = json.loads(output)
        assert data["success"] is True
        assert len(data["results"]) <= 2

    def test_results_have_by_file(self, indexed_project):
        from tools.symbol_search import symbol_search
        output = symbol_search("", indexed_project)
        data = json.loads(output)
        assert data["success"] is True
        assert "by_file" in data


class TestSymbolSearchSchema:
    def test_schema_has_required_fields(self):
        from tools.symbol_search import SYMBOL_SEARCH_SCHEMA
        assert SYMBOL_SEARCH_SCHEMA["name"] == "symbol_search"
        props = SYMBOL_SEARCH_SCHEMA["parameters"]["properties"]
        assert "query" in props
        assert "project_root" in props
        assert "symbol_type" in props
        assert "language" in props
        assert "find_usages" in props


# ---------------------------------------------------------------------------
# Regression: cross-file find_usages
# ---------------------------------------------------------------------------


class TestCrossFileUsages:
    """find_usages must search all indexed files, not just the definition's file."""

    def test_usage_in_different_file(self):
        from tools.symbol_search import symbol_search
        from tools.code_index import code_index
        with tempfile.TemporaryDirectory() as tmpdir:
            # File A defines the symbol
            with open(os.path.join(tmpdir, "defs.py"), "w") as f:
                f.write("class Calculator:\n    pass\n")
            # File B uses the symbol
            with open(os.path.join(tmpdir, "main.py"), "w") as f:
                f.write("from defs import Calculator\ncalc = Calculator()\n")

            code_index(tmpdir, operation="build")
            output = symbol_search("Calculator", tmpdir, find_usages=True)
            data = json.loads(output)
            assert data["success"] is True
            assert data["total"] >= 1
            result = data["results"][0]
            assert result["usage_count"] >= 2  # def + import + usage
            # Usages should span both files
            usage_files = {u["file"] for u in result["usages"]}
            assert len(usage_files) >= 2


class TestCredentialExclusionInUsages:
    """Credential files are never returned as results or read during usage search."""

    def test_legacy_credential_rows_not_returned_or_read_for_usages(self, tmp_path):
        import sqlite3
        from tools.code_index import _index_db_path, code_index
        from tools.symbol_search import symbol_search

        root = tmp_path / "legacy"
        root.mkdir()
        (root / "app.py").write_text("def public_fn():\n    return 1\n\npublic_fn()\n")
        (root / ".env").write_text("def hidden_env():\n    pass\n# public_fn SECRET=xyz\n")
        (root / "id_rsa").write_text("def hidden_key():\n    pass\n# public_fn\n")
        code_index(str(root), operation="build", include_unsafe=True)

        # Simulate a legacy index built before credential exclusion existed.
        conn = sqlite3.connect(_index_db_path(str(root)))
        for rel in (".env", "id_rsa"):
            conn.execute("INSERT OR REPLACE INTO files VALUES (?, 'python', 0, 1, 1)", (rel,))
        conn.execute(
            "INSERT INTO symbols (file_path, name, type, line) "
            "VALUES ('.env', 'hidden_env', 'function', 1)"
        )
        conn.execute(
            "INSERT INTO symbols (file_path, name, type, line) "
            "VALUES ('id_rsa', 'hidden_key', 'function', 1)"
        )
        conn.commit()
        conn.close()

        assert json.loads(symbol_search("hidden_env", str(root)))["total"] == 0
        assert json.loads(symbol_search("hidden_key", str(root)))["total"] == 0

        res = json.loads(symbol_search("public_fn", str(root), find_usages=True))
        assert res["total"] == 1
        usage_files = {u["file"] for u in res["results"][0]["usages"]}
        assert usage_files == {"app.py"}
        assert ".env" not in usage_files
        assert "id_rsa" not in usage_files


class TestUsageScanningGrouped:
    """Usage search scans each indexed file once per query and bounds retained samples."""

    def test_duplicate_names_scan_each_file_once_and_bound_samples(self, tmp_path, monkeypatch):
        import builtins
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search

        root = tmp_path / "usage_group"
        root.mkdir()
        calls = "\n".join("Dup()" for _ in range(40))
        (root / "a.py").write_text("def Dup():\n    pass\n\n" + calls + "\n")
        (root / "b.py").write_text("def Dup():\n    pass\n\nDup()\n")

        built = json.loads(code_index(str(root), operation="build"))
        assert built["success"] is True
        assert built["stats"]["new_files"] == 2

        opened: list[str] = []
        real_open = builtins.open

        def counting_open(file, *args, **kwargs):
            opened.append(os.fspath(file))
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", counting_open)
        res = json.loads(symbol_search("Dup", str(root), exact=True, find_usages=True))
        monkeypatch.undo()

        assert res["success"] is True
        assert res["total"] == 2  # two declarations named Dup (a.py, b.py)
        scanned = [p for p in opened if p.endswith(".py")]
        assert sorted(os.path.basename(p) for p in scanned) == ["a.py", "b.py"]
        # Each result gets the full occurrence count (43: 41 in a.py + 2 in b.py)
        # but at most 30 retained context samples.
        for result in res["results"]:
            assert result["usage_count"] == 43
            assert len(result["usages"]) == 30
            assert result["usage_count"] > len(result["usages"])
