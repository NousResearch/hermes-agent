"""Tests for code_index tool."""

import json
import os
import tempfile

import pytest


class TestCodeIndex:
    @pytest.fixture
    def temp_project(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "src")
            os.makedirs(src)
            py_file = os.path.join(src, "main.py")
            with open(py_file, "w") as f:
                f.write("class User:\n    def __init__(self, name):\n        self.name = name\n")
                f.write("\ndef hello():\n    return 'world'\n")
                f.write("\nimport os\nfrom pathlib import Path\n")
            ts_file = os.path.join(src, "types.ts")
            with open(ts_file, "w") as f:
                f.write("export interface User {\n  name: string;\n  age: number;\n}\n")
                f.write("\nexport function greet(name: string): string {\n  return `Hello ${name}`;\n}\n")
            yield tmpdir

    def test_check_requirements(self):
        from tools.code_index import check_code_index_requirements
        assert check_code_index_requirements() is True

    def test_build_index(self, temp_project):
        from tools.code_index import code_index
        output = code_index(temp_project, operation="build")
        data = json.loads(output)
        assert data["success"] is True
        assert data["operation"] == "build"
        assert data["stats"]["new_files"] >= 2
        assert data["stats"]["symbols_found"] >= 4

    def test_clear_index(self, temp_project):
        from tools.code_index import code_index
        code_index(temp_project, operation="build")
        output = code_index(temp_project, operation="clear")
        data = json.loads(output)
        assert data["success"] is True
        assert data["operation"] == "clear"

    def test_status_after_build(self, temp_project):
        from tools.code_index import code_index
        code_index(temp_project, operation="build")
        output = code_index(temp_project, operation="status")
        data = json.loads(output)
        assert data["success"] is True
        assert data["indexed"] is True
        assert data["symbols"] >= 4

    def test_status_no_index(self, temp_project):
        from tools.code_index import code_index
        output = code_index(temp_project, operation="status")
        data = json.loads(output)
        assert data["success"] is True
        assert data["indexed"] is False

    def test_project_root_not_found(self):
        from tools.code_index import code_index
        output = code_index("/nonexistent/path", operation="build")
        data = json.loads(output)
        assert data["success"] is False

    def test_build_with_file_pattern(self, temp_project):
        from tools.code_index import code_index
        output = code_index(temp_project, operation="build", file_pattern="*.ts")
        data = json.loads(output)
        assert data["success"] is True
        assert data["stats"]["new_files"] >= 1

    def test_build_targeted_path(self, temp_project):
        from tools.code_index import code_index
        src = os.path.join(temp_project, "src")
        output = code_index(temp_project, operation="build", path=src)
        data = json.loads(output)
        assert data["success"] is True
        assert data["stats"]["new_files"] >= 2


class TestCodeIndexSchema:
    def test_schema_has_required_fields(self):
        from tools.code_index import CODE_INDEX_SCHEMA
        assert CODE_INDEX_SCHEMA["name"] == "code_index"
        props = CODE_INDEX_SCHEMA["parameters"]["properties"]
        assert "project_root" in props
        assert "operation" in props
        assert props["operation"]["enum"] == ["build", "status", "clear"]


class TestExtractSymbols:
    def test_python_symbols(self):
        from tools.code_index import _extract_symbols
        content = "class Foo:\n    def bar(self):\n        pass\ndef baz():\n    pass"
        symbols = _extract_symbols(content, "python")
        names = [s["name"] for s in symbols if s["type"] in ("class", "function")]
        assert "Foo" in names
        assert "baz" in names

    def test_ts_symbols(self):
        from tools.code_index import _extract_symbols
        content = "interface User {}\nfunction greet() {}\nconst x = 1"
        symbols = _extract_symbols(content, "typescript")
        names = [s["name"] for s in symbols]
        assert "User" in names
        assert "greet" in names

    def test_go_symbols(self):
        from tools.code_index import _extract_symbols
        content = "func Hello() {}\ntype Config struct {}\nconst MaxValue = 100"
        symbols = _extract_symbols(content, "go")
        names = [s["name"] for s in symbols]
        assert "Hello" in names

    def test_rust_symbols(self):
        from tools.code_index import _extract_symbols
        content = "fn hello() {}\nstruct Config {}"
        symbols = _extract_symbols(content, "rust")
        names = [s["name"] for s in symbols]
        assert "hello" in names

    def test_detect_language(self):
        from tools.code_index import _detect_language
        assert _detect_language("test.py") == "python"
        assert _detect_language("test.ts") == "typescript"
        assert _detect_language("test.js") == "javascript"
        assert _detect_language("test.go") == "go"
        assert _detect_language("test.rs") == "rust"
        assert _detect_language("test.unknown") == "unknown"


# ---------------------------------------------------------------------------
# Regression: Rust impl capture group
# ---------------------------------------------------------------------------


class TestRustImplCapture:
    """Rust impl lines must be captured with a valid symbol name, not skipped."""

    def test_impl_named_type(self):
        from tools.code_index import _extract_symbols
        content = "impl Foo {\n    fn bar(&self) {}\n}"
        symbols = _extract_symbols(content, "rust")
        impl_names = [s["name"] for s in symbols if s["type"] == "impl"]
        assert "Foo" in impl_names

    def test_impl_for_type(self):
        from tools.code_index import _extract_symbols
        content = "impl Display for MyStruct {\n    fn fmt(&self) {}\n}"
        symbols = _extract_symbols(content, "rust")
        impl_names = [s["name"] for s in symbols if s["type"] == "impl"]
        assert "Display for MyStruct" in impl_names

    def test_impl_no_crash_on_bare_impl(self):
        """Bare 'impl {' without a name must not crash."""
        from tools.code_index import _extract_symbols
        content = "impl {\n    fn new() {}\n}"
        # Should not raise IndexError
        symbols = _extract_symbols(content, "rust")
        # No impl symbol should be captured (no name to capture)
        impl_syms = [s for s in symbols if s["type"] == "impl"]
        assert len(impl_syms) == 0


# ---------------------------------------------------------------------------
# Regression: DB key collision (basename → hash)
# ---------------------------------------------------------------------------


class TestIndexDbCollision:
    """Two projects with the same basename must get separate indexes."""

    def test_same_basename_different_roots(self):
        from tools.code_index import code_index, _index_db_path
        with tempfile.TemporaryDirectory() as tmpdir:
            root_a = os.path.join(tmpdir, "work", "a", "api")
            root_b = os.path.join(tmpdir, "work", "b", "api")
            os.makedirs(root_a)
            os.makedirs(root_b)

            with open(os.path.join(root_a, "a.py"), "w") as f:
                f.write("def alpha(): pass\n")
            with open(os.path.join(root_b, "b.py"), "w") as f:
                f.write("def beta(): pass\n")

            code_index(root_a, operation="build")
            code_index(root_b, operation="build")

            db_a = _index_db_path(os.path.abspath(root_a))
            db_b = _index_db_path(os.path.abspath(root_b))
            assert db_a != db_b

            # Verify each index only contains its own file
            import sqlite3
            conn_a = sqlite3.connect(db_a)
            rows_a = conn_a.execute("SELECT path FROM files").fetchall()
            conn_a.close()
            assert any("a.py" in r[0] for r in rows_a)
            assert not any("b.py" in r[0] for r in rows_a)

            conn_b = sqlite3.connect(db_b)
            rows_b = conn_b.execute("SELECT path FROM files").fetchall()
            conn_b.close()
            assert any("b.py" in r[0] for r in rows_b)
            assert not any("a.py" in r[0] for r in rows_b)


# ---------------------------------------------------------------------------
# Regression: stale rows on rebuild (deleted files pruned)
# ---------------------------------------------------------------------------


class TestStaleRowPruning:
    """Rebuild must remove rows for files that no longer exist on disk."""

    def test_deleted_file_removed_after_rebuild(self):
        from tools.code_index import code_index
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = os.path.join(tmpdir, "keep.py")
            f2 = os.path.join(tmpdir, "delete_me.py")
            with open(f1, "w") as f:
                f.write("def keep(): pass\n")
            with open(f2, "w") as f:
                f.write("def doomed(): pass\n")

            code_index(tmpdir, operation="build")

            # Verify both are indexed
            status1 = json.loads(code_index(tmpdir, operation="status"))
            assert status1["files"] == 2

            # Delete one file and rebuild
            os.unlink(f2)
            code_index(tmpdir, operation="build")

            status2 = json.loads(code_index(tmpdir, operation="status"))
            assert status2["files"] == 1

            # Verify the deleted file's symbols are also gone
            import sqlite3

            # Use the helper to find the DB
            from tools.code_index import _index_db_path
            db_path = _index_db_path(os.path.abspath(tmpdir))
            conn = sqlite3.connect(db_path)
            sym_files = conn.execute("SELECT DISTINCT file_path FROM symbols").fetchall()
            conn.close()
            assert not any("delete_me.py" in r[0] for r in sym_files)


class TestToolsetScope:
    """Re-scoped per review: opt-in `code_search` toolset, never in the core schema."""

    def test_code_search_tools_are_opt_in_not_core_and_not_in_web_search(self):
        import tools.code_index
        import tools.symbol_search
        from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, resolve_toolset

        for tool in ("code_index", "symbol_search"):
            assert tool not in _HERMES_CORE_TOOLS
            assert tool in TOOLSETS["code_search"]["tools"]
            assert tool in resolve_toolset("code_search")
            assert tool not in resolve_toolset("search")
            assert tool not in resolve_toolset("hermes-cli")


# ---------------------------------------------------------------------------
# Regression: targeted path updates must preserve the rest of the index
# ---------------------------------------------------------------------------


class TestTargetedPathUpdate:
    def _make_project(self, tmp_path):
        root = tmp_path / "proj"
        (root / "src").mkdir(parents=True)
        (root / "other").mkdir()
        (root / "src" / "a.py").write_text("def alpha_one():\n    pass\n")
        (root / "other" / "b.py").write_text("def beta_two():\n    pass\n")
        return root

    def test_relative_path_update_preserves_other_files(self, tmp_path):
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = self._make_project(tmp_path)
        first = json.loads(code_index(str(root), operation="build"))
        assert first["success"] is True
        assert first["stats"]["new_files"] == 2

        (root / "src" / "a.py").write_text(
            "def alpha_one():\n    pass\n\ndef alpha_new():\n    pass\n"
        )
        upd = json.loads(code_index(str(root), operation="build", path="src"))
        assert upd["success"] is True
        assert upd["stats"]["new_files"] == 1
        assert upd["stats"]["files_scanned"] == 1
        assert json.loads(code_index(str(root), operation="status"))["files"] == 2
        assert json.loads(symbol_search("beta_two", str(root)))["total"] == 1
        assert json.loads(symbol_search("alpha_new", str(root)))["total"] >= 1

    def test_absolute_file_path_update_preserves_other_files(self, tmp_path):
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = self._make_project(tmp_path)
        code_index(str(root), operation="build")
        (root / "src" / "a.py").write_text("def alpha_patched(): pass\n")
        upd = json.loads(code_index(str(root), operation="build", path=str(root / "src" / "a.py")))
        assert upd["success"] is True
        assert json.loads(code_index(str(root), operation="status"))["files"] == 2
        assert json.loads(symbol_search("beta_two", str(root)))["total"] == 1
        assert json.loads(symbol_search("alpha_patched", str(root)))["total"] >= 1

    def test_targeted_update_prunes_deleted_file_inside_scope_only(self, tmp_path):
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = self._make_project(tmp_path)
        code_index(str(root), operation="build")
        (root / "src" / "a.py").unlink()
        upd = json.loads(code_index(str(root), operation="build", path="src"))
        assert upd["success"] is True
        assert upd["stats"]["stale_files_pruned"] == 1
        assert json.loads(code_index(str(root), operation="status"))["files"] == 1
        assert json.loads(symbol_search("beta_two", str(root)))["total"] == 1
        assert json.loads(symbol_search("alpha_one", str(root)))["total"] == 0

    def test_path_escape_rejected(self, tmp_path):
        from tools.code_index import code_index
        root = self._make_project(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "x.py").write_text("def escaped():\n    pass\n")
        code_index(str(root), operation="build")

        rel = json.loads(code_index(str(root), operation="build", path=os.path.join("..", "outside")))
        assert rel["success"] is False
        assert "escapes" in rel["error"].lower()
        absolute = json.loads(code_index(str(root), operation="build", path=str(outside)))
        assert absolute["success"] is False
        assert "escapes" in absolute["error"].lower()
        # Index untouched by rejected targeted updates.
        assert json.loads(code_index(str(root), operation="status"))["files"] == 2

    @pytest.mark.parametrize("root_path", [".", "", "ROOT_ABS"])
    def test_targeted_root_path_prunes_deleted_files(self, tmp_path, root_path):
        """path='.', path='' or the absolute root is a full rebuild and must prune stale rows."""
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = self._make_project(tmp_path)
        code_index(str(root), operation="build")
        (root / "src" / "a.py").unlink()

        arg = str(root) if root_path == "ROOT_ABS" else root_path
        upd = json.loads(code_index(str(root), operation="build", path=arg))
        assert upd["success"] is True, upd
        assert upd["stats"]["stale_files_pruned"] == 1
        assert json.loads(code_index(str(root), operation="status"))["files"] == 1
        assert json.loads(symbol_search("beta_two", str(root)))["total"] == 1
        assert json.loads(symbol_search("alpha_one", str(root)))["total"] == 0


class TestCanonicalRootIdentity:
    def test_symlink_root_shares_index_and_search(self, tmp_path):
        from tools.code_index import _index_db_path, code_index
        from tools.symbol_search import symbol_search
        real = tmp_path / "real_project"
        real.mkdir()
        (real / "mod.py").write_text("def symlink_symbol():\n    pass\n")
        link = tmp_path / "link_project"
        try:
            link.symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        assert _index_db_path(str(link)) == _index_db_path(str(real))
        built = json.loads(code_index(str(link), operation="build"))
        assert built["success"] is True
        found = json.loads(symbol_search("symlink_symbol", str(real)))
        assert found["total"] == 1
        upd = json.loads(code_index(str(real), operation="build"))
        assert upd["success"] is True
        assert json.loads(code_index(str(link), operation="status"))["files"] == 1


class TestCredentialExclusion:
    def test_credential_files_not_indexed_even_with_include_unsafe(self, tmp_path):
        import sqlite3
        from tools.code_index import _index_db_path, code_index
        root = tmp_path / "credproj"
        root.mkdir()
        (root / "app.py").write_text("def public_fn():\n    return 1\n")
        (root / ".env").write_text("SECRET_TOKEN=abc123\ndef leaked_env(): pass\n")
        (root / "id_rsa").write_text("PRIVATEKEYDATA\ndef leaked_key(): pass\n")
        (root / "server.pem").write_text("PEMDATA\ndef leaked_pem(): pass\n")
        (root / "notes.key").write_text("KEYDATA\ndef leaked_key2(): pass\n")

        built = json.loads(code_index(str(root), operation="build", include_unsafe=True))
        assert built["success"] is True
        conn = sqlite3.connect(_index_db_path(str(root)))
        files = {r[0] for r in conn.execute("SELECT path FROM files").fetchall()}
        symbols = {r[0] for r in conn.execute("SELECT name FROM symbols").fetchall()}
        conn.close()
        assert files == {"app.py"}
        assert "leaked_env" not in symbols
        assert "leaked_key" not in symbols
        assert "leaked_pem" not in symbols
        assert "leaked_key2" not in symbols
        assert "public_fn" in symbols
