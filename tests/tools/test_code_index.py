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


class TestSymbolExtractionRegressions:
    def test_blank_line_separated_top_level_functions_not_duplicated_as_methods(self):
        from tools.code_index import _extract_symbols
        content = "def first():\n    pass\n\n\ndef second():\n    pass\n"
        symbols = _extract_symbols(content, "python")
        functions = [s["name"] for s in symbols if s["type"] == "function"]
        methods = [s["name"] for s in symbols if s["type"] == "method"]
        assert functions == ["first", "second"]
        assert methods == []

    def test_typescript_interface_not_classified_as_class(self):
        from tools.code_index import _extract_symbols
        content = "export interface User {\n  name: string;\n}\nexport class Service {}\n"
        symbols = _extract_symbols(content, "typescript")
        by_name = {s["name"]: s["type"] for s in symbols}
        assert by_name["User"] == "interface"
        assert by_name["Service"] == "class"

    def test_project_relative_glob_rejects_unintended_matches(self):
        from tools.code_index import _matches_file_pattern
        assert _matches_file_pattern("src/app.ts", "*.ts")
        assert not _matches_file_pattern("src/app.tsx", "*.ts")
        assert not _matches_file_pattern("ts_dir/app.py", "*.ts")
        assert not _matches_file_pattern("src/app.ts.bak", "*.ts")
        assert _matches_file_pattern("src/a.py", "src/**/*.py")
        assert _matches_file_pattern("src/pkg/a.py", "src/**/*.py")
        assert not _matches_file_pattern("other/a.py", "src/**/*.py")


class TestFilterAwarePruning:
    def test_filtered_refresh_preserves_unselected_language_rows(self, tmp_path):
        import time
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = tmp_path / "mixed"
        root.mkdir()
        (root / "keep.py").write_text("def py_keep():\n    pass\n")
        ts_file = root / "app.ts"
        ts_file.write_text("export function ts_one() { return 1; }\n")
        built = json.loads(code_index(str(root), operation="build"))
        assert built["success"] is True
        assert built["stats"]["new_files"] == 2

        time.sleep(0.02)
        ts_file.write_text(
            "export function ts_one() { return 1; }\nexport function ts_two() { return 2; }\n"
        )
        refreshed = json.loads(code_index(str(root), operation="build", file_pattern="*.ts"))
        assert refreshed["success"] is True, refreshed
        assert refreshed["stats"]["stale_files_pruned"] == 0
        # Python rows outside the selected filter scope remain indexed/searchable.
        assert json.loads(symbol_search("py_keep", str(root)))["total"] == 1
        assert json.loads(symbol_search("ts_two", str(root)))["total"] >= 1
        assert json.loads(code_index(str(root), operation="status"))["files"] == 2

        # A second unchanged *.ts refresh still keeps the Python rows.
        again = json.loads(code_index(str(root), operation="build", file_pattern="*.ts"))
        assert again["stats"]["stale_files_pruned"] == 0
        assert json.loads(symbol_search("py_keep", str(root)))["total"] == 1


class TestTaskAwareRoots:
    def test_relative_root_uses_task_context_for_index_and_lookup(self, tmp_path, monkeypatch):
        import terminal_backends.workspace_paths as wp
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        project = tmp_path / "task_project"
        project.mkdir()
        (project / "mod.py").write_text("class TaskSymbol:\n    pass\n\ndef task_func():\n    pass\n")
        cwd_dir = tmp_path / "process_cwd"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        calls = []

        def fake_resolve(filepath, task_id="default"):
            calls.append((filepath, task_id))
            if filepath == "rel_project" and task_id == "task-B":
                return project
            raise AssertionError(f"unexpected resolve {filepath!r} for {task_id!r}")

        monkeypatch.setattr(wp, "_resolve_path_for_task", fake_resolve)
        built = json.loads(code_index("rel_project", operation="build", task_id="task-B"))
        assert built["success"] is True, built
        found = json.loads(symbol_search("TaskSymbol", "rel_project", task_id="task-B"))
        assert found["success"] is True
        assert found["total"] == 1
        assert found["results"][0]["name"] == "TaskSymbol"
        assert calls == [("rel_project", "task-B"), ("rel_project", "task-B")]

    def test_unsupported_backend_rejected_before_host_walk(self, tmp_path, monkeypatch):
        import tools.builtin.files.tool as file_tool
        from tools.code_index import code_index
        from tools.symbol_search import symbol_search
        root = tmp_path / "host_project"
        root.mkdir()
        (root / "a.py").write_text("def x(): pass\n")
        monkeypatch.setattr(file_tool, "_file_ops_uses_host_paths", lambda ops: False)
        monkeypatch.setattr(file_tool, "_get_file_ops", lambda task_id="default": object())
        res = json.loads(code_index(str(root), operation="build", task_id="remote"))
        assert res["success"] is False
        assert "requires a host-local terminal backend" in res["error"]
        res2 = json.loads(symbol_search("x", str(root), task_id="remote"))
        assert res2["success"] is False
        assert "requires a host-local terminal backend" in res2["error"]


class TestRegistryDiscovery:
    def test_fresh_registry_discovers_and_dispatches_code_search_tools(self, tmp_path):
        import os
        import subprocess
        import sys
        from pathlib import Path

        project = tmp_path / "discover_proj"
        project.mkdir()
        (project / "sample.py").write_text("class DiscoveredSymbol:\n    pass\n")
        home = tmp_path / "hermes_home"
        home.mkdir()
        repo_root = Path(__file__).resolve().parents[2]
        env = dict(os.environ)
        env["HERMES_HOME"] = str(home)
        code = f'''
import json, sys
import tools.registry as reg
assert "tools.code_index" not in sys.modules
assert "tools.symbol_search" not in sys.modules
imported = reg.discover_builtin_tools()
assert "tools.code_index" in imported and "tools.symbol_search" in imported
for name, toolset in (("code_index", "code_search"), ("symbol_search", "code_search")):
    entry = reg.registry.get_entry(name)
    assert entry is not None and entry.toolset == toolset, (name, entry)
built = json.loads(reg.registry.dispatch(
    "code_index", {{"project_root": {str(project)!r}, "operation": "build"}},
))
assert built["success"] is True, built
found = json.loads(reg.registry.dispatch(
    "symbol_search", {{"project_root": {str(project)!r}, "query": "DiscoveredSymbol"}},
))
assert found["success"] is True and found["total"] >= 1, found
print("ok")
'''
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(repo_root), env=env,
            capture_output=True, text=True, timeout=240, check=False,
        )
        assert proc.returncode == 0, proc.stderr[-2000:] + proc.stdout[-2000:]
        assert "ok" in proc.stdout

    def test_code_search_in_configurable_and_default_off_lists(self):
        import tools.toolsets as ts
        configurable = {entry[0] for entry in ts.CONFIGURABLE_TOOLSETS}
        assert "code_search" in configurable
        assert "code_search" in ts._DEFAULT_OFF_TOOLSETS
