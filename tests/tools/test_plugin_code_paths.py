"""ctx.register_code_path: plugins expose helper packages inside their install dir to execute_code."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli import plugins_code_paths
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
from tools.code_execution_env import _build_child_env
from tools.code_execution_tool import execute_code
from tools.code_kernel import shutdown_all_kernels


@pytest.fixture(autouse=True)
def _clean_code_paths(monkeypatch):
    monkeypatch.setattr(plugins_code_paths, "_REGISTRATIONS", {})
    shutdown_all_kernels()
    yield
    shutdown_all_kernels()


def _make_plugin_home(
    root: Path,
    plugins: dict[str, dict[str, str]],
    *,
    isolation: str = "in_process",
) -> Path:
    """Create a HERMES_HOME with one or more plugins and enable them in config.yaml."""
    for name, files in plugins.items():
        plugin_dir = root / "plugins" / name
        plugin_dir.mkdir(parents=True, exist_ok=True)
        (plugin_dir / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\n", encoding="utf-8")
        for rel, text in files.items():
            target = plugin_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    (root / "config.yaml").write_text(
        f"plugins:\n  enabled: [{', '.join(plugins)}]\n  isolation: {isolation}\n",
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize("isolation", ["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def test_plugin_code_path_importable_in_execute_code_and_removed_on_unload(tmp_path, monkeypatch, isolation):
    """Enabled plugin exposes its bundled package to execute_code; unloading removes it immediately."""
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: tmp_path / "no-bundled")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    home = _make_plugin_home(
        tmp_path / "home",
        {
            "codekit_probe": {
                "__init__.py": (
                    "from pathlib import Path\n"
                    "def register(ctx):\n"
                    "    ctx.register_code_path(Path(__file__).parent / 'lib')\n"
                ),
                "lib/codekit_probe_pkg/__init__.py": "VALUE = 'from-plugin-lib'\n",
                # Decoy hermes_tools.py must NEVER shadow the staging dir's hermes_tools.py.
                "lib/hermes_tools.py": "SHADOWED = True\n",
            },
        },
        isolation=isolation,
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    try:
        manager.discover_and_load()
        assert manager._plugins["codekit_probe"].error is None
        expected_dir = str((home / "plugins" / "codekit_probe" / "lib").resolve())
        assert plugins_code_paths.resolve_code_paths() == (expected_dir,)

        # Import succeeds inside a real execute_code session kernel, and hermes_tools is NOT shadowed.
        raw = execute_code(
            "import codekit_probe_pkg, hermes_tools\n"
            "print(codekit_probe_pkg.VALUE, hasattr(hermes_tools, 'SHADOWED'))\n",
            task_id="test-code-path",
        )
        result = json.loads(raw)
        assert result["status"] == "success", result
        assert result["output"].strip() == "from-plugin-lib False"

        # Reload keeps the path once (no duplicate registration).
        manager.discover_and_load(force=True)
        assert manager._plugins["codekit_probe"].error is None
        assert plugins_code_paths.resolve_code_paths() == (expected_dir,)

        # Unloading removes the path, and the next execute_code cell cannot import it (even without reset=True).
        manager.unload("codekit_probe")
        assert plugins_code_paths.resolve_code_paths() == ()
        raw_after = execute_code(
            "import codekit_probe_pkg\n",
            task_id="test-code-path",
        )
        result_after = json.loads(raw_after)
        assert result_after["status"] == "error", result_after
        assert "ModuleNotFoundError" in (result_after.get("output", "") + result_after.get("error", ""))
    finally:
        plugins_mod._reset_plugin_managers_for_tests()


def test_pythonpath_ordering_and_deduplication(tmp_path, monkeypatch):
    """Staging dir stays first, followed by Hermes entries, inherited PYTHONPATH, then plugin paths."""
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "order_probe"
    lib_a = plugin_dir / "lib_a"
    lib_b = plugin_dir / "lib_b"
    inherited = tmp_path / "user_project"
    staging = tmp_path / "staging"
    for d in (lib_a, lib_b, inherited, staging):
        d.mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("PYTHONPATH", str(inherited))

    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="order_probe", path=str(plugin_dir), source="user"), manager)
    # Relative path, duplicate registration, and absolute Path all resolve cleanly.
    h1 = ctx.register_code_path("lib_a")
    h2 = ctx.register_code_path(lib_a)
    h3 = ctx.register_code_path("lib_b")
    assert h1.kind == "code_path"

    env = _build_child_env(
        rpc_endpoint="sock",
        rpc_token="tok",
        tmpdir=str(staging),
        child_python=sys.executable,
    )
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(staging)
    idx_inherited = parts.index(str(inherited))
    idx_a = parts.index(str(lib_a.resolve()))
    idx_b = parts.index(str(lib_b.resolve()))
    assert 0 < idx_inherited < idx_a < idx_b
    assert parts.count(str(lib_a.resolve())) == 1

    # Disposing one of two duplicate handles keeps lib_a active; disposing both removes it.
    h1.dispose()
    assert str(lib_a.resolve()) in plugins_code_paths.resolve_code_paths()
    h2.dispose()
    assert str(lib_a.resolve()) not in plugins_code_paths.resolve_code_paths()
    assert plugins_code_paths.resolve_code_paths() == (str(lib_b.resolve()),)
    h3.dispose()
    assert plugins_code_paths.resolve_code_paths() == ()


def test_external_project_interpreter_still_receives_plugin_code_paths(tmp_path, monkeypatch):
    """When child_python is an external venv (Hermes root omitted), plugin code paths are still appended."""
    from tools import code_execution_env

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "ext_probe"
    lib_dir = plugin_dir / "lib"
    staging = tmp_path / "staging"
    lib_dir.mkdir(parents=True)
    staging.mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(code_execution_env, "_uses_hermes_python_environment", lambda _py: False)

    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="ext_probe", path=str(plugin_dir), source="user"), manager)
    ctx.register_code_path("lib")

    env = _build_child_env(
        rpc_endpoint="sock",
        rpc_token="tok",
        tmpdir=str(staging),
        child_python="/opt/project-venv/bin/python",
    )
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts == [str(staging), str(lib_dir.resolve())]


def test_inherited_pythonpath_duplicate_is_not_appended_twice(tmp_path, monkeypatch):
    """If inherited PYTHONPATH already contains the plugin dir, _build_child_env does not duplicate it."""
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "dup_probe"
    lib_dir = plugin_dir / "lib"
    staging = tmp_path / "staging"
    lib_dir.mkdir(parents=True)
    staging.mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("PYTHONPATH", str(lib_dir.resolve()))

    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="dup_probe", path=str(plugin_dir), source="user"), manager)
    ctx.register_code_path("lib")

    env = _build_child_env(
        rpc_endpoint="sock",
        rpc_token="tok",
        tmpdir=str(staging),
        child_python=sys.executable,
    )
    parts = env["PYTHONPATH"].split(os.pathsep)
    assert parts.count(str(lib_dir.resolve())) == 1


def test_validation_rejects_outside_missing_non_dir_and_entrypoint(tmp_path, monkeypatch):
    """Paths outside the plugin dir, symlinks escaping it, missing paths, files, and entrypoints fail."""
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "val_probe"
    sub_dir = plugin_dir / "sub"
    outside_dir = tmp_path / "outside"
    for d in (sub_dir, outside_dir):
        d.mkdir(parents=True)
    regular_file = plugin_dir / "helper.py"
    regular_file.write_text("X = 1\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="val_probe", path=str(plugin_dir), source="user"), manager)

    # Plugin root itself ('.') is valid.
    root_handle = ctx.register_code_path(".")
    assert plugins_code_paths.resolve_code_paths() == (str(plugin_dir.resolve()),)
    root_handle.dispose()

    # Outside paths (absolute and relative traversal) are refused.
    with pytest.raises(ValueError, match="must be inside plugin directory"):
        ctx.register_code_path(outside_dir)
    with pytest.raises(ValueError, match="must be inside plugin directory"):
        ctx.register_code_path("../../outside")
    with pytest.raises(ValueError, match="must be inside plugin directory"):
        ctx.register_code_path("../nonexistent_outside")

    # Missing directory inside plugin dir raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        ctx.register_code_path("does_not_exist")

    # Regular file inside plugin dir raises ValueError.
    with pytest.raises(ValueError, match="not a directory"):
        ctx.register_code_path("helper.py")

    # Empty / wrong-type arguments raise ValueError / TypeError.
    with pytest.raises(ValueError, match="non-empty"):
        ctx.register_code_path("   ")
    with pytest.raises(TypeError):
        ctx.register_code_path(123)  # type: ignore[arg-type]

    # Entrypoint plugins have no install directory and are refused.
    ep_ctx = PluginContext(
        PluginManifest(name="ep_probe", path="pkg.mod:register", source="entrypoint"),
        manager,
    )
    with pytest.raises(ValueError, match="no install directory"):
        ep_ctx.register_code_path("lib")

    # Symlink escaping plugin dir is refused; symlink staying inside is allowed.
    escape_link = plugin_dir / "escape"
    internal_link = plugin_dir / "alias"
    try:
        escape_link.symlink_to(outside_dir, target_is_directory=True)
        internal_link.symlink_to(sub_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted in this environment")

    with pytest.raises(ValueError, match="must be inside plugin directory"):
        ctx.register_code_path("escape")

    alias_handle = ctx.register_code_path("alias")
    assert plugins_code_paths.resolve_code_paths() == (str(sub_dir.resolve()),)
    alias_handle.dispose()


@pytest.mark.platforms("posix")
def test_validation_rejects_pathsep_in_directory_name(tmp_path, monkeypatch):
    """A directory name containing os.pathsep (':') cannot split into bogus PYTHONPATH entries."""
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "colon_probe"
    bad_dir = plugin_dir / f"a{os.pathsep}b"
    bad_dir.mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="colon_probe", path=str(plugin_dir), source="user"), manager)

    with pytest.raises(ValueError, match="must not contain"):
        ctx.register_code_path(bad_dir)


def test_deleted_directory_is_skipped_at_resolve_time(tmp_path, monkeypatch):
    """If a registered directory is deleted after registration, resolve_code_paths omits it."""
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "gone_probe"
    lib_dir = plugin_dir / "lib"
    lib_dir.mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = PluginContext(PluginManifest(name="gone_probe", path=str(plugin_dir), source="user"), manager)
    ctx.register_code_path("lib")
    assert plugins_code_paths.resolve_code_paths() == (str(lib_dir.resolve()),)

    lib_dir.rmdir()
    assert plugins_code_paths.resolve_code_paths() == ()


def test_profile_isolation_keeps_code_paths_separate(tmp_path, monkeypatch):
    """Profile A's plugin code paths never leak into Profile B's execute_code child env."""
    home_a, home_b = tmp_path / "profile_a", tmp_path / "profile_b"
    lib_a = home_a / "plugins" / "alpha" / "lib"
    lib_b = home_b / "plugins" / "beta" / "lib"
    staging = tmp_path / "staging"
    for d in (lib_a, lib_b, staging):
        d.mkdir(parents=True)

    monkeypatch.delenv("PYTHONPATH", raising=False)
    mgr_a = PluginManager(scope_key=hermes_home_key(home_a), owner_home=home_a)
    mgr_b = PluginManager(scope_key=hermes_home_key(home_b), owner_home=home_b)
    PluginContext(PluginManifest(name="alpha", path=str(lib_a.parent), source="user"), mgr_a).register_code_path("lib")
    PluginContext(PluginManifest(name="beta", path=str(lib_b.parent), source="user"), mgr_b).register_code_path("lib")

    def build_for(home: Path) -> list[str]:
        token = set_hermes_home_override(home)
        try:
            env = _build_child_env(
                rpc_endpoint="sock",
                rpc_token="tok",
                tmpdir=str(staging),
                child_python=sys.executable,
            )
            return env["PYTHONPATH"].split(os.pathsep)
        finally:
            reset_hermes_home_override(token)

    pp_a = build_for(home_a)
    pp_b = build_for(home_b)
    assert str(lib_a.resolve()) in pp_a and str(lib_b.resolve()) not in pp_a
    assert str(lib_b.resolve()) in pp_b and str(lib_a.resolve()) not in pp_b
