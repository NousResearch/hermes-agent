"""The manual install default, the shared ResolveResult seam and the profile-scoped install cache,
driven against a temporary ``HERMES_HOME`` with real executables on disk: the installer is never
faked in Python (a ``go`` on PATH that records its argv stands in for the toolchain)."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from agent.lsp import install
from agent.lsp.manager import LSPService
from agent.lsp.workspace import clear_cache
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

pytestmark = pytest.mark.platforms("posix")

_MOCK = str(Path(__file__).parent / "_mock_lsp_server.py")


@pytest.fixture(autouse=True)
def _fresh_caches():
    clear_cache()
    yield
    clear_cache()


def _executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh profile home, a trusted Go module checkout, and a PATH whose only ``go`` logs its argv."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    tools = tmp_path / "tools"
    go_log = tmp_path / "go.log"
    _executable(tools / "go", f'echo "$@" >> "{go_log}"\nexit 0\n')
    path = os.pathsep.join([str(tools), "/usr/bin", "/bin"])
    monkeypatch.setenv("PATH", path)
    if any(shutil.which(b, path=path) for b in ("gopls", "rust-analyzer", "typescript-language-server")):
        pytest.skip("a system language server is on the minimal PATH")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "go.mod").write_text("module example.com/m\n\ngo 1.22\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    def configure(**lsp):
        lsp = {"enabled": True, "idle_timeout": 0, "wait_timeout": 5.0, "trusted_workspaces": [str(repo)], **lsp}
        (home / "config.yaml").write_text(json.dumps({"lsp": lsp}), encoding="utf-8")
        svc = LSPService.create_from_config()
        assert svc is not None
        monkeypatch.setattr("agent.lsp.get_service", lambda: svc)
        return svc

    def go_calls():
        return go_log.read_text(encoding="utf-8").splitlines() if go_log.exists() else []

    return home, repo, configure, go_calls


def _settle(future):
    return None if future is None else future.result(timeout=60)


def test_fresh_home_installs_nothing_by_default(world):
    """No ``lsp.install_strategy`` in config: editing a Go file never runs an installer."""
    home, repo, configure, go_calls = world
    svc = configure()
    src = repo / "main.go"
    src.write_text("package main\n", encoding="utf-8")
    try:
        _settle(svc.start_edit_check(str(src), pre_text=None, post_text="package main\n"))
        assert not [c for c in go_calls() if c.startswith("install")], go_calls()
        assert not (home / "lsp" / "node_modules").exists()
        assert svc.get_status()["install_strategy"] == "manual"
    finally:
        svc.shutdown()


def test_binary_staged_in_hermes_home_is_used_under_manual(world):
    """A server an earlier ``hermes lsp install`` staged in ``<HERMES_HOME>/lsp/bin`` still runs."""
    home, repo, configure, go_calls = world
    _executable(home / "lsp" / "bin" / "gopls", f'exec "{sys.executable}" "{_MOCK}" "$@"\n')
    svc = configure(servers={"gopls": {"env": {"MOCK_LSP_SCRIPT": "errors"}}})
    src = repo / "main.go"
    src.write_text("package main\n", encoding="utf-8")
    try:
        result = _settle(svc.start_edit_check(str(src), pre_text=None, post_text="package main\n"))
        assert result.diagnostics and result.diagnostics[0]["source"] == "mock-lsp"
        assert not [c for c in go_calls() if c.startswith("install")]
    finally:
        svc.shutdown()


@pytest.mark.parametrize("ext", [".ts", ".go", ".rs"])
def test_edit_with_no_server_binary_runs_the_shell_linter(world, monkeypatch, ext):
    """No language server binary anywhere: the per-file shell linter runs instead of being skipped for
    an LSP tier that cannot start.  The linter process itself is the terminal backend's; only its
    launch is recorded here."""
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.models import ExecuteResult
    from tools.builtin.files.operations import ShellFileOperations

    _home, repo, configure, _go_calls = world
    svc = configure(install_strategy="manual")
    fops = ShellFileOperations(LocalEnvironment(cwd=str(repo)))
    ran = []
    monkeypatch.setattr(fops.shell, "has_command", lambda _cmd: True)
    monkeypatch.setattr(fops.shell, "run", lambda cmd, **_k: ran.append(cmd) or ExecuteResult(stdout="", exit_code=0))
    monkeypatch.setattr(fops.linter, "_run_managed_node_linter",
                        lambda _ext, path: ran.append(f"npx tsc --noEmit {path}") or ExecuteResult(stdout="", exit_code=0))
    src = repo / f"main{ext}"
    src.write_text("x\n", encoding="utf-8")
    try:
        result = fops.linter.check(str(src))
        assert result.success and not result.skipped, result
        assert ran and str(src) in ran[0]
    finally:
        svc.shutdown()


def test_multiplexed_profiles_do_not_share_install_results(tmp_path):
    """Two profiles served by one process each get the server staged in their own home."""
    staged = {}
    for name in ("a", "b"):
        home = tmp_path / name
        staged[name] = _executable(home / "lsp" / "bin" / "gopls", "exit 0\n")
    for name in ("a", "b"):
        token = set_hermes_home_override(tmp_path / name)
        try:
            assert install.try_install("gopls", "auto") == str(staged[name])
        finally:
            reset_hermes_home_override(token)


def test_reset_install_cache_forgets_every_profile(tmp_path):
    _executable(tmp_path / "a" / "lsp" / "bin" / "gopls", "exit 0\n")
    token = set_hermes_home_override(tmp_path / "a")
    try:
        install.try_install("gopls", "auto")
    finally:
        reset_hermes_home_override(token)
    assert install._install_results
    install.reset_install_cache()
    assert not install._install_results and not install._install_locks


def test_missing_preferred_server_falls_through_without_marking_broken(world, full_registry, monkeypatch):
    """When the preferred server for an extension has no binary, resolve_server falls through
    to the next runnable candidate and start_edit_check uses it without marking the preferred
    server permanently broken."""
    import pm
    from agent.lsp import servers as lsp_servers

    home, repo, configure, _go_calls = world
    (repo / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    _executable(
        home / "lsp" / "bin" / "pyright-langserver",
        f'exec "{sys.executable}" "{_MOCK}" "$@"\n',
    )
    real_python_tool = pm.python_tool
    monkeypatch.setattr(pm, "python_tool", lambda name, *a, **k: None if name == "ty" else real_python_tool(name, *a, **k))
    svc = configure(
        install_strategy="manual",
        servers={"pyright": {"env": {"MOCK_LSP_SCRIPT": "errors"}}},
    )
    src = repo / "app.py"
    src.write_text("x: int = 1\n", encoding="utf-8")
    try:
        cands = svc._candidates(str(src))
        assert [c.server_id for c in cands][:2] == ["ty", "pyright"]
        assert lsp_servers.resolve_command(cands[0], str(repo), svc._context(str(repo), True)) is None
        resolved = svc.resolve_server(str(src))
        assert resolved.reason == "" and resolved.server is not None
        assert resolved.server.server_id == "pyright"
        result = _settle(svc.start_edit_check(str(src), pre_text=None, post_text="x: int = 1\n"))
        assert result is not None and result.diagnostics and result.diagnostics[0]["source"] == "mock-lsp"
        assert ("ty", str(repo)) not in svc._broken
        assert not any(sid == "ty" for sid, _ in svc._broken)
    finally:
        svc.shutdown()


def test_auto_strategy_still_treats_missing_binary_as_runnable(world):
    """Under install_strategy='auto', a missing binary still resolves as runnable so spawn installs it."""
    _home, repo, configure, _go_calls = world
    svc = configure(install_strategy="auto")
    src = repo / "main.go"
    src.write_text("package main\n", encoding="utf-8")
    try:
        resolved = svc.resolve_server(str(src))
        assert resolved.reason == "" and resolved.server is not None
        assert resolved.server.server_id == "gopls"
    finally:
        svc.shutdown()


def test_npx_no_install_missing_package_counts_as_unusable_linter():
    """``npx --no-install`` with no local ``tsc`` (online: 'canceled due to missing packages'; offline:
    ENOTCACHED) skips the shell lint instead of flagging false syntax errors, and never fetches one."""
    from tools.builtin.files.lint import _MANAGED_NODE_LINTERS, LINTERS, _looks_like_linter_unusable

    assert "--no-install" in LINTERS[".ts"].split() and "--no-install" in _MANAGED_NODE_LINTERS[".ts"]
    assert _looks_like_linter_unusable(
        "npx",
        'npm error npx canceled due to missing packages and no YES option: ["tsc@2.0.4"]\n',
    ) is True
    assert _looks_like_linter_unusable(
        "npx",
        "npm error code ENOTCACHED\nnpm error request to https://registry.npmjs.org/tsc failed: cache mode "
        "is 'only-if-cached' but no cached response is available.\n",
    ) is True
    assert _looks_like_linter_unusable("npx", "npm ERR! code ENOTFOUND\nnpm ERR! network request failed\n") is True
    assert _looks_like_linter_unusable("npx", "npm \x1b[31merror\x1b[39m \x1b[94mcode\x1b[39m EAI_AGAIN\n") is True
    assert _looks_like_linter_unusable(
        "npx",
        "app.ts(3,7): error TS2304: Cannot find name 'ENOTFOUND'.\n",
    ) is False
    assert _looks_like_linter_unusable(
        "npx",
        "app.ts(1,7): error TS2322: Type '\"npm error code ENOTFOUND\"' is not assignable to type '\"ok\"'.\n",
    ) is False
    assert _looks_like_linter_unusable(
        "npx",
        "app.ts(1,1): error TS2304: Cannot find name 'foo'.\n",
    ) is False


@pytest.mark.parametrize("fault", ["agent.lsp.get_service", "agent.lsp.deferred.take"])
def test_lsp_fault_after_the_write_landed_never_raises(world, monkeypatch, fault):
    """The file is already on disk when the LSP tier runs: a fault there costs the check, not the write."""
    from agent.lsp import check

    home, repo, configure, _go_calls = world
    _executable(home / "lsp" / "bin" / "gopls", f'exec "{sys.executable}" "{_MOCK}" "$@"\n')
    svc = configure()
    src = repo / "main.go"
    src.write_text("package main\n", encoding="utf-8")

    def boom(*_a, **_k):
        raise RuntimeError("injected")

    try:
        assert svc.resolve_server(str(src)).runnable
        monkeypatch.setattr(fault, boom)
        assert check.check_edit(str(src), post_content="package main\n") == ""
        assert check.handles_extension(".go") is True
    finally:
        svc.shutdown()


def test_one_write_asks_once_which_server_checks_the_file(world, monkeypatch):
    """The lint skip and the edit check of one write act on the same resolve_server answer."""
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    home, repo, configure, _go_calls = world
    _executable(home / "lsp" / "bin" / "gopls", f'exec "{sys.executable}" "{_MOCK}" "$@"\n')
    svc = configure()
    asked = []
    resolve = svc.resolve_server
    monkeypatch.setattr(svc, "resolve_server", lambda path: asked.append(path) or resolve(path))
    src = repo / "main.go"
    try:
        ops = ShellFileOperations(LocalEnvironment(cwd=str(repo)))
        result = ops.write_file(str(src), "package main\n")
        assert result.error is None and "LSP server handles .go" in result.lint["message"]
        assert asked == [str(src)]
        # An extension whose lint does not depend on the answer: nothing is asked for a write that
        # fails its lint, and a clean one asks once, after the lint.
        del asked[:]
        script = repo / "tool.py"
        assert ops.write_file(str(script), "def broken(:\n").lint["status"] == "error"
        assert asked == []
        assert ops.write_file(str(script), "x = 1\n").lint["status"] == "ok"
        assert asked == [str(script)]
    finally:
        svc.shutdown()
