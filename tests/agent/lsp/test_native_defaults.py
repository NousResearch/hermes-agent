"""ty and tsrs are the defaults only where they keep the project's meaning; everything else keeps the
checker it had (agent.lsp.compat)."""
from __future__ import annotations

import json
import os

import pytest

from agent.lsp import install, manager, servers
from agent.lsp.manager import LSPService


@pytest.fixture
def repo(tmp_path, monkeypatch, full_registry):
    monkeypatch.setattr(manager, "resolve_workspace_for_file", lambda _p: (str(tmp_path), True))
    return tmp_path


def _serving(path, **kw):
    srv = LSPService(enabled=False, wait_mode="document", wait_timeout=0.1, install_strategy="manual",
                     idle_timeout=0, **kw)._server_for(str(path))
    return srv.server_id if srv else None


def test_typescript_project_on_removed_options_keeps_typescript_language_server(repo):
    (repo / "tsconfig.json").write_text('{"compilerOptions": {"strict": true, "moduleResolution": "bundler"}}')
    assert _serving(repo / "a.ts") == "tsrs"

    # baseUrl reached through extends, in a JSONC file with comments and a trailing comma.
    (repo / "base.json").write_text('{\n  // shared\n  "compilerOptions": {"baseUrl": "./src",},\n}\n')
    (repo / "tsconfig.json").write_text(json.dumps({"extends": "./base", "compilerOptions": {"strict": True}}))
    assert _serving(repo / "a.ts") == "typescript"
    assert _serving(repo / "a.ts", binary_overrides={"tsrs": ["/opt/tsrs"]}) == "tsrs"  # an explicit choice
    assert _serving(repo / "a.ts", disabled_servers=["typescript"]) is None  # documented opt-out still holds

    for broken in ('{"extends": 42}', '{"references": {"path": "x"}}', b"\xff\xfe{"):  # unreadable -> old checker
        (repo / "tsconfig.json").write_bytes(broken if isinstance(broken, bytes) else broken.encode())
        assert _serving(repo / "a.ts") == "typescript"


def test_python_project_configuring_pyright_keeps_pyright(repo):
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    assert _serving(repo / "a.py") == "ty"
    (repo / "pyrightconfig.json").write_text("{}")
    assert _serving(repo / "a.py") == "pyright"
    # A pinned pyright that cannot start never hands this project to ty.
    svc = LSPService(enabled=False, wait_mode="document", wait_timeout=0.1, install_strategy="manual",
                     idle_timeout=0, binary_overrides={"pyright": ["/missing/pyright"]})
    svc._mark_broken(("pyright", str(repo)))
    assert svc._server_for(str(repo / "a.py")).server_id == "pyright"
    (repo / "pyproject.toml").write_bytes(b"[project]\nname = '\xff'\n")  # not UTF-8 -> old checker
    assert _serving(repo / "a.py") == "pyright"
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n[tool.ty]\n")
    assert _serving(repo / "a.py") == "ty"
    assert _serving(repo / "a.py", disabled_servers=["pyright"]) is None


@pytest.mark.usefixtures("full_registry")
@pytest.mark.parametrize("location", ["missing", "path", "managed"])
def test_standalone_context_discovers_pyright_without_installing(tmp_path, monkeypatch, location):
    """The default ServerContext can use an existing pyright without installing one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path_bin = tmp_path / "path-bin"
    path_bin.mkdir()
    monkeypatch.setenv("PATH", str(path_bin))

    def unexpected_install(pkg):
        pytest.fail(f"unexpected installation of {pkg}")

    monkeypatch.setattr(install, "_do_install", unexpected_install)
    pyright = next(server for server in servers.SERVERS if server.server_id == "pyright")
    context = servers.ServerContext(workspace_root=str(tmp_path))
    if location == "missing":
        assert pyright.build_spawn(str(tmp_path), context) is None
        return

    folder = path_bin if location == "path" else install.hermes_lsp_bin_dir()
    binary = folder / ("pyright-langserver.exe" if os.name == "nt" else "pyright-langserver")
    binary.touch(mode=0o755)
    spawn = pyright.build_spawn(str(tmp_path), context)
    assert spawn is not None
    assert spawn.command == [str(binary), "--stdio"]


@pytest.mark.platforms("linux")
def test_native_tsrs_binary_is_the_hosts_package(tmp_path):
    modules = tmp_path / "node_modules"
    launcher = modules / "tsrs" / "bin" / "tsrs"
    for package in ("darwin-arm64", "linux-arm64-gnu", "linux-x64-gnu", "win32-x64"):
        exe = modules / "@tsrs" / package / ("tsrs.exe" if package.startswith("win32") else "tsrs")
        exe.parent.mkdir(parents=True)
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n")
    chosen = servers._tsrs_native(str(launcher))
    assert os.path.basename(os.path.dirname(chosen)).startswith("linux-")
    assert os.uname().machine.replace("x86_64", "x64").replace("aarch64", "arm64") in chosen


def test_shellcheck_from_config_starts_bash_language_server(tmp_path, monkeypatch):
    shellcheck = tmp_path / "shellcheck"
    shellcheck.write_text("#!/bin/sh\n")
    shellcheck.chmod(0o755)
    monkeypatch.setattr(servers, "_which", lambda *names: "/opt/bls" if "bash-language-server" in names else None)
    ctx = servers.ServerContext(str(tmp_path), install_strategy="manual",
                                init_overrides={"bash-language-server": {"shellcheckPath": str(shellcheck)}})
    srv = next(s for s in servers.SERVERS if s.server_id == "bash-language-server")
    assert srv.build_spawn(str(tmp_path), ctx).command[0] == "/opt/bls"
    assert srv.build_spawn(str(tmp_path), servers.ServerContext(str(tmp_path), install_strategy="manual")) is None
