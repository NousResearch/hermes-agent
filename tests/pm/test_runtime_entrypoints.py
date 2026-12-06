"""Bootstrap entrypoints must hand dependency operations to PM's own interpreter."""
import json
from types import SimpleNamespace

import pytest


def test_cli_dispatches_before_calling_engine(monkeypatch):
    from pm import cli, runtime

    calls = []
    monkeypatch.setattr(runtime, "is_runtime", lambda: False)
    monkeypatch.setattr(runtime, "run_cli", lambda argv: calls.append(argv) or 19)
    monkeypatch.setattr(cli, "cmd_install", lambda args: pytest.fail("caller imported the engine"))
    argv = ["install", "venv"]
    assert cli.main(argv) == 19
    assert calls == [argv]


def test_cli_runtime_executes_without_redispatch(monkeypatch):
    from pm import cli, runtime

    monkeypatch.setattr(runtime, "is_runtime", lambda: True)
    monkeypatch.setattr(runtime, "run_cli", lambda argv: pytest.fail("recursive PM dispatch"))
    monkeypatch.setattr(cli, "cmd_install", lambda args: 7 if args.names == ["venv"] else 1)
    assert cli.main(["install", "venv"]) == 7


@pytest.mark.parametrize("stray", ['{"name": "unrelated-app", "version": "1.0.0"}', '{"repo": "elsewhere"}'])
def test_unrelated_manifest_beside_a_checkout_does_not_demand_a_packaged_runtime(tmp_path, monkeypatch, stray):
    """#129301: `python -m pm.cli install` (setup-hermes.sh) in a checkout whose parent holds some
    other tool's manifest.json bootstraps PM's runtime instead of failing "packaged PM runtime is
    missing or invalid"."""
    from pm import cli, paths, runtime

    project = tmp_path / "hermes-agent"
    project.mkdir()
    (tmp_path / "manifest.json").write_text(stray, encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: project)
    monkeypatch.delenv("HERMES_INSTALL_ROOT", raising=False)
    calls = []
    monkeypatch.setattr(runtime, "run_cli", lambda argv: calls.append(argv) or 0)
    assert cli.main(["install", "venv"]) == 0
    assert calls == [["install", "venv"]]


def test_stamped_bundle_with_a_damaged_manifest_keeps_its_packaged_runtime(tmp_path, monkeypatch):
    """Only a stray manifest beside a checkout is ignored: a sealed Desktop bundle (stamp says
    `payload: bundled`) whose manifest is unreadable still runs its shipped PM runtime, never a
    mutable bootstrap."""
    from pm import paths, runtime

    payload = tmp_path / "payload"
    project = payload / "hermes-agent"
    project.mkdir(parents=True)
    (payload / "manifest.json").write_text('{"repo": "hermes-ag', encoding="utf-8")
    (project / "install-stamp.json").write_text(json.dumps({"payload": "bundled", "distribution": "desktop-app"}))
    shipped = payload / "pm-runtime"
    (shipped / "site").mkdir(parents=True)
    (shipped / "bin").mkdir()
    (shipped / "bin" / "python").write_text("")
    (shipped / "pm-runtime.json").write_text(json.dumps({"python": "bin/python", "sitePackages": "site"}))
    monkeypatch.setattr(paths, "repo_root", lambda: project)
    monkeypatch.delenv("HERMES_INSTALL_ROOT", raising=False)
    assert runtime._resident_runtime() == ((shipped / "bin" / "python").resolve(), (shipped / "site").resolve())


def test_ci_dependency_phase_uses_isolated_runtime(tmp_path, monkeypatch):
    from pm import client
    from pm import paths
    from scripts.ci import setup_toolchain

    project = tmp_path / "source"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname="ci-proof"\nversion="1"\n'
                                            '[dependency-groups]\ndev=[]\ntest=[]\n')
    monkeypatch.setattr(paths, "repo_root", lambda: project)
    monkeypatch.setattr(client, "is_runtime", lambda: False)
    calls = []

    def request(operation, arguments, **kwargs):
        calls.append((operation, arguments))
        return str(tmp_path / "test-environment/bin/python") if operation == "ensure_project_environment" else None

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(setup_toolchain, "python3_alias", lambda _: None)
    monkeypatch.setattr(setup_toolchain, "file_commands", lambda *args: None)
    monkeypatch.setattr(setup_toolchain, "add_path", lambda *args: None)
    setup_toolchain.dependencies(SimpleNamespace(home=tmp_path, extras=[], test_environment=True, toolchain="all"))
    assert [operation for operation, _ in calls] == ["check_project_lock", "ensure_project_environment"]
    assert calls[0][1]["source"] == str(project)
    assert calls[1][1]["extras"] == []
    assert calls[1][1]["groups"] == ["dev", "test"]
    assert all(arguments["explicit"] for _, arguments in calls)


def test_store_root_reads_executing_trees_canonical_install_stamp(tmp_path, monkeypatch):
    from pm import environments, paths

    project = tmp_path / "source"
    project.mkdir()
    package = tmp_path / "package"
    package.mkdir()
    runtime = tmp_path / "packaged-tools"
    (package / "install-stamp.json").write_text(json.dumps({"runtimeDir": str(runtime)}))
    monkeypatch.setattr(paths, "repo_root", lambda: project)
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(package))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)

    assert environments.store_root(project) == runtime


@pytest.mark.parametrize("layout", ["beside-tree", "install-root"])
def test_store_root_resolves_a_relative_runtime_dir_against_its_stamp(tmp_path, monkeypatch, layout):
    """``runtimeDir`` is relative to the stamp's directory (scripts/write_install_stamp.py), never the cwd."""
    from pm import environments, paths

    project = tmp_path / "package" / "hermes-agent"
    project.mkdir(parents=True)
    stamp_dir, value = project, ".."
    if layout == "install-root":
        stamp_dir, value = tmp_path / "package" / "share", "tools"
        stamp_dir.mkdir()
        monkeypatch.setattr(paths, "repo_root", lambda: project)
        monkeypatch.setenv("HERMES_INSTALL_ROOT", str(stamp_dir))
    (stamp_dir / "install-stamp.json").write_text(json.dumps({"runtimeDir": value}))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    shell = tmp_path / "shell" / "cwd"
    shell.mkdir(parents=True)
    monkeypatch.chdir(shell)

    assert environments.store_root(project) == (stamp_dir / value).resolve()


@pytest.mark.parametrize("distribution", ["nix", "docker"])
def test_packaged_runtime_uses_explicit_stamp_without_tool_downloads(tmp_path, monkeypatch, distribution):
    from pm import runtime, paths

    monkeypatch.setattr("pm._uv._toolchain", lambda **kw: pytest.fail("packaged PM tried to download tools"))
    project = tmp_path / "app"
    project.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: project)
    install_root = tmp_path / "package"
    install_root.mkdir()
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(install_root))
    pm = install_root / "pm-runtime"
    site = pm / "site-packages"
    site.mkdir(parents=True)
    python = install_root / "python"
    python.touch()
    (pm / "pm-runtime.json").write_text(json.dumps({"python": str(python), "sitePackages": str(site)}))
    stamp = {"distribution": distribution, "pmRuntime": str(pm)}
    (install_root / "install-stamp.json").write_text(json.dumps(stamp))
    command = runtime.runtime_command(project / "worker.py", ["argument"])
    assert command[:4] == [str(python), "-I", "-S", "-B"]
    assert str(site) in command
    assert command[-2:] == [str(project / "worker.py"), "argument"]
    (pm / "pm-runtime.json").unlink()
    from pm.package import InstallError
    with pytest.raises(InstallError, match="PM runtime"):
        runtime.runtime_command(project / "worker.py")
