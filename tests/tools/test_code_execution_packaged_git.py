"""Git inherited by an external process launched from a local kernel (#161495)."""

import os
import sys
from pathlib import Path

import pytest

from agent.session_client_env import client_env_scope
from hermes_cli.boot_bootstrap import _git_binary
from pm import install, paths, registry
from pm.lock import Facts, Lockfile
from pm.packages import Git
from pm.store import current_target, tree_digest
from tests.tools import _child_env_fixtures
from tools.code_execution_env import _build_child_env

child_env = _child_env_fixtures.child_env
project_python = _child_env_fixtures.project_python


@pytest.fixture
def packaged_git(child_env, monkeypatch):
    # A real store and copy on this host. The package path is data, not an OS override.
    programs = child_env.resolve() / "Program Files"
    store = programs / "WindowsApps/Hermes_1.0.0.0_x64__publisher/payload/tools"
    writable = child_env / "writable"
    monkeypatch.setattr(paths, "writable_store_root", lambda: writable)
    monkeypatch.setattr(install, "lazy_installs_allowed", lambda: True)
    package, target = Git(), current_target()
    if os.name != "nt":
        # PM normally leaves Git to the system on POSIX. Give this fixture a native probe.
        package.gaps = {}
        package.binary_rel = {target: "cmd/git"}
    monkeypatch.setitem(registry._packages, "git", package)
    lock, artifact = Lockfile(child_env / "lock.json"), "1" * 64
    lock.set_pin("git", "test", {target: {"url": "https://test.invalid", "sha256": artifact}})
    lock.save()
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
    entry = store / package.store_entry("test", target)
    binary = package.binary(entry, target)
    assert binary is not None
    binary.parent.mkdir(parents=True)
    (entry / "usr/bin").mkdir(parents=True)
    (store.parent / "manifest.json").write_text("{}", encoding="utf-8")
    if os.name == "nt":
        binary.write_bytes(b"fixture")
        package.verify = lambda entry, target: ""
    else:
        binary.write_text('#!/bin/sh\nprintf "%s\\n" "$0"\n', encoding="utf-8")
        binary.chmod(0o755)
    Facts(store / "facts.json").record("git", "test", entry.name, package.env(entry, target), store,
                                       target=target, artifacts=[artifact], digest=tree_digest(entry))
    # Unwind these overrides before child_env restores the outer process environment.
    with monkeypatch.context() as env:
        env.setenv("ProgramFiles", str(programs))
        env.setenv("HERMES_RUNTIME_DIR", str(store))
        env.setenv("PATH", install.store_first_path(""))
        yield entry, writable / entry.name


@pytest.mark.platforms("windows")
def test_terminal_git_and_ssh_resolve_outside_the_package(child_env, monkeypatch, tmp_path):
    """The terminal ran the packaged login bash, whose /etc/profile put the packaged git and
    ssh first for every program the terminal starts (#161495)."""
    import shutil

    from hermes_platform.resolver.windows_package import package_full_name
    from pm import user_facing
    from terminal_backends import local

    system_git = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git"
    if not (system_git / "usr/bin/ssh.exe").is_file():
        pytest.skip("a Git for Windows installation is required")
    package, target = Git(), current_target()
    monkeypatch.setitem(registry._packages, "git", package)
    lock, artifact = Lockfile(child_env / "lock.json"), "1" * 64
    lock.set_pin("git", "test", {target: {"url": "https://test.invalid", "sha256": artifact}})
    lock.save()
    monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
    monkeypatch.setattr(paths, "writable_store_root", lambda: child_env / "writable")
    monkeypatch.setattr(install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(package, "verify", lambda entry, target: "")
    # The same sealed payload twice: first outside every installed-package root (a non-Store bundle),
    # then with ProgramFiles naming its WindowsApps root, so package_full_name finds the package.
    store = child_env / "WindowsApps/Hermes_1.0.0.0_x64__publisher/payload/tools"
    shipped = store / package.store_entry("test", target)
    shutil.copytree(system_git, shipped, ignore=shutil.ignore_patterns("doc", "man", "locale", "info", "*.html"))
    (store.parent / "manifest.json").write_text("{}", encoding="utf-8")
    Facts(store / "facts.json").record("git", "test", shipped.name, package.env(shipped, target), store,
                                       target=target, artifacts=[artifact], digest=tree_digest(shipped))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setenv("PATH", install.store_first_path(os.environ["PATH"]))

    def resolved():
        local._git_bash_bin_dirs_cache = None
        result = local.LocalEnvironment(cwd=str(tmp_path), timeout=120).execute(
            'for p in "$BASH" "$(type -P git)" "$(type -P ssh)"; do cygpath -w "$p"; done')
        found = [Path(line.strip()).resolve() for line in result["output"].splitlines() if line.strip()]
        assert len(found) == 3, result
        return found

    monkeypatch.setattr(local, "_git_bash_bin_dirs_cache", None)
    assert user_facing.applies() and package_full_name(str(store), os.environ) is None
    assert all(p.is_relative_to(shipped.resolve()) for p in resolved())  # unchanged outside a package

    monkeypatch.setenv("ProgramFiles", str(child_env))  # spelled as HERMES_RUNTIME_DIR is
    assert package_full_name(str(store), os.environ) == "Hermes_1.0.0.0_x64__publisher"
    found = resolved()
    assert not [p for p in found if p.is_relative_to(shipped.resolve())], found
    assert all(p.is_relative_to((child_env / "writable").resolve()) for p in found), found


@pytest.mark.platforms("posix")
def test_external_python_inherits_runnable_git_without_system_git(project_python, packaged_git):
    shipped, copied = packaged_git
    parent_path = os.environ["PATH"]
    assert _git_binary() == str(shipped / "cmd/git")
    outside = 'import subprocess; print(subprocess.check_output(["git", "--version"], text=True).strip())'
    ran = _child_env_fixtures.run_code(
        'import json, subprocess\n'
        f'print(json.dumps(subprocess.check_output([{str(project_python[0])!r}, "-I", "-c", {outside!r}], '
        'text=True).strip()))', mode="strict",
    )
    assert Path(ran) == copied / "cmd/git"
    assert tree_digest(copied) == tree_digest(shipped)
    assert _git_binary() == str(shipped / "cmd/git")
    assert os.environ["PATH"] == parent_path


@pytest.mark.platforms("any")
def test_only_inherited_msix_git_dirs_move_in_place(packaged_git, monkeypatch, tmp_path):
    from terminal_backends.local import _append_missing_sane_path_entries as completed  # unchanged on Windows

    shipped, copied = packaged_git

    def kernel_path(path):
        with client_env_scope({"PATH": path}):
            return _build_child_env(rpc_endpoint="unused", rpc_token="unused", tmpdir=str(tmp_path),
                                    child_python=sys.executable)["PATH"]

    client = str(tmp_path / "client" / "WindowsApps")
    assert kernel_path(client) == completed(client)
    assert not copied.exists()
    path = os.pathsep.join([client, str(shipped / "usr/bin"), "", client, str(shipped / "cmd")])
    with monkeypatch.context() as blocked:
        blocked.setattr(install, "lazy_installs_allowed", lambda: False)
        assert kernel_path(path) == completed(path)
    assert not copied.exists()
    with monkeypatch.context() as unpackaged:
        unpackaged.setenv("ProgramFiles", str(tmp_path / "elsewhere"))
        assert kernel_path(path) == completed(path)
    assert not copied.exists()
    extra = shipped / "unrecorded"
    extra.write_bytes(b"changed after staging")
    assert kernel_path(path) == completed(path)
    assert not copied.exists()
    extra.unlink()
    assert kernel_path(path) == completed(path.replace(str(shipped), str(copied)))


@pytest.mark.platforms("any")
def test_verify_phases_run_with_the_git_copy_inside_a_package(packaged_git, monkeypatch, tmp_path):
    """``hermes verify`` ran recipe commands on Hermes's own PATH, packaged tools first (#161495)."""
    from agent.verify import runner
    from pm import user_facing

    shipped, copied = packaged_git
    monkeypatch.setattr(user_facing, "applies", lambda: True)  # the fixture's store is the sealed payload
    command = "echo %PATH%" if os.name == "nt" else 'echo "$PATH"'

    result = runner._run_phase_command("test", command, tmp_path, timeout=60)

    entries = result.output_tail.strip().split(os.pathsep)
    assert str(copied / "cmd") in entries
    assert not [d for d in entries if str(shipped) in d]
