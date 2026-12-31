"""Command diagnostics use the same selection and launch contract as setup."""

import json
from argparse import Namespace
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from hermes_cli import _launchers, doctor, doctor_platform, env_loader
from pm import environments
from pm.environments import install_state_dir, site_packages


def _tree(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    project = tmp_path / "source"
    project.mkdir()
    (project / ".install_method").write_text("git", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(home / "tools"))
    monkeypatch.delenv("PREFIX", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(doctor, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor, "HERMES_HOME", home)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_platform._check_command_installation),))
    command = tmp_path / ".local" / "bin" / "hermes"
    command.parent.mkdir(parents=True)
    monkeypatch.setenv("PATH", str(command.parent))
    return project, home, command


def _generation(project):
    selected = install_state_dir(project) / "environments" / "selected" / "venv"
    site_packages(selected).mkdir(parents=True)
    (selected / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
    (install_state_dir(project) / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(selected)}}}), encoding="utf-8"
    )
    return selected


def _pm_source(project, home):
    root = Path(__file__).resolve().parents[2]
    for relative in (
        "hermes", "hermes_bootstrap.py", "hermes_constants.py", "hermes_cli/__init__.py",
        "hermes_agent/__init__.py", "hermes_agent/compat/__init__.py", "hermes_agent/compat/finder.py",
        "hermes_agent/compat/moves.py",
        "pm/environments.py", "pm/filesystem.py", "hermes_cli/runtime_state.py",
        "hermes_cli/_early_recovery.py", "hermes_cli/_parser.py",
        "hermes_cli/venv_sync.py", "hermes_cli/steward.py", "hermes_cli/stderr_timestamp.py",
    ):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    (project / "hermes_cli/main.py").write_text(
        "def main():\n    import selected_probe\n    print(selected_probe.VALUE)\n    return 0\n",
        encoding="utf-8",
    )
    interpreter = home / "tools" / "python-fixture" / "bin" / "python3"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(Path(sys._base_executable).resolve())
    (home / "tools" / "facts.json").write_text(
        json.dumps({"packages": {"python": {"entry": "python-fixture"}}}), encoding="utf-8"
    )
    return interpreter


@pytest.mark.platforms("posix")
def test_pm_generation_does_not_require_a_legacy_console_script(tmp_path, monkeypatch, capsys):
    project, home, command = _tree(tmp_path, monkeypatch)
    selected = _generation(project)
    _pm_source(project, home)
    assert _launchers.stage_launcher("hermes", project, command.parent) == command

    doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert "All checks passed" in out
    assert not (project / "venv").exists()
    assert not (selected / "bin" / "hermes").exists()
    assert command.is_file() and not command.is_symlink()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("prior", ["missing", "legacy"])
def test_pm_fix_publishes_a_generation_aware_launcher(tmp_path, monkeypatch, capsys, prior):
    project, home, command = _tree(tmp_path, monkeypatch)
    _pm_source(project, home)
    selected = _generation(project)
    (site_packages(selected) / "selected_probe.py").write_text("VALUE = 'selected'\n", encoding="utf-8")
    stale = project / "venv" / "bin" / "hermes"
    stale.parent.mkdir(parents=True)
    stale.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    stale.chmod(0o755)
    if prior == "legacy":
        command.symlink_to(stale)

    doctor.run_doctor(Namespace(fix=True))

    assert "Fixed 1 issue" in capsys.readouterr().out
    assert not command.is_symlink()
    result = subprocess.run([str(command)], cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "selected"
    assert stale.is_file()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["wrapper", "symlink"])
def test_fix_preserves_user_managed_commands(tmp_path, monkeypatch, capsys, kind):
    project, home, command = _tree(tmp_path, monkeypatch)
    _pm_source(project, home)
    _generation(project)
    wrapper = tmp_path / "custom-wrapper"
    body = "#!/bin/sh\nexit 42\n"
    wrapper.write_text(body, encoding="utf-8")
    wrapper.chmod(0o755)
    if kind == "symlink":
        command.symlink_to(wrapper)
    else:
        shutil.copy2(wrapper, command)

    doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert "Fixed 1 issue" not in out
    assert command.read_text(encoding="utf-8") == body
    if kind == "symlink":
        assert command.is_symlink() and command.resolve() == wrapper
        assert "manual" in out.lower()


@pytest.mark.parametrize("layout", ["legacy", "generation"])
@pytest.mark.parametrize("active", [True, False])
def test_doctor_reports_selected_import_tree_not_interpreter_prefix(tmp_path, monkeypatch, capsys, layout, active):
    import importlib
    import pm.paths

    project, _home, _command = _tree(tmp_path, monkeypatch)
    if layout == "generation":
        selected = _generation(project)
    else:
        selected = project / "venv"
        site_packages(selected).mkdir(parents=True)
        (selected / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
    monkeypatch.setattr(pm.paths, "repo_root", lambda: project)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_platform._check_python_environment),))
    # A venv prefix with no selected imports is not evidence of activation;
    # conversely PM's base interpreter can import the selected tree directly.
    monkeypatch.setattr(sys, "prefix", sys.base_prefix if active else str(selected))
    if active:
        module = site_packages(selected) / "doctor_selected_probe.py"
        module.write_text("VALUE = 'selected'\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(site_packages(selected)))
        monkeypatch.delitem(sys.modules, "doctor_selected_probe", raising=False)
        loaded = importlib.import_module("doctor_selected_probe")
        assert Path(loaded.__file__) == module
        monkeypatch.delitem(sys.modules, "doctor_selected_probe")

    doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert str(selected) in out
    assert ("active in this process" in out) is active
    assert ("runs outside it" in out) is not active


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("method, remedy", [
    ("git", "hermes pm repair"), ("nix", "Nix"), ("docker", "docker pull"), ("apt", "pkg upgrade"),
])
def test_remedies_and_launcher_repairs_respect_install_owner(tmp_path, monkeypatch, capsys, method, remedy):
    project, _home, command = _tree(tmp_path, monkeypatch)
    (project / ".install_method").write_text(method, encoding="utf-8")
    entry = project / "venv" / "bin" / "hermes"
    entry.parent.mkdir(parents=True)
    entry.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    entry.chmod(0o755)
    monkeypatch.setattr(doctor_platform, "_PACKAGES", (("doctor_missing_dependency_probe", "Required dependency", False),))
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", (
        (None, doctor_platform._check_required_packages), (None, doctor_platform._check_command_installation),
    ))

    doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert remedy in out
    assert "pip install" not in out
    if method == "git":
        assert command.is_symlink() and command.resolve() == entry
    else:
        assert not command.exists()
        assert "hermes pm repair" not in out


def _bundled_tree(tmp_path, monkeypatch, *, app_dir: Path | None = None, cli_name: str = "hermes",
                  with_manifest: bool = True, with_runtime_stamp: bool = True, on_path: bool = True):
    home = tmp_path / "data"
    home.mkdir(exist_ok=True)
    user_home = tmp_path / "user"
    user_home.mkdir(exist_ok=True)
    payload_root = (app_dir or (tmp_path / "Applications" / "Hermes Agent Canary.app" / "Contents" / "Resources")) / "agent-payload"
    project = payload_root / "hermes-agent"
    project.mkdir(parents=True)
    (project / "hermes").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (project / "hermes").chmod(0o755)
    bin_dir = payload_root / "bin"
    bin_dir.mkdir(parents=True)
    launcher = bin_dir / cli_name
    launcher.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    launcher.chmod(0o755)
    if cli_name != "hermes":
        (bin_dir / "hermes").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (bin_dir / "hermes").chmod(0o755)
    runtime = {
        "repoDir": "hermes-agent",
        "toolsDir": "tools",
        "storePython": "tools/python-fixture/bin/python3",
        "sitePackages": "venv/lib/python3.14/site-packages",
        "commands": {"hermes": f"bin/{cli_name}"},
    }
    stamp = {"payload": "bundled", "distribution": "desktop-app", "updateMechanism": "electron-updater"}
    if with_runtime_stamp:
        stamp["runtime"] = runtime
    (project / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    if with_manifest:
        (payload_root / "manifest.json").write_text(
            json.dumps({"schema": 1, "repo": "hermes-agent", "venv": "venv", "store": "tools", "runtime": runtime}),
            encoding="utf-8",
        )
    interpreter = payload_root / "tools" / "python-fixture" / "bin" / "python3"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(Path(sys._base_executable).resolve())
    (payload_root / "tools" / "facts.json").write_text(
        json.dumps({"packages": {"python": {"entry": "python-fixture"}}}), encoding="utf-8"
    )
    venv_dir = payload_root / "venv"
    site_packages(venv_dir).mkdir(parents=True)
    (venv_dir / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(payload_root / "tools"))
    monkeypatch.delenv("PREFIX", raising=False)
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setattr(Path, "home", lambda: user_home)
    monkeypatch.setattr(doctor, "PROJECT_ROOT", project)
    monkeypatch.setattr(doctor, "HERMES_HOME", home)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_platform._check_command_installation),))
    link_dir = user_home / ".local" / "bin"
    link_dir.mkdir(parents=True)
    monkeypatch.setenv("PATH", str(link_dir) if on_path else "/usr/local/bin:/usr/bin:/bin")
    return project, launcher, link_dir


@pytest.mark.platforms("posix")
def test_bundled_payload_accepts_bundle_bin_symlink_macos_layout(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch)
    (link_dir / "hermes").symlink_to(launcher)

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "All checks passed" in out
    assert "points to wrong target" not in out
    assert str(launcher) in out
    assert "~/.local/bin/hermes → correct target" in out


@pytest.mark.platforms("posix")
def test_bundled_payload_accepts_minimal_stamp_without_manifest(tmp_path, monkeypatch, capsys):
    app_dir = tmp_path / "local" / "share" / "hermes" / "bundles" / "v0.23.1-abc123"
    _project, launcher, link_dir = _bundled_tree(
        tmp_path, monkeypatch, app_dir=app_dir, with_manifest=False, with_runtime_stamp=False,
    )
    (link_dir / "hermes").symlink_to(launcher)

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "All checks passed" in out
    assert "points to wrong target" not in out
    assert "~/.local/bin/hermes → correct target" in out


@pytest.mark.platforms("posix")
def test_bundled_payload_respects_qualified_canary_command_name(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, cli_name="hermes-canary")
    other = tmp_path / "stable-hermes"
    other.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (link_dir / "hermes").symlink_to(other)
    (link_dir / "hermes-canary").symlink_to(launcher)

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "All checks passed" in out
    assert "~/.local/bin/hermes-canary → correct target" in out
    assert (link_dir / "hermes").resolve() == other.resolve()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("prior", ["missing", "dangling_bundle", "superseded_appimage"])
def test_bundled_payload_fix_symlinks_bundle_trampoline(tmp_path, monkeypatch, capsys, prior):
    bundles = tmp_path / "bundles"
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, app_dir=bundles / "build-2")
    command = link_dir / "hermes"
    if prior == "dangling_bundle":
        command.symlink_to(tmp_path / "Old.app" / "Contents" / "Resources" / "agent-payload" / "bin" / "hermes")
    elif prior == "superseded_appimage":
        old = bundles / "build-1" / "agent-payload" / "bin" / "hermes"
        old.parent.mkdir(parents=True)
        old.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        command.symlink_to(old)

    rc = doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert rc == 0
    assert "Fixed 1 issue" in out
    assert command.is_symlink()
    assert command.resolve() == launcher.resolve()


@pytest.mark.platforms("posix")
def test_bundled_fix_keeps_a_command_published_after_the_check(tmp_path, monkeypatch, capsys):
    _project, _launcher, link_dir = _bundled_tree(tmp_path, monkeypatch)
    command = link_dir / "hermes"
    other = "#!/bin/sh\necho other installer\n"
    real_symlink = os.symlink

    def other_installer_publishes_first(src, dst, *args, **kwargs):
        if not os.path.lexists(command):
            command.write_text(other, encoding="utf-8")
        return real_symlink(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "symlink", other_installer_publishes_first)
    rc = doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert rc == 1
    assert not command.is_symlink() and command.read_text(encoding="utf-8") == other
    assert "Fixed 1 issue" not in out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("foreign_kind", ["other_tool", "other_app"])
def test_bundled_payload_fix_preserves_live_foreign_symlink(tmp_path, monkeypatch, capsys, foreign_kind):
    _project, _launcher, link_dir = _bundled_tree(tmp_path, monkeypatch)
    command = link_dir / "hermes"
    if foreign_kind == "other_tool":
        foreign = tmp_path / "other-tool" / "hermes"
    else:
        foreign = tmp_path / "Other.app" / "Contents" / "Resources" / "agent-payload" / "bin" / "hermes"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    command.symlink_to(foreign)

    rc = doctor.run_doctor(Namespace(fix=True))

    out = capsys.readouterr().out
    assert rc == 1
    assert "Fixed 1 issue" not in out
    assert command.is_symlink() and command.resolve() == foreign.resolve()
    assert "manual" in out.lower()


@pytest.mark.platforms("posix")
def test_command_installation_warns_when_local_bin_missing_from_path(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 1
    assert "~/.local/bin/hermes → correct target" in out
    assert "~/.local/bin is not on your PATH" in out
    assert "~/.zprofile" in out
    assert 'export PATH="$HOME/.local/bin:$PATH"' in out


_DOCTOR_AFTER_STARTUP = """
import os, sys
from argparse import Namespace
from pathlib import Path
from pm.environments import activate_dependencies

project = Path(sys.argv[1])
activate_dependencies(project)
# main() then runs pm.install.activate(), which moves the tool store's dirs to the front of PATH.
import pm.install
pm.install._store_path_dirs = lambda: [sys.argv[2]]
os.environ["PATH"] = pm.install.store_first_path(os.environ["PATH"])
print("startup PATH=" + os.environ["PATH"], file=sys.stderr)
from hermes_cli import doctor, doctor_platform
doctor.PROJECT_ROOT = project
doctor.HERMES_HOME = Path(os.environ["HERMES_HOME"])
doctor.DOCTOR_CHECKS = ((None, doctor_platform._check_command_installation),)
sys.exit(doctor.run_doctor(Namespace(fix=False)))
"""


def _doctor_after_startup(project: Path, inherited: str, tools: Path) -> subprocess.CompletedProcess:
    """Doctor's command check in a child that boots like `hermes doctor`: real activation first."""
    repo = Path(__file__).resolve().parents[2]
    # The payload venv stands in for the bundle's own dependencies.
    (site_packages(project.parent / "venv") / "test-deps.pth").write_text(
        "\n".join(entry for entry in sys.path if entry.endswith("site-packages")) + "\n", encoding="utf-8"
    )
    env = {**os.environ, "PATH": inherited, "HOME": str(Path.home()), "PYTHONPATH": str(repo)}
    return subprocess.run([sys.executable, "-c", _DOCTOR_AFTER_STARTUP, str(project), str(tools)],
                          cwd=repo, env=env, capture_output=True, text=True, check=False)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("inherited, rc", [
    ("system", 1),  # startup's own <payload>/bin must not hide the missing ~/.local/bin
    ("payload_bin", 0),  # the user put the bundle's bin dir on PATH themselves
    ("other_link", 0),  # another PATH dir links to the launcher; the venv's own hermes must not shadow it
])
def test_path_check_judges_the_path_doctor_inherited(tmp_path, monkeypatch, inherited, rc):
    project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    venv_hermes = project.parent / "venv" / "bin" / "hermes"
    venv_hermes.parent.mkdir(parents=True)
    venv_hermes.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    venv_hermes.chmod(0o755)
    other_bin = tmp_path / "other-bin"
    other_bin.mkdir()
    (other_bin / "hermes").symlink_to(launcher)
    first = {"system": [], "payload_bin": [str(launcher.parent)], "other_link": [str(other_bin)]}[inherited]
    tools = tmp_path / "store" / "node" / "bin"
    tools.mkdir(parents=True)

    done = _doctor_after_startup(project, os.pathsep.join([*first, "/usr/bin", "/bin"]), tools)

    sep = os.pathsep
    assert f"startup PATH={tools}{sep}{launcher.parent}{sep}{venv_hermes.parent}{sep}" in done.stderr, done.stderr
    assert done.returncode == rc, done.stdout + done.stderr
    assert ("~/.local/bin is not on your PATH" in done.stdout) == (rc == 1)


@pytest.mark.platforms("posix")
def test_path_check_survives_a_path_entry_that_cannot_resolve(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    resolve = Path.resolve

    def resolve_like_python_3_11(self, strict=False):
        # 3.11 and 3.12 raise RuntimeError on a symlink loop; 3.13+ hand the path back.
        if self == loop:
            raise RuntimeError(f"Symlink loop from {str(self)!r}")
        return resolve(self, strict)

    monkeypatch.setattr(Path, "resolve", resolve_like_python_3_11)
    monkeypatch.setenv("PATH", f"{loop}:{launcher.parent}")

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0, out
    assert "is not on your PATH" not in out


@pytest.mark.platforms("posix")
def test_command_installation_path_check_respects_zdotdir_and_configured_rc(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    zdotdir = Path.home() / ".config" / "zsh"
    zdotdir.mkdir(parents=True)
    monkeypatch.setenv("ZDOTDIR", str(zdotdir))
    (Path.home() / ".zprofile").write_text('export PATH="$HOME/.local/bin:$PATH"\n', encoding="utf-8")
    (zdotdir / ".zprofile").write_text('# export PATH="$HOME/.local/bin:$PATH"\n', encoding="utf-8")

    rc_missing = doctor.run_doctor(Namespace(fix=False))
    out_missing = capsys.readouterr().out
    assert rc_missing == 1
    assert f"{zdotdir}/.zprofile" in out_missing

    (zdotdir / ".zprofile").write_text(
        '# Hermes Agent command\n'
        'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac\n',
        encoding="utf-8",
    )
    rc_configured = doctor.run_doctor(Namespace(fix=False))
    out_configured = capsys.readouterr().out
    assert rc_configured == 0
    assert "⚠" not in out_configured
    assert "configured in" in out_configured


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("others, rc, expected", [
    ((), 0, ["configured in ~/.profile"]),
    # A login bash reads the first of ~/.bash_profile, ~/.bash_login, ~/.profile, so ~/.profile never runs.
    ((".bash_profile",), 1, ["add to ~/.bashrc and ~/.bash_profile:", "a login bash skips ~/.profile"]),
    ((".bash_login", ".bashrc"), 1, ["add to ~/.bashrc and ~/.bash_login:", "a login bash skips ~/.profile"]),
], ids=["profile_read", "bash_profile_first", "bash_login_first"])
def test_bash_path_check_trusts_only_the_login_file_bash_reads(tmp_path, monkeypatch, capsys, others, rc, expected):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("SHELL", "/bin/bash")
    (Path.home() / ".profile").write_text('export PATH="$HOME/.local/bin:$PATH"\n', encoding="utf-8")
    for name in others:
        (Path.home() / name).write_text("alias ll='ls -l'\n", encoding="utf-8")

    assert doctor.run_doctor(Namespace(fix=False)) == rc

    out = capsys.readouterr().out
    assert all(text in out for text in expected), out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("shell, rc_file, line", [
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin-tools:$PATH"'),
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin/scripts:$PATH"'),
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin+tools:$PATH"'),
    ("zsh", ".zprofile", 'export PATH="/opt/team/.local/bin:$PATH"'),
    ("zsh", ".zprofile", 'export PYTHONPATH="$HOME/.local/bin:$PYTHONPATH"'),
    ("zsh", ".zprofile", 'export PATH+="$HOME/.local/bin"'),  # appends without a colon: glued to the last entry
    ("zsh", ".zprofile", 'export PATH="~/.local/bin:$PATH"'),  # a quoted ~ stays a literal ~
    ("zsh", ".zprofile", 'export PATH+=":~/.local/bin"'),
    ("zsh", ".zprofile", "export PATH='$HOME/.local/bin':$PATH"),  # single quotes keep $HOME literal
    ("fish", ".config/fish/config.fish", 'fish_add_path "~/.local/bin"'),
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin backup:$PATH"'),  # a quoted space is part of the entry
    ("zsh", ".zprofile", 'export PATH="\\$HOME/.local/bin:$PATH"'),  # an escaped $ stays literal
    ("bash", ".bashrc", 'export PATH="$HOME/.local/bi\\n:$PATH"'),  # in double quotes, \n keeps its backslash
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" /usr/bin/true'),  # PATH for that one command only
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" 2>/dev/null /usr/bin/true'),
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" 2>&1 /usr/bin/true'),  # >& and &> are redirections
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" &>/dev/null /usr/bin/true'),
    ("bash", ".bashrc", 'env PATH="$HOME/.local/bin:$PATH"'),  # an argument of another command
    ("bash", ".bashrc", 'echo export PATH="$HOME/.local/bin:$PATH"'),
    ("fish", ".config/fish/config.fish", "echo set -gx PATH $HOME/.local/bin $PATH"),
    ("bash", ".bashrc", 'env ROOT=$(pwd) PATH="$HOME/.local/bin:$PATH"'),  # $(...) is part of a word
    ("bash", ".bashrc", 'env ROOT=`pwd` PATH="$HOME/.local/bin:$PATH"'),
    ("bash", ".bashrc", 'LC_ALL=C env PATH="$HOME/.local/bin:$PATH"'),
    # A quoted name is no assignment: bash runs LC_ALL=C (or A=1) as the command.
    ("bash", ".bashrc", '"LC_ALL"=C export PATH="$HOME/.local/bin:$PATH"'),
    ("bash", ".bashrc", '"A"=1 PATH="$HOME/.local/bin:$PATH"'),
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" "A"=1'),
    ("zsh", ".zprofile", 'export PATH="$PATH:$HOME/.local/bin#backup"'),  # a # inside a word is no comment
    ("fish", ".config/fish/config.fish", 'fish_add_path "$HOME/.local/bin:/usr/local/bin"'),  # one directory
    ("zsh", ".zprofile", 'path=("$HOME/.local/bin:/usr/local/bin" $path)'),
    ("zsh", ".zprofile", 'export PATH="/usr/bin:/bin"; export BACKUP_BIN="$HOME/.local/bin"'),  # not PATH's value
    ("zsh", ".zprofile", "export PATH=/usr/local/bin:$PATH; ls ~/.local/bin"),
    ("fish", ".config/fish/config.fish", "set -l saved_path $PATH; contains ~/.local/bin $PATH"),
    ("bash", ".bashrc", "path=(~/.local/bin $path)"),  # an ordinary array outside zsh
    ("fish", ".config/fish/config.fish", 'fish_add_path "$HOME/.local/bin-tools"'),
    ("fish", ".config/fish/config.fish", "fish_add_path /opt/team/.local/bin"),
    ("fish", ".config/fish/config.fish", 'fish_add_path "$HOME/.local/bin/scripts"'),
])
def test_path_check_needs_a_line_that_puts_local_bin_on_path(tmp_path, monkeypatch, capsys, shell, rc_file, line):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("SHELL", f"/bin/{shell}")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    (Path.home() / rc_file).parent.mkdir(parents=True, exist_ok=True)
    (Path.home() / rc_file).write_text(line + "\n", encoding="utf-8")

    assert doctor.run_doctor(Namespace(fix=False)) == 1

    assert "~/.local/bin is not on your PATH" in capsys.readouterr().out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("shell, rc_file, line", [
    ("zsh", ".zprofile", 'export PATH+=":$HOME/.local/bin"'),  # an append that starts a new entry
    ("zsh", ".zprofile", "PATH+=:~/.local/bin"),
    ("zsh", ".zprofile", 'export PATH="$PATH":~/.local/bin'),  # the ~ is outside the quotes
    ("zsh", ".zprofile", 'export PATH="$HOME"/.local/bin:$PATH'),
    ("fish", ".config/fish/config.fish", "set -gx PATH $HOME/.local/bin $PATH"),
    ("zsh", ".zprofile", "path=(~/.local/bin $path)"),
    ("zsh", ".zprofile", 'export PATH="${HOME}/.local/bin${PATH:+:${PATH}}"'),
    ("zsh", ".zprofile", 'export PATH=/usr/local/bin:$PATH; export PATH="$HOME/.local/bin:$PATH"'),
    ("zsh", ".zprofile", 'PATH="$HOME/.local/bin:$PATH" EDITOR=vim'),  # assignments only: both last
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" 2>/dev/null'),  # a redirection is no command
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" > /dev/null'),
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" 2>&1'),
    ("bash", ".bashrc", 'PATH="$HOME/.local/bin:$PATH" &>/dev/null'),
    ("bash", ".bashrc", 'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac'),
    ("zsh", ".zprofile", 'if true; then export PATH="$HOME/.local/bin:$PATH"; fi'),
    ("fish", ".config/fish/config.fish", "status is-login; and fish_add_path ~/.local/bin"),
    ("bash", ".bashrc", 'ROOT=$(pwd) PATH="$HOME/.local/bin:$PATH"'),
    ("bash", ".bashrc", 'LC_ALL=C export PATH="$HOME/.local/bin:$PATH"'),  # a prefix assignment, then export
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin:$PATH"  # added by the installer'),
    ("zsh", ".zprofile", 'export PATH="$HOME/.local/bin:$PATH" EDITOR'),
])
def test_path_check_counts_a_line_that_puts_local_bin_on_path(tmp_path, monkeypatch, capsys, shell, rc_file, line):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("SHELL", f"/bin/{shell}")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    (Path.home() / rc_file).parent.mkdir(parents=True, exist_ok=True)
    (Path.home() / rc_file).write_text(line + "\n", encoding="utf-8")

    assert doctor.run_doctor(Namespace(fix=False)) == 0

    assert f"configured in ~/{rc_file}" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_fish_path_check_reads_the_config_under_xdg_config_home(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    (xdg / "fish").mkdir(parents=True)
    (xdg / "fish" / "config.fish").write_text('fish_add_path "$HOME/.local/bin"\n', encoding="utf-8")

    rc_configured = doctor.run_doctor(Namespace(fix=False))
    out_configured = capsys.readouterr().out
    assert rc_configured == 0, out_configured
    assert "configured in" in out_configured

    (xdg / "fish" / "config.fish").unlink()
    assert doctor.run_doctor(Namespace(fix=False)) == 1
    assert f"add to {xdg}/fish/config.fish" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_bash_path_check_passes_over_a_login_file_bash_cannot_read(tmp_path, monkeypatch, capsys):
    if os.geteuid() == 0:
        pytest.skip("root reads a file without read permission")
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("SHELL", "/bin/bash")
    (Path.home() / ".profile").write_text('export PATH="$HOME/.local/bin:$PATH"\n', encoding="utf-8")
    (Path.home() / ".bash_profile").write_text("alias ll='ls -l'\n", encoding="utf-8")
    (Path.home() / ".bash_profile").chmod(0)

    assert doctor.run_doctor(Namespace(fix=False)) == 0

    assert "configured in ~/.profile" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_command_installation_path_check_accepts_trailing_slash_or_other_path_symlink(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    monkeypatch.setenv("PATH", f"{link_dir}/:/usr/bin")

    rc_slash = doctor.run_doctor(Namespace(fix=False))
    assert rc_slash == 0
    assert "is not on your PATH" not in capsys.readouterr().out

    alt_bin = tmp_path / "usr-local-bin"
    alt_bin.mkdir()
    (alt_bin / "hermes").symlink_to(launcher)
    monkeypatch.setenv("PATH", f"{alt_bin}:/usr/bin")

    rc_alt = doctor.run_doctor(Namespace(fix=False))
    assert rc_alt == 0
    assert "is not on your PATH" not in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_path_check_ignores_a_path_only_the_hermes_env_file_sets(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    # A process whose startup put nothing in front of PATH, then loaded ~/.hermes/.env as main.py does.
    monkeypatch.setattr(environments, "_inherited_path", None)
    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    env_file = Path(os.environ["HERMES_HOME"]) / ".env"
    env_file.write_text(f"PATH={link_dir}:${{PATH}}\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_file.parent, load_external_secrets=False)
    assert os.environ["PATH"].split(os.pathsep)[0] == str(link_dir)

    # Hermes's own processes see the .env PATH; a new terminal never reads that file.
    assert doctor.run_doctor(Namespace(fix=False)) == 1

    assert "~/.local/bin is not on your PATH" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_path_check_does_not_expand_a_literal_tilde_in_path(tmp_path, monkeypatch, capsys):
    _project, launcher, link_dir = _bundled_tree(tmp_path, monkeypatch, on_path=False)
    (link_dir / "hermes").symlink_to(launcher)
    # What export PATH="~/.local/bin:$PATH" leaves behind: sh and exec take the ~ literally.
    monkeypatch.setenv("PATH", "~/.local/bin:/usr/bin")

    assert doctor.run_doctor(Namespace(fix=False)) == 1

    assert "~/.local/bin is not on your PATH" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_source_checkout_with_sibling_bin_is_not_treated_as_bundled(tmp_path, monkeypatch, capsys):
    project, home, command = _tree(tmp_path, monkeypatch)
    _pm_source(project, home)
    _generation(project)
    decoy = project.parent / "bin" / "hermes"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    decoy.chmod(0o755)
    command.symlink_to(decoy)

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 1
    assert "points to wrong target" in out


@pytest.mark.platforms("posix")
def test_source_install_warns_when_local_bin_missing_from_path_even_when_launcher_exists(tmp_path, monkeypatch, capsys):
    project, home, command = _tree(tmp_path, monkeypatch)
    _generation(project)
    _pm_source(project, home)
    assert _launchers.stage_launcher("hermes", project, command.parent) == command
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    monkeypatch.setenv("SHELL", "/bin/bash")

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 1
    assert "~/.local/bin is not on your PATH" in out

    (tmp_path / ".bashrc").write_text(
        '# Hermes Agent command\n'
        'case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac\n',
        encoding="utf-8",
    )
    rc_after_rc = doctor.run_doctor(Namespace(fix=False))
    out_after_rc = capsys.readouterr().out
    assert rc_after_rc == 0
    assert "⚠" not in out_after_rc
    assert "configured in" in out_after_rc


def _homebrew_bottle(tmp_path, monkeypatch):
    """A healthy Homebrew bottle: code in Cellar site-packages, the packaged launcher next to the
    libexec interpreter, and brew's prefix symlink pointing at it. No stamps, no managed marker."""
    version_dir = tmp_path / ".linuxbrew" / "Cellar" / "hermes-agent" / "1.1.2"
    site = version_dir / "libexec" / "lib" / "python3.14" / "site-packages"
    (site / "hermes_cli").mkdir(parents=True)
    (version_dir / "INSTALL_RECEIPT.json").write_text("{}", encoding="utf-8")
    libexec_bin = version_dir / "libexec" / "bin"
    libexec_bin.mkdir(parents=True)
    packaged = libexec_bin / "hermes"
    packaged.write_text("#!/bin/sh\n", encoding="utf-8")
    packaged.chmod(0o755)
    brew_bin = tmp_path / ".linuxbrew" / "bin"
    brew_bin.mkdir()
    (brew_bin / "hermes").symlink_to(packaged)
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(home / "tools"))
    monkeypatch.delenv("PREFIX", raising=False)
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(doctor, "PROJECT_ROOT", site)
    monkeypatch.setattr(doctor, "DOCTOR_CHECKS", ((None, doctor_platform._check_command_installation),))
    return site, packaged, brew_bin


@pytest.mark.platforms("posix")
def test_homebrew_bottle_install_passes_command_install(tmp_path, monkeypatch, capsys):
    from hermes_cli.config import detect_install_method

    site, packaged, brew_bin = _homebrew_bottle(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "executable", str(packaged.parent / "python3.14"))
    monkeypatch.setenv("PATH", str(brew_bin))
    assert detect_install_method(site) == "homebrew"

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "Packaged entry point exists" in out
    assert "Repair or reinstall" not in out


@pytest.mark.platforms("posix")
def test_homebrew_bottle_passes_even_without_prefix_symlink(tmp_path, monkeypatch, capsys):
    _site, packaged, _brew_bin = _homebrew_bottle(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "executable", str(packaged.parent / "python3.14"))
    monkeypatch.setenv("PATH", "")

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    assert "Packaged entry point exists" in out
    assert "Repair or reinstall" not in out


@pytest.mark.platforms("posix")
def test_homebrew_broken_install_gets_brew_hint_not_pm_repair_hint(tmp_path, monkeypatch, capsys):
    _site, packaged, brew_bin = _homebrew_bottle(tmp_path, monkeypatch)
    (brew_bin / "hermes").unlink()
    packaged.unlink()
    monkeypatch.setenv("PATH", str(brew_bin))  # hermetic: no hermes anywhere on PATH
    monkeypatch.setattr(sys, "executable", str(packaged.parent / "python3.14"))

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 1
    assert "brew reinstall hermes-agent" in out
    assert "Repair or reinstall the Hermes launcher" not in out


@pytest.mark.platforms("posix")
def test_detect_install_method_cellar_root(tmp_path, monkeypatch):
    from hermes_cli.config import detect_install_method

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)

    version_dir = tmp_path / "opt" / "homebrew" / "Cellar" / "hermes-agent" / "1.2.0"
    libexec_bin = version_dir / "libexec" / "bin"
    libexec_bin.mkdir(parents=True)
    (libexec_bin / "hermes").write_text("#!/bin/sh\n", encoding="utf-8")
    # A real bottle links its libexec interpreter to the python@3.14 formula; the link must not
    # matter: the project root under the hermes formula decides.
    (libexec_bin / "python3.14").symlink_to(tmp_path / "opt" / "homebrew" / "Cellar" / "python@3.14" / "3.14.8_2" / "bin" / "python3.14")
    (tmp_path / "opt" / "homebrew" / "Cellar" / "python@3.14" / "3.14.8_2" / "bin").mkdir(parents=True)
    site = version_dir / "libexec" / "lib" / "python3.14" / "site-packages"
    site.mkdir(parents=True)
    plain = tmp_path / "plain"
    plain.mkdir()

    assert detect_install_method(site) == "homebrew"
    assert detect_install_method(plain) == "unknown"


@pytest.mark.platforms("posix")
def test_non_hermes_formula_under_cellar_is_not_homebrew(tmp_path, monkeypatch):
    """Hermes pip-installed into a brew python's site-packages is pip-managed, not brew-managed:
    only the hermes formulae count."""
    from hermes_cli.config import detect_install_method

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)

    formula = tmp_path / "opt" / "homebrew" / "Cellar" / "python@3.14" / "3.14.8_2"
    formula.mkdir(parents=True)
    (formula / "INSTALL_RECEIPT.json").write_text("{}", encoding="utf-8")
    site = formula / "lib" / "python3.14" / "site-packages"
    site.mkdir(parents=True)

    assert detect_install_method(site) == "unknown"


@pytest.mark.platforms("posix")
def test_homebrew_arrow_shown_only_for_the_bottles_own_launcher(tmp_path, monkeypatch, capsys):
    """An unrelated `hermes` first on PATH must not be printed as the bottle's launcher."""
    _site, packaged, brew_bin = _homebrew_bottle(tmp_path, monkeypatch)
    foreign_bin = tmp_path / "foreign" / "bin"
    foreign_bin.mkdir(parents=True)
    (foreign_bin / "hermes").write_text("#!/bin/sh\n", encoding="utf-8")
    (foreign_bin / "hermes").chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(packaged.parent / "python3.14"))
    monkeypatch.setenv("PATH", f"{foreign_bin}:{brew_bin}")

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    line = next(line for line in out.splitlines() if "Packaged entry point exists" in line)
    assert "→" not in line


@pytest.mark.platforms("posix")
def test_homebrew_arrow_points_at_the_packaged_launcher(tmp_path, monkeypatch, capsys):
    _site, packaged, brew_bin = _homebrew_bottle(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "executable", str(packaged.parent / "python3.14"))
    monkeypatch.setenv("PATH", str(brew_bin))

    rc = doctor.run_doctor(Namespace(fix=False))

    out = capsys.readouterr().out
    assert rc == 0
    line = next(line for line in out.splitlines() if "Packaged entry point exists" in line)
    assert str(packaged) in line
