"""The ``.cmd`` launcher (published when no ``.exe`` can be made) under a non-ASCII user name.

cmd.exe reads a batch file in the console's code page, so the interpreter's path must not be spelled out in
one, and the arguments must reach Hermes exactly as typed, exclamation marks included.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from hermes_cli import _launchers
from hermes_cli.bundle_migration.git_safety import _generated_launcher

pytestmark = pytest.mark.platforms("windows")

_ARGS = ["a!b", "!PATH!", "wow!", "100%", "^ x", "it's 5\" wide!", ""]


@pytest.fixture(params=["\u5f20\u4e09", "\u5f20\u4e09! x"])
def launcher(request, tmp_path, monkeypatch):
    """A real interpreter below ``<user>/tools`` and the launcher in ``<user>/bin``; no ``.exe`` can be made."""
    home = tmp_path / request.param
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(home / "tools" / "python")], check=True)
    (home / "bin").mkdir()
    # As long as the real script: past what cmd.exe allows on a line that also expands variables.
    script = f"import json, sys\n#{'x' * 9000}\nprint(json.dumps(sys.argv[1:]))\nsys.exit(7)\n"
    monkeypatch.setattr(_launchers, "_load_script_maker", lambda: None)
    monkeypatch.setattr(_launchers, "_store_script_maker", lambda python: None)
    monkeypatch.setattr(_launchers, "_launcher_script", lambda *args: script)
    python = home / "tools" / "python" / "Scripts" / "python.exe"
    return _launchers.mint_launcher("hermes", home / "hermes-agent", home / "bin", python, None), python


def test_non_ascii_launcher_runs_and_passes_arguments_unchanged(launcher, tmp_path):
    cmd, _python = launcher
    arguments = subprocess.list2cmdline(_ARGS)
    env = {**os.environ, "PATH": f"{cmd.parent};{os.environ['PATH']}"}
    for spelling in (f'"{cmd}"', "hermes", '"hermes"'):
        for page in (936, 437, 65001):
            result = subprocess.run(f'cmd /d /s /c "chcp {page}>nul & {spelling} {arguments}"', cwd=tmp_path, env=env,
                                    capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=False)
            assert (result.returncode, result.stdout and json.loads(result.stdout)) == (7, _ARGS), (
                spelling, page, result.stdout, result.stderr)


def test_the_interpreter_of_a_non_ascii_launcher_is_recognised(launcher):
    """An unread interpreter counts as gone, and another home's update would then replace a working launcher."""
    cmd, python = launcher
    assert cmd.read_bytes().isascii()
    assert _launchers._launcher_python(cmd) == python


def test_a_command_runs_once_when_an_update_replaces_its_launcher(launcher, tmp_path):
    """cmd.exe reads on at its old offset in the new, longer file."""
    cmd, python = launcher
    ran, longer = tmp_path / "ran", tmp_path / "longer.cmd"
    longer.write_bytes(_launchers._cmd_launcher_body(python, f"#{'x' * 12000}", cmd.parent).encode())
    script = (f"import os, sys\nopen({str(ran)!r}, 'a').write('x')\n"
              f"if os.path.exists({str(longer)!r}): os.replace({str(longer)!r}, {str(cmd)!r})\n#{'x' * 9000}\nsys.exit(7)\n")
    cmd.write_bytes(_launchers._cmd_launcher_body(python, script, cmd.parent).encode())
    result = subprocess.run(["cmd", "/d", "/c", str(cmd)], capture_output=True, timeout=60, check=False)
    assert (ran.read_text(), result.returncode, longer.exists()) == ("x", 7, False)


def test_the_migration_check_knows_both_forms_of_a_non_ascii_launcher(tmp_path):
    root = tmp_path / "\u5f20\u4e09" / "hermes-agent"
    python, cmd = root.parent / "tools" / "python.exe", root.parent / "bin" / "hermes.cmd"
    cmd.parent.mkdir(parents=True)
    script = _launchers._launcher_script("hermes", root, None)
    for folder in (cmd.parent, None):
        body = _launchers._cmd_launcher_body(python, script, folder)
        cmd.write_bytes(body.encode())
        assert _generated_launcher(cmd, root, python)
        cmd.write_bytes((body + "echo edited\r\n").encode())
        assert not _generated_launcher(cmd, root, python)
