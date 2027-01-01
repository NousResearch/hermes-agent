"""install.sh wires ~/.local/bin into the startup file a login bash reads, without duplicating it (#123424).

Distro skeletons put ~/.local/bin on PATH with a bare assignment
(`PATH="$HOME/.local/bin:$PATH"`), not `export PATH=...`; that must count as
existing setup. The appended line must also be a no-op when PATH already has the
entry, because Fedora's ~/.bash_profile sources ~/.bashrc in every login shell.
"""
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.platforms("posix")
INSTALL_SH = Path(__file__).resolve().parents[3] / "scripts" / "install.sh"
MARKER = "# Hermes Agent command"

# Fedora /etc/skel (bash-5.2): ~/.bashrc guards and prepends with a bare assignment.
FEDORA_BASHRC = """\
# .bashrc

# Source global definitions
if [ -f /etc/bashrc ]; then
    . /etc/bashrc
fi

# User specific environment
if ! [[ "$PATH" =~ "$HOME/.local/bin:$HOME/bin:" ]]; then
    PATH="$HOME/.local/bin:$HOME/bin:$PATH"
fi
export PATH
"""
FEDORA_BASH_PROFILE = """\
# .bash_profile

# Get the aliases and functions
if [ -f ~/.bashrc ]; then
    . ~/.bashrc
fi

# User specific environment and startup programs
"""
# Debian /etc/skel/.profile tail.
DEBIAN_PROFILE = """\
# set PATH so it includes user's private bin if it exists
if [ -d "$HOME/.local/bin" ] ; then
    PATH="$HOME/.local/bin:$PATH"
fi
"""


def _wire(home: Path, runs: int = 1, login_shell: str = "/bin/bash", **extra: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "GITHUB_ACTIONS", "ZDOTDIR", "XDG_CONFIG_HOME")}
    env.update(HOME=str(home), HERMES_HOME=str(home / "hermes"), SHELL=login_shell,
               NO_COLOR="1", TERM="dumb", CI="true", **extra)
    script = f"source {shlex.quote(INSTALL_SH.as_posix())} --manifest\nset -e\n" + "wire_shell_path\n" * runs + "print_path_reload_hint\n"
    result = subprocess.run(["bash", "-c", script], env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


# The login half of bash's startup ("looks for ~/.bash_profile, ~/.bash_login, and ~/.profile, in that
# order, and reads and executes commands from the first one that exists and is readable"), run under
# --noprofile: the host's /etc/profile is not part of this contract and may rewrite HOME before bash looks
# for the user files (Blacksmith CI's /etc/profile.d/blacksmith.sh resets it to the runner's passwd home).
_LOGIN_FILES = 'for f in ~/.bash_profile ~/.bash_login ~/.profile; do if [ -r "$f" ]; then . "$f"; break; fi; done'


def _login_path(home: Path) -> list[str]:
    # Absolute path: the pinned PATH below has no bash on hosts like NixOS.
    result = subprocess.run([shutil.which("bash"), "--noprofile", "--norc", "-c", f'{_LOGIN_FILES}; printf %s "$PATH"'],
                            env={"HOME": str(home), "PATH": "/usr/local/bin:/usr/bin:/bin"},
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout.split(":")


def _home(tmp_path: Path, **files: str) -> Path:
    (tmp_path / ".local" / "bin").mkdir(parents=True)
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("name, text", [(".bashrc", FEDORA_BASHRC), (".profile", DEBIAN_PROFILE)])
def test_bare_assignment_counts_as_existing_setup(tmp_path, name, text):
    home = _home(tmp_path, **{name: text})
    _wire(home)
    assert (home / name).read_text(encoding="utf-8-sig") == text


def test_fedora_login_shell_has_local_bin_once(tmp_path):
    home = _home(tmp_path, **{".bashrc": FEDORA_BASHRC, ".bash_profile": FEDORA_BASH_PROFILE})
    _wire(home, runs=2)
    assert (home / ".bash_profile").read_text(encoding="utf-8-sig").count(MARKER) == 1
    assert _login_path(home).count(str(home / ".local" / "bin")) == 1


def test_bash_login_only_user_gets_local_bin(tmp_path):
    # bash reads ~/.bash_login before ~/.profile, so the .profile line alone is hidden.
    home = _home(tmp_path, **{".bash_login": "# mine\n"})
    _wire(home)
    assert str(home / ".local" / "bin") in _login_path(home)


@pytest.mark.parametrize("shell, variable, subdir, files", [
    ("/bin/zsh", "ZDOTDIR", "zsh dir", (".zshrc", ".zprofile")),
    ("/usr/bin/fish", "XDG_CONFIG_HOME", "xdg dir", ("fish/config.fish",)),
])
def test_relocated_shell_config_gets_the_line_the_shell_reads(tmp_path, shell, variable, subdir, files):
    # zsh reads its rc files from $ZDOTDIR and fish its config from $XDG_CONFIG_HOME, never $HOME then.
    home = _home(tmp_path)
    moved = home / subdir
    out = _wire(home, login_shell=shell, **{variable: str(moved)})
    for name in files:
        assert MARKER in (moved / name).read_text(encoding="utf-8")
    assert not (home / ".zshrc").exists() and not (home / ".config").exists()
    hint = out.rsplit("or run: ", 1)[1].splitlines()[0]
    assert shlex.split(hint) == ["source", str(moved / files[0])]


def test_read_only_shell_config_does_not_end_the_install(tmp_path):
    # Home Manager links $ZDOTDIR/.zshrc into a read-only store; a directory refuses the write for root too.
    home = _home(tmp_path)
    (home / "zsh" / ".zshrc").mkdir(parents=True)
    out = _wire(home, login_shell="/bin/zsh", ZDOTDIR=str(home / "zsh"))
    assert MARKER in (home / "zsh" / ".zprofile").read_text(encoding="utf-8")
    assert "could not write" in out and "or run: " not in out
