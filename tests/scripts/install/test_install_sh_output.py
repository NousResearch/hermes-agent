"""install.sh child output: one status line on a terminal, the full stream in CI."""
import os
from pathlib import Path
import re
import shlex
import subprocess

import pytest

pytestmark = pytest.mark.platforms("posix")
INSTALL_SH = Path(__file__).resolve().parents[3] / "scripts" / "install.sh"
NOISY = "echo noisy-first; echo noisy-second >&2; exit {code}"


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "GITHUB_ACTIONS", "HERMES_INSTALL_VERBOSE")}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(tmp_path / "home"), NO_COLOR="1", TERM="dumb", **extra)
    return env


def _script(code: int) -> str:
    return (f"source {shlex.quote(INSTALL_SH.as_posix())} --manifest\n"
            f"run_logged 'Noisy step' sh -c {shlex.quote(NOISY.format(code=code))}\n"
            "echo \"rc=$?\"\n")


def _terminal_output(tmp_path: Path, script: str, *, acknowledge: bytes = b"") -> str:
    """Capture redraws, optionally acknowledging a live update on the terminal."""
    import pty  # POSIX-only (needs termios); a module-level import breaks collection on Windows

    controller, terminal = pty.openpty()
    proc = subprocess.Popen(["bash", "-c", script], stdin=terminal, stdout=terminal, stderr=terminal,
                            env=_env(tmp_path), close_fds=True, umask=0o022)
    os.close(terminal)
    transcript = bytearray()
    while True:
        try:
            chunk = os.read(controller, 4096)
        except OSError:  # EIO: the child closed the terminal
            break
        if not chunk:
            break
        transcript.extend(chunk)
        if acknowledge and acknowledge in transcript:
            os.write(controller, b"ok\n")
            acknowledge = b""
    os.close(controller)
    assert proc.wait(timeout=30) == 0, transcript
    return transcript.decode("utf-8", "replace").replace("\r\n", "\n")


def _on_terminal(tmp_path: Path, code: int) -> tuple[str, str]:
    raw = _terminal_output(tmp_path, _script(code))
    # A carriage return redraws its line: the screen keeps what follows the last one.
    screen = "\n".join(re.sub(r"\x1b\[K", "", line).rsplit("\r", 1)[-1] for line in raw.split("\n"))
    return screen, (tmp_path / "home" / "logs" / "install.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("verbose", [False, True])
def test_repository_progress_reaches_terminal_before_newline(tmp_path, verbose):
    # Like Git, emit progress only when requested through a pipe. Hold the
    # final newline until the terminal has seen the intermediate percentage.
    flags = "--verbose" if verbose else ""
    destination = tmp_path / ("checkout-" + "x" * 60)
    script = (f"source {shlex.quote(INSTALL_SH.as_posix())} --manifest --channel stable "
              f"{flags} --dir {shlex.quote(destination.as_posix())}\n")
    script += r"""
        tput() { echo 80; }
        latest_stable_release() { echo v1.2.3; }
        exec 4<&0
        git() {
            if [ "$1" = -C ]; then shift 2; fi
            if [ "$1" = clone ]; then mkdir -p "${!#}/.git"; fi
            case " $* " in *" --progress "*) ;; *) return 0 ;; esac
            case "$1" in
                clone)
                    printf 'Receiving objects: 42%%\r' >&2
                    if read -r -t 5 <&4 && [ "$REPLY" = ok ]; then
                        printf 'Receiving objects: 100%%\r\n' >&2
                    fi ;;
                fetch|checkout) printf '%s: 100%%\r\n' "$1" >&2 ;;
            esac
        }
        stage_repository
    """
    raw = _terminal_output(tmp_path, script, acknowledge=b"Receiving objects: 42%")
    assert "Receiving objects: 100%" in raw, raw
    assert "fetch: 100%" in raw and "checkout: 100%" in raw, raw
    log = tmp_path / "home/logs/install.log"
    if verbose:
        assert not log.exists()
    else:
        text = log.read_text(encoding="utf-8")
        assert "Receiving objects: 42%\nReceiving objects: 100%\n" in text
        assert text.endswith("checkout: 100%\n")


def test_fresh_pinned_clone_downloads_its_files_with_progress(tmp_path):
    # A blobless checkout fetches file contents through git's lazy fetch, which
    # prints nothing through a pipe. The checkout must find them already fetched
    # by a step that shows progress, so it is run here with lazy fetch forbidden.
    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stdout.strip()

    origin = tmp_path / "origin.git"
    source = tmp_path / "source"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(origin)], check=True, capture_output=True)
    source.mkdir()
    git(source, "init", "-b", "main")
    git(source, "config", "user.email", "fixture@example.invalid")
    git(source, "config", "user.name", "Fixture")
    (source / "docs").mkdir()
    for name in ("README", "docs/guide.txt"):
        (source / name).write_text(f"{name} contents\n", encoding="utf-8")
    git(source, "add", ".")
    git(source, "commit", "-m", "pinned")
    pin = git(source, "rev-parse", "HEAD")
    (source / "README").write_text("newer tip\n", encoding="utf-8")
    git(source, "commit", "-am", "tip")
    git(source, "push", origin.as_posix(), "main")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")

    destination = tmp_path / "install"
    script = (f"export HERMES_REPO_URL={shlex.quote(origin.as_uri())} GIT_PROGRESS_DELAY=0\n"
              f"source {shlex.quote(INSTALL_SH.as_posix())} --manifest --commit {pin} "
              f"--dir {shlex.quote(destination.as_posix())}\n")
    script += r"""
        sleep() { :; }
        git() {
            case " $* " in *" checkout "*) GIT_NO_LAZY_FETCH=1 command git "$@"; return ;; esac
            command git "$@"
        }
        stage_repository
    """
    _terminal_output(tmp_path, script)
    assert (destination / "docs/guide.txt").read_text(encoding="utf-8") == "docs/guide.txt contents\n"
    assert (destination / "README").read_text(encoding="utf-8") == "README contents\n"
    log = (tmp_path / "home/logs/install.log").read_text(encoding="utf-8")
    download = log.split("==> Downloading files (attempt 1 of 2)", 1)[1].split("==> Checking out", 1)[0]
    assert "Receiving objects: 100%" in download, log


def test_terminal_run_keeps_output_in_the_log_and_shows_it_only_on_failure(tmp_path):
    screen, log = _on_terminal(tmp_path / "ok", 0)
    assert "noisy" not in screen and "rc=0" in screen
    assert "noisy-first" in log and "noisy-second" in log

    screen, log = _on_terminal(tmp_path / "failed", 3)
    assert "rc=3" in screen
    assert "Noisy step failed (exit 3)" in screen
    assert "noisy-first" in screen and "noisy-second" in screen
    assert str(tmp_path / "failed" / "home" / "logs" / "install.log") in screen


@pytest.mark.parametrize("code", [0, 3])
def test_linked_log_streams_without_changing_target(tmp_path, code):
    target = tmp_path / "other"
    target.write_bytes(b"earlier")
    target.chmod(0o644)
    log = tmp_path / "home/logs/install.log"
    log.parent.mkdir(parents=True)
    log.symlink_to(target)
    screen, text = _on_terminal(tmp_path, code)
    assert "noisy-first" in screen and f"rc={code}" in screen
    assert text == "earlier" and target.stat().st_mode & 0o777 == 0o644


def test_ci_streams_every_line_and_writes_no_log(tmp_path):
    result = subprocess.run(["bash", "-c", _script(0)], env=_env(tmp_path, CI="true"),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "noisy-first" in result.stdout and "noisy-second" in result.stderr
    assert "Noisy step" in result.stdout
    assert not (tmp_path / "home" / "logs" / "install.log").exists()


@pytest.mark.parametrize("rerun", [False, True])
def test_repository_url_goes_to_git_not_installer_output(tmp_path, rerun):
    url = "https://demo:sample-value@example.invalid/project.git"
    checkout = tmp_path / "checkout"
    if rerun:
        (checkout / ".git").mkdir(parents=True)
    script = r'''
        source "$1" --manifest --channel main
        quiet_output() { return 0; }
        git() {
            case "$1:$3" in
                clone:*) mkdir -p "${!#}/.git" ;;
                -C:remote) ;;
                *) return 0 ;;
            esac
            printf '%s\n' "$@" > "$HOME/args"
            [ "$1" = clone ]
        }
        stage_repository
    '''
    result = subprocess.run(
        ["bash", "-c", script, "bash", str(INSTALL_SH)],
        env=_env(tmp_path, HERMES_REPO_URL=url, HERMES_INSTALL_DIR=str(checkout)),
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=False,
    )
    assert url in (tmp_path / "args").read_text(encoding="utf-8").splitlines()
    output = result.stdout + result.stderr
    if rerun:
        assert result.returncode == 1 and "origin" in output
    else:
        assert result.returncode == 0, output
        log = (tmp_path / "home/logs/install.log").read_text(encoding="utf-8")
        assert "Cloning" in log
        output += log
    assert "sample-value" not in output


@pytest.mark.parametrize("existing", [False, True])
def test_install_log_is_owner_only(tmp_path, existing):
    log = tmp_path / "home/logs/install.log"
    if existing:
        log.parent.mkdir(parents=True)
        log.write_text("earlier\n", encoding="utf-8")
        log.chmod(0o644)
    _, text = _on_terminal(tmp_path, 0)
    assert log.stat().st_mode & 0o777 == 0o600
    assert "noisy-first" in text
    if existing:
        assert text.startswith("earlier\n")
    else:
        assert log.parent.stat().st_mode & 0o077 == 0
