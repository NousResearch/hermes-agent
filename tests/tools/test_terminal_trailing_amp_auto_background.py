"""A foreground command whose ONLY backgrounding is a trailing `&` runs as terminal(background=true).

Refusing it cost a full model turn to resend the same command with background=true (488 refusals in
30 days of one user's sessions). Ambiguous shapes (inline `a & b`, nohup/disown/setsid, long-lived
servers without `&`) keep the refusal: the caller may expect later commands to run after a check.
"""
import json
import shutil
import subprocess
import time
from unittest.mock import patch

import pytest


def _env_config(cwd):
    return {
        "env_type": "local", "timeout": 180, "cwd": str(cwd), "host_cwd": None, "modal_mode": "auto",
        "docker_image": "", "modal_image": "", "daytona_image": "",
    }


def test_trailing_amp_runs_as_tracked_background_through_the_same_guards(tmp_path, monkeypatch):
    """Real local backend + registry: one tracked session, the payload runs once, the approval
    guard sees the command that actually runs, and the result says what Hermes did."""
    from terminal_backends.process_registry import process_registry
    from tools.terminal_tool import terminal_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    marker = tmp_path / "ran"
    seen = []

    def guard(command, env_type, **kw):
        seen.append(command)
        return {"approved": True}

    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._check_all_guards", side_effect=guard):
        result = json.loads(terminal_tool(command=f"echo x >> {marker} && sleep 0.2 &"))

    assert result.get("error") is None, result
    assert result["session_id"].startswith("proc_")
    assert "trailing & was converted to background=true" in result["auto_backgrounded"]
    assert "hint" not in result  # the silent-bg hint would tell it to re-launch a second copy
    assert seen == [f"echo x >> {marker} && sleep 0.2"]
    session = process_registry.get(result["session_id"])
    assert session.command == f"echo x >> {marker} && sleep 0.2"
    deadline = time.time() + 10
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.read_text(encoding="utf-8-sig").count("x") == 1


@pytest.mark.parametrize("command, expected", [
    ("python3 -m http.server 8765 & curl -s localhost:8765", "'&' backgrounding"),
    ("sleep 1 & sleep 2 &", "'&' backgrounding"),
    ("nohup ./worker.sh > /dev/null 2>&1 &", "nohup/disown/setsid"),
    ("python3 -m http.server 8765", "long-lived server"),
    # Approval keys on the `&` here (gateway outside its service manager): no conversion.
    ("hermes gateway run &", "'&' backgrounding"),
])
def test_ambiguous_backgrounding_is_still_refused_unchanged(tmp_path, command, expected):
    from tools.terminal_tool import terminal_tool

    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._acquire_env", side_effect=AssertionError("must not run")):
        result = json.loads(terminal_tool(command=command))
    assert expected in result["error"]


@pytest.mark.parametrize("command", [
    "mkdir -p out && ln -sfn ../docs docs && nohup ./worker.sh > /dev/null 2>&1 &",
    "cd site && python3 -m http.server 8765 & curl -s localhost:8765",
    "cd site && python3 -m http.server 8765",
])
def test_a_refused_command_says_none_of_it_ran(tmp_path, command):
    """A refusal skips the whole command, setup steps included. Re-sending only the launch loses them
    (the relaunch then dies on the missing symlink or directory), so the refusal says nothing ran."""
    from tools.terminal_tool import terminal_tool

    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._acquire_env", side_effect=AssertionError("must not run")):
        result = json.loads(terminal_tool(command=command))
    assert "Nothing in this command ran" in result["error"], result


def test_converted_command_never_gets_relaunch_hint_even_with_another_hint(tmp_path, monkeypatch):
    """A converted `&` command whose spawn also earns another hint (CI-poller shape) still carries
    the conversion note and never the silent-background "re-launch" advice (a second copy)."""
    from tools.terminal_tool import terminal_tool
    from tools.terminal_tool_background import _HOMEBREW_CI_POLLER_HINT, _SILENT_BACKGROUND_HINT

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        result = json.loads(terminal_tool(command="echo statusCheckRollup >/dev/null &"))

    assert result.get("error") is None, result
    assert "trailing & was converted to background=true" in result["auto_backgrounded"]
    assert _HOMEBREW_CI_POLLER_HINT in result["hint"]
    assert _SILENT_BACKGROUND_HINT not in result["hint"]


@pytest.mark.parametrize("command", [
    # A second background job hidden in an executable substitution would escape tracking.
    'pid="$(sleep 60 >/dev/null 2>&1 & echo $!)" && printf "%s" "$pid" &',
    'pid="`sleep 60 >/dev/null 2>&1 & echo $!`" && printf "%s" "$pid" &',
    # Same danger, different approval key: a pre-approval of the stripped key must not apply.
    "hermes gateway run && cp src .env &",
    # The escaped space belongs to the argument.
    "printf '<%s>' trailing\\ &",
])
def test_conversion_never_changes_what_runs_or_how_it_is_approved(command):
    """Either the old refusal stands, or the converted command is the same shell program with
    the same approval identity, minus only the background operator."""
    from approval.detection.patterns import detect_dangerous_command
    from tools.terminal_tool_guards import trailing_amp_background_command

    stripped = trailing_amp_background_command(command)
    if stripped is None:
        return
    assert "$(" not in stripped and "`" not in stripped
    assert detect_dangerous_command(stripped) == detect_dangerous_command(command)
    if shutil.which("bash"):
        def out(script):
            return subprocess.run(["bash", "-c", script], check=False, capture_output=True, timeout=10).stdout
        assert out(stripped) == out(command + " wait")


_EXCUSED_WAIT_SHAPES = [
    "{j1} & {j2} & wait",
    "{j1} & {j2}; wait",
    "for i in 1 2; do {j1} & done; {j2} & wait;",
    "({j1}) & ({j2} 2>&1 | cat) &\nwait",
    "cd . || exit 1; {j1} & {j2} || true & wait",
    "({j1} & {j2} & wait) 2>&1",
]


@pytest.mark.parametrize("command, expected", [
    *[pytest.param(shape, None, marks=pytest.mark.platforms("posix")) for shape in _EXCUSED_WAIT_SHAPES],
    # Not a bare final wait that always runs: one job, conditional, backgrounded, or more after it.
    ("{j1} & {j2}; wait $!", "'&' backgrounding"),
    ("{j1} & {j2} && wait", "'&' backgrounding"),
    ("{j1} & false &&\nwait", "'&' backgrounding"),
    ("{j1} & wait &", "'&' backgrounding"),
    ("{j1} & wait; {j2} &", "'&' backgrounding"),
    # The shell could end before `wait`.
    ("{j1} & exit 0; wait", "'&' backgrounding"),
    ("{j1} & command exit 0; wait", "'&' backgrounding"),
    ("{j1} & true && exit 0; wait", "'&' backgrounding"),
    ("set -euo pipefail; {j1} & {j2}; wait", "'&' backgrounding"),
    ("{j1} & echo ${{X:?}}; wait", "'&' backgrounding"),
    ("{j1} &\nfi\nwait", "'&' backgrounding"),
    # A job this shell's `wait` cannot reach: a subshell's, a pipeline stage's, a backgrounded group's.
    ("( {j1} & ); wait", "'&' backgrounding"),
    ("({j1} & wait) & {j2}", "'&' backgrounding"),
    ("{{ {j1} & echo r; }} | cat; wait", "'&' backgrounding"),
    ("for i in 1; do {j1} & done | cat; wait", "'&' backgrounding"),
    ("{{ {j1} & }} & wait", "'&' backgrounding"),
    # Hidden text: a substitution, a comment, a heredoc.
    ('x="$({j1} & echo 1)"; {j2} & wait', "'&' backgrounding"),
    ("{j1} & # ; wait", "'&' backgrounding"),
    ("bash <<EOF\n{j1} &\nEOF\nwait", "'&' backgrounding"),
    # A server under `wait` still never returns: its own refusal stands.
    ("python3 -m http.server 8765 & curl -s localhost:8765; wait", "long-lived server"),
])
def test_jobs_awaited_by_a_final_bare_wait_run_in_the_foreground(command, expected):
    """Inspired by Muse Code 1.4.28: a command that starts jobs and waits for them is one bounded
    foreground call. Only the provable shape is excused; every other spelling keeps the refusal."""
    from tools.terminal_tool_guards import _foreground_background_guidance

    msg = _foreground_background_guidance(command.format(j1="sleep 0.1", j2="echo b"))
    if expected is None:
        assert msg is None
    else:
        assert msg is not None and expected in msg


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("shape", _EXCUSED_WAIT_SHAPES)
def test_excused_command_returns_only_after_every_job_finished(tmp_path, shape):
    """The excuse is sound only if bash returns after ALL jobs. Each job sleeps, then creates its
    marker; output goes to DEVNULL so a leaked job cannot hold a pipe open. A shell that did not
    wait would return before the markers exist."""
    from tools.terminal_tool_guards import _foreground_background_guidance

    jobs = {name: f"sleep 0.4 && touch {tmp_path / name}" for name in ("j1", "j2")}
    command = shape.format(**jobs)
    assert _foreground_background_guidance(command) is None
    subprocess.run(["bash", "-c", command], cwd=tmp_path, check=True, timeout=20,
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert all((tmp_path / name).exists() for name in jobs)


@pytest.mark.platforms("posix")
def test_the_marker_check_sees_a_job_bash_did_not_wait_for(tmp_path):
    """Negative control for the test above, race-free: the jobs block on a release file, so their
    markers cannot exist when a shell without `wait` returns; releasing them lets them exit."""
    from tools.terminal_tool_guards import _foreground_background_guidance

    release, marker = tmp_path / "release", tmp_path / "marker"
    job = f"until [ -e {release} ]; do sleep 0.05; done; touch {marker}"
    command = f"{{ {job}; }} & {{ {job}; }} &"
    assert _foreground_background_guidance(command) is not None
    subprocess.run(["bash", "-c", command], cwd=tmp_path, check=True, timeout=20,
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert not marker.exists()
    release.touch()
    deadline = time.time() + 10
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists()
