"""The sudo password Hermes pipes to ``sudo -S`` is masked by exact value in the profile's output.

sudo reads its stdin line only when it authenticates. With a cached timestamp the line is left on
stdin, so a later reader in the same command (``cat``) prints the password into the tool result
the model sees, the transcript and the logs.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
from contextlib import contextmanager

import pytest

from agent import redact_secret_sources
from agent.redact import redact_sensitive_text
from agent.redact_secret_sources import publish_secret_source_values
from agent.tool_dispatch_helpers import _redact_secret_source_content
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from tools import terminal_tool as tt
from terminal_backends import sudo as tts
from terminal_backends.lifecycle import cleanup_all_environments

TYPED = "Hunter2-typed-sudo-pw"

# A sudo with a cached timestamp: authenticates nothing, reads no stdin, rejects -A (so Hermes
# keeps the stdin form, as for a sudo built without askpass support).
_CACHED_SUDO = """#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in
    -A) exit 1 ;;
    -p) shift 2 ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ $# -eq 0 ] && exit 0
exec "$@"
"""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    tts._reset_cached_sudo_passwords()
    yield
    tts._reset_cached_sudo_passwords()
    tt.set_sudo_password_callback(None)
    cleanup_all_environments()  # the next test's shell starts with its own PATH and directory


@contextmanager
def _profile(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _cached_sudo_with_typed_password(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sudo = bindir / "sudo"
    sudo.write_text(_CACHED_SUDO, encoding="utf-8")
    sudo.chmod(sudo.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("SUDO_PASSWORD", raising=False)
    tt.set_sudo_password_callback(lambda: TYPED)
    # Typed at an earlier prompt of this session: cached, so no prompt and no NOPASSWD probe now.
    tts._set_cached_sudo_password(TYPED)
    # Hermes picks the askpass form by asking a bare `sudo -A -V`. Answered here as the stub would,
    # so the stdin form does not depend on which sudo that probe's PATH finds.
    monkeypatch.setattr("terminal_backends.environment.BaseEnvironment._sudo_askpass_supported", lambda _env: False)
    # The tests run the stub by this path: a login profile that puts the host's sudo ahead of the
    # test's PATH (macOS path_helper) would hand the test password to the real one.
    return shlex.quote(str(sudo))


@pytest.mark.platforms("posix")
def test_typed_password_left_on_stdin_is_masked_in_the_tool_result(tmp_path, monkeypatch):
    sudo = _cached_sudo_with_typed_password(tmp_path, monkeypatch)

    result = _redact_secret_source_content(tt.terminal_tool(f"{sudo} true; cat", timeout=30))

    output = json.loads(result)["output"]
    assert TYPED not in result
    assert output == redact_secret_sources.REDACTED_SECRET_SOURCE_VALUE  # the leftover line, masked


@pytest.mark.platforms("posix")
def test_no_fragment_of_the_leftover_password_survives_the_output_cap(tmp_path, monkeypatch):
    sudo = _cached_sudo_with_typed_password(tmp_path, monkeypatch)
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 2000)
    # The leftover line printed back-to-back past the cap: the head and tail cuts land inside a copy.
    # Three paddings 7 apart put at least one head cut 4+ characters into a copy.
    fragments = {TYPED[i:i + 4] for i in range(len(TYPED) - 3)}
    for pad in (0, 7, 14):
        command = f"{sudo} true; read -r pw; printf '%{pad}s' ''; for i in $(seq 300); do printf %s \"$pw\"; done"
        output = json.loads(_redact_secret_source_content(tt.terminal_tool(command, timeout=30)))["output"]
        assert "truncated" in output.lower() or "omitted" in output.lower()
        assert not [frag for frag in fragments if frag in output], (pad, output)


@pytest.mark.platforms("posix")
def test_a_password_inside_the_new_directory_name_does_not_lose_the_session_cwd(tmp_path, monkeypatch):
    sudo = _cached_sudo_with_typed_password(tmp_path, monkeypatch)
    tts._set_cached_sudo_password("sudo")
    project = tmp_path / "sudo-project"
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 1000)
    # Its cwd line is longer than the capped tail (600 chars), its path under macOS's 1024 PATH_MAX.
    deep = project.joinpath(*["sudo-" + "d" * 200] * 3)
    deep.mkdir(parents=True)

    for target, noise in ((project, ""), (deep, "head -c 3000 /dev/zero | tr '\\0' x; ")):
        result = json.loads(tt.terminal_tool(f"{noise}cd {shlex.quote(str(target))} && {sudo} true", timeout=30))

        assert result["cwd"] == str(target.resolve()), result
        assert "HERMES_" not in result["output"]

    # This session's marker in the command's own output (a cut log of an earlier command): a pair
    # across lines and an opener the output ends in are ordinary output, and the real lines still count.
    marker = next(iter(tt._active_environments.values()))._cwd_marker
    printed = f"a\\n{marker} hidden\\nline2 {marker}\\nb\\n{marker}/home/te"
    command = f"cd {shlex.quote(str(project))} && {sudo} true; printf '{printed}'"
    result = json.loads(tt.terminal_tool(command, timeout=30))

    assert result["cwd"] == str(project.resolve()), result
    assert result["output"] == f"a\n{marker} hidden\nline2 {marker}\nb\n{marker}/home/te"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("password", "rejection"), [
    ("sudo", "sudo: 3 incorrect password attempts"),
    ("attempt", "sudo: 1 incorrect password attempt"),  # sudo >= 1.9 counts the attempts
    ("authentication", "sudo-rs: Authentication failed, try again."),
    ("sorry", "[sudo] password for alice: Sorry, try again."),  # sudo's prompt has no newline
])
def test_a_rejected_password_that_is_a_word_of_sudos_message_is_dropped_from_the_cache(
        tmp_path, monkeypatch, password, rejection):
    _cached_sudo_with_typed_password(tmp_path, monkeypatch)
    tts._set_cached_sudo_password(password)
    # A sudo that rejects the password, as a shell function: a login profile that puts the host's
    # sudo ahead of the test's PATH (macOS path_helper) cannot swap it out. Called as 'sudo': an
    # alias of that name would otherwise be expanded before the function is looked up.
    rejecting = f"function sudo {{ printf '%s\\n' '{rejection}' >&2; return 1; }}; "
    # Only the text the model is shown counts: the message in the omitted middle of the output does
    # not, nor one quoted after other text on its line (an auth.log line), when shown.
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 2000)
    hidden = f"head -c 5000 /dev/zero | tr '\\0' a; printf '\\n%s\\n' '{rejection}'; head -c 5000 /dev/zero"
    quoted = f"echo 'Dec  1 10:00:00 host sudo[42]: {rejection}'"
    for command in (hidden, quoted):
        result = json.loads(tt.terminal_tool("function sudo { return 0; }; 'sudo' true; " + command, timeout=30))
        assert not result.get("sudo_cache_cleared") and tts._get_cached_sudo_password() == password, result

    result = json.loads(tt.terminal_tool(rejecting + "'sudo' true", timeout=30))

    assert result.get("sudo_cache_cleared") is True, result
    assert tts._get_cached_sudo_password() == ""


def test_piped_password_is_masked_for_its_profile_only_and_survives_a_source_republish(tmp_path, monkeypatch):
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("SUDO_PASSWORD", "Configured-env-sudo-pw")
    with _profile(home_a):
        _command, sudo_stdin = tts._transform_sudo_command("sudo true")
        assert sudo_stdin == "Configured-env-sudo-pw\n"
        publish_secret_source_values(home_a, {})  # a secret-source re-pull that applies nothing
        assert "Configured-env-sudo-pw" not in redact_sensitive_text("leftover: Configured-env-sudo-pw")
    with _profile(home_b):
        assert redact_sensitive_text("Configured-env-sudo-pw") == "Configured-env-sudo-pw"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("typed", ["hunter2", "t00r!"])
def test_short_typed_password_is_masked_without_lowering_the_source_value_floor(tmp_path, monkeypatch, typed):
    sudo = _cached_sudo_with_typed_password(tmp_path, monkeypatch)
    tt.set_sudo_password_callback(lambda: typed)
    tts._set_cached_sudo_password(typed)
    publish_secret_source_values(get_hermes_home(), {"API_TOKEN": "abc1234"})  # vault-style, 7 chars

    result = tt.terminal_tool(f"{sudo} true; cat; echo abc1234", timeout=30)
    output = json.loads(_redact_secret_source_content(result))["output"]

    assert typed not in output
    assert output.splitlines() == [redact_secret_sources.REDACTED_SECRET_SOURCE_VALUE, "abc1234"]


@pytest.mark.platforms("posix")
def test_no_fragment_of_a_password_survives_the_background_process_output_cuts(tmp_path, monkeypatch):
    from terminal_backends.process_registry import process_registry

    secret_file = tmp_path / "leftover"
    secret_file.write_text(TYPED, encoding="utf-8")
    tts._register_piped_sudo_password(TYPED)
    fragments = {TYPED[i:i + 4] for i in range(len(TYPED) - 3)}
    # poll keeps the last 1000 chars, wait/completion the last 2000: back-to-back copies at three
    # paddings put at least one of those cuts 4+ characters into a copy.
    for pad in (0, 7, 14):
        command = f"printf '%{pad}s' ''; for i in $(seq 300); do cat {shlex.quote(str(secret_file))}; done; sleep 0.3"
        session_id = json.loads(tt.terminal_tool(command, background=True, timeout=30))["session_id"]
        results = [process_registry.wait(session_id, timeout=20), process_registry.poll(session_id)]
        assert results[0]["status"] == "exited", results[0]
        seen = _redact_secret_source_content(json.dumps(results))
        assert not [frag for frag in fragments if frag in seen], (pad, seen[:300])


def test_background_output_split_anywhere_reads_as_the_whole_text_scrub_after_exit():
    """A value that is the start of a longer one (a password reused with a suffix) is held whole
    until the longer one can no longer complete, and the text held back at exit is kept."""
    import random

    from agent.redaction.exact_stream import redact_exact_values
    from terminal_backends.process_registry import ProcessSession

    tts._register_piped_sudo_password("hunter2")
    publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": "hunter2-Prod-DB!"})
    rng = random.Random(7)
    for _ in range(300):
        text = "".join(rng.choice(["conn=", "hunter2", "hunter2-Prod-DB!", "hunter2-Pro", " ", "h", "-"])
                       for _ in range(rng.randint(1, 8)))
        cuts = sorted(rng.sample(range(1, len(text)), min(3, len(text) - 1)))
        session = ProcessSession(id="proc_split", command="split")
        for start, end in zip([0, *cuts], [*cuts, len(text)]):
            session.append_output_if_running(text[start:end])
        with session._lock:
            session.mark_exited(0)
        assert session.output_buffer == redact_exact_values(text), (text, cuts)

    # A self-overlapping value repeated without end: the carry stays under twice the longest value.
    tts._register_piped_sudo_password("12341234")
    session = ProcessSession(id="proc_repeat", command="repeat")
    carried = []
    for _ in range(100):
        session.append_output_if_running("1234")
        carried.append(len(session._scrubber.held_back()))
    assert max(carried) < 2 * len("hunter2-Prod-DB!"), carried


@pytest.mark.platforms("posix")
def test_killed_background_process_keeps_output_that_ends_in_a_value_prefix():
    from terminal_backends.process_registry import process_registry
    from tests.waiting import wait_until

    tts._register_piped_sudo_password("hunter2")
    session_id = json.loads(tt.terminal_tool("printf 'stage hun'; sleep 30", background=True, timeout=30))["session_id"]
    wait_until(lambda: process_registry.get(session_id)._scrubber.held_back() == "hun", timeout=10,
               what="the value prefix held back")

    receipt = process_registry.kill_process(session_id)

    assert receipt["status"] == "killed", receipt
    # The shell may append its own noise on kill (macOS bash: "tcsetattr: Inappropriate ioctl"); the
    # invariant is that the held-back value prefix reaches the receipt.
    assert receipt["output"].startswith("stage hun"), receipt["output"]
