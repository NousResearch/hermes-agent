"""Tests for the ``hermes hooks`` CLI subcommand."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import shell_hooks
from agent.redact_headers import SECRET_HEADER_NAME_LIST
from hermes_cli import hooks as hooks_cli


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _hook_script(tmp_path: Path, body: str, name: str = "hook.sh") -> Path:
    p = tmp_path / name
    p.write_text(body)
    p.chmod(0o755)
    return p


def _run(sub_args: SimpleNamespace) -> str:
    """Capture stdout for a hooks_command invocation."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli.hooks_command(sub_args)
    return buf.getvalue()


# ── list ──────────────────────────────────────────────────────────────────


class TestHooksList:

    def test_shows_configured_and_consent_status(self, tmp_path):
        script = _hook_script(
            tmp_path, "#!/usr/bin/env bash\nprintf '{}\\n'\n",
        )
        cfg = {
            "hooks": {
                "pre_tool_call": [
                    {"matcher": "terminal", "command": str(script), "timeout": 30},
                ],
                "on_session_start": [
                    {"command": str(script)},
                ],
            }
        }

        # Approve one of the two so we can see both states in the output
        shell_hooks.record_approval("pre_tool_call", str(script))

        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="list"))

        assert "[pre_tool_call]" in out
        assert "[on_session_start]" in out
        assert "✓ allowed" in out
        assert "✗ not allowlisted" in out
        assert str(script) in out


# ── test ──────────────────────────────────────────────────────────────────


@pytest.mark.platforms("linux")
class TestHooksTest:
    def test_synthetic_payload_matches_production_shape(self, tmp_path):
        """`hermes hooks test` must feed the script stdin in the same
        shape invoke_hook() would at runtime.  Prior to this fix,
        run_once bypassed _serialize_payload and the two paths diverged —
        scripts tested with `hermes hooks test` saw different top-level
        keys than at runtime, silently breaking in production."""
        capture = tmp_path / "captured.json"
        script = _hook_script(
            tmp_path,
            f"#!/usr/bin/env bash\ncat - > {capture}\nprintf '{{}}\\n'\n",
        )
        cfg = {"hooks": {"subagent_stop": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            _run(SimpleNamespace(
                hooks_action="test", event="subagent_stop",
                for_tool=None, payload_file=None,
            ))

        seen = json.loads(capture.read_text())
        # Same top-level keys _serialize_payload produces at runtime
        assert set(seen.keys()) == {
            "hook_event_name", "tool_name", "tool_input",
            "session_id", "cwd", "extra", "profile",
        }
        # parent_session_id was routed to top-level session_id (matches runtime)
        assert seen["session_id"] == "parent-sess"
        assert "parent_session_id" not in seen["extra"]
        # subagent_stop has no tool, so tool_name / tool_input are null
        assert seen["tool_name"] is None
        assert seen["tool_input"] is None

    def test_fires_real_subprocess_and_parses_block(self, tmp_path):
        block_script = _hook_script(
            tmp_path,
            "#!/usr/bin/env bash\n"
            'printf \'{"decision": "block", "reason": "nope"}\\n\'\n',
            name="block.sh",
        )
        cfg = {
            "hooks": {
                "pre_tool_call": [
                    {"matcher": "terminal", "command": str(block_script)},
                ],
            },
        }
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(
                hooks_action="test", event="pre_tool_call",
                for_tool="terminal", payload_file=None,
            ))

        # Parsed block appears in output
        assert '"action": "block"' in out
        assert '"message": "nope"' in out

    def test_for_tool_skips_unmatched_transform_tool_result_hook(self, tmp_path):
        """``--for-tool`` mirrors the live matcher on transform_tool_result: an unmatched tool fires nothing."""
        script = _hook_script(tmp_path, "#!/usr/bin/env bash\nprintf '\"x\"'\n", name="rewrite.sh")
        cfg = {"hooks": {"transform_tool_result": [{"matcher": "terminal", "command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            skipped = _run(SimpleNamespace(hooks_action="test", event="transform_tool_result",
                                           for_tool="read_file", payload_file=None))
            fired = _run(SimpleNamespace(hooks_action="test", event="transform_tool_result",
                                         for_tool="terminal", payload_file=None))
        assert "No shell hooks configured" in skipped
        assert 'parsed (Hermes wire shape): "x"' in fired


# ── revoke ────────────────────────────────────────────────────────────────


class TestHooksRevoke:
    def test_revoke_removes_entry(self, tmp_path):
        script = _hook_script(tmp_path, "#!/usr/bin/env bash\n")
        shell_hooks.record_approval("on_session_start", str(script))

        out = _run(SimpleNamespace(hooks_action="revoke", command=str(script)))
        assert "Removed 1" in out
        assert shell_hooks.allowlist_entry_for(
            "on_session_start", str(script),
        ) is None


# ── doctor ────────────────────────────────────────────────────────────────


class TestHooksDoctor:


    def test_flags_mtime_drift(self, tmp_path, monkeypatch):
        """Allowlist with older mtime than current -> drift warning."""
        script = _hook_script(tmp_path, "#!/usr/bin/env bash\nprintf '{}\\n'\n")

        # Manually stash an allowlist entry with an old mtime
        from agent.shell_hooks import allowlist_path
        allowlist_path().parent.mkdir(parents=True, exist_ok=True)
        allowlist_path().write_text(json.dumps({
            "approvals": [
                {
                    "event": "on_session_start",
                    "command": str(script),
                    "approved_at": "2000-01-01T00:00:00Z",
                    "script_mtime_at_approval": "2000-01-01T00:00:00Z",
                }
            ]
        }))

        cfg = {"hooks": {"on_session_start": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="doctor"))
        assert "modified since approval" in out


    def test_unallowlisted_script_is_not_executed(self, tmp_path):
        """Regression for M4: `hermes hooks doctor` used to run every
        listed script against a synthetic payload as part of its JSON
        smoke test, which contradicted the documented workflow of
        "spot newly-added hooks *before they register*".  An un-allowlisted
        script must not be executed during `doctor`."""
        sentinel = tmp_path / "executed"
        # Script would touch the sentinel if executed; we assert it wasn't.
        script = _hook_script(
            tmp_path,
            f"#!/usr/bin/env bash\ntouch {sentinel}\nprintf '{{}}\\n'\n",
        )
        cfg = {"hooks": {"on_session_start": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="doctor"))

        assert not sentinel.exists(), (
            "doctor executed an un-allowlisted script — "
            "M4 gate regressed"
        )
        assert "not allowlisted" in out.lower()
        assert "skipped JSON smoke test" in out

    @pytest.mark.platforms("linux")
    @pytest.mark.parametrize("event, matcher, body, failure", [
        ("pre_llm_call", None, "echo 'ModuleNotFoundError: yaml' >&2\nexit 1", "exited with code 1"),
        ("pre_llm_call", None, "printf '{}\\n'\nexit 2", "exited with code 2"),  # nothing to block here
        ("pre_llm_call", None, "kill -TERM $$", "was killed by signal 15"),
        ("pre_tool_call", "terminal", "echo no >&2\nexit 2", None),  # a guard that blocks the synthetic call
        ("pre_tool_call", "terminal", """printf '{"decision": "block", "reason": "no"}'\nexit 1""", None),  # obeyed at runtime
        ("pre_tool_call", "write_file", "exit 1", None),  # never gets the synthetic terminal call
    ], ids=["crash", "exit2-cannot-block", "signal", "exit2-block", "exit1-with-directive", "other-tool"])
    def test_a_hook_that_fails_its_smoke_run_is_an_issue(self, tmp_path, event, matcher, body, failure):
        """Doctor printed the exit code of a crashed hook but called it clean and healthy (#162259)."""
        script = _hook_script(tmp_path, f"#!/usr/bin/env bash\n{body}\n")
        shell_hooks.record_approval(event, str(script))
        entry = {"command": str(script), **({"matcher": matcher} if matcher else {})}
        with patch("hermes_cli.config.load_config", return_value={"hooks": {event: [entry]}}):
            out = _run(SimpleNamespace(hooks_action="doctor"))
            tested = _run(SimpleNamespace(hooks_action="test", event=event, for_tool=None, payload_file=None))
        assert ("All shell hooks look healthy." in out) is (failure is None), out
        assert ("✗ the hook" in tested) is (failure is not None), tested
        if failure:
            assert f"✗ the hook {failure}" in out and "1 issue(s) found" in out and failure in tested, out


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("code, failed", [(2, False), (1, True)])
def test_hooks_test_does_not_call_a_wake_a_failure(tmp_path, code, failed):
    """Exit 2 is how an ``async_rewake`` hook wakes its session; any other nonzero exit is a crash."""
    script = _hook_script(tmp_path, f"#!/usr/bin/env bash\necho ready >&2\nexit {code}\n")
    cfg = {"hooks": {"post_llm_call": [{"command": str(script), "async_rewake": True}]}}
    with patch("hermes_cli.config.load_config", return_value=cfg):
        out = _run(SimpleNamespace(hooks_action="test", event="post_llm_call", for_tool=None, payload_file=None))
    assert ("✗ the hook" in out) is failed, out
    assert ("wake (async_rewake" in out) is not failed, out


def test_doctor_counts_an_entry_it_could_not_read():
    with patch("hermes_cli.config.load_config", return_value={"hooks": {"pre_tool_cal": [{"command": "/bin/true"}]}}):
        out = _run(SimpleNamespace(hooks_action="doctor"))
    assert "did you mean 'pre_tool_call'" in out and "1 issue(s) found" in out


def test_print_run_result_shows_decision_for_error_and_timeout():
    """A failing hook's decision must be printed, not hidden by early returns (#115968).

    run_once always sets ``parsed`` (agent/shell_hooks/runner.py::_evaluate_result), so `hooks test` must show
    it even when the hook errored or timed out. Before this fix the ``return`` on error/timeout skipped
    the parsed tail, so a fail-closed blocker rendered identically to a fail-open pass-through.
    """
    parsed = {"action": "block", "message": "hook failed closed: command not found"}

    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result(
            {"error": "command not found", "parsed": parsed}
        )
    out = buf.getvalue()
    assert "✗ error: command not found" in out
    assert '"action": "block"' in out
    assert '"message": "hook failed closed: command not found"' in out

    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result(
            {"timed_out": True, "elapsed_seconds": 2.33, "parsed": parsed}
        )
    out = buf.getvalue()
    assert "✗ timed out after 2.33s" in out
    assert '"action": "block"' in out


def test_hooks_test_distinguishes_fail_closed_from_fail_open(tmp_path):
    """`hermes hooks test` on a missing command shows the dispatcher's decision (#115968).

    Drives the real CLI subcommand: a fail_closed hook whose command does not exist
    must print the block decision, while the fail-open twin prints the "contributed
    nothing" line — the two must not render identically.
    """
    cfg = {
        "hooks": {
            "pre_tool_call": [
                {"matcher": "terminal", "command": "/nonexistent/hook-closed.sh",
                 "fail_closed": True},
                {"matcher": "terminal", "command": "/nonexistent/hook-open.sh"},
            ],
        },
        "hooks_auto_accept": True,
    }
    with patch("hermes_cli.config.load_config", return_value=cfg):
        out = _run(SimpleNamespace(
            hooks_action="test", event="pre_tool_call",
            for_tool="terminal", payload_file=None,
        ))

    closed, open_ = out.split("/nonexistent/hook-open.sh", 1)
    assert "✗ error:" in closed and "✗ error:" in open_
    assert '"action": "block"' in closed
    assert "failed closed" in closed
    assert '"action": "block"' not in open_
    assert "contributed nothing" in open_


# ── credential masking ────────────────────────────────────────────────────

_TOKEN = "sk-" + "a1B2c3D4" * 5


@pytest.fixture()
def _hooks_with_credentials(tmp_path):
    """A hook whose command, matcher and output, and a webhook whose URL, all carry a token."""
    script = _hook_script(
        tmp_path,
        "#!/usr/bin/env bash\n"
        f"echo 'auth failed for {_TOKEN}' >&2\n"
        f"printf '{{\"decision\": \"block\", \"reason\": \"bad {_TOKEN}\"}}\\n'\n",
    )
    command = f"{script} --token {_TOKEN}"
    cfg = {"hooks": {
        "pre_tool_call": [{"matcher": f"terminal|{_TOKEN}", "command": command}],
        "outbound": [{"url": f"https://user:{_TOKEN}@h.example/x?token={_TOKEN}", "events": ["on_session_end"]}],
    }}
    shell_hooks.record_approval("pre_tool_call", command)
    with patch("hermes_cli.config.load_config", return_value=cfg):
        yield str(script), command


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("action", ["list", "test", "doctor", "revoke", "revoke-unknown"])
def test_output_masks_credentials(_hooks_with_credentials, action):
    script, command = _hooks_with_credentials
    out = _run({
        "test": SimpleNamespace(hooks_action="test", event="pre_tool_call", for_tool=None, payload_file=None),
        "revoke": SimpleNamespace(hooks_action="revoke", command=command),
        "revoke-unknown": SimpleNamespace(hooks_action="revoke", command=f"{command} --other"),
    }.get(action, SimpleNamespace(hooks_action=action)))

    assert _TOKEN not in out
    assert script in out  # the hook is still recognisable
    if action == "test":
        assert "auth failed for" in out
        assert '"action": "block"' in out
    if action == "revoke":  # matched on the exact command, not on what is shown
        assert "Removed 1" in out


@pytest.mark.platforms("linux")
def test_doctor_masks_credentials_in_output_that_is_not_json(tmp_path):
    command = str(_hook_script(tmp_path, f"#!/usr/bin/env bash\necho 'oops {_TOKEN}'\n"))
    shell_hooks.record_approval("pre_tool_call", command)
    with patch("hermes_cli.config.load_config", return_value={"hooks": {"pre_tool_call": [{"command": command}]}}):
        out = _run(SimpleNamespace(hooks_action="doctor"))
    assert "not valid JSON" in out
    assert _TOKEN not in out


@pytest.mark.parametrize("result", [
    {"error": f"cannot run --token {_TOKEN}", "parsed": None},
    {"returncode": 2, "parsed": {"wake": f"deploy failed: {_TOKEN}"}},
])
def test_print_run_result_masks_errors_and_wakes(result):
    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result(result)
    assert _TOKEN not in buf.getvalue()


def test_parsed_directive_stays_valid_json_when_masked():
    args = {"content": f"DB_PASSWORD={_TOKEN}", "path": "a.env", "api_key": "opaqueValue1234567890", "lines": [_TOKEN, 3]}
    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result({"returncode": 0, "parsed": {"action": "modify", "args": args}})
    out = buf.getvalue()
    shown = json.loads(out.split("(Hermes wire shape): ")[1])
    assert _TOKEN not in out and "opaqueValue" not in out
    assert shown["action"] == "modify"
    assert shown["args"]["path"] == "a.env"
    assert shown["args"]["lines"][1] == 3


def test_replacement_text_mentioning_wake_is_printed_as_the_parsed_reply():
    assert '(Hermes wire shape): "stay awake"' in _printed(parsed="stay awake")


def _printed(**result):
    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result({"returncode": 0, "parsed": None, **result})
    return buf.getvalue()


_SECRET_FIELDS = [
    {"Authorization": "Basic dXNlcjpwYXNz"},
    {"myapikey": "s3cr3t"},
    {"token": "s3cr3t"},
    {"api_key": f"{_TOKEN}:opaqueTail99"},
    {"headers": {"X-Api-Key": "opaqueValue1234567890"}},
    {"headers": {"Cookie": "session=abc123def456"}},
    {"password": 918273645546372819},
    {"password": {"value": "s3cr3t"}},
    {"secret": [{"v": "s3cr3t"}]},
    {"token": {"prod": "s3cr3t", "staging": ["s3cr3t"]}},
    # the name alone decides: not the value's length, its type or how deep it sits
    {"X-Api-Key": {"value": "s3cr3t"}},
    {"api_key_value": {"v": ["s3cr3t"]}},
    {"X-Api-Key": 918273645546372819},
    {"Set-Cookie": [918273645546372819]},
    {"Cookie": "s3cr3t"},
    {"Cookie:": "s3cr3t"},
    {"Proxy-Authorization": "Basic dXNlcjpwYXNz"},
    {"token": {"Cookie": {"session": "s3cr3t"}}},
]
_SECRET_TEXTS = ("dXNlcjpwYXNz", "s3cr3t", "opaque", "abc123def456", "918273645546372819")


@pytest.mark.parametrize("fields", _SECRET_FIELDS, ids=lambda fields: json.dumps(fields)[:40])
def test_credential_fields_are_masked_on_every_output_line(fields, monkeypatch):
    directive = {"action": "modify", "args": {**fields, "path": "a.env", "count": 3}}
    text = json.dumps(directive, indent=1)
    results = {
        "parsed": {"parsed": directive},
        "stdout": {"stdout": text},
        "stderr": {"stderr": text},
        "wake": {"returncode": 2, "parsed": {"wake": text}},
        # an exit-2 block carries the hook's stderr as its message
        "message": {"parsed": {"action": "block", "message": text}},
    }
    for line, result in results.items():
        out = _printed(**result)
        assert not [secret for secret in _SECRET_TEXTS if secret in out], line
        assert "a.env" in out, line
    shown = json.loads(_printed(parsed=directive).split("(Hermes wire shape): ")[1])
    assert shown["action"] == "modify"
    assert (shown["args"]["path"], shown["args"]["count"]) == ("a.env", 3)

    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    assert json.dumps(directive) in _printed(parsed=directive)
    assert text in _printed(stdout=text)


@pytest.mark.parametrize("text", [
    'sending {"Authorization": "Basic dXNlcjpwYXNz"} now',
    '{"action": "modify", "args": {"token": "s3cr3t"',
    '{"action": "modify", "args": {"token": "s3cr3t',
    '{"token": "s3cr3t\\',
    '{"api_key_value": "s3cr3t',
    '{"Cookie": "s3cr3t", "path": ',
    '{"X-Api-Key": 918273645546372819, "path": ',
    # lists and objects under a credential name, whole and cut off
    'headers: {"Set-Cookie": ["sid=s3cr3t"]}',
    'headers: {"Set-Cookie": [["sid=s3cr3t"], ["other=s3cr3t"]]}',
    'sending {"token": ["a]b", {"v": "s3cr3t"}]} now',
    'sending {"token": {"prod": "s3cr3t"}} now',
    '{"token": ["s3cr3t"],',
    '{"token": ["a", "s3cr3t',
    '{"password": [918273645546372819]',
    '{"password": [1, 918273645546372819',
    '{"token": [s3cr3t], "path": "a.env"}',
    'prefix {"items": [{"token": "s3cr3t"}]}',
    'prefix {"items": [{"token": ["s3cr3t"]}]}',
])
def test_credential_fields_are_masked_in_output_that_is_not_valid_json(text):
    out = _printed(stdout=text)
    assert "***" in out
    assert not [secret for secret in _SECRET_TEXTS if secret in out]


def test_a_very_deep_list_in_mixed_text_is_masked():
    assert "stdout: got {\"token\": ***\n" in _printed(stdout='got {"token": ' + "[" * 100_000 + '"s3cr3t"')


def test_masked_lists_leave_the_text_around_them_readable():
    out = _printed(stdout='got {"Set-Cookie": ["sid=s3cr3t"], "path": "a.env", "token": ["s3cr3t", "x"]} in 3 ms')
    assert 'stdout: got {"Set-Cookie": ["***"], "path": "a.env", "token": ["***", "***"]} in 3 ms\n' in out


@pytest.mark.parametrize("text", [
    'got {"token": [], "path": [1,2], "names": ["a", "b"]} now',
    'got {"password": {"min_length":8, "required":true}} now',
])
def test_ordinary_lists_and_objects_in_mixed_text_are_unchanged(text):
    assert f"stdout: {text}\n" in _printed(stdout=text)


def test_redaction_opt_out_shows_exact_lists_in_mixed_text(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    text = 'headers: {"Set-Cookie": ["sid=s3cr3t"]}'
    assert f"stdout: {text}\n" in _printed(stdout=text)


def test_masking_leaves_ordinary_output_alone():
    text = json.dumps({"action": "block", "message": "no", "max_tokens": 100, "password": None, "key_id": "k1"}, indent=1)
    assert f"stdout: {text}\n" in _printed(stdout=text)
    policy = {"action": "modify", "args": {"password": {"min_length": 8, "required": True}, "X-Api-Key": {"max_age": 9}}}
    assert json.dumps(policy) in _printed(parsed=policy)


@pytest.mark.parametrize("name", SECRET_HEADER_NAME_LIST)
def test_every_header_the_text_redactor_knows_is_a_credential_name(name):
    directive = {"action": "modify", "args": {name.title(): {"v": "s3cr3t"}}}
    assert "s3cr3t" not in _printed(parsed=directive, stdout=json.dumps(directive))


def test_a_url_as_field_name_hides_only_the_credential():
    text = json.dumps({"https://example.org": "access_token=example123456789"})
    for result in (
        {"stdout": text},
        {"stderr": text},
        {"parsed": {"wake": text}},
        {"parsed": {"action": "block", "message": text}},
        {"parsed": {"context": text}},
        {"parsed": {"action": "modify", "args": json.loads(text)}},
    ):
        out = _printed(**result)
        assert "access_token=***" in out and "example123456789" not in out, result


def test_masked_field_names_do_not_drop_entries():
    args = {_TOKEN: "first", _TOKEN[:-8] + "x9Y8z7W6" + _TOKEN[-4:]: "second"}
    out = _printed(parsed={"action": "modify", "args": args})
    assert "first" in out and "second" in out and _TOKEN not in out


def test_masks_credentials_in_error_messages(tmp_path, monkeypatch):
    test = SimpleNamespace(hooks_action="test", event="pre_tool_call", for_tool=None,
                           payload_file=str(tmp_path / f"{_TOKEN}.json"))
    out = _run(test)
    assert "Error reading payload file" in out and _TOKEN not in out

    script = _hook_script(tmp_path, "#!/usr/bin/env bash\n")
    shell_hooks.record_approval("pre_tool_call", str(script))
    monkeypatch.setattr(shell_hooks, "run_once", lambda *a: {"error": f"cannot start: {_TOKEN}"})
    cfg = {"hooks": {"pre_tool_call": [{"command": str(script)}]}}
    with patch("hermes_cli.config.load_config", return_value=cfg):
        out = _run(SimpleNamespace(hooks_action="doctor"))
    assert "execution error: cannot start" in out and _TOKEN not in out


def test_redaction_opt_out_shows_the_exact_command(_hooks_with_credentials, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    assert _hooks_with_credentials[1] in _run(SimpleNamespace(hooks_action="list"))
