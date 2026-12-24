"""Failed foreground commands can report a diagnostic lost between head and tail."""

import json
from pathlib import Path

import pytest

from tools import terminal_tool, terminal_tool_result


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 2000)

    def dispatch(command):
        args = {"command": command, "workdir": str(tmp_path)}
        result = terminal_tool.registry.dispatch("terminal", args)
        assert isinstance(result, str)
        return json.loads(result)

    return dispatch


def test_spill_keeps_first_hidden_error_redacted(run):
    secret = "sk-proj-" + "abc123XYZ456" * 5
    result = run(
        r"printf 'start%2500s\n\033[31mbuild.c:3: error: rejected %s\033[0m\n"
        r"error: second\n%2500send\n' '' " + secret + " ''; false"
    )
    assert result["exit_code"] == 1
    assert "build.c" not in result["output"]
    full = Path(result["full_output_path"]).read_text(encoding="utf-8")
    assert "error: second" in full and "build.c" in full
    assert secret not in full and secret not in json.dumps(result)
    assert result["first_failure"].startswith("build.c:3: error: rejected ")
    assert result["first_failure"] in full
    assert "\x1b" not in result["first_failure"]


def test_transformed_output_owns_the_diagnostic(run, monkeypatch):
    replacement = "top\n" * 600 + "error TS1234: missing export\n" + "end\n" * 600

    def transform(name, **kwargs):
        return [replacement] if name == "transform_terminal_output" else []

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", transform)
    result = run(r"printf '%2500s\nerror: private detail\n%2500s\n'; false")
    assert "private detail" not in json.dumps(result)
    assert "missing export" not in result["output"]
    assert result["first_failure"] == "error TS1234: missing export"


@pytest.mark.parametrize(
    "command",
    [
        r"printf '%2500s\nerror: old log\n%2500s\n'",
        r"printf 'error: visible\n%5500s\n'; false",
        r"printf '%2500s\nnothing diagnostic\n%2500s\n'; false",
    ],
)
def test_no_extra_field_for_success_visible_or_unrecognized_output(run, command):
    result = run(command)
    assert "full_output_path" in result
    assert "first_failure" not in result


def test_short_plugin_replacement_does_not_restore_original_failure(run, monkeypatch):
    def transform(name, **kwargs):
        return ["filtered"] if name == "transform_terminal_output" else []

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", transform)
    result = run(r"printf '%2500s\nerror: private detail\n%2500s\n'; false")
    assert result["output"] == "filtered"
    assert "first_failure" not in result


def test_spill_rewrite_failure_does_not_expose_a_diagnostic(run, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("utils.spill_safety.write_text_exclusive", unavailable)
    result = run(r"printf '%2500s\nerror: omitted\n%2500s\n'; false")
    assert result["exit_code"] == 1
    assert "full_output_path" not in result
    assert "first_failure" not in result


@pytest.mark.parametrize(
    "assignment", ["password=opaque", "API_KEY=opaque", "token: opaque"]
)
def test_credential_assignments_are_not_promoted(assignment):
    assert (
        terminal_tool_result._hidden_failure(f"error: failed with {assignment}", "head")
        is None
    )


def test_excerpt_is_scrubbed_before_clipping():
    text = (
        "Traceback (most recent call last):\n"
        "ValueError: https://user:opaque@example.test/path?key=other " + "x" * 600
    )
    excerpt = terminal_tool_result._hidden_failure(text, "head")
    assert excerpt and excerpt.startswith("ValueError: ")
    assert len(excerpt) <= 480
    assert "opaque" not in excerpt and "other" not in excerpt


def test_no_promoted_output_when_redaction_is_disabled(monkeypatch):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    assert terminal_tool_result._hidden_failure("error: private detail", "head") is None


def test_expected_nonzero_exit_keeps_its_existing_meaning(run):
    result = run(
        r"printf '%2500s\nerror: log content\n%2500s\n'; grep absent /dev/null"
    )
    assert result["exit_code"] == 1
    assert "No matches" in result["exit_code_meaning"]
    assert "first_failure" not in result


@pytest.mark.parametrize(
    "noise",
    [
        "last_error: None",
        "on_error: continue",
        "stderror: 0.031",
        "error: 0",
        "error: None",
        "error: null",
        "[build] error: 0",
        "summary: error: 0",
        "lastError: null",
        "onError: 'continue'",
        "errors.lastError: undefined",
        "E   lastError: None",
        "PASSED: 10, FAILED: 0",
        "0 failed, 42 passed",
    ],
)
def test_harmless_status_lines_do_not_hide_real_error(noise):
    from tools.terminal_hints import first_failure_line

    text = f"{noise}\nbuild.c:3: error: missing header\n"
    assert first_failure_line(text) == "build.c:3: error: missing header"


@pytest.mark.parametrize(
    "snippet,expected",
    [
        ("Traceback (most recent call last):\n  File \"a.py\", line 1\nAssertionError\nerror: cleanup failed\n", "AssertionError"),
        ("Traceback (most recent call last):\n  File \"a.py\", line 1\nValidationFailed: invalid\nerror: cleanup failed\n", "ValidationFailed: invalid"),
        ("Traceback (most recent call last):\n  File \"a.py\", line 1\nsubprocess.TimeoutExpired: timed out\n", "subprocess.TimeoutExpired: timed out"),
        ("E   AssertionError: invalid\nerror: cleanup failed\n", "E   AssertionError: invalid"),
        (
            "  + Exception Group Traceback (most recent call last):\n"
            "  |   File \"a.py\", line 9, in <module>\n"
            "  | ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)\n"
            "  +-+---------------- 1 ----------------\n"
            "    | Traceback (most recent call last):\n"
            "    | ValueError: x\n",
            "| ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)",
        ),
        (
            "Traceback (most recent call last):\n"
            "  File \"a.py\", line 1\n"
            "__main__.f.<locals>.ValidationFailed: bad\n",
            "__main__.f.<locals>.ValidationFailed: bad",
        ),
        ("E   mod.test_fn.<locals>.LocalError: boom\n", "E   mod.test_fn.<locals>.LocalError: boom"),
        ("E   ExceptionGroup: boom\n", "E   ExceptionGroup: boom"),
        (
            "Traceback (most recent call last):\n"
            "  File \"a.py\", line 1\n"
            "INFO:root:retrying\n"
            "[worker] progress\n"
            "done\n"
            "ValidationFailed: invalid\n",
            "ValidationFailed: invalid",
        ),
    ],
)
def test_python_exceptions_without_error_colon_suffix_are_captured(snippet, expected):
    from tools.terminal_hints import first_failure_line

    assert first_failure_line(snippet) == expected
