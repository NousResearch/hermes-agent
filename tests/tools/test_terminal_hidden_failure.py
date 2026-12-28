"""Failed foreground commands can report a diagnostic lost between head and tail."""

import json
import re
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


@pytest.mark.parametrize("command, shown", [
    (r"(printf '%2500s\nbuild.c:3: error: missing header\n%2500s\n'; exit 2) | cat", True),
    (r"(printf '%2500s\nbuild.c:3: error: an old log\n%2500s\n'; exit 0) | cat", False),
    (r"diff <(printf '%2500s\nerror: a line of the file\n%2500s\n') /dev/null | cat", False),
    (r"echo building; (printf '%2500s\nbuild.c:3: error: missing header\n%2500s\n'; exit 2) | cat", True),
    (r"cd . && diff <(printf '%2500s\nerror: a line of the file\n%2500s\n') /dev/null | cat", False),
])
def test_a_failure_in_front_of_a_pipe_that_exits_0_is_shown(run, command, shown):
    result = run(command)
    assert result["exit_code"] == 0 and "full_output_path" in result
    assert (result.get("first_failure") == "build.c:3: error: missing header") is shown
    assert ("first_failure" in result) is shown


def test_the_shown_error_does_not_make_the_result_longer(run):
    line = "build.c:3: error: " + "missing header " * 20
    log = f"yes 'compiling one more file' | sed 120q; echo '{line}'; yes 'compiling one more file' | sed 120q; "
    failed, passed = run(log + "false"), run(log + "true")
    assert failed["first_failure"] == line.strip() and "first_failure" not in passed
    size = {name: len(json.dumps({k: v for k, v in r.items() if k in ("output", "first_failure")}))
            for name, r in (("failed", failed), ("passed", passed))}
    assert size["failed"] <= size["passed"]
    # Whole lines went, from the head only, and the notice counts them.
    head, notice, tail = re.split(r"\n\n(\.\.\. \[OUTPUT TRUNCATED[^\n]*)\n\n", failed["output"])
    assert set(head.split("\n")) == {"compiling one more file"} and passed["output"].endswith(tail)
    omitted, total = (int(n.replace(",", "")) for n in re.findall(r"[\d,]+(?= chars| total)", notice))
    assert omitted + len(head) + len(tail) in range(total - 3, total + 1)  # the result is stripped at its ends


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


@pytest.mark.parametrize("line", [
    "ValueError: missing column: title in " + json.dumps([{"id": i, "text": "word " * 8} for i in range(150)]),
    "x" * 1500 + ": error: missing column: title in " + "word " * 1500,
    "ValueError: missing column: title in " + "word " * 900 + "https://bot:" + "hunter2" * 20 + "@example.com",
])
def test_a_very_long_error_line_is_shown_in_part(line):
    excerpt = terminal_tool_result._hidden_failure(f"start\n{line}\nend", "start\nend")
    assert excerpt and "missing column: title" in excerpt and len(excerpt) <= 480 and excerpt in line


def test_a_secret_cut_off_at_the_end_of_a_very_long_line_is_not_shown():
    start = "word " * 890 + "https://bot:"  # the read ends inside the password, so nothing there masks it
    line = start + "hunter2" * 40 + "@example.com: error: missing"
    masked = "x" * 4000 + ": error: missing column at " + start[-400:] + "hunter2" * 40 + "@example.com"
    for text in (line, masked):
        assert "hunter2" not in (terminal_tool_result._hidden_failure(f"start\n{text}\nend", "start\nend") or "")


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
        "Error: null",
        "Error: 0",
        "LastError: None",
        "error: null,",
        "E   Error: None",
        "E   LastError: None",
        "PASSED: 12, FAILED:    0",
        "BUILD FAILED: 0",
        "panic: false",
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


@pytest.mark.parametrize("line", ["KeyError: 0", "E   KeyError: None", "AssertionError: None", "E   AssertionError: False",
                                  "ValueError: 0 is not valid", "ninja: FAILED: 0abc.o", "FAILED:   app.o",
                                  "BUILD FAILED: 0 targets built", "panic: 0 workers left"])
def test_real_errors_with_empty_looking_values_are_still_reported(line):
    from tools.terminal_hints import first_failure_line

    assert first_failure_line(f"start\n{line}\nerror: cleanup failed\n") == line


_FRAMES = 'Traceback (most recent call last):\n  File "a.py", line 1\n'


@pytest.mark.parametrize("noise", ["Warning: retrying", "Downloading: pkg", "Done", "Note: x", "Progress: 0", "RetryCount: 0", "LastError: None"])
@pytest.mark.parametrize("error", ["ValueError: bad", "KeyError: 0", "ValidationFailed: invalid", "app.Timeout: slow", "KeyboardInterrupt"])
def test_lines_printed_inside_a_traceback_do_not_replace_the_exception(noise, error):
    from tools.terminal_hints import first_failure_line

    assert first_failure_line(f"{_FRAMES}{noise}\n{error}\n") == error


@pytest.mark.parametrize("after", ["", "error: cleanup failed\n", _FRAMES + "ValueError: second\n", "[worker] step\n" * 60 + "ValueError: later\n"])
def test_a_plain_exception_name_is_kept_when_nothing_better_follows(after):
    from tools.terminal_hints import first_failure_line

    assert first_failure_line(f"{_FRAMES}Abort: stopped\n{after}") == "Abort: stopped"


def test_foreground_result_and_saved_log_skip_lines_inside_a_traceback(run):
    result = run(
        r"printf '%2500s\nTraceback (most recent call last):\n  File \"a.py\", line 1\nWarning: retrying\nValueError: bad\n%2500s\n'; false"
    )
    assert result["first_failure"] == "ValueError: bad"


def test_a_diagnostic_that_reads_like_a_credential_does_not_hide_the_next_one():
    text = "ERROR: Unexpected token: punc (})\nreal.c:7: error: real failure\n"
    assert terminal_tool_result._hidden_failure(text, "head") == "real.c:7: error: real failure"
