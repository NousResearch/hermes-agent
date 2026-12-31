"""Long text is cut before it reaches the model, a chat or a file: no part of a secret may be left at the cut."""
import io
import json
import re
import sys
import urllib.error
from functools import partial
from pathlib import Path

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.redaction.cut import hidden_tail
from agent.redaction.exact_stream import ExactValueStreamScrubber

TOKEN = "ghp_Q7wE9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm"
MASKED = "ghp_Q7...VbNm"  # how a whole one is shown
OFFSETS = range(-2, len(TOKEN) + 3)
NOTICE = re.compile(r"\n\n\.\.\. \[OUTPUT TRUNCATED - ([\d,]+) chars omitted out of ([\d,]+) total\] \.\.\.\n\n")


def words(n: int) -> str:
    return ("word " * (n // 5 + 1))[: n - 1] + " " if n > 0 else ""


def with_token(before: int, after: int) -> str:
    return words(before) + TOKEN + " " + words(after)


def assert_no_part(shown: str) -> None:
    rest = shown.replace(MASKED, "").replace("«redacted:ghp_…»", "")
    parts = [TOKEN[i:i + 4] for i in range(len(TOKEN) - 3) if TOKEN[i:i + 4] in rest]
    assert not parts, rest[-200:]


def terminal(text: str, monkeypatch, tmp_path, *, env=None) -> dict:
    from terminal_backends import environment_output
    from tools import terminal_tool_result

    monkeypatch.setattr(terminal_tool_result, "_verification_evidence", lambda *a, **k: None)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    collector = environment_output._BoundedOutputCollector(
        2000, scrubber=ExactValueStreamScrubber(), spill_path=tmp_path / "cache" / "terminal-output")
    for i in range(0, len(text), 700):
        collector.append(text[i:i + 700])
    raw = environment_output._finalize_wait_result(collector, collector.render(), 0)
    return json.loads(terminal_tool_result.finalize_foreground_result(
        command="make", result=raw, env=env, env_type="local", effective_task_id="t", task_id="t", session_id="t",
        session_key="", workdir="/", command_cwd="/", approval_note=None))


def saved_output(shown: dict) -> str:
    from tools.terminal_output_artifacts import read_terminal_output

    return read_terminal_output(shown["output_artifact"]["uri"]).decode("utf-8")


@pytest.mark.parametrize("side", ["head", "tail"])
def test_terminal_output(side, monkeypatch, tmp_path):
    clean = terminal(words(6000), monkeypatch, tmp_path)["output"]
    notice = NOTICE.search(clean)
    assert notice
    cut = notice.start() if side == "head" else 6000 - (len(clean) - notice.end())
    for offset in OFFSETS:
        text = with_token(cut - offset, 6000 - cut + offset - len(TOKEN) - 1)
        shown = terminal(text, monkeypatch, tmp_path)["output"]
        assert_no_part(shown)
        notice = NOTICE.search(shown)
        assert notice
        if MASKED not in shown:  # the count still adds up
            omitted = int(notice[1].replace(",", ""))
            assert abs(len(text) - omitted - (len(shown) - len(notice[0]))) <= 2  # blanks at the ends are stripped


def test_control_marker_removal_does_not_hide_a_secret_from_preview_sealing(monkeypatch, tmp_path):
    from types import SimpleNamespace

    notice = NOTICE.search(terminal(words(6000), monkeypatch, tmp_path)["output"])
    assert notice
    marker = "__HERMES_CWD_TEST__"
    line = f"\n{marker}/work{marker} "
    before = words(notice.start() - len(line) - 15) + line
    text = before + TOKEN + "\n" + words(6000 - len(before) - len(TOKEN) - 1)
    result = terminal(text, monkeypatch, tmp_path, env=SimpleNamespace(_cwd_marker=marker))
    assert_no_part(result["output"])
    assert_no_part(saved_output(result))


def test_saved_terminal_output_at_its_size_limit(monkeypatch, tmp_path):
    from terminal_backends.environment_output import _BoundedOutputCollector

    monkeypatch.setattr(_BoundedOutputCollector, "_SPILL_CAP_CHARS", 4000)
    for offset in OFFSETS:
        saved = saved_output(terminal(with_token(4000 - offset, 3000), monkeypatch, tmp_path))
        assert_no_part(saved)
        assert saved.endswith("\n... [capture limit reached, remaining output unavailable] ...\n")


@pytest.mark.parametrize("tool", ["terminal", "execute_code"])
def test_saved_output_ends_at_its_limit_whatever_the_line_ends(tool, monkeypatch, tmp_path):
    from terminal_backends.environment_output import _BoundedOutputCollector
    from tools import code_kernel

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(_BoundedOutputCollector, "_SPILL_CAP_CHARS", 4000)
    limit, mark = (4000, "\n... [capture limit reached") if tool == "terminal" else (5_000_000, "\n\n[... spill capped")

    def saved(text: str) -> str:
        if tool == "terminal":
            return saved_output(terminal(text, monkeypatch, tmp_path))
        (tmp_path / "in.txt").write_bytes(text.encode())
        reply = json.loads(code_kernel.execute_in_session_kernel(
            f"import sys; _ = sys.stdout.write(open({str(tmp_path / 'in.txt')!r}, encoding='utf-8', newline='').read())",
            task_id="cut", mode="strict", child_python=sys.executable, child_cwd=str(tmp_path), sandbox_tools=frozenset(),
            timeout=60, max_tool_calls=1, reset=False, is_interrupted=lambda: False))
        return Path(reply["stdout_spill_path"]).read_text(encoding="utf-8")

    try:
        for row in ("abcdefg\r\n", "abcdefgh\r", "\u00e9\u6f22\U0001f642bc\r\n"):
            text = row * (limit // len(row) + 2000)
            as_saved = text[:limit].replace("\r\n", "\n")
            if tool == "execute_code":
                as_saved = as_saved.replace("\r", "\n")  # read back as a text file; the artifact keeps a bare \\r
            assert saved(text).split(mark)[0] == as_saved
            secret = saved(text[:limit - 20] + "\r\n" + TOKEN + "\r\n" + text[limit:])
            assert_no_part(secret)
            assert mark in secret and len(secret.split(mark)[0]) < len(as_saved)
    finally:
        code_kernel.shutdown_all_kernels()


@pytest.mark.parametrize("reader", ["notice", "list", "receipt", "log"])
def test_background_output(reader, monkeypatch, tmp_path):
    from terminal_backends import process_registry as registry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    size = {"notice": registry.COMPLETION_OUTPUT_CHARS, "list": 200, "receipt": 3000, "log": 3000}[reader]
    for offset in OFFSETS:
        session = registry.ProcessSession(id=f"proc_{offset + 9}", command="make", max_output_chars=3000)
        with session._lock:
            session._append_locked(with_token(5000, size - len(TOKEN) - 1 + offset))
        monkeypatch.setattr(registry.process_registry, "_running", {session.id: session})
        if reader == "notice":
            shown = registry._redact_process_result({"command": "make", **registry._completion_output(session)})["output"]
        elif reader == "list":
            shown = registry._redact_process_result(registry.process_registry.list_sessions()[0])["output_preview"]
        elif reader == "log":
            shown = registry._redact_process_result(registry.process_registry.read_log(session.id))["output"]
        else:
            session.exited, session.exit_code = True, 0
            registry.save_completed_result(session)
            shown = json.loads((tmp_path / "logs" / "process-results" / f"{session.id}.json").read_text())["output"]
        assert_no_part(shown)


def test_a_line_read_file_shortens(tmp_path):
    from tools.builtin.files.tool import read_file_tool
    from tools.results import get_max_line_length

    for offset in OFFSETS:
        path = tmp_path / f"f{offset}.txt"
        path.write_text(with_token(get_max_line_length() - offset, 500) + "\nlast\n")
        shown = json.loads(read_file_tool(str(path), task_id="cut"))["content"]
        assert_no_part(shown)
        assert "[truncated]\n2|last" in shown


def test_a_first_line_longer_than_the_read_budget(monkeypatch, tmp_path):
    from tools.builtin.files import tool

    monkeypatch.setattr(tool, "_get_max_read_chars", lambda: 1000)
    for offset in OFFSETS:
        path = tmp_path / f"f{offset}.txt"
        path.write_text(with_token(998 - offset, 300) + "\n")
        assert_no_part(json.loads(tool.read_file_tool(str(path), task_id="cut"))["content"])


def test_a_search_preview(tmp_path):
    from tools.builtin.files.tool import search_tool

    for offset in range(0, len(TOKEN) + 3, 3):
        (tmp_path / f"{offset}.txt").write_text(
            words(900) + TOKEN + " " + words(247 - offset) + "needle " + words(900) + "\n")
    shown = search_tool("needle", path=str(tmp_path), task_id="cut")
    assert shown.count("needle") >= len(range(0, len(TOKEN) + 3, 3))
    assert_no_part(shown)


@pytest.mark.parametrize("cut", ["clip", "raw", "saved"])
def test_execute_code_output(cut, monkeypatch, tmp_path):
    from tools import code_execution_tool, code_kernel

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(code_execution_tool, "MAX_SPILLED_STDOUT_BYTES", 1000)
    source = code_kernel.RUNNER_CELL_SOURCE
    runner: dict = {}
    exec("_CAPTURE_LIMIT = 1000\n" + source[source.index("def _clip"):source.index("_MODULE_RECORDS")], runner)
    for offset in OFFSETS:
        text = with_token(1000 - offset, 3000)
        if cut == "saved":
            path = code_execution_tool._spill_full_stdout(text)
            assert path
            shown = Path(path).read_text()
        elif cut == "raw":
            buffer = code_kernel._BoundedBuffer()
            buffer.append(text.encode(), 1000)
            shown = code_execution_tool._sanitize_output_text(buffer.drain())
        else:
            payload = {"stdout": runner["_clip"](text)[0], "stdout_after": runner.get("_after_clip", lambda _: "")(text)}
            read = getattr(code_kernel, "captured_stream", lambda reply, name: reply[name])
            shown = code_execution_tool._sanitize_output_text(read(payload, "stdout"))
        assert "word" in shown
        assert_no_part(shown)


@pytest.mark.parametrize("message", ["api error", "worker stderr", "relay body", "subagent log"])
def test_a_shortened_message(message, tmp_path):
    from agent.api_error_summary import ApiErrorSummaryMixin
    from agent.subagents.live_log import _one_line, _redact
    from cron.scheduler_diagnostics import _WORKER_STDERR_TAIL_CHARS, external_worker_stderr_tail
    from gateway.relay.http_diagnostics import BODY_EXCERPT_CHARS, describe_http_error

    for offset in OFFSETS:
        if message == "worker stderr":
            path = tmp_path / "stderr"
            path.write_text(with_token(3000, _WORKER_STDERR_TAIL_CHARS - len(TOKEN) - 1 + offset))
            shown = external_worker_stderr_tail(path)
        elif message == "relay body":
            error = urllib.error.HTTPError("https://x.y", 403, "no", {}, io.BytesIO())  # ty: ignore[invalid-argument-type]
            shown = describe_http_error(error, with_token(BODY_EXCERPT_CHARS - offset, 500).encode())
        elif message == "subagent log":
            shown = _redact(_one_line(with_token(400 - offset, 500), 400))
        else:
            shown = ApiErrorSummaryMixin._summarize_api_error(
                type("GeminiAPIError", (Exception,), {})(with_token(1000 - offset, 500)))
        assert_no_part(shown)


@pytest.mark.parametrize("line", [
    "Cookie: preferences={0}; sid={1}", "Set-Cookie: preferences={0}; sid={1}; Path=/", "Authorization: Bearer {0}{1}",
    "X-Api-Key: {0}{1}", "API_KEY={0}{1}", '{{"id": 7, "password": "{0}{1}"}}', "https://host.example/x?access_token={0}{1}",
    "-----BEGIN RSA PRIVATE KEY-----\n{0}\n{1}\n-----END RSA PRIVATE KEY-----"])
@pytest.mark.parametrize("filler", [1_800, 12_000, 60_000])
def test_a_name_far_in_front_of_its_value(line, filler):
    from terminal_backends.process_registry import ProcessSession
    from terminal_backends.process_registry_results import output_tail

    value = "yU5iO8pA3sD6fG1hJ4kL0zXc"
    text = f"start\n{line.format('Qw7e' * (filler // 4), value)}"
    hide = partial(redact_sensitive_text, force=True, redact_url_credentials=True)
    for shown_chars in (30, 200, 1_500):
        shown = hidden_tail(text, shown_chars, hide)
        assert value[-12:] not in shown and "Qw7eQw7eQw7e" not in shown
    session = ProcessSession(id="proc_far", command="make", output_buffer=text + "\nbuild done")
    assert value[-12:] not in hide(output_tail(session, 200, hide))


@pytest.mark.parametrize("printed", [50, 5_000])
def test_a_secret_half_printed_when_its_command_moves_to_the_background(printed, monkeypatch):
    """The end of what was printed so far must stay as it is: its other half is still to come."""
    from terminal_backends.environment_output import _BoundedOutputCollector
    from terminal_backends.process_registry import ProcessSession
    from terminal_backends.process_registry_results import output_tail

    output = _BoundedOutputCollector(1_000)
    output.append(words(printed)[:300] + " " + TOKEN + " " + words(printed) + "\nkey " + TOKEN[:22])
    so_far = output.render(final=False)
    if output.cut:
        so_far = output.cut.sealed(so_far, redact_terminal_output, more_follows=True)
    session = ProcessSession(id="proc_moved", command="make", output_buffer=so_far + output.held_back() + TOKEN[22:])
    assert_no_part(redact_terminal_output(output_tail(session, 2_000)))


def test_a_cut_stays_where_nothing_is_hidden_and_clears_a_long_key():
    from agent.redact import redact_terminal_output
    from agent.redaction.cut import clean_cut

    text = words(9000) + "MAX_TOKENS=100 " + words(9000)
    assert [clean_cut(text, at, redact_terminal_output, keep="head") for at in range(8990, 9020)] == [*range(8990, 9020)]
    body = "Q7wE9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNmQ7wE9rT2yU5iO8pA3sD6fG1hJ4kL\n" * 50
    key = "a line\n-----BEGIN RSA PRIVATE KEY-----\n" + body + "-----END RSA PRIVATE KEY-----\nb line\n"
    for at in range(40, len(key) - 40, 211):
        assert "Q7wE" not in key[:clean_cut(key, at, redact_terminal_output, keep="head")]
        assert "Q7wE" not in key[clean_cut(key, at, redact_terminal_output, keep="tail"):]
