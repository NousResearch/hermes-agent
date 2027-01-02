import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

from hermes_constants import hermes_home_key
from tools import results as tool_output_limits
from tools.builtin.files.tool import read_file_tool
from tools.terminal_tool import terminal_tool


def test_terminal_spill_is_readable_as_an_opaque_artifact(tmp_path, monkeypatch):
    home = tmp_path / "fixture-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(tool_output_limits, "_cached_limits", {hermes_home_key(): {
        "max_bytes": 2000, "max_lines": 2000, "max_line_length": 2000,
    }})
    script = "print('start'); [print(f'fixture_row_{i}', 'x'*80) for i in range(200)]; print('end')"
    command = f"{shlex.quote(Path(sys.executable).as_posix())} -c {shlex.quote(script)}"
    result = json.loads(terminal_tool(command, task_id="terminal-artifact-fixture"))
    assert result["exit_code"] == 0, result
    assert "OUTPUT TRUNCATED" in result["output"]
    artifact = result["output_artifact"]
    assert artifact["capture_capped"] is False
    assert artifact["uri"].startswith("hermes-artifact://terminal-output/")
    assert "full_output_path" not in result
    page = json.loads(read_file_tool(artifact["uri"], offset=102, limit=2, task_id="terminal-artifact-fixture"))
    assert "fixture_row_100" in page["content"]
    assert page["artifact_ref"] == artifact["uri"]
    assert page["total_lines"] == 202
    assert page["next_offset"] == 104
    tail = json.loads(read_file_tool(artifact["uri"], offset=-1, task_id="terminal-artifact-fixture"))
    assert tail["content"] == "202|end"

    stored, = (home / "cache" / "artifacts" / "terminal-output").glob("*.txt")
    data = stored.read_bytes()
    assert b"__HERMES_CWD_" not in data and b"__HERMES_PIPE_" not in data
    assert artifact["size"] == len(data)
    assert artifact["sha256"] == hashlib.sha256(data).hexdigest()
    assert not list((home / "cache" / "terminal-output").glob("out-*.log"))

    with monkeypatch.context() as foreign:
        foreign.setenv("HERMES_HOME", str(tmp_path / "another-profile"))
        assert "error" in json.loads(read_file_tool(artifact["uri"], task_id="terminal-artifact-fixture"))

    os.utime(stored, (1, 1))
    assert "expired" in json.loads(read_file_tool(artifact["uri"], task_id="terminal-artifact-fixture"))["error"]


def test_discarded_spill_does_not_reopen_after_late_output(tmp_path):
    from terminal_backends.environment_output import _BoundedOutputCollector

    path = tmp_path / "private.log"
    collector = _BoundedOutputCollector(20, spill_path=path)
    collector.append("a" * 100)
    assert not path.exists()
    collector.discard_spill()
    collector.append("b" * 100)
    assert collector.close_spill() is None
    assert not path.exists()


def test_capture_stays_in_memory_until_redaction(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector
    from tools.terminal_output_artifacts import publish_terminal_output, read_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    collector = _new_output_collector(object(), True)
    secret = "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 3
    for chunk in ("a" * 20000 + "\n" + secret[:23], secret[23:] + "\n" + "b" * 20000):
        collector.append(chunk)
        assert not list((tmp_path / "cache").rglob("out-*.log"))
    collector.render()
    capture = collector.close_spill()
    assert capture is not None
    assert secret not in repr(capture)
    artifact = publish_terminal_output(capture, collector.total_chars, "fixture", ())
    assert capture.closed
    data = read_terminal_output(artifact["uri"])
    assert b"a" * 100 in data and b"b" * 100 in data
    assert secret.encode() not in data
    assert b"a1B2c3D4e5F6g7H8" not in data


def test_capture_cap_and_preview_truncation_are_distinct(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector, _finalize_wait_result
    from tools.terminal_output_artifacts import read_terminal_output
    from tools.terminal_tool_result import finalize_foreground_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    prefix = "first row\n" * 40
    limit = len(prefix) + 16
    for extra in ("", "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 3 + "\n" + "z" * 500):
        collector = _new_output_collector(object(), True)
        monkeypatch.setattr(collector, "_SPILL_CAP_CHARS", limit)
        collector.append(prefix)
        collector.append(extra or "x" * 16)
        result = _finalize_wait_result(collector, collector.render(), 0)
        response = json.loads(finalize_foreground_result(
            command="fixture", result=result, env=None, env_type="local", effective_task_id="cap",
            task_id="cap", session_id=None, session_key="cap", workdir=None,
            command_cwd=None, approval_note=None,
        ))
        artifact = response["output_artifact"]
        assert artifact["capture_capped"] is bool(extra)
        assert ("Only a prefix" in response["truncation_note"]) is bool(extra)
        data = read_terminal_output(artifact["uri"]).decode()
        if extra:
            assert data.startswith(prefix) and "remaining output unavailable" in data
            assert "sk-proj-" not in data and "z" * 50 not in data
        else:
            assert data == prefix + "x" * 16


def test_plugin_replacement_drops_original_capture(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector, _finalize_wait_result
    from tools.terminal_tool_result import finalize_foreground_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *a, **kw: ["filtered"])
    collector = _new_output_collector(object(), True)
    collector.append("private text\n" * 100)
    result = _finalize_wait_result(collector, collector.render(), 0)
    capture = result["_terminal_capture"]
    response = json.loads(finalize_foreground_result(
        command="fixture", result=result, env=None, env_type="local", effective_task_id="replace",
        task_id="replace", session_id=None, session_key="replace", workdir=None,
        command_cwd=None, approval_note=None,
    ))
    assert capture.closed
    assert response["output"] == "filtered"
    assert "output_artifact" not in response
    assert not list((tmp_path / "cache" / "artifacts").rglob("*.txt"))


def test_single_line_pages_round_trip_without_backend_io(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 1000)
    monkeypatch.setattr("tools.builtin.files.tool.get_max_line_length", lambda: 2000)
    text = json.dumps({"data": "x" * 300_000 + "CENTER" + "y" * 300_000})
    collector = _new_output_collector(object(), True)
    collector.append(text)
    collector.render()
    ref = publish_terminal_output(collector.close_spill(), collector.total_chars, "fixture", ())["uri"]

    def no_backend(*args, **kwargs):
        raise AssertionError("artifact lookup should precede backend path resolution")

    monkeypatch.setattr("tools.builtin.files.tool._hosted_tilde", no_backend)
    offset = 1
    pieces = []
    while True:
        page = json.loads(read_file_tool(ref, offset=offset, limit=17, task_id="remote"))
        pieces.extend(line.partition("|")[2] for line in page["content"].splitlines())
        if not page["truncated"]:
            break
        assert offset < page["next_offset"] <= page["total_lines"]
        offset = page["next_offset"]
    assert "".join(pieces) == text


def _make_capture(home, text: str, *, capped: bool = False):
    from terminal_backends.environment_output import TerminalCapture

    cap = TerminalCapture(home / "cache" / "terminal-output", 5_000_000)
    cap.write(text)
    cap.capped = capped
    return cap


def test_removed_control_line_never_vouches_for_unchecked_preview_content(tmp_path, monkeypatch):
    from tools.terminal_output_artifacts import redact_capture

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    marker = "__HERMES_CWD_TEST__"
    for text, clean in (("first\nlast", True), (f"first\n{marker}/work{marker} hidden\nlast", False)):
        output = redact_capture(_make_capture(tmp_path, text), "fixture", (marker,))
        assert output.clean is clean
        assert "hidden" not in output.text


def test_artifact_cell_reads_keep_requested_lines_and_raw_text(tmp_path, monkeypatch):
    from tools.builtin.files.tracking import programmatic_file_read
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.builtin.files.tool._get_max_read_chars", lambda: 1024)
    rows = [f"{index} | fixture row" for index in range(1250)]
    body = "\n".join(rows)
    ref = publish_terminal_output(_make_capture(tmp_path, body), len(body), "fixture", ())["uri"]
    rendered = json.loads(read_file_tool(ref, limit=1200))
    assert "text" not in rendered and rendered["next_offset"] < 1201
    with programmatic_file_read():
        first = json.loads(read_file_tool(ref, limit=1200))
        last = json.loads(read_file_tool(ref, offset=first["next_offset"], limit=1200))
    assert first["text"] == "\n".join(rows[:1200])
    assert first["next_offset"] == 1201 and first["truncated"]
    assert last["text"] == "\n".join(rows[1200:])
    assert not last["truncated"] and "next_offset" not in last


def test_user_device_reads_only_host_artifacts_without_contacting_the_device(tmp_path, monkeypatch):
    from tools.builtin.files.tool import _handle_read_file
    from tools.terminal_output_artifacts import publish_terminal_output
    from tools.user_device.dispatch import device_dispatch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ref = publish_terminal_output(_make_capture(tmp_path, "saved"), 5, "fixture", ())["uri"]
    calls = []
    monkeypatch.setattr("tools.user_device.dispatch.route_for_task", lambda task: calls.append(task))

    def read(path):
        return json.loads(device_dispatch(
            "read_file", {"device": "user", "path": path}, {"task_id": "t"}, "id",
            lambda args, kw: _handle_read_file(args, **kw),
        ))

    assert read(ref)["content"] == "1|saved"
    assert "error" in read(ref + "/../not-a-file")
    assert calls == []
    assert "error" in read("other.txt")
    assert calls == ["t"]


def test_artifact_paging_preserves_cr_and_unicode_line_separators(tmp_path, monkeypatch):
    """P2: paging splits only on \\n, preserving \\r progress updates and U+2028."""
    from tools.builtin.files.tool import read_file_tool
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cr_line = "\r".join(f"step {i}" for i in range(5))
    body = f"{cr_line}\nrow_1\npartA\u2028partB\n"
    ref = publish_terminal_output(_make_capture(tmp_path, body), len(body), "fixture", ())["uri"]
    page = json.loads(read_file_tool(ref, offset=1, limit=10, task_id="t"))
    assert page["total_lines"] == 3
    lines = [ln.partition("|")[2] for ln in page["content"].split("\n")]
    assert lines == [cr_line, "row_1", "partA\u2028partB"]


def test_symlinked_profile_cache_publishes_and_reads_artifacts(tmp_path, monkeypatch):
    """P2: relocating $HERMES_HOME/cache via symlink keeps publish and read working, while links below cache fail."""
    import pytest
    from tools.builtin.files.tool import read_file_tool
    from tools.terminal_output_artifacts import publish_terminal_output

    home = tmp_path / "home"
    real_cache = tmp_path / "disk2_cache"
    home.mkdir()
    real_cache.mkdir()
    cache_link = home / "cache"
    try:
        cache_link.symlink_to(real_cache, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    monkeypatch.setenv("HERMES_HOME", str(home))
    body = "\n".join(f"row_{i}" for i in range(20)) + "\n"
    ref = publish_terminal_output(_make_capture(home, body), len(body), "fixture", ())["uri"]
    page = json.loads(read_file_tool(ref, offset=11, limit=5, task_id="t"))
    assert page["total_lines"] == 20 and "11|row_10" in page["content"]


def test_capped_capture_redacts_unterminated_pgp_and_quoted_headers(tmp_path, monkeypatch):
    """P2: secrets cut mid-body by the capture cap (PGP block, quoted headers/cookies) are still masked."""
    from tools.builtin.files.tool import read_file_tool
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    samples = [
        ("-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG\n\nlQOYBGX0123456789ABCDEF\nMNOP3456QRST7890UVWXYZ\n", "MNOP3456"),
        ('curl -H "x-api-key: alpha123 beta456 ', "alpha123"),
        ("curl -H 'x-api-key: gamma123 delta456 ", "gamma123"),
        ('curl -H "Cookie: sid=tok111; csrf=tok222 ', "tok111"),
        ("curl -H 'Set-Cookie: sid=tok333; csrf=tok444 ", "tok333"),
    ]
    for raw, leak in samples:
        ref = publish_terminal_output(_make_capture(tmp_path, raw, capped=True), len(raw), "curl", ())["uri"]
        text = json.loads(read_file_tool(ref, offset=1, limit=50, task_id="t"))["content"]
        assert leak not in text, f"leaked {leak!r} in {text!r}"


def test_uncapped_source_code_with_multiline_curl_header_stays_intact():
    """P2: unterminated header masks apply only to capped captures, not ordinary read_file source."""
    from agent.redact import redact_sensitive_text

    line = 'cmd = ("curl -H \'x-api-key: " + key)'
    assert redact_sensitive_text(line) == line


def test_pgp_private_key_tail_with_checksum_line_is_redacted():
    """P2: backward partial-PGP scan skips the CRC24 checksum line (=xxxx) and redacts body + short trailer."""
    from agent.redact import redact_sensitive_text

    tail_dump = (
        "lQOYBGX0123456789ABCDEFGHIJKLMNOP\n"
        "MNOP3456QRST7890UVWXYZ1234567890\n"
        "QFBgc=\n"
        "=njUN\n"
        "-----END PGP PRIVATE KEY BLOCK-----\n"
    )
    out = redact_sensitive_text(tail_dump)
    assert "[REDACTED PRIVATE KEY]" in out
    assert "MNOP3456" not in out and "QFBgc=" not in out and "=njUN" not in out
    # Lone checksum + END with no body above stays untouched.
    lone = "=njUN\n-----END PGP PRIVATE KEY BLOCK-----\n"
    assert redact_sensitive_text(lone) == lone


def _published(tmp_path, monkeypatch, raw):
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ref = publish_terminal_output(_make_capture(tmp_path, raw, capped=True), len(raw), "cat", ())["uri"]
    return json.loads(read_file_tool(ref, offset=1, limit=50, task_id="t"))["content"]


def test_capped_capture_leaves_complete_source_lines_alone(tmp_path, monkeypatch):
    """Only a header still open where the capture ends was cut by the cap."""
    lines = [
        "cmd = (\"curl -H 'x-api-key: \" + key)",
        "alt = ('curl -H \"x-auth-token: ' + key)",
        "jar = (\"curl -H 'Cookie: \" + cookie)",
    ]
    for tail in ("next line \n", "it's 'quoted' and \"quoted\" later \n" * 200):
        content = _published(tmp_path, monkeypatch, "\n".join(lines) + "\n" + tail)
        for line in lines:
            assert line in content


def test_header_opened_on_an_earlier_line_is_masked_when_the_cap_cuts_it(tmp_path, monkeypatch):
    for raw in (
        'curl -H "x-api-key: alpha one \\\n bravo two ',
        "curl -H 'x-api-key: alpha one\n bravo two ",
        'curl -H "Cookie: sid=alpha; t=one \\\n u=bravo two ',
        "curl -H 'Cookie: sid=alpha; t=one\n u=bravo two ",
    ):
        content = _published(tmp_path, monkeypatch, "before\n" + raw)
        assert "before" in content and "***" in content
        assert not any(part in content for part in ("alpha", "one", "bravo")), content


def test_code_that_names_a_pgp_marker_is_not_a_key():
    from agent.redact import redact_sensitive_text

    begin, end = (f"-----{edge} PGP PRIVATE KEY BLOCK-----" for edge in ("BEGIN", "END"))
    body = "lQOYBGX0123456789ABCDEFGHIJKLMNOP"
    for code in (
        f'if "{begin}" in text:\nprivatekeyfound=True\n',
        f"privatekeyfound=True\nif '{end}' in text:\n",
        f'note = "find \\"{begin}\\""\nprivatekeyfound=True\n',
    ):
        assert redact_sensitive_text(code) == code
    for key in (f'KEY = """{begin}\n\n{body}\n', f'KEY="{begin}\n\n{body}\n', f'{body}\n=njUN\n{end}"""\n'):
        assert body not in redact_sensitive_text(key)
