"""Column continuation verifies current file bytes and live secret policy."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from agent import redact, redact_secret_sources, redact_vault_values
from hermes_constants import (
    get_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from tools.builtin.files import tool
from tools.builtin.files.tracking import programmatic_file_read
from tools.code_execution_tool import generate_hermes_tools_module
from tools.registry import registry


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    monkeypatch.setattr(redact_vault_values, "_VAULT_REDACTION_VALUES", {})
    yield
    for task in ("columns-a", "columns-b"):
        tool.clear_file_ops_cache(task)


def read(args, task="columns-a"):
    return json.loads(tool.read_file_tool(**args, task_id=task))


def preview(path, text):
    path.write_bytes(text.encode())
    return read({"path": str(path), "limit": 1})


def refused(args, task="columns-a"):
    result = read(args, task)
    assert "error" in result and "content" not in result and "next_read" not in result


def test_unchanged_clean_file_checks_shapes_once_and_rereads_bytes(tmp_path):
    path = tmp_path / "large.txt"
    text = "λ🙂" * 2500
    with patch.object(
        redact, "redact_credential_shapes", wraps=redact.redact_credential_shapes
    ) as scan:
        page = preview(path, text + "\r\n" + "z" * 280000)
        next_read = page["next_read"]
        mid = read(next_read)
        last = read(mid["next_read"])
        assert mid["content"] == "1|" + text[2000:4000]
        assert last["content"] == "1|" + text[4000:]
        assert "next_read" not in last
        assert scan.call_count == 1
    stat = path.stat()
    path.write_bytes((text + "\r\n" + "z" * 279999 + "x").encode())
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    refused(next_read)


@pytest.mark.parametrize("kind", ["vault", "source"])
@pytest.mark.parametrize("enabled", [False, True])
def test_newly_registered_value_cannot_be_returned(
    tmp_path, monkeypatch, kind, enabled
):
    monkeypatch.setattr(redact, "_redact_enabled", lambda: enabled)
    value = "mxq7Tpl2vRw9Kd"
    path = tmp_path / "values.txt"
    text = "a" * 2050 + " " + value + " trailing"
    cursor = preview(path, text)["next_read"]
    assert value in read(cursor)["content"]
    if kind == "vault":
        redact_vault_values.register_vault_redaction_value(value)
    else:
        redact_secret_sources.publish_secret_source_values(
            get_hermes_home(), {"API_KEY": value}
        )
    refused(cursor)
    start = read({"path": str(path), "limit": 1, "column_offset": 1})
    assert value not in json.dumps(read(start["next_read"]))


def test_policy_flip_never_reuses_unmasked_output(tmp_path, monkeypatch):
    token = "ghp_" + "SyntheticFixtureOnly" * 2
    path = tmp_path / "policy.txt"
    monkeypatch.setattr(redact, "_redact_enabled", lambda: False)
    old = preview(path, "x" * 2120 + " " + token)["next_read"]
    assert token in read(old)["content"]
    monkeypatch.setattr(redact, "_redact_enabled", lambda: True)
    refused(old)
    page = read({"path": str(path), "limit": 1, "column_offset": 1})
    assert "Synthetic" not in read(page["next_read"])["content"]


def test_secret_across_chunk_boundary_matches_fresh_redaction(tmp_path):
    secret = "ghp_" + "SyntheticFixtureOnly" * 2
    text = "X" * 1985 + " " + secret + " " + "Y" * 2300
    page = preview(tmp_path / "split.txt", text)
    joined = page["content"][2:].removesuffix("... [truncated]")
    for _ in range(2):
        page = read(page["next_read"])
        joined += page["content"][2:]
    assert "Synthetic" not in joined
    assert joined == redact.redact_sensitive_text(text, file_read=True)


def test_cursor_scope_and_tampering(tmp_path):
    text = "a" * 2000 + "last"
    path = tmp_path / "first.txt"
    cursor = preview(path, text)["next_read"]
    other = tmp_path / "second.txt"
    other.write_bytes(text.encode())
    refused(dict(cursor, path=str(other)))
    refused(cursor, "columns-b")
    refused(dict(cursor, file_version="0" * 64))
    refused(dict(cursor, file_version="bad\u2603"))
    profile = tmp_path / "other-home"
    profile.mkdir()
    key = set_hermes_home_override(str(profile))
    try:
        refused(cursor)
    finally:
        reset_hermes_home_override(key)
    assert read(cursor)["content"] == "1|last"
    path.unlink()
    refused(cursor)


def test_overlapping_continuations_do_not_share_output(tmp_path):
    items = [
        (preview(tmp_path / f"{i}.txt", "a" * 2000 + str(i))["next_read"], i)
        for i in range(4)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(read, [cursor for cursor, _ in items]))
    assert [r["content"] for r in results] == [f"1|{i}" for _, i in items]


def test_different_sandbox_cannot_reuse_cursor(tmp_path, monkeypatch):
    path = tmp_path / "same.txt"
    monkeypatch.setattr(tool, "current_sandbox_key", lambda: "sandbox-a")
    cursor = preview(path, "x" * 2100)["next_read"]
    monkeypatch.setattr(tool, "current_sandbox_key", lambda: "sandbox-b")
    refused(cursor)


def test_disappearing_exact_value_does_not_unmask_a_continuation(tmp_path):
    value = "opaquePrivateFixture778"
    path = tmp_path / "rotated.txt"
    redact_vault_values.register_vault_redaction_value(value)
    cursor = preview(path, "a" * 2010 + " " + value)["next_read"]
    page = read(cursor)
    assert "content" in page and value not in json.dumps(page)
    redact_vault_values.clear_vault_redaction_values()
    refused(cursor)


def test_changed_masked_value_and_untrusted_cursor_cannot_return_text(tmp_path):
    path = tmp_path / "masked.txt"
    token = "ghp_" + "SyntheticFixtureOnly" * 2
    text = "a" * 2120 + " " + token
    cursor = preview(path, text)["next_read"]
    assert "Synthetic" not in read(cursor)["content"]
    path.write_bytes(text.replace("Synthetic", "Different").encode())
    refused(cursor)
    refused(dict(cursor, file_version=None))


def test_registry_resumes_first_clipped_line_without_skipping_a_character(tmp_path):
    path = tmp_path / "long line.txt"
    line = "λ🙂" * 1300
    path.write_bytes(f"head\r\n{line}\r\ntail\r\n".encode())

    def dispatch(args):
        raw = registry.dispatch("read_file", args, task_id="columns-a")
        return json.loads(raw) if isinstance(raw, str) else raw

    page = dispatch({"path": str(path)})
    cursor = page["next_read"]
    assert cursor["offset"] == 2 and cursor["column_offset"] == 2001
    # The Windows native backend normalizes CRLF. A clipped read must use
    # the same line endings as ordinary reads from that backend.
    head = dispatch({"path": str(path), "limit": 1})["content"]
    tail = dispatch({"path": str(path), "offset": 3})["content"]
    assert page["content"] == f"{head}\n2|{line[:2000]}... [truncated]\n{tail}"
    end = dispatch(cursor)
    assert end["content"] == "2|" + line[2000:]
    assert "next_read" not in end


@pytest.mark.parametrize("extra", [0, 1])
def test_offer_matches_the_whole_file_byte_limit(tmp_path, extra):
    path = tmp_path / "boundary.txt"
    first = "λ" * 2400
    text = first + "\n"
    page = preview(path, text + "z" * (1024 * 1024 + extra - len(text.encode())))
    assert page["truncated_lines"]
    if extra:
        assert "next_read" not in page and "line_continuation" not in page
        refused({"path": str(path), "limit": 1, "column_offset": 1})
    else:
        assert read(page["next_read"])["content"] == "1|" + first[2000:]


def test_char_budget_uses_visible_columns_and_skips_hidden_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "_get_max_read_chars", lambda: 82)
    page = preview(tmp_path / "budget.txt", "a" * 80 + "b" * 120)
    assert page["content"] == "1|" + "a" * 80
    assert page["next_read"]["column_offset"] == 81
    assert read(page["next_read"])["content"] == "1|" + "b" * 10
    path = tmp_path / "hidden.txt"
    path.write_bytes(b"first\n" + b"x" * 2100)
    page = read({"path": str(path)})
    assert page["next_offset"] == 2 and "next_read" not in page


def test_no_page_of_a_long_line_splits_a_redaction_mark(tmp_path):
    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2
    masked = redact.redact_sensitive_text(token, file_read=True)
    for lead in range(1980, 2004):
        path = tmp_path / f"{lead}.txt"
        path.write_bytes((("w " * 1200)[:lead] + " " + token + " " + "z " * 1900 + token + " end").encode())
        with programmatic_file_read():
            page = read({"path": str(path)})
            pieces = [page["text"]]
            while cursor := page.get("next_read"):
                page = read(cursor)
                pieces.append(page["text"])
        assert "".join(pieces).count(masked) == 2
        assert all(piece.count("«redacted:") == piece.count(masked) for piece in pieces)


def test_generated_file_helper_can_follow_the_returned_cursor(tmp_path):
    path = tmp_path / "long.txt"
    path.write_bytes(b"header\n" + b"a" * 2000 + b"last word\n")
    namespace = {}
    exec(generate_hermes_tools_module(["read_file"], transport="file"), namespace)

    def call(name, args):
        with programmatic_file_read():
            raw = registry.dispatch(name, args, task_id="columns-a")
        return json.loads(raw) if isinstance(raw, str) else raw

    namespace["_call"] = call
    read_file = namespace["read_file"]
    page = read_file(str(path), 2, 1)
    end = read_file(**page["next_read"])
    assert end["content"] == "2|last word"
    assert end["text"] == "last word"
    assert "next_read" not in end
    assert page["text"] + end["text"] == "a" * 2000 + "last word"
    assert page["content"].endswith("... [truncated]")


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_cell_text_rebuilds_a_clipped_json_record_and_keeps_literal_markers(tmp_path, ending):
    path = tmp_path / "records.jsonl"
    record = json.dumps({"value": "x" * 4500})
    literal = "a source line that says ... [truncated]"
    path.write_bytes(ending.join([literal, record, "tail", ""]).encode())

    with programmatic_file_read():
        page = read({"path": str(path)})
        first, rebuilt, after = page["text"].split("\n")[:3]
        cursor = page["next_read"]
        while cursor:
            fragment = read(cursor)
            rebuilt += fragment["text"]
            cursor = fragment.get("next_read")

    marker = "" if os.name == "nt" else ending.removesuffix("\n")
    assert (first, after) == (literal + marker, "tail" + marker)
    assert json.loads(rebuilt) == json.loads(record)


def test_url_on_another_line_does_not_unmask_env_or_yaml_secrets(tmp_path, monkeypatch):
    """P1: a URL on line 1 must not disable assignment redaction on later lines."""
    env_text = (
        "API_BASE_URL=https://api.example.com/v1?token=callback_query_ok\n"
        "db_password=Xy9!mK2pQ7zR4wV8\n"
        "service.secret = Jk8#nP3qW6tZ2bM9\n"
        f"LONG_BLOB={'x' * 2200}\n"
    )
    env_file = tmp_path / ".env"
    env_file.write_text(env_text, encoding="utf-8")
    monkeypatch.setattr(tool, "_denied_or_directory_listing", lambda *a: None)
    first = json.loads(tool.read_file_tool(str(env_file), offset=2, limit=3, task_id="p1-env"))
    assert "Xy9!mK2pQ7zR4wV8" not in first["content"]
    assert "Jk8#nP3qW6tZ2bM9" not in first["content"]
    col = json.loads(tool.read_file_tool(str(env_file), offset=2, limit=1, column_offset=1, task_id="p1-env-col"))
    assert "Xy9!mK2pQ7zR4wV8" not in col["content"]
    url_col = json.loads(tool.read_file_tool(str(env_file), offset=1, limit=1, column_offset=1, task_id="p1-env-url"))
    assert "https://api.example.com/v1?token=callback_query_ok" in url_col["content"]

    cfg_dir = tmp_path / ".hermes"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "config.yaml"
    cfg_file.write_text(
        "base_url: https://api.example.com/v1?key=keep_me_query\n"
        "service_password: Zm7$vL4rT9pX2cK8\n"
        f"note: {'y' * 2200}\n",
        encoding="utf-8",
    )
    cfg_page = json.loads(tool.read_file_tool(str(cfg_file), offset=2, limit=2, task_id="p1-cfg"))
    assert "Zm7$vL4rT9pX2cK8" not in cfg_page["content"]
    cfg_col = json.loads(tool.read_file_tool(str(cfg_file), offset=2, limit=1, column_offset=1, task_id="p1-cfg-col"))
    assert "Zm7$vL4rT9pX2cK8" not in cfg_col["content"]
    # Confirm other callers keep URL query parameters intact while masking non-URL lines.
    mixed = "callback: https://api.example.com/cb?token=roundtrip_ok\nservice_password: Zm7$vL4rT9pX2cK8\n"
    for fn in (
        redact.redact_sensitive_text,
        redact.redact_terminal_output,
        redact.redact_for_egress,
    ):
        out = fn(mixed) if fn is not redact.redact_terminal_output else fn(mixed, "cat .env")
        assert "token=roundtrip_ok" in out
        assert "Zm7$vL4rT9pX2cK8" not in out
    assert "Zm7$vL4rT9pX2cK8" not in redact.redact_derived_text(mixed)
    assert "token=roundtrip_ok" in redact.redact_code_output(mixed)


def test_placeholder_cursor_fields_do_not_break_ordinary_reads(tmp_path):
    """P2: zero/empty/default placeholder cursor args behave like omitted args."""
    path = tmp_path / "plain.txt"
    path.write_text("first\nsecond\n", encoding="utf-8")
    for idx, kwargs in enumerate((
        {"column_offset": 0},
        {"column_offset": 1},
        {"file_version": ""},
        {"column_offset": 0, "file_version": ""},
        {"column_offset": "null"},
    )):
        res = json.loads(tool.read_file_tool(str(path), task_id=f"p2-placeholders-{idx}", **kwargs))
        assert "error" not in res, (kwargs, res)
        assert "1|first\n2|second" in res["content"]
    # Explicit column_offset=1 with limit=1 and empty file_version restarts the line cleanly.
    restart = json.loads(tool.read_file_tool(str(path), offset=1, limit=1, column_offset=1, file_version="", task_id="p2-restart"))
    assert restart["content"] == "1|first"
    # Empty file_version past column 1 is still rejected.
    bad = json.loads(tool.read_file_tool(str(path), offset=1, limit=1, column_offset=2, file_version="", task_id="p2-bad"))
    assert "error" in bad


def test_repeated_column_reads_hit_consecutive_read_loop_guard(tmp_path):
    """P2: repeating the same next_read warns on call 3 and blocks on call 4."""
    path = tmp_path / "loop.txt"
    cursor = preview(path, "a" * 2100 + "tail")["next_read"]
    r1 = json.loads(tool.read_file_tool(task_id="columns-a", **cursor))
    r2 = json.loads(tool.read_file_tool(task_id="columns-a", **cursor))
    r3 = json.loads(tool.read_file_tool(task_id="columns-a", **cursor))
    r4 = json.loads(tool.read_file_tool(task_id="columns-a", **cursor))
    assert "_warning" not in r1 and "_warning" not in r2
    assert "_warning" in r3
    assert "BLOCKED:" in r4.get("error", "")


def test_continuation_backend_failure_preserves_clipped_preview(tmp_path, monkeypatch):
    """P2: an error while preparing next_read falls back to the already-read clipped preview."""
    path = tmp_path / "drop.txt"
    path.write_text("a" * 2200 + "\n", encoding="utf-8")

    def boom(self, target, max_bytes):
        raise OSError("shell spawn failed")

    monkeypatch.setattr(tool.ShellFileOperations, "read_text_for_continuation", boom)
    res = json.loads(tool.read_file_tool(str(path), task_id="p2-drop"))
    assert "error" not in res
    assert "1|aaaa" in res["content"]
    assert "next_read" not in res
    explicit = json.loads(tool.read_file_tool(str(path), offset=1, limit=1, column_offset=1, task_id="p2-drop-col"))
    assert "error" in explicit


def test_url_on_other_line_keeps_all_secret_shapes_redacted():
    """P1: per-line URL skipping keeps dotted, multi-word, and uppercase secrets masked on other lines."""
    from agent.redact import redact_sensitive_text

    text = (
        "base_url: https://example.test/v1?token=public_query\n"
        "password=correct.horse.battery.staple\n"
        "password: correct horse battery staple\n"
        "api_key: YOUR_LIVE_SECRET_VALUE\n"
    )
    out = redact_sensitive_text(text)
    assert "token=public_query" in out
    assert "correct.horse.battery.staple" not in out
    assert "correct horse" not in out
    assert "YOUR_LIVE_SECRET_VALUE" not in out


def test_text_placeholder_cursor_fields_match_ordinary_reads(tmp_path):
    """P2: trimmed case-insensitive null/none/empty/0/1/0.0 placeholders normalize like omitted cursor args,
    including one-line reads with limit=1 and blank file_version."""
    path = tmp_path / "plain.txt"
    path.write_text("first\nsecond\n", encoding="utf-8")
    for lim, col, ver in [
        (10, 0, "null"),
        (10, 0, "none"),
        (10, 0.0, " NULL "),
        (10, "", "None"),
        (10, "none", ""),
        (10, " NULL ", None),
        (10, None, "null"),
        (1, 1, ""),
        (1, 1, "null"),
        (1, "0", None),
        (1, "1", None),
    ]:
        res = json.loads(tool.read_file_tool(str(path), limit=lim, column_offset=col, file_version=ver, task_id=f"ph-{lim}-{col}-{ver}"))
        assert "error" not in res, (lim, col, ver, res)
        assert "1|first" in res["content"] and res.get("total_lines") == 2
    # Explicit column 2 with placeholder file_version must still fail closed.
    bad = json.loads(tool.read_file_tool(str(path), offset=1, limit=1, column_offset=2, file_version="null", task_id="ph-bad"))
    assert "error" in bad


def test_partial_row_preserves_other_rows_and_reports_the_cell_index(tmp_path):
    path = tmp_path / "mixed.txt"
    path.write_bytes(b"skip\nabc\r\nxyz\n" + b"q" * 2401 + b"\r\nefg\r\n")
    with programmatic_file_read():
        normal = read({"path": str(path), "offset": 2, "limit": 2})
        page = read({"path": str(path), "offset": 2, "limit": 4})
        cursor = page["next_read"]
        continuation = read(cursor)

    marker = "" if os.name == "nt" else "\r"
    assert normal["text"] == f"abc{marker}\nxyz"
    for key in ("text", "content"):
        rows = page[key].split("\n")
        assert rows[:2] == normal[key].split("\n")
        assert rows[3].endswith("efg" + marker)
    assert (cursor["offset"], cursor["column_offset"]) == (4, 2001)
    assert "row 2" in page["line_continuation"]
    rows = page["text"].split("\n")
    rows[cursor["offset"] - 2] += continuation["text"]
    assert rows == ["abc" + marker, "xyz", "q" * 2401, "efg" + marker]
