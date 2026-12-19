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
    assert page["content"] == f"1|head\n2|{line[:2000]}... [truncated]\n3|tail"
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
