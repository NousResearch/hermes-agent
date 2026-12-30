"""search_files shows no line of a private-key block: read_file masks the block, a search row is one line of it."""

from __future__ import annotations

import base64
import json

import pytest

from agent import redact
from tools.builtin.files.models import SearchResult
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import read_file_tool, search_tool

MASK = "[REDACTED PRIVATE KEY]"
# Made-up bytes, not a key: 64-character base64 lines as a PEM body has them.
_BODY = [base64.b64encode(bytes((7 * row + i) % 251 for i in range(48))).decode() for row in range(4)]
_BEGIN, _END = "-----BEGIN " + "RSA PRIVATE KEY-----", "-----END " + "RSA PRIVATE KEY-----"


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    proj = tmp_path / "proj"
    proj.mkdir()
    return proj


def _rows(pattern: str, path, task: str, **kwargs) -> tuple[str, dict[tuple[str, int], str]]:
    """The raw tool reply and its rows as ``{(file name, line): content}``, from either row layout."""
    raw = search_tool(pattern=pattern, path=str(path), task_id=task, **kwargs)
    reply = json.loads(raw)
    rows = {(m["path"].rsplit("/", 1)[-1], m["line"]): m["content"] for m in reply.get("matches", [])}
    name = ""
    for line in reply.get("matches_text", "").split("\n"):
        if line.startswith("  "):
            number, _, content = line[2:].partition(": ")
            rows[(name, int(number))] = content
        else:
            name = line.rsplit("/", 1)[-1]
    return raw, rows


def test_rows_inside_a_key_block_are_masked_and_keep_their_place(project):
    (project / "server.key").write_text(
        "\n".join(["# deploy key", _BEGIN, *_BODY, _END, "# " + _BODY[1][:20] + " is not in the block", ""]),
        encoding="utf-8")
    (project / "notes.txt").write_text(_BODY[1] + "\n", encoding="utf-8")
    needle = _BODY[1][:20]

    assert _BODY[1] not in read_file_tool(str(project / "server.key"), task_id="key-read")  # the read this follows
    raw, rows = _rows(needle, project, "key-rows")

    assert rows[("server.key", 4)] == MASK
    assert _BODY[1] not in rows[("server.key", 4)]
    # The same text outside a block, and in a file without one, is an ordinary row.
    assert rows[("server.key", 8)].startswith("# " + needle)
    assert rows[("notes.txt", 1)] == _BODY[1]
    assert raw.count(_BODY[1]) == 1


def test_context_rows_of_a_block_are_masked_and_only_its_base64(project):
    tail = "Qk9FTg"  # a key's last line can be a few characters without padding
    (project / "id_rsa").write_text(
        "\n".join(["before", _BEGIN, "Proc-Type: 4,ENCRYPTED", *_BODY, tail, _END, "after", ""]), encoding="utf-8")

    raw, rows = _rows(_BODY[0][:20], project / "id_rsa", "key-context", context=1)
    assert rows[("id_rsa", 3)] == "Proc-Type: 4,ENCRYPTED"
    assert rows[("id_rsa", 4)] == rows[("id_rsa", 5)] == MASK
    assert not any(line in raw for line in _BODY)

    # The armor line says what the short line above it is; the plain word below it is found as before.
    raw, rows = _rows("END RSA|after", project / "id_rsa", "key-context-2", context=1)
    assert rows[("id_rsa", 8)] == MASK and tail not in raw
    assert rows[("id_rsa", 9)] == _END and rows[("id_rsa", 10)] == "after"


def test_a_key_written_on_one_line_does_not_hide_the_lines_after_it(project):
    one_line = "\\n".join([_BEGIN, *(_BODY[:2] * 13), _END])  # the size of a 2048-bit key: longer than a row shows
    (project / "account.json").write_text(
        "\n".join(['{"private_key": "' + one_line + '",', _BODY[3], "production", "}", ""]), encoding="utf-8")

    raw, rows = _rows(f"{_BODY[3][:20]}|private_key|production", project, "key-one-line")
    assert rows[("account.json", 2)] == _BODY[3] and rows[("account.json", 3)] == "production"
    assert _BODY[0] not in raw and _BODY[1] not in raw  # the masking of the line itself, as before


def test_source_that_only_names_the_armor_keeps_its_rows(project):
    (project / "check.py").write_text(
        "\n".join(["def is_key(text):", f'    if "{_BEGIN}" in text:', "        return", f'    if "{_END}" in text:',
                   "        return", ""]), encoding="utf-8")

    _, rows = _rows("PRIVATE KEY", project, "key-named", context=1)
    assert rows[("check.py", 3)].strip() == rows[("check.py", 5)].strip() == "return"


def test_a_key_line_that_holds_a_token_pattern_is_masked_whole(project):
    line = _BODY[2][:20] + "eyJhbGciOiJIUzI1NiJ9" + _BODY[2][40:]
    (project / "server.key").write_text("\n".join([_BEGIN, _BODY[0], line, _END, ""]), encoding="utf-8")

    raw, rows = _rows(_BODY[2][:20], project, "key-token")
    assert rows[("server.key", 3)] == MASK
    assert line[:20] not in raw and line[-20:] not in raw


def test_a_key_body_without_line_breaks_is_masked_in_its_preview(project):
    body = "".join(_BODY * 6)  # longer than a row shows
    (project / "unwrapped.pem").write_text("\n".join([_BEGIN, body, _END, ""]), encoding="utf-8")

    for needle, task in ((body[:24], "key-long-head"), (body[700:724], "key-long-middle")):
        raw, rows = _rows(needle, project, task)
        assert rows[("unwrapped.pem", 2)] == MASK
        assert needle not in raw


def test_a_block_cut_at_either_end_is_still_a_key(project):
    (project / "head.pem").write_text("\n".join([_BEGIN, *_BODY, ""]), encoding="utf-8")
    (project / "tail.pem").write_text("\n".join([*_BODY, _END, "trailer " + _BODY[2][:20], ""]), encoding="utf-8")

    raw, rows = _rows(_BODY[2][:20], project, "key-cut")
    assert rows[("head.pem", 4)] == MASK and rows[("tail.pem", 3)] == MASK
    assert rows[("tail.pem", 6)].startswith("trailer ")
    assert _BODY[2] not in raw


def test_keys_joined_without_a_line_break_are_two_blocks(project):
    public = [base64.b64encode(bytes((11 * row + i + 100) % 251 for i in range(48))).decode() for row in range(2)]
    (project / "bundle.pem").write_text(
        "\n".join(["-----BEGIN CERTIFICATE-----", *public, "-----END CERTIFICATE-----",
                   _BEGIN, *_BODY[:2], _END + _BEGIN, *_BODY[2:], ""]), encoding="utf-8")

    raw, rows = _rows("[A-Za-z0-9+/]{60}", project, "key-joined")
    assert rows[("bundle.pem", 2)] == public[0] and rows[("bundle.pem", 3)] == public[1]
    assert all(rows[("bundle.pem", line)] == MASK for line in (6, 7, 9, 10))
    assert not any(line in raw for line in _BODY)


def test_putty_key_lines_are_masked_by_their_count(project):
    (project / "login.ppk").write_text(
        "\n".join(["PuTTY-User-Key-File-3: ssh-ed25519", "Public-Lines: 1", _BODY[0],
                   "Private-Lines: 2", _BODY[1], _BODY[2], "Private-MAC: " + _BODY[3][:20], ""]),
        encoding="utf-8")

    raw, rows = _rows("[A-Za-z0-9+/]{40}", project, "key-putty")
    assert rows[("login.ppk", 5)] == rows[("login.ppk", 6)] == MASK
    assert rows[("login.ppk", 3)] == _BODY[0]
    assert _BODY[1] not in raw and _BODY[2] not in raw


def _raise(error: Exception) -> SearchResult:
    raise error


@pytest.mark.parametrize("lookup", [
    lambda: SearchResult(error="backend went away"),
    lambda: SearchResult(truncated=True),
    lambda: _raise(RuntimeError("backend went away")),
], ids=["error", "truncated", "raises"])
def test_rows_stay_hidden_when_the_file_cannot_be_checked(project, monkeypatch, lookup):
    (project / "server.key").write_text("\n".join([_BEGIN, *_BODY, _END, "plain words here", ""]), encoding="utf-8")
    real, calls = ShellFileOperations.search, []

    def first_only(self, *args, **kwargs):
        calls.append(kwargs.get("path"))
        return real(self, *args, **kwargs) if len(calls) == 1 else lookup()

    monkeypatch.setattr(ShellFileOperations, "search", first_only)
    raw, rows = _rows(f"{_BODY[3][:20]}|plain words", project, "key-unchecked")

    assert len(calls) == 2  # one look at the file for all of its rows
    assert rows[("server.key", 5)] == MASK and _BODY[3] not in raw
    assert rows[("server.key", 7)] == "plain words here"


def test_a_search_without_key_like_rows_runs_once(project, monkeypatch):
    (project / "app.py").write_text("def handler():\n    return 'handler'\n", encoding="utf-8")
    (project / "app.sha256").write_text("handler\n" + "0f" * 32 + "\n", encoding="utf-8")
    real, calls = ShellFileOperations.search, []

    def counted(self, *args, **kwargs):
        calls.append(kwargs.get("path"))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ShellFileOperations, "search", counted)
    _, rows = _rows("handler|0f0f", project, "key-none")
    assert len(rows) == 4 and len(calls) == 1


def test_masking_follows_the_redaction_setting(project, monkeypatch):
    (project / "server.key").write_text("\n".join([_BEGIN, *_BODY, _END, ""]), encoding="utf-8")
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)

    _, rows = _rows(_BODY[1][:20], project, "key-off")
    assert rows[("server.key", 3)] == _BODY[1]
