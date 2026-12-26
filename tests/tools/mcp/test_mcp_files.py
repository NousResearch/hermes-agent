"""MCP file transfer, live: a real 2026-07-28 MCP server (stdio and Streamable HTTP) and a real TLS storage
endpoint, driven through ``handle_function_call``. The only stand-ins are the storage's DNS name and its CA."""

from __future__ import annotations

import base64
import json
import logging
import re
import sys

import pytest

import hermes_logging
from approval.context import get_current_session_key
from approval.gate import clear_session
from model_tools import handle_function_call
from tests.tools.mcp.fixtures import files_server, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import get_runtime_store
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.registry import registry
from tools.terminal_tool import set_approval_callback
from utils import url_safety

SAVE, EXPORT = "mcp__docs__save_file", "mcp__docs__export"
BOTH = {"upload": {}, "maxInlineBytes": 1000}
CONTENT = b"quarterly numbers\n" * 5000


class World:
    def __init__(self, hermes_home, tmp_path, monkeypatch):
        self.home, self.storage = hermes_home, files_server.Storage(tmp_path / "server")
        self.answer, self.prompts, self._process = "once", [], None
        self.file = tmp_path / "Q3 report.txt"
        self.file.write_bytes(CONTENT)
        real = url_safety._resolved_http_connect_ips
        monkeypatch.setattr(url_safety, "_resolved_http_connect_ips", lambda host, *a, **kw: (
            ["127.0.0.1"] if host == "upload.test" else real(host, *a, **kw)))
        monkeypatch.setattr("certifi.where", lambda: str(self.storage.ca))
        set_approval_callback(self._approve)

    def _approve(self, command, description, **_kwargs):
        self.prompts.append(command)
        return self.answer

    def connect(self, transport: str = "stdio", settings: dict | None = BOTH, **config) -> None:
        env = self.storage.env(settings)
        if transport == "stdio":
            entry = {"command": sys.executable, "args": [files_server.__file__, "stdio"], "env": env}
        else:
            self._process, url = files_server.start_http(env)
            entry = {"url": url, "headers": {"Authorization": "Bearer mcp-token"}}
        self.home.write_config({"mcp_servers": {"docs": {**entry, **config}}})
        discover_mcp_tools()

    def save(self, mode: str = "put", file=None) -> dict:
        args = {"folder": "inbox", "mode": mode, "file": str(file or self.file)}
        text = handle_function_call(SAVE, args)
        assert "SECRET" not in text, "a target's address, header or form field reached the model"
        return json.loads(text)

    def close(self) -> None:
        set_approval_callback(None)
        clear_session(get_current_session_key())
        self.storage.close()
        if self._process is not None:
            self._process.kill()
            self._process.wait()


@pytest.fixture
def world(hermes_home, tmp_path, monkeypatch):
    with reset_mcp_state():
        made = World(hermes_home, tmp_path, monkeypatch)
        try:
            yield made
        finally:
            made.close()


@pytest.mark.parametrize(("transport", "mode"), [
    ("stdio", "put"), ("stdio", "form"), ("http", "put"), ("http", "path"), ("http", "include")])
def test_a_local_path_reaches_the_tool_as_a_file_outside_the_chat(world, transport, mode) -> None:
    world.connect(transport)
    shown = registry.get_schema(SAVE)["parameters"]["properties"]["file"]
    assert shown["type"] == "string" and "local file path" in shown["description"] and "293.0 KB" in shown["description"]

    out = world.save(mode)

    assert out["result"] == f"saved Q3 report.txt ({len(CONTENT)} bytes, intact=True) to inbox"
    first, retry = world.storage.calls()
    assert first["declared"] == retry["declared"] == {files_server.EXTENSION: {"upload": {}, "download": {}}}
    assert first["arguments"] == retry["arguments"] and "data" not in first["arguments"]["file"]
    assert (first["state"], retry["state"]) == (None, json.dumps({"issued": "file-1"}))
    assert len(world.prompts) == 1 and str(world.file) in world.prompts[0] and "'docs'" in world.prompts[0]
    assert all("Authorization" not in headers for _, _, headers, _ in world.storage.requests)
    if transport == "http" and mode != "put":
        sent = (world.storage.folder / "stored" / "authorization").read_text(encoding="utf-8")
        assert sent == ("Bearer mcp-token" if mode == "include" else "")


def test_a_small_file_travels_inside_the_call_and_a_session_answer_is_kept(world) -> None:
    world.connect()
    world.answer = "session"
    world.file.write_bytes(b"short note\n")
    assert all("intact=True" in world.save()["result"] for _ in range(2))
    assert len(world.storage.calls()) == 2 and world.storage.requests == []
    assert len(world.prompts) == 1


@pytest.mark.parametrize(("name", "size", "answer", "cron", "settings", "asked"), [
    ("a.txt", 5000, "deny", False, BOTH, 1),
    ("a.txt", 5000, "once", True, BOTH, 0),
    ("a.txt", 300_001, "once", False, BOTH, 0),
    (".env", 5000, "once", False, BOTH, 0),
    ("a.txt", 5000, "once", False, {"maxInlineBytes": 1000}, 0),
], ids=["denied", "nobody-there", "oversize", "credential", "inline-only"])
def test_a_refused_file_sends_nothing_at_all(world, monkeypatch, name, size, answer, cron, settings, asked) -> None:
    world.connect(settings=settings)
    world.answer, world.file = answer, world.file.with_name(name)
    world.file.write_bytes(b"x" * size)
    if cron:
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    out = world.save()

    assert "did not run" in out["error"]
    assert world.storage.calls() == [] and world.storage.requests == []
    assert len(world.prompts) == asked, "size and path are checked before asking"


@pytest.mark.parametrize(("mode", "reached_storage"), [
    ("http", 0), ("private", 0), ("punycode", 0), ("elsewhere", 0), ("cookie", 0), ("redirect", 1), ("refuse", 1), ("stall", 1), ("twice", 1)])
def test_a_bad_or_failed_upload_ends_the_call_without_running_the_tool(world, mode, reached_storage) -> None:
    world.connect(**({"timeout": 3} if mode == "stall" else {}))
    out = world.save(mode)
    assert "did not run" in out["error"] and ("took too long" in out["error"]) is (mode == "stall")
    if mode == "punycode":
        assert not any(get_runtime_store().error_counts.values()), "no failed call of the server"
    assert len(world.storage.requests) == reached_storage
    assert len(world.storage.calls()) == (2 if mode == "twice" else 1), "no repeat after a failed upload"


@pytest.mark.parametrize("mode", ["consumed", "crash"])
def test_a_call_lost_after_the_upload_is_reported_as_unknown(world, mode) -> None:
    world.connect()
    out = world.save(mode)
    assert ("outcome is UNKNOWN" in out["error"] if mode == "consumed" else out["outcome_uncertain"])
    assert "did not run" not in out["error"]
    assert len(world.storage.calls()) == 2


def test_offered_files_are_saved_and_only_their_path_is_shown(world) -> None:
    world.connect()
    text = handle_function_call(EXPORT, {})
    lines = json.loads(text)["result"].splitlines()
    assert "SECRET" not in text and lines[0] == "Exported."
    path = world.home.path / lines[1].removeprefix("[MCP file saved to ").partition(" (")[0]
    assert path.read_bytes() == files_server.REPORT and path.name.endswith("_orders.csv")
    assert path.stat().st_mode & 0o111 == 0
    assert lines[2] == "[MCP file short.csv was not saved: it is larger than the server said]"
    assert [p.name for p in path.parent.iterdir()] == [path.name], "a failed download leaves nothing behind"
    assert len(world.storage.calls()) == 1


@pytest.mark.parametrize(("files", "saved", "why"), [
    (["label", "punycode", "moved", "good"], [False, False, False, True], "Unicode|Codepoint|Protocol|not a public"),
    (["corrupt", "good"], [False, False], "do not match|limit for one result"),
], ids=["malformed-address", "failed-bytes-count"])
def test_a_failed_download_is_one_line_and_its_bytes_count(world, monkeypatch, files, saved, why) -> None:
    monkeypatch.setattr("tools.mcp.files._DOWNLOAD_BYTES", 2 * len(files_server.REPORT) - 1)
    world.connect()
    text = handle_function_call(EXPORT, {"files": files})
    first, *lines = json.loads(text)["result"].splitlines()
    assert first == "Exported." and "SECRET" not in text and len(world.storage.calls()) == 1
    assert [line.startswith("[MCP file saved to ") for line in lines] == saved, lines
    assert all(ok or re.search(why, line) for ok, line in zip(saved, lines, strict=True)), lines


def test_a_docker_sandbox_is_shown_the_path_it_can_open(world, monkeypatch) -> None:
    world.connect()
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    assert "[MCP file saved to /root/.hermes/cache/documents/doc_" in handle_function_call(EXPORT, {"files": ["good"]})


def test_a_server_without_the_extension_is_left_alone(world) -> None:
    world.connect(settings=None)
    assert registry.get_schema(SAVE)["parameters"]["properties"]["file"]["type"] == "object"
    world.save(file="plain text")
    call = world.storage.calls()[0]
    assert world.prompts == [] and call["arguments"]["file"] == "plain text" and call["declared"] is None


@pytest.mark.parametrize(("name", "value"), [
    *((name, value) for name in ("source", "nested", "wrapped", "both") for value in ("doc-17", "file:PATH")),
    ("tagged", {"kind": "id", "value": "doc-17"}), ("tagged", {"kind": "file", "value": "file:PATH"}),
    ("listed", ["doc-17", "doc-18"]), ("listed", ["file:PATH"]),
    ("optional", "PATH"), ("pointer", "doc-17"), ("address", "Main St 1")])
def test_a_value_of_another_alternative_passes_unchanged_and_a_path_is_sent(world, name, value) -> None:
    world.connect()
    world.file.write_bytes(b"short note\n")
    given = json.loads(json.dumps(value).replace("PATH", str(world.file)))
    args = {"folder": "inbox", "file": str(world.file), name: given}
    out = handle_function_call("tool_call", {"name": SAVE, "arguments": args}, enabled_tools=[SAVE, "tool_call"])
    assert "saved Q3 report.txt" in out
    sent = world.storage.calls()[0]["arguments"][name]
    if "PATH" in json.dumps(value):
        assert '"name": "Q3 report.txt"' in json.dumps(sent) and str(world.file) not in json.dumps(sent)
    else:
        assert sent == value


def test_debug_logs_hold_no_file_bytes_or_upload_address(world, caplog) -> None:
    hermes_logging._quiet_noisy_loggers()
    with caplog.at_level(logging.DEBUG):
        world.connect("http")
        world.save()
        world.file.write_bytes(b"short note\n")
        world.save()
    names = {record.name for record in caplog.records}
    assert "tools.mcp.client" in names, "Hermes' own debug lines stay"
    assert not [name for name in names if name.startswith(("mcp.", "httpcore2"))]
    for private in ("upload.test", "SECRET-", "issued", base64.b64encode(b"short note").decode()[:12]):
        assert private not in caplog.text


@pytest.mark.parametrize(("recorded", "shown"), [(None, "string"), (False, "object")], ids=["before-upgrade", "decided"])
def test_a_tools_list_cached_before_file_support_is_read_again(world, recorded, shown) -> None:
    fingerprint = config_fingerprint({"command": sys.executable, "args": [files_server.__file__, "stdio"]})
    tools = [{"name": "save_file", "description": "", "inputSchema": files_server.SAVE}]
    write_cache_entry("docs", fingerprint, tools=tools, file_inputs=recorded)
    world.connect(lazy=True)
    assert registry.get_schema(SAVE)["parameters"]["properties"]["file"]["type"] == shown
    assert bool(get_runtime_store().servers) is (recorded is None), "a decided list still needs no connection"
