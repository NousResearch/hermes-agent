"""MCP file transfer, live: a real 2026-07-28 MCP server (stdio and Streamable HTTP) and a real TLS storage
endpoint, driven through ``handle_function_call``. The only stand-ins are the storage's DNS name and its CA."""

from __future__ import annotations

import json
import sys

import pytest

from approval.context import get_current_session_key
from approval.gate import clear_session
from model_tools import handle_function_call
from tests.tools.mcp.fixtures import files_server, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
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
    ("http", 0), ("private", 0), ("elsewhere", 0), ("cookie", 0), ("redirect", 1), ("refuse", 1), ("stall", 1), ("twice", 1)])
def test_a_bad_or_failed_upload_ends_the_call_without_running_the_tool(world, mode, reached_storage) -> None:
    world.connect(**({"timeout": 3} if mode == "stall" else {}))
    out = world.save(mode)
    assert "did not run" in out["error"]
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


def test_a_server_without_the_extension_is_left_alone(world) -> None:
    world.connect(settings=None)
    assert registry.get_schema(SAVE)["parameters"]["properties"]["file"]["type"] == "object"
    world.save(file="plain text")
    assert world.prompts == [] and world.storage.calls()[0]["arguments"]["file"] == "plain text"
