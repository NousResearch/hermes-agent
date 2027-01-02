"""Staged Desktop files at the final gateway and CLI message boundary."""

from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_cli_turn import cli_turn, cli_turn_scope


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "persistent", "session"])
@pytest.mark.parametrize("api", [False, True])
@pytest.mark.parametrize("size", [1, 4000, 0, 4])
async def test_gateway_paste(tmp_path, monkeypatch, mode, api, size):
    home = tmp_path / "profile"
    path = home / "composer-pastes/paste.txt"
    path.parent.mkdir(parents=True)
    if size:
        path.write_text("inline sample\n" * size)
    (tmp_path / "notes.txt").write_text("second attachment")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local" if mode == "local" else "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", str(mode == "persistent"))
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {}
    runner._session_model_overrides = {}
    runner._inbound_model_context_length = AsyncMock(return_value=1000)
    source = SessionSource(platform=Platform.LOCAL, chat_id="test", chat_type="dm", user_id="42")
    authored = f"Check @file:{path} and @file:notes.txt"
    if size == 4:
        authored = f"Compare (@file:{path}:1-2), with @file:{path}:3-4. and @file:notes.txt"
    event = MessageEvent(text=authored, source=source, message_id="adm-1")
    with cli_turn_scope("adm-1", {"api_text": f"[voice] {authored}"} if api else {}):
        prepared = await runner._prepare_inbound_message_text(event=event, source=source, session_key="test", history=[])
        assert prepared is not None and event.text == authored and "[voice]" not in prepared
        if api:
            assert cli_turn("adm-1")["api_text"] == f"[voice] {prepared}"
    assert prepared.count("second attachment") == 1
    assert (str(path) in prepared) == (mode != "session")
    if size == 4:
        assert prepared.count("inline sample") == 4
        if mode == "session":
            assert "Compare (paste.txt:1-2), with paste.txt:3-4." in prepared
            assert "📄 paste.txt:1-2" in prepared and "📄 paste.txt:3-4" in prepared
    elif size == 1:
        assert "inline sample" in prepared
    elif not size:
        assert "not found" in prepared
    elif mode == "session":
        assert "unavailable" in prepared and "read_file" not in prepared
    else:
        assert "Use read_file" in prepared
