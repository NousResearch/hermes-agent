"""Slash-command dispatch on the native api_server session-chat routes.

HTTP chat clients (the desktop dashboard, peer DMs, OpenAI-compatible UIs on the native session
routes) must reach the same command machinery the messaging platforms do. These tests pin detection
(a file path or ``//`` URL stays plain text), the minimal supported subset, refusals for unknown and
platform-unsupported commands (never a silent fall-through to the model), non-slash pass-through, and
the streaming writer.
"""

from unittest.mock import AsyncMock, Mock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms import api_server_slash as slash
from gateway.platforms.api_server import (
    APIServerAdapter,
    cors_middleware,
    security_headers_middleware,
)


@pytest.fixture
def adapter():
    return APIServerAdapter(PlatformConfig(enabled=True, extra={}))


def _create_app(adapter):
    mws = [mw for mw in (cors_middleware, security_headers_middleware) if mw is not None]
    app = web.Application(middlewares=mws)
    app["api_server_adapter"] = adapter
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_post("/api/sessions/{session_id}/chat/stream", adapter._handle_session_chat_stream)
    return app


def _session(adapter, *, history=None):
    """Patch the two session lookups the chat prelude performs, as a context manager pair."""
    return (
        patch.object(adapter, "_get_existing_session_or_404", new_callable=AsyncMock,
                     return_value=({"id": "s1"}, None)),
        patch.object(adapter, "_conversation_history_for_session", new_callable=AsyncMock,
                     return_value=history if history is not None else []),
    )


class TestDetection:
    @pytest.mark.parametrize("message", ["/Users/x/file.md", "//example.com/path", "plain text", ""])
    def test_non_commands_stay_plain_text(self, message):
        assert slash.detect_slash_command(message) is None
        # The shared, dependency-free predicate agrees (one implementation for every surface).
        from hermes_cli.slash_detect import looks_like_slash_command
        assert looks_like_slash_command(message) is False

    def test_empty_after_slash_falls_through(self):
        # A bare "/" is a heuristic command but has no name, so dispatch never claims it.
        assert slash.detect_slash_command("/") is None

    def test_shared_detector_flags_a_bare_command(self):
        from hermes_cli.slash_detect import looks_like_slash_command
        assert looks_like_slash_command("/help") is True
        assert looks_like_slash_command("/help skills") is True
        assert looks_like_slash_command("/Users/x/file.md") is False
        assert looks_like_slash_command("//example.com/path") is False

    def test_command_and_args_are_split(self):
        assert slash.detect_slash_command("/help skills") == ("help", "skills")

    def test_alias_is_canonicalized(self):
        assert slash.detect_slash_command("/ctx all") == ("context", "all")

    @pytest.mark.asyncio
    async def test_dispatch_returns_none_for_plain_text(self, adapter):
        reply = await slash.dispatch_session_slash_command(
            adapter, session_id="s1", message="/Users/x/notes.md")
        assert reply is None


class TestHelpCommand:
    @pytest.mark.asyncio
    async def test_help_short_circuits_the_agent_turn(self, adapter):
        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                resp = await cli.post("/api/sessions/s1/chat", json={"message": "/help"})
                body = await resp.json()
        assert resp.status == 200
        assert body["status"] == "completed"
        assert body["message"]["role"] == "assistant"
        assert "/help" in body["message"]["content"]
        mock_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_streaming_help_emits_sse_and_skips_the_agent(self, adapter):
        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                resp = await cli.post("/api/sessions/s1/chat/stream", json={"message": "/help"})
                text = await resp.text()
        assert resp.status == 200
        assert "assistant.completed" in text
        assert "run.completed" in text
        mock_run.assert_not_called()


class TestRefusals:
    @pytest.mark.asyncio
    async def test_unknown_command_is_refused_not_sent_to_the_model(self, adapter):
        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                resp = await cli.post("/api/sessions/s1/chat", json={"message": "/frobnicate"})
                body = await resp.json()
        assert resp.status == 200
        assert "frobnicate" in body["message"]["content"]
        mock_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_known_but_unsupported_command_is_refused(self, adapter):
        reply = await slash.dispatch_session_slash_command(adapter, session_id="s1", message="/new")
        assert "not available" in reply


class TestModelCommand:
    @pytest.mark.asyncio
    async def test_model_command_persists_a_session_lock(self, adapter):
        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_persist_session_runtime_lock", Mock(return_value=True)) as mock_persist, \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                resp = await cli.post("/api/sessions/s1/chat", json={"message": "/model gpt-4o-via-http"})
                body = await resp.json()
        assert resp.status == 200
        assert "gpt-4o-via-http" in body["message"]["content"]
        mock_run.assert_not_called()
        assert any((call.args[1].get("requested") or {}).get("model") == "gpt-4o-via-http"
                   for call in mock_persist.call_args_list)

    @pytest.mark.asyncio
    async def test_bad_model_args_return_the_canonical_parser_error(self, adapter):
        reply = await slash.dispatch_session_slash_command(
            adapter, session_id="s1", message="/model --once --global x")
        assert "--once cannot be combined with --global" in reply

    @pytest.mark.asyncio
    async def test_model_reset_clears_the_persisted_lock(self, adapter):
        calls = {}

        class _FakeSessions:
            def set_runtime_lock(self, session_id, lock):
                calls["session_id"] = session_id
                calls["confirmed"] = lock.confirmed

        class _FakeStore:
            def __init__(self):
                self.sessions = _FakeSessions()

        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_ensure_store_async", new_callable=AsyncMock, return_value=object()), \
                 patch.object(adapter, "_store_beside", return_value=_FakeStore()), \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                resp = await cli.post("/api/sessions/s1/chat", json={"message": "/model reset"})
                body = await resp.json()
        assert resp.status == 200
        assert "reset" in body["message"]["content"].lower()
        assert calls.get("session_id") == "s1"
        assert calls.get("confirmed") is False
        mock_run.assert_not_called()


class TestReadOnlyCommands:
    @pytest.mark.asyncio
    async def test_context_reports_a_transcript_estimate(self, adapter):
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        with patch.object(adapter, "_conversation_history_for_session", new_callable=AsyncMock,
                          return_value=history):
            reply = await slash.dispatch_session_slash_command(adapter, session_id="s1", message="/context")
        assert "Context Window" in reply

    @pytest.mark.asyncio
    async def test_tools_lists_the_api_server_toolsets(self, adapter):
        reply = await slash.dispatch_session_slash_command(adapter, session_id="s1", message="/tools")
        assert "api_server" in reply


class TestNonSlashPassThrough:
    @pytest.mark.asyncio
    async def test_non_slash_message_reaches_the_agent_unchanged(self, adapter):
        app = _create_app(adapter)
        session_patches = _session(adapter)
        async with TestClient(TestServer(app)) as cli:
            with session_patches[0], session_patches[1], \
                 patch.object(adapter, "_answer_through_live_bot_chat", new_callable=AsyncMock,
                              return_value=None), \
                 patch.object(adapter, "_run_agent", new_callable=AsyncMock) as mock_run:
                mock_run.return_value = ({"final_response": "ok", "messages": [], "api_calls": 1},
                                         {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
                resp = await cli.post("/api/sessions/s1/chat", json={"message": "/Users/x/notes.md"})
                body = await resp.json()
        assert resp.status == 200
        assert body["message"]["content"] == "ok"
        mock_run.assert_awaited_once()
