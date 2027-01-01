"""Inline audio on /v1/chat/completions and /v1/responses: native-audio models get the core
``input_audio`` part; every other model keeps the refusal; a settled admission keeps no clip."""

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

WAV = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64).decode()
CORE = {"type": "input_audio", "input_audio": {"data": WAV, "format": "wav"}}


def _app(adapter):
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
    app.router.add_post("/v1/responses", adapter._handle_responses)
    return app


async def _post(path, body, *, native):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    captured = {}

    async def _stub(**kwargs):
        captured.update(kwargs)
        return {"final_response": "ok", "messages": [], "api_calls": 1}, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=MagicMock(side_effect=_stub)), patch(
                "gateway.platforms.api_server_media_parts.audio_input_native", return_value=native):
            resp = await cli.post(path, json=body)
            return resp.status, await resp.json(), captured


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["%89PNG%0D%0A", "x"])
async def test_non_base64_images_rejected_before_size_check(monkeypatch, payload):
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: 2)
    part = {"type": "image_url", "image_url": {"url": f"data:image/png,{payload}"}}
    status, err, captured = await _post("/v1/chat/completions", {
        "model": "hermes-agent", "messages": [{"role": "user", "content": [part]}]}, native=True)
    assert status == 400 and err["error"]["code"] == "unsupported_content_type" and not captured


@pytest.mark.asyncio
@pytest.mark.parametrize("locked,native", [(False, True), (True, True), (True, False)])
async def test_session_audio_runtime_and_lock_admission(locked, native):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    request = MagicMock(headers={}, match_info={"session_id": "audio"},
                        json=AsyncMock(return_value={"message": [CORE]}))
    runtime = {"require_model_lock": True, "requested": {"model": "locked"},
               "route": {"model": "locked"}, "route_source": "request"} if locked else {}
    with patch.object(adapter, "_get_existing_session_or_404", return_value=({"model": "stored"}, None)), \
            patch.object(adapter, "_effective_session_runtime_request", return_value=runtime), \
            patch.object(adapter, "_persist_session_runtime_lock", return_value=True) as persist, \
            patch("gateway.platforms.api_server_request_options.resolve_agent_runtime",
                  return_value=("model", {})) as resolve, \
            patch("agent.media_input.decide_media_input_mode", return_value="native" if native else "tool"):
        ctx, err = await adapter._prepare_session_chat(request)
    if not native:
        assert ctx is None and err.status == 400
        persist.assert_not_called()
        return
    assert err is None
    if locked:
        persist.assert_called_once_with("audio", runtime)
    kwargs = resolve.call_args.kwargs
    assert kwargs["session_model"] == ctx["run_kwargs"]["session_model"] == (None if locked else "stored")
    assert kwargs["confirmed_runtime_lock"] == ctx["run_kwargs"]["confirmed_runtime_lock"] == locked


@pytest.mark.asyncio
@pytest.mark.parametrize("part", [CORE, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{WAV}"}}])
async def test_inline_media_decoded_size_boundary(monkeypatch, part):
    size = len(base64.b64decode(WAV))
    body = {"model": "hermes-agent", "messages": [{"role": "user", "content": [part]}]}
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: size)
    status, _, _ = await _post("/v1/chat/completions", body, native=True)
    assert status == 200
    monkeypatch.setattr("gateway.platforms.base.get_inbound_media_max_bytes", lambda: size - 1)
    status, err, captured = await _post("/v1/chat/completions", body, native=True)
    assert status == 400 and err["error"]["code"] == "file_too_large" and not captured


@pytest.mark.asyncio
@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"model": "hermes-agent", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "beeps?"}, {"type": "input_audio", "input_audio": {"data": WAV, "format": "wav"}}]}]}),
    ("/v1/responses", {"model": "hermes-agent", "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "beeps?"}, {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{WAV}"}]}]}),
])
async def test_native_audio_model_gets_core_input_audio_part_and_others_keep_the_refusal(path, body):
    status, _, captured = await _post(path, body, native=True)
    assert status == 200
    assert captured["user_message"] == [{"type": "text", "text": "beeps?"}, CORE]

    status, err, captured = await _post(path, body, native=False)
    assert status == 400 and not captured
    assert err["error"]["code"] == "unsupported_content_type"


def test_audio_admission_judges_the_runtime_the_request_runs_with_not_the_default_api_mode():
    """An explicit openai-api/gpt-6.3-astra request under an Anthropic default runs on Responses, so its
    audio is admitted; the default's ``anthropic_messages`` api_mode must not refuse it."""
    from gateway.platforms.api_server_media_parts import audio_input_native

    cfg = {"agent": {"audio_input_mode": "native"},
           "model": {"provider": "anthropic", "default": "claude-sonnet-5", "api_mode": "anthropic_messages"}}
    openai = {"provider": "openai-api", "api_mode": "codex_responses", "base_url": "https://api.openai.com/v1", "api_key": "k"}
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    with patch("hermes_cli.config.load_config", return_value=cfg), \
            patch("hermes_cli.runtime_provider._get_model_config", return_value=cfg["model"]), \
            patch("gateway.run._resolve_gateway_model", return_value="claude-sonnet-5"), \
            patch("gateway.platforms.api_server._resolve_request_runtime_agent_kwargs", return_value=openai), \
            patch.object(adapter, "_session_model_override_for", return_value=None):
        assert audio_input_native(adapter, route=None, session_key=None, overrides={
            "requested_provider": "openai-api", "requested_model": "gpt-6.3-astra"}) is True
        # The default's own route still refuses: anthropic_messages has no audio part.
        with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                "provider": "anthropic", "api_mode": "anthropic_messages"}):
            assert audio_input_native(adapter, route=None, session_key=None, overrides={}) is False


def test_settled_payload_drops_inline_audio_in_text_and_kept_history():
    from session_rules.api_payloads import AUDIO_OMITTED, compacted_api_payload

    turn = [{"type": "text", "text": "beeps?"}, CORE]
    payload = {"text": turn, "api_turn_v1": {"media": [], "history": [{"role": "user", "content": turn}]}}
    out = compacted_api_payload(payload, "responses:scope:key")
    assert out["text"] == [{"type": "text", "text": "beeps?"}, AUDIO_OMITTED]
    assert out["api_turn_v1"]["history"][0]["content"] == [{"type": "text", "text": "beeps?"}, AUDIO_OMITTED]
    assert WAV not in repr(out)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_stored_responses_snapshot_keeps_no_inline_audio_and_chains_the_marker(stream):
    """The previous_response_id snapshot (response_store.db) follows the settled-admission rule:
    the clip becomes the omission marker, and a chained follow-up replays that marker."""
    from session_rules.api_payloads import AUDIO_OMITTED

    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    calls = []

    async def _stub(**kwargs):
        calls.append(kwargs)
        user = {"role": "user", "content": kwargs["user_message"]}
        messages = [*kwargs.get("conversation_history", []), user, {"role": "assistant", "content": "4 beeps"}]
        return {"final_response": "4 beeps", "messages": messages, "api_calls": 1}, {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    audio = {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{WAV}"}
    first = {"model": "hermes-agent", "stream": stream, "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "beeps?"}, audio]}]}
    async with TestClient(TestServer(_app(adapter))) as cli:
        with patch.object(adapter, "_run_agent", new=MagicMock(side_effect=_stub)), patch(
                "gateway.platforms.api_server_media_parts.audio_input_native", return_value=True):
            resp = await cli.post("/v1/responses", json=first)
            assert resp.status == 200
            body = await resp.text()
            store = adapter._current_response_store()
            rows = store._conn.execute("SELECT response_id, data FROM responses").fetchall()
            assert rows and not any(WAV in data for _, data in rows)
            response_id = next(rid for rid, _ in rows if not rid.startswith("idem:"))
            assert response_id in body
            resp = await cli.post("/v1/responses", json={
                "model": "hermes-agent", "input": "how many?", "previous_response_id": response_id})
            assert resp.status == 200
    replayed = calls[-1]["conversation_history"]
    assert {"role": "user", "content": [{"type": "text", "text": "beeps?"}, AUDIO_OMITTED]} in [
        {"role": m["role"], "content": m["content"]} for m in replayed]
    assert WAV not in repr(replayed)


@pytest.mark.asyncio
async def test_chained_image_followup_receives_original_png_bytes(api, owner):
    """Real admission (Idempotency-Key -> admit_api_steps -> commit_api_images): a
    previous_response_id follow-up must be handed the first turn's PNG again, rehydrated
    from its digest ref, not the omission marker. Only the downstream turn is stubbed."""
    from gateway.session_api_turn import api_execution
    from gateway.session_results import execution_result

    png = b"\x89PNG\r\n\x1a\n" + b"chained-image-bytes" * 8
    seen = []

    async def handle(event):
        seen.append(api_execution.get()["history"])
        execution_result.get()["result"] = {"final_response": "ok", "messages": []}
        return "ok"

    owner.runner._handle_message = handle
    app = web.Application()
    app.router.add_post("/v1/responses", api._handle_responses)
    image = {"type": "input_image",
             "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}
    async with TestClient(TestServer(app)) as client:
        first = await client.post("/v1/responses", json={
            "model": "hermes-agent",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "what is this?"}, image]}]},
            headers={"Idempotency-Key": "image-first"})
        assert first.status == 200, await first.text()
        response_id = (await first.json())["id"]
        second = await client.post("/v1/responses", json={
            "model": "hermes-agent", "input": "what was in the image?",
            "previous_response_id": response_id},
            headers={"Idempotency-Key": "image-followup"})
        assert second.status == 200, await second.text()
    assert len(seen) == 2
    follow_up_history = seen[1]
    decoded = []
    for message in follow_up_history:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            url = part.get("image_url", {}).get("url", "") if isinstance(part, dict) else ""
            if isinstance(url, str) and url.startswith("data:image/png;base64,"):
                decoded.append(base64.b64decode(url.partition(",")[2]))
    assert decoded == [png]
    assert "hermes-retained:" not in repr(follow_up_history)
    assert "[image omitted" not in repr(follow_up_history)
    assert "[Image no longer retained]" not in repr(follow_up_history)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["assistant", "system"])
async def test_responses_input_audio_on_non_user_role_is_invalid_content_part(role):
    status, err, captured = await _post("/v1/responses", {"model": "hermes-agent", "input": [
        {"role": role, "content": [
            {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{WAV}"}]}]}, native=True)
    assert status == 400 and not captured
    assert err["error"]["code"] == "invalid_content_part"
