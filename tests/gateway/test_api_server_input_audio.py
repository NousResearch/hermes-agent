"""Inline audio on /v1/chat/completions and /v1/responses: native-audio models get the core
``input_audio`` part; every other model keeps the refusal; a settled admission keeps no clip."""

import base64
from unittest.mock import MagicMock, patch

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
