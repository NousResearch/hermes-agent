"""A model id's own ``::`` namespace survives the API server's provider-prefix split.

Unsloth Desktop serves models as ``connection::<id>``; reading ``connection`` as a provider
prefix sent the truncated id upstream, where it rejects tool calls with HTTP 400 (#181556).
"""

from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

UNSLOTH_MODEL = "connection::qe-gl-262k-64934e2f6c61ba4b270cf5a7"


def _adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-secret"}))


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app["api_server_adapter"] = adapter
    app.router.add_post("/api/sessions/{session_id}/model", adapter._handle_session_model_lock)
    return app


def test_connection_scoped_model_id_is_not_split():
    runtime_request = _adapter()._session_runtime_request_from_body({"model": UNSLOTH_MODEL})
    assert runtime_request["requested"] == {
        "provider": "", "model": UNSLOTH_MODEL, "raw_model": UNSLOTH_MODEL}
    assert runtime_request["route"] == {"model": UNSLOTH_MODEL}


@pytest.mark.parametrize(("prefixed", "provider", "model"), [
    ("openrouter::anthropic/claude-sonnet-4", "openrouter", "anthropic/claude-sonnet-4"),
    ("nous::Hermes-4-405B", "nous", "Hermes-4-405B"),
    ("ollama::qwen3:0.5b", "ollama", "qwen3:0.5b"),
])
def test_routable_provider_prefix_still_splits(prefixed, provider, model):
    runtime_request = _adapter()._session_runtime_request_from_body({"model": prefixed})
    assert runtime_request["requested"] == {
        "provider": provider, "model": model, "raw_model": prefixed}
    assert runtime_request["route"] == {"provider": provider, "model": model}


@pytest.mark.asyncio
async def test_model_lock_keeps_the_connection_scoped_model_id():
    """The Browser model lock the server persists and reports keeps the full id."""
    adapter = _adapter()

    async with TestClient(TestServer(_app(adapter))) as cli:
        with (
            patch.object(adapter, "_get_existing_session_or_404", return_value=({"id": "s1"}, None)),
            patch.object(adapter, "_persist_session_runtime_lock", return_value=True) as persist,
        ):
            resp = await cli.post(
                "/api/sessions/s1/model",
                json={"model": UNSLOTH_MODEL},
                headers={"Authorization": "Bearer sk-secret"},
            )
            assert resp.status == 200
            body = await resp.json()

    assert persist.call_args.args[1]["route"] == {"model": UNSLOTH_MODEL}
    assert body["runtime"]["model"] == UNSLOTH_MODEL
    assert body["runtime"]["requested"]["model"] == UNSLOTH_MODEL
