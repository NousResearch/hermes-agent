"""A model id's own ``::`` namespace survives the API server's provider-prefix split.

Unsloth Desktop serves models as ``connection::<id>``; reading ``connection`` as a provider
prefix sent the truncated id upstream, where it rejects tool calls with HTTP 400 (#181556).
"""

from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent import models_dev
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli import runtime_provider_custom

UNSLOTH_MODEL = "connection::qe-gl-262k-64934e2f6c61ba4b270cf5a7"


@pytest.fixture(autouse=True)
def _pinned_catalog(monkeypatch):
    """Record how each routable-provider resolution runs, and refuse models.dev downloads.

    Provider resolution reaches the catalog, whose miss path downloads it (up to 15s on the
    event loop). ``True`` in the returned list means that resolution was pinned to the cache
    the process already holds, so a miss could not download.
    """
    pinned: list[bool] = []
    real_resolve = runtime_provider_custom.is_routable_provider

    def spy(name):
        pinned.append(models_dev._cached_only.get())
        return real_resolve(name)

    def blocked(*args, **kwargs):
        raise RuntimeError("models.dev download attempted")

    monkeypatch.setattr(runtime_provider_custom, "is_routable_provider", spy)
    monkeypatch.setattr(models_dev, "_fetch_models_dev_from_network", blocked)
    return pinned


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


@pytest.mark.parametrize("provider", ["copilot", "google"])
def test_locked_provider_survives_missing_plugin(provider):
    """A lock naming a provider whose plugin is gone keeps that provider explicit, so runtime
    resolution refuses the missing plugin rather than the id falling through to the default."""
    prefixed = f"{provider}::some-model"
    runtime_request = _adapter()._session_runtime_request_from_body(
        {"model": prefixed, "require_model_lock": True})
    assert runtime_request["requested"] == {"provider": provider, "model": "some-model", "raw_model": prefixed}
    assert runtime_request["route"] == {"provider": provider, "model": "some-model"}


def test_registry_only_provider_prefix_splits_from_the_cached_catalog(_pinned_catalog):
    """``openai-api`` is a registry id with no provider profile: the provider chain answers for
    it, so the prefix still splits — from the cache, never by downloading the catalog."""
    runtime_request = _adapter()._session_runtime_request_from_body({"model": "openai-api::gpt-4o"})
    assert runtime_request["requested"] == {
        "provider": "openai-api", "model": "gpt-4o", "raw_model": "openai-api::gpt-4o"}
    assert _pinned_catalog == [True]


def test_unknown_prefix_never_downloads_the_catalog(_pinned_catalog):
    runtime_request = _adapter()._session_runtime_request_from_body({"model": UNSLOTH_MODEL})
    assert runtime_request["route"] == {"model": UNSLOTH_MODEL}
    assert _pinned_catalog == [True]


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
