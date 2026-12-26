"""A speed tier written for one provider must not break another provider's request.

``auxiliary.<task>.extra_body`` goes to every route the task uses, fallbacks included. With
``service_tier: ultrafast`` set for a Codex compression route, the Anthropic auxiliary adapter
forwarded the key verbatim; Anthropic accepts only ``auto`` and ``standard_only`` and answered
HTTP 400, so a primary outage took the Anthropic fallback down too.

Real config, real ``call_llm`` ladder and real adapters; only the provider SDK objects are faked,
and the fake Anthropic SDK enforces Anthropic's documented ``service_tier`` contract.
"""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import hermes_yaml as yaml
import httpx
import openai
import pytest
from anthropic.types import Message, TextBlock, Usage

from agent import auxiliary_client
from agent.auxiliary_client import AnthropicAuxiliaryClient, CodexAuxiliaryClient, call_llm

CODEX_URL = "https://chatgpt.com/backend-api/codex"
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_TIERS = {"auto", "standard_only"}


class _FakeAnthropicSDK:
    """``anthropic.Anthropic`` stand-in: records each Messages request, enforces the tier enum."""

    def __init__(self):
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        tier = (kwargs.get("extra_body") or {}).get("service_tier", "auto")
        if tier not in ANTHROPIC_TIERS:
            raise anthropic.BadRequestError(
                "service_tier: Input should be 'auto' or 'standard_only'",
                response=httpx.Response(400, request=httpx.Request("POST", f"{ANTHROPIC_URL}/v1/messages")),
                body=None,
            )
        return Message(
            id="msg_test", type="message", role="assistant", model=kwargs["model"],
            content=[TextBlock(type="text", text="summary from opus")],
            stop_reason="end_turn", stop_sequence=None, usage=Usage(input_tokens=10, output_tokens=5),
        )

    def close(self):
        pass


class _FailingCodexSDK:
    """``openai.OpenAI`` stand-in for the Codex backend: records each Responses request, then 503s."""

    base_url = CODEX_URL
    api_key = "codex-access-token"

    def __init__(self):
        self.requests: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        raise openai.InternalServerError(
            "upstream overloaded",
            response=httpx.Response(503, request=httpx.Request("POST", f"{CODEX_URL}/responses")),
            body=None,
        )

    def close(self):
        pass


@pytest.fixture
def sdks(tmp_path, monkeypatch):
    """Route ``resolve_provider_client`` to real adapters over fake SDKs; no client survives a test."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    codex, anthropic_sdk = _FailingCodexSDK(), _FakeAnthropicSDK()

    def _resolve(provider, model=None, *_args, **_kwargs):
        if provider == "openai-codex":
            return CodexAuxiliaryClient(codex, model), model
        if provider == "anthropic":
            return AnthropicAuxiliaryClient(anthropic_sdk, model, "sk-ant-test", ANTHROPIC_URL), model
        return None, None

    def _forget_routes():
        for provider in ("openai-codex", "anthropic"):
            auxiliary_client._evict_cached_clients(provider)
        auxiliary_client._reset_aux_unhealthy_cache()

    _forget_routes()
    monkeypatch.setattr(auxiliary_client, "resolve_provider_client", _resolve)
    monkeypatch.setattr(auxiliary_client, "_TRANSIENT_RETRY_BACKOFF_BASE", 0.0)
    yield SimpleNamespace(home=tmp_path, codex=codex, anthropic=anthropic_sdk)
    _forget_routes()


def _write_compression_config(home, compression):
    (home / "config.yaml").write_text(yaml.safe_dump({"auxiliary": {"compression": compression}}), encoding="utf-8")


def _summarize():
    response = call_llm(task="compression", messages=[{"role": "user", "content": "Summarize the conversation."}])
    return response.choices[0].message.content


def test_codex_ultrafast_primary_failure_falls_back_to_anthropic(sdks):
    """The issue's acceptance: the Codex request keeps its tier, the Anthropic fallback answers."""
    _write_compression_config(sdks.home, {
        "provider": "openai-codex",
        "model": "gpt-6.2-sol",
        "extra_body": {"service_tier": "ultrafast"},
        "fallback_chain": [{"provider": "anthropic", "model": "claude-opus-5-5"}],
    })

    assert _summarize() == "summary from opus"
    assert sdks.codex.requests, "the primary Codex route must be attempted first"
    assert all(request["service_tier"] == "ultrafast" for request in sdks.codex.requests)
    assert (sdks.anthropic.requests[-1].get("extra_body") or {}).get("service_tier", "auto") in ANTHROPIC_TIERS


@pytest.mark.parametrize(
    ("configured", "sent"),
    [("ultrafast", None), ("priority", None), ("flex", None), ("auto", "auto"), ("standard_only", "standard_only")],
)
def test_anthropic_route_sends_only_anthropic_service_tiers(sdks, configured, sent):
    """Anthropic's own tier words reach the wire; another provider's tier words never do."""
    _write_compression_config(sdks.home, {
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "extra_body": {"service_tier": configured},
    })

    assert _summarize() == "summary from opus"
    assert (sdks.anthropic.requests[-1].get("extra_body") or {}).get("service_tier") == sent
