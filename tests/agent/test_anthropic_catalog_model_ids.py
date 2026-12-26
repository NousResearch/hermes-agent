"""Catalog-routing gateways get the model id verbatim (no prefix strip, no dot→hyphen).

Vercel AI Gateway knows ``claude-opus-5.5-fast`` / ``anthropic/claude-opus-5.5-fast`` but 404s
``claude-opus-5-5-fast`` (model_not_found), so the generic Claude normalization broke every
turn routed there.
"""

from agent.anthropic_adapter import build_anthropic_kwargs

MSGS = [{"role": "user", "content": "hi"}]


def _wire_model(model, base_url):
    return build_anthropic_kwargs(model, MSGS, None, 16, None, base_url=base_url)["model"]


def test_vercel_ai_gateway_keeps_catalog_id():
    assert _wire_model("anthropic/claude-opus-5.5-fast", "https://ai-gateway.vercel.sh") == "anthropic/claude-opus-5.5-fast"
    assert _wire_model("anthropic/claude-opus-5.5", "https://ai-gateway.vercel.sh/v1") == "anthropic/claude-opus-5.5"


def test_native_anthropic_still_normalizes():
    assert _wire_model("anthropic/claude-opus-5.5", "https://api.anthropic.com") == "claude-opus-5-5"
    assert _wire_model("claude-opus-5.5", None) == "claude-opus-5-5"


def test_lookalike_host_is_not_a_catalog_gateway():
    from agent.anthropic_endpoints import _keeps_catalog_model_ids

    assert not _keeps_catalog_model_ids("https://ai-gateway.vercel.sh.evil.com")
    assert not _keeps_catalog_model_ids("https://evil.com/ai-gateway.vercel.sh")
    assert _keeps_catalog_model_ids("https://inference-api.nousresearch.com/v1")
