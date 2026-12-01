"""Thinking-prefix block binding (Claude 5.1+) — port of anomalyco/opencode#47884.

Claude 5.1+ binds each thinking-block signature to the full conversation prefix; a replay
behind a changed prefix answers HTTP 400 unless the request opts into
``thinking.block_binding.prefix_mismatch_behavior="drop_block"`` under the
``thinking-binding-controls-2026-08-01`` beta. Hermes mutates the prefix in sanctioned ways
(compression, orphan tool-call stripping), so the opt-in defaults on for enforcing models.
"""

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs


_MSGS = [{"role": "user", "content": "hello"}]
_BINDING = {"prefix_mismatch_behavior": "drop_block"}
_BETA = "thinking-binding-controls-2026-08-01"
_ON = {"enabled": True, "effort": "medium"}
_NO_BINDING = object()


def _build(model, reasoning_config=_ON, base_url=None):
    kwargs = build_anthropic_kwargs(
        model=model, messages=list(_MSGS), tools=None, max_tokens=1024,
        reasoning_config=reasoning_config, base_url=base_url,
    )
    return kwargs.get("thinking"), kwargs.get("extra_headers", {}).get("anthropic-beta", "")


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-fable-5-1", True),
        ("claude-fable-5.1", True),
        ("anthropic/claude-fable-5.1", True),
        ("claude-sonnet-6", True),
        # A snapshot date is not a minor version.
        ("claude-opus-5-20260901", False),
        ("claude-opus-4-8", False),
        ("claude-fable-5", False),
        ("claude-haiku-5-1", False),  # no thinking request below Haiku 5.5
        ("kimi-k2.5", False),
    ],
)
def test_block_binding_defaults_by_model_version(model, expected):
    """Enforcing models (5.1+) get drop_block + the binding beta; older/foreign models are
    untouched (some deployments reject the unknown parameter — opencode#46848)."""
    thinking, header = _build(model)
    if expected:
        assert (thinking or {}).get("block_binding") == _BINDING
        assert _BETA in header
        # The rebuilt header must keep the always-on betas (it OVERRIDES the client header).
        assert "interleaved-thinking-2025-05-14" in header
    else:
        assert "block_binding" not in (thinking or {})
        assert _BETA not in header


@pytest.mark.parametrize(
    "model, reasoning_config, base_url, expected_thinking",
    [
        # Bound on the thinking param Hermes already sends, with no extra ``display``.
        ("claude-fable-5-1", _ON, None, {"type": "adaptive", "display": "summarized", "block_binding": _BINDING}),
        ("anthropic/claude-opus-5.5", _ON, "https://inference-api.nousresearch.com/v1",
         {"type": "adaptive", "display": "summarized", "block_binding": _BINDING}),
        # An omitted, disabled or between_tools param stays exactly as main builds it: binding
        # would materialize thinking (and its summaries) where the user turned it off.
        ("claude-opus-5-5", {"enabled": False}, None, None),
        ("claude-fable-5-1", None, None, None),
        ("claude-sonnet-5-5", {"enabled": False}, None, {"type": "between_tools"}),
        ("claude-sonnet-6", {"enabled": False}, None, {"type": "disabled"}),
        # Relays strip signatures; Bedrock is not known to accept the beta.
        ("claude-fable-5-1", _ON, "https://api.minimax.io/anthropic", _NO_BINDING),
        ("claude-opus-5-5", _ON, "https://bedrock-runtime.us-east-1.amazonaws.com", _NO_BINDING),
    ],
)
def test_block_binding_never_changes_what_thinking_runs(model, reasoning_config, base_url, expected_thinking):
    """The binding rides on the thinking param main already sends: it never switches thinking on,
    adds a ``display``, or reaches a route that cannot take the beta."""
    thinking, header = _build(model, reasoning_config, base_url)
    if expected_thinking is _NO_BINDING:
        assert "block_binding" not in (thinking or {})
    else:
        assert thinking == expected_thinking
    assert (_BETA in header) == bool(thinking and "block_binding" in thinking)


def test_request_beta_header_keeps_a_configured_custom_provider_beta():
    """The per-request header replaces the client's, so a beta the user configured on the route's
    ``custom_providers[].extra_headers`` must ride along with the binding beta."""
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        "custom_providers:\n"
        "  - name: anthropic-direct\n"
        "    base_url: https://api.anthropic.com\n"
        "    api_mode: anthropic_messages\n"
        "    extra_headers:\n"
        "      anthropic-beta: context-1m-2025-08-07\n",
        encoding="utf-8",
    )
    _, header = _build("claude-opus-5-5", base_url="https://api.anthropic.com")
    assert _BETA in header.split(",")
    assert "context-1m-2025-08-07" in header.split(",")
