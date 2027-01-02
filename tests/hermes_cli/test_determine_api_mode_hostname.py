"""Regression tests for ``determine_api_mode`` hostname handling.

Companion to tests/hermes_cli/test_detect_api_mode_for_url.py — the same
false-positive class (custom URLs containing ``api.openai.com`` /
``api.anthropic.com`` as a path segment or host suffix) must be rejected
by ``determine_api_mode`` as well, since it's the code path used by
custom/unknown providers in ``resolve_custom_provider``.
"""

from __future__ import annotations

from hermes_cli.providers import determine_api_mode


class TestOpenAIHostHardening:
    def test_native_openai_url_is_codex_responses(self):
        assert determine_api_mode("", "https://api.openai.com/v1") == "codex_responses"


class TestAnthropicHostHardening:


    def test_anthropic_path_suffix_still_wins(self):
        # Third-party Anthropic-compatible gateways (MiniMax, Zhipu GLM, LiteLLM
        # proxies) expose the Anthropic protocol under a ``/anthropic`` suffix.
        # That convention must still resolve to anthropic_messages.
        assert determine_api_mode("", "https://api.minimax.io/anthropic") == "anthropic_messages"


    def test_dash_anthropic_gateway_segment_wins(self):
        # #17438: /api-sse-anthropic is the gateway's native Messages route.
        assert determine_api_mode("", "https://proxy.example.com/api-sse-anthropic") == "anthropic_messages"

    def test_anthropic_v1_tail_wins(self):
        assert determine_api_mode("", "https://proxy.example.com/anthropic/v1") == "anthropic_messages"

    def test_query_string_does_not_trigger(self):
        assert determine_api_mode("", "https://proxy.example.com/v1?route=/anthropic") == "chat_completions"


class TestCustomProviderTransport:
    """``resolve_custom_provider``: explicit transport/api_mode wins; otherwise the
    gateway route is auto-detected instead of hardcoding ``openai_chat`` (#17438)."""

    def _resolve(self, entry):
        from hermes_cli.providers import resolve_custom_provider
        pdef = resolve_custom_provider(entry["name"], [entry])
        assert pdef is not None
        return pdef.transport

    def test_gateway_route_auto_detected(self):
        assert self._resolve({"name": "gw", "base_url": "https://proxy.example.com/api-sse-anthropic"}) == "anthropic_messages"

    def test_openai_surface_stays_openai_chat(self):
        assert self._resolve({"name": "gw", "base_url": "https://proxy.example.com/api-sse-anthropic/v1"}) == "openai_chat"

    def test_explicit_transport_wins_over_detection(self):
        entry = {"name": "gw", "base_url": "https://proxy.example.com/api-sse-anthropic", "transport": "openai_chat"}
        assert self._resolve(entry) == "openai_chat"

    def test_explicit_api_mode_wins_over_detection(self):
        entry = {"name": "gw", "base_url": "https://proxy.example.com/v1", "api_mode": "anthropic_messages"}
        assert self._resolve(entry) == "anthropic_messages"
