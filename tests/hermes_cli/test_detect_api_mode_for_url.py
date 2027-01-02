"""Tests for hermes_cli.runtime_provider._detect_api_mode_for_url.

The helper maps base URLs to api_modes for four cases:
  * api.openai.com    → codex_responses
  * api.x.ai          → codex_responses
  * api.anthropic.com → anthropic_messages (Pro/Max OAuth is only billed
                                            against /v1/messages; the
                                            chat_completions shim counts
                                            against a separate empty
                                            "extra usage" pool, see #32243)
  * */anthropic       → anthropic_messages (third-party gateways like MiniMax,
                                            Zhipu GLM, LiteLLM proxies)

Consolidating the /anthropic detection in this helper (instead of three
inline ``endswith`` checks spread across _resolve_runtime_from_pool_entry,
the explicit-provider path, and the api-key-provider path) means every
future update to the detection logic lives in one place.
"""

from __future__ import annotations

from hermes_cli.runtime_provider import _detect_api_mode_for_url


class TestCodexResponsesDetection:
    def test_openai_api_returns_codex_responses(self):
        assert _detect_api_mode_for_url("https://api.openai.com/v1") == "codex_responses"


class TestDirectAnthropicHost:
    """Native api.anthropic.com → /v1/messages. Pinned for issue #32243.

    The Anthropic OpenAI-compat ``/chat/completions`` shim on the same
    host bills against a separate "extra usage" pool that Pro/Max OAuth
    subscriptions don't fund, so a fresh OAuth credential 400s with
    "out of extra usage" the moment a request lands there. The detector
    must keep ``api.anthropic.com`` on the native Messages API.
    """


    def test_lookalike_subdomain_does_not_match(self):
        # ``api.anthropic.com.attacker.test`` is an attacker-controlled
        # host; the registrable label is ``attacker``, not Anthropic.
        # Must NOT be routed to anthropic_messages — leaking an
        # Anthropic OAuth token there is the worst case.
        assert (
            _detect_api_mode_for_url("https://api.anthropic.com.attacker.test/v1")
            is None
        )


class TestAnthropicGatewayPath:
    """Custom gateways naming the native route in the final path segment.

    Regression for #17438: a LiteLLM-style ``/api-sse-anthropic`` route fell
    through to ``chat_completions`` because detection only matched a final
    ``/anthropic`` segment.
    """

    def test_dash_anthropic_segment_is_anthropic_messages(self):
        assert _detect_api_mode_for_url("https://proxy.example.com/api-sse-anthropic") == "anthropic_messages"

    def test_dash_anthropic_with_v1_tail_is_openai_surface(self):
        # Same gateway, /v1 tail: the OpenAI-compatible surface.
        assert _detect_api_mode_for_url("https://proxy.example.com/api-sse-anthropic/v1") is None

    def test_anthropic_v1_tail_preserved(self):
        assert _detect_api_mode_for_url("https://proxy.example.com/anthropic/v1") == "anthropic_messages"

    def test_anthropic_subpath_is_not_a_base_url(self):
        assert _detect_api_mode_for_url("https://proxy.example.com/anthropic/v1/models") is None

    def test_hostname_and_query_do_not_trigger(self):
        assert _detect_api_mode_for_url("https://anthropic.example.com/v1") is None
        assert _detect_api_mode_for_url("https://proxy.example.com/v1?route=/anthropic") is None

    def test_segment_merely_containing_anthropic_does_not_trigger(self):
        assert _detect_api_mode_for_url("https://proxy.example.com/fooanthropic") is None
        assert _detect_api_mode_for_url("https://proxy.example.com/anthropic-foo") is None
