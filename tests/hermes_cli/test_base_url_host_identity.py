"""Regression tests: provider-identity checks must compare URL *hostnames*,
not raw substrings.

Port of earendil-works/pi#7933's bug class (DeepSeek base-URL detection used a
substring check, missing case variants and matching lookalike URLs). Hermes
had the same class at several sites: keyless-endpoint detection, /model
catalog routing, local-endpoint detection, and Nous Portal cache-layout
detection all used ``"host" in base_url``. A proxy URL that merely *contains*
a provider host in its path (``https://proxy.internal/openrouter.ai/v1``) or
a lookalike domain (``https://openrouter.ai.evil.com``) must not be treated
as that provider, and casing must not matter.
"""

from __future__ import annotations

from unittest.mock import patch

from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin


class _Host(CLIAgentSetupMixin):
    def __init__(self):
        self.requested_provider = "auto"
        self._explicit_api_key = None
        self._explicit_base_url = None


def _ready_with(runtime: dict) -> bool:
    host = _Host()
    with patch(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        return_value=runtime,
    ):
        return host._runtime_credentials_ready()


def test_keyless_real_openrouter_not_ready():
    # OpenRouter itself requires a key: keyless => not ready.
    assert _ready_with({"api_key": None, "base_url": "https://openrouter.ai/api/v1"}) is False


def test_keyless_uppercase_openrouter_not_ready():
    # Case variants of the real host are still the real host (pi#7933 class).
    assert _ready_with({"api_key": None, "base_url": "https://OpenRouter.AI/api/v1"}) is False


def test_keyless_proxy_with_openrouter_in_path_is_ready():
    # A custom proxy whose *path* contains the substring is NOT OpenRouter —
    # it's a keyless custom endpoint and must count as ready.
    assert _ready_with({"api_key": None, "base_url": "https://proxy.internal/openrouter.ai/v1"}) is True


def test_keyless_lookalike_domain_is_ready():
    assert _ready_with({"api_key": None, "base_url": "https://openrouter.ai.evil.com/v1"}) is True


def test_keyless_local_endpoint_is_ready():
    assert _ready_with({"api_key": None, "base_url": "http://localhost:11434/v1"}) is True


# ── Widened class coverage (follow-up to #85737) ─────────────────────────────


def test_run_agent_azure_url_predicate():
    from run_agent import AIAgent

    probe = object.__new__(AIAgent)
    assert probe._is_azure_openai_url("https://myres.openai.azure.com/openai/v1") is True
    assert probe._is_azure_openai_url("https://proxy.internal/openai.azure.com/v1") is False
    assert probe._is_azure_openai_url("https://openai.azure.com.evil.io/v1") is False


def test_dotted_model_name_provider_allowlist_host_anchored():
    from run_agent import AIAgent

    probe = object.__new__(AIAgent)
    probe.provider = ""
    probe.base_url = "https://open.bigmodel.cn/api/paas/v4"
    assert probe._anthropic_preserve_dots() is True
    probe.base_url = "https://gateway.example.com/bigmodel.cn/v4"
    assert probe._anthropic_preserve_dots() is False
    probe.base_url = "https://aiplatform.googleapis.com/v1"
    assert probe._anthropic_preserve_dots() is True
    probe.base_url = "https://evil.io/aiplatform.googleapis.com/v1"
    assert probe._anthropic_preserve_dots() is False


def test_custom_anthropic_compatible_endpoint_preserves_dotted_models():
    from run_agent import AIAgent

    probe = object.__new__(AIAgent)
    probe.provider = "custom:proxy"
    probe.base_url = "https://anthropic-compatible.proxy.example/v1"
    assert probe._anthropic_preserve_dots() is True


def test_custom_provider_at_native_anthropic_keeps_dot_conversion():
    from run_agent import AIAgent

    probe = object.__new__(AIAgent)
    probe.provider = "custom"
    probe.base_url = "https://api.anthropic.com/v1"
    assert probe._anthropic_preserve_dots() is False


def test_figma_remote_mcp_host_anchored():
    from tools.mcp.auth import _is_figma_remote_mcp

    assert _is_figma_remote_mcp(server_url="https://mcp.figma.com/mcp") is True
    assert _is_figma_remote_mcp(server_url="https://www.figma.com/mcp") is True
    assert _is_figma_remote_mcp(server_url="https://evil.example/mcp.figma.com/mcp") is False
    assert _is_figma_remote_mcp(server_url="https://figma.com.evil.io/mcp") is False
    # Name fallback still host-checks the URL when one is present.
    assert _is_figma_remote_mcp(server_name="figma", server_url="https://phish.example/figma") is False
    assert _is_figma_remote_mcp(server_name="figma") is True
