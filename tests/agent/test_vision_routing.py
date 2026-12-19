"""Regression tests for issue #31179.

Before the fix:
  - ``auxiliary.vision.provider: openai`` silently failed to resolve because
    ``openai`` is not a first-class provider in PROVIDER_REGISTRY (only
    ``openai-codex`` for OAuth and ``custom`` for OPENAI_BASE_URL).
  - The vision branch of ``call_llm`` then silently fell back to ``auto``
    which happily picked the user's main provider (e.g. DeepSeek), sending
    image content to a text-only endpoint and producing cryptic
    ``unknown variant 'image_url', expected 'text'`` errors.
  - ``check_vision_requirements`` used the explicit-only path, so
    ``vision_analyze`` disappeared from the tool list while ``browser_vision``
    stayed (its check_fn only validated the browser).

The three fixes covered here:
  1. ``provider: openai`` in auxiliary task config resolves to
     ``custom`` + ``https://api.openai.com/v1``.
  2. The vision auto-detect chain skips the user's main provider when it
     reports ``supports_vision=False`` instead of routing image content to
     a text-only endpoint.
  3. ``check_vision_requirements`` mirrors the runtime fallback chain so
     ``vision_analyze`` shows up whenever the auto chain can serve vision.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import pytest


# ---------------------------------------------------------------------------
# Test infrastructure
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_home(monkeypatch):
    """Temp HERMES_HOME with config + clean credential env vars."""
    test_home = tempfile.mkdtemp(prefix="hermes_test_31179_")
    hermes_home = os.path.join(test_home, ".hermes")
    os.makedirs(hermes_home)
    monkeypatch.setenv("HERMES_HOME", hermes_home)

    # Strip all credential-shaped env vars so each scenario starts hermetic.
    for k in list(os.environ.keys()):
        if k.endswith("_API_KEY") or k.endswith("_TOKEN"):
            monkeypatch.delenv(k, raising=False)

    yield hermes_home
    shutil.rmtree(test_home, ignore_errors=True)


def _write_config(home: str, text: str) -> None:
    with open(os.path.join(home, "config.yaml"), "w") as fp:
        fp.write(text)


_RELOAD_PREFIXES = ("agent.auxiliary_client", "agent.image_routing",
                    "tools.vision_tools", "hermes_cli.config")


def _drop_reload_targets():
    for mod in list(sys.modules.keys()):
        if mod.startswith(_RELOAD_PREFIXES):
            del sys.modules[mod]


@pytest.fixture(autouse=True)
def _module_isolation():
    """Save/restore sys.modules entries this file reloads.

    Without this, reloaded copies of agent.image_routing & friends leak
    into sys.modules after the test, splitting module identity for any
    later test that patches ``agent.image_routing.*`` while holding
    function refs from the original module (issue #61597).
    """
    saved = {name: mod for name, mod in sys.modules.items()
             if name.startswith(_RELOAD_PREFIXES)}
    yield
    _drop_reload_targets()
    sys.modules.update(saved)


def _fresh_modules():
    """Drop cached hermes modules so each test reloads against current env."""
    _drop_reload_targets()


def _seed_models_dev(monkeypatch, registry: dict) -> None:
    """Serve ``registry`` as the in-memory models.dev catalog (fresh, so no fetch is attempted).

    Capability verdicts come from models.dev; left unseeded, the test read whatever models.dev
    served live, and offline every model was "capability unknown"."""
    from agent import models_dev

    monkeypatch.setattr(models_dev, "_models_dev_cache", registry)
    monkeypatch.setattr(models_dev, "_models_dev_cache_time", float("inf"))


# ---------------------------------------------------------------------------
# Fix 1: provider=openai → custom + api.openai.com/v1
# ---------------------------------------------------------------------------


class TestOpenAiAliasForAuxiliary:
    """``auxiliary.<task>.provider: openai`` should produce a working client."""

    def test_provider_openai_routes_to_openai_dot_com(self, isolated_home, monkeypatch):
        _write_config(isolated_home, """
auxiliary:
  vision:
    provider: openai
    model: gpt-4o-mini
""")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _fresh_modules()

        from agent.auxiliary_client import _resolve_task_provider_model
        provider, model, base_url, _key, _mode = _resolve_task_provider_model("vision")
        assert provider == "custom"
        assert model == "gpt-4o-mini"
        assert base_url == "https://api.openai.com/v1"

    def test_provider_openai_with_explicit_base_url_preserves_user_endpoint(
        self, isolated_home, monkeypatch
    ):
        """User-supplied base_url wins; alias still normalizes provider name
        to ``custom`` so resolution doesn't hit the unknown-provider path."""
        _write_config(isolated_home, """
auxiliary:
  vision:
    provider: openai
    model: gpt-4o-mini
    base_url: https://my-proxy.example.com/v1
""")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _fresh_modules()

        from agent.auxiliary_client import _resolve_task_provider_model
        provider, _model, base_url, _key, _mode = _resolve_task_provider_model("vision")
        assert provider == "custom"
        assert base_url == "https://my-proxy.example.com/v1"

    def test_provider_openai_resolves_to_working_client(self, isolated_home, monkeypatch):
        """End-to-end: the resolved client points at api.openai.com."""
        _write_config(isolated_home, """
auxiliary:
  vision:
    provider: openai
    model: gpt-4o-mini
""")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        from urllib.parse import urlparse
        _provider, client, model = resolve_vision_provider_client()
        assert client is not None, "openai alias should produce a usable client"
        # Exact hostname comparison (not substring) — defends against URLs
        # like ``api.openai.com.evil.example`` and keeps CodeQL happy.
        host = urlparse(str(getattr(client, "base_url", ""))).hostname or ""
        assert host == "api.openai.com", f"expected api.openai.com host, got {host!r}"
        assert model == "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Fix 2: auto chain skips text-only main providers
# ---------------------------------------------------------------------------


class TestTextOnlyMainSkippedForVision:
    """Vision auto-detect must not return a text-only main-provider client."""

    def test_text_only_main_skipped_when_no_aggregator(self, isolated_home, monkeypatch):
        """DeepSeek main + no aggregator credentials → no client built.

        Pre-fix this silently returned the deepseek client with model
        substitution, producing ``unknown variant 'image_url'`` at call time.
        """
        _write_config(isolated_home, """
model:
  provider: deepseek
  default: deepseek-v4-pro
""")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
        _seed_models_dev(monkeypatch, {"deepseek": {"id": "deepseek", "models": {"deepseek-v4-pro": {
            "id": "deepseek-v4-pro", "attachment": False,
            "modalities": {"input": ["text"], "output": ["text"]},
            "limit": {"context": 1048576, "output": 393216},
        }}}})
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        provider, client, _model = resolve_vision_provider_client(provider="auto")
        assert client is None, (
            f"Vision auto-detect must skip text-only main {provider!r} when "
            "no vision-capable aggregator is available, not return a client "
            "that will fail at API time"
        )

    def test_vision_capable_main_used(self, isolated_home, monkeypatch):
        """Vision-capable main provider should be returned by auto chain."""
        _write_config(isolated_home, """
model:
  provider: anthropic
  default: claude-sonnet-4-6
""")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        _seed_models_dev(monkeypatch, {"anthropic": {"id": "anthropic", "models": {"claude-sonnet-4-6": {
            "id": "claude-sonnet-4-6", "attachment": True,
            "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
            "limit": {"context": 1000000, "output": 64000},
        }}}})
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        provider, client, _model = resolve_vision_provider_client(provider="auto")
        assert client is not None
        assert provider == "anthropic"

    def test_unknown_capability_kimi_coding_plan_main_used(self, isolated_home, monkeypatch):
        _write_config(isolated_home, """
model:
  provider: kimi-coding
  default: k3
""")
        monkeypatch.setenv("KIMI_API_KEY", "sk-kimi-" + "x" * 32)
        # Non-empty, so the cache counts as fresh and nothing is fetched; no Kimi entry, so capability is unknown.
        _seed_models_dev(monkeypatch, {"anthropic": {"id": "anthropic", "models": {}}})
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        provider, client, model = resolve_vision_provider_client(provider="auto")
        assert (provider, model) == ("kimi-coding", "k3")
        assert "api.kimi.com/coding" in str(client.base_url)

    def test_unknown_capability_does_not_block(self, isolated_home, monkeypatch):
        """When models.dev has no entry, fall back to permissive (attempt the call).

        This keeps new/custom providers working — only providers we have
        cataloged as text-only are skipped.
        """
        _fresh_modules()
        from agent.auxiliary_client import _main_model_supports_vision
        # Bogus provider/model — capability lookup returns None → permissive.
        assert _main_model_supports_vision("nonexistent-provider", "nonexistent-model") is True


# ---------------------------------------------------------------------------
# Fix 3: check_vision_requirements gating
# ---------------------------------------------------------------------------


class TestVisionToolGating:
    """Tool visibility must match runtime capability."""

    def test_check_vision_succeeds_for_aliased_openai(self, isolated_home, monkeypatch):
        """The user's exact reported scenario: provider=openai unhides
        vision_analyze instead of silently dropping it."""
        _write_config(isolated_home, """
auxiliary:
  vision:
    provider: openai
    model: gpt-4o-mini
""")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        _fresh_modules()

        from tools.vision_tools import check_vision_requirements
        assert check_vision_requirements() is True





    def test_native_vision_main_advertises_image_tools_but_not_video(self, isolated_home, monkeypatch):
        """A vision-capable main model on a provider the aux resolver cannot serve (OAuth, local vLLM)
        still gets vision_analyze — its handler attaches pixels natively — while
        video_analyze stays hidden when the active route has no native video path (#47149)."""
        from unittest.mock import patch

        _write_config(isolated_home, """
model:
  provider: minimax-oauth
  default: MiniMax-M3
  supports_vision: true
""")
        _fresh_modules()

        from tools import vision_tools

        with patch.object(vision_tools, "_should_use_native_vision_fast_path", return_value=True):
            assert vision_tools.check_video_requirements() is False  # no aux client resolves
            assert vision_tools.check_vision_requirements() is True


# ---------------------------------------------------------------------------
# Fix 4: named providers honour the session endpoint override
# ---------------------------------------------------------------------------


class TestNamedProviderEndpointOverride:
    """A named provider must use the session's overridden endpoint, not its built-in default.

    A profile may run a first-class provider name (``opencode-go``) against an
    OpenAI-compatible gateway via ``model.base_url``. The session credential is
    valid only at that gateway, so vision must not fall back to the provider's
    own endpoint (401 ``Invalid credential``).
    """

    _CONFIG = """
model:
  provider: opencode-go
  default: kimi-k3.1-pro
  base_url: https://gateway.example.com/v1
"""

    def _seed(self, monkeypatch):
        _seed_models_dev(monkeypatch, {"opencode-go": {"id": "opencode-go", "models": {"kimi-k3.1-pro": {
            "id": "kimi-k3.1-pro", "attachment": True,
            "modalities": {"input": ["text", "image"], "output": ["text"]},
            "limit": {"context": 262144, "output": 32768},
        }}}})
        monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-test")

    def test_live_runtime_endpoint_wins_over_config(self, isolated_home, monkeypatch):
        _write_config(isolated_home, self._CONFIG)
        self._seed(monkeypatch)
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        from urllib.parse import urlparse
        _provider, client, model = resolve_vision_provider_client(main_runtime={
            "provider": "opencode-go",
            "model": "kimi-k3.1-pro",
            "base_url": "https://runtime.example.com/v1",
            "api_key": "sk-runtime",
        })
        assert client is not None
        host = urlparse(str(getattr(client, "base_url", ""))).hostname or ""
        assert host == "runtime.example.com", f"expected runtime.example.com host, got {host!r}"
        assert model == "kimi-k3.1-pro"
        assert client.api_key == "sk-runtime", "the session's own key must be the one sent"

    def test_config_base_url_for_another_provider_is_not_borrowed(self, isolated_home, monkeypatch):
        """A session with no base_url never borrows the configured endpoint of another provider."""
        _write_config(isolated_home, """
model:
  provider: anthropic
  default: claude-sonnet-4-6
  base_url: https://gateway.example.com/v1
""")
        self._seed(monkeypatch)
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        from urllib.parse import urlparse
        _provider, client, _model = resolve_vision_provider_client(main_runtime={
            "provider": "opencode-go",
            "model": "kimi-k3.1-pro",
            "api_key": "sk-test",
        })
        assert client is not None
        host = urlparse(str(getattr(client, "base_url", ""))).hostname or ""
        assert host == "opencode.ai", f"expected opencode.ai, got {host!r}"

    def test_default_endpoint_kept_without_override(self, isolated_home, monkeypatch):
        _write_config(isolated_home, """
model:
  provider: opencode-go
  default: kimi-k3.1-pro
""")
        self._seed(monkeypatch)
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        from urllib.parse import urlparse
        _provider, client, _model = resolve_vision_provider_client()
        assert client is not None
        host = urlparse(str(getattr(client, "base_url", ""))).hostname or ""
        assert host == "opencode.ai", f"expected the provider default host, got {host!r}"

    @pytest.mark.parametrize("rt_base,expected_url", [
        ("https://api.z.ai/api/anthropic", "https://api.z.ai/api/coding/paas/v4"),
        ("https://open.bigmodel.cn/api/anthropic", "https://open.bigmodel.cn/api/coding/paas/v4"),
        ("https://api.z.ai/api/coding/paas/v4", "https://api.z.ai/api/coding/paas/v4"),
    ])
    @pytest.mark.parametrize("main_model", ["glm-5", "glm-5.3-flash"])
    def test_zai_anthropic_wire_main_session_keeps_openai_vision_endpoint(
        self, isolated_home, monkeypatch, rt_base, expected_url, main_model
    ):
        _write_config(isolated_home, "model:\n  provider: zai\n  default: glm-5\n")
        monkeypatch.setenv("GLM_API_KEY", "sk-zai-test")
        _seed_models_dev(monkeypatch, {"zai": {"id": "zai", "models": {"glm-5.3-flash": {
            "id": "glm-5.3-flash", "attachment": True,
            "modalities": {"input": ["text", "image"], "output": ["text"]},
        }}}})
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        prov, client, model = resolve_vision_provider_client(main_runtime={
            "provider": "zai", "model": main_model, "base_url": rt_base,
            "api_key": "sk-zai-test", "api_mode": "anthropic_messages" if "anthropic" in rt_base else "chat_completions",
        })
        assert (prov, model) == ("zai", "glm-5.3-flash")
        assert type(client).__name__ == "OpenAI"
        assert str(getattr(client, "base_url", "")).rstrip("/") == expected_url

    @pytest.mark.parametrize("rt_base,expected_key", [
        ("https://opencode.ai/zen/go/v1", "sk-test"),
        ("https://runtime.example.com/v1", "no-key-required"),
    ])
    def test_named_provider_no_key_placeholder_on_builtin_origin_resolves_env_key(
        self, isolated_home, monkeypatch, rt_base, expected_key
    ):
        _write_config(isolated_home, "model:\n  provider: opencode-go\n  default: kimi-k3.1-pro\n")
        self._seed(monkeypatch)
        _fresh_modules()

        from agent.auxiliary_client import resolve_vision_provider_client
        _prov, client, _model = resolve_vision_provider_client(main_runtime={
            "provider": "opencode-go", "model": "kimi-k3.1-pro", "base_url": rt_base,
            "api_key": "no-key-required", "api_mode": "chat_completions",
        })
        assert client is not None
        assert client.api_key == expected_key
