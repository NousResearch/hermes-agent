"""Shared reasoning-effort vocabulary parity on the auxiliary Responses adapter.

``agent/transports/codex.py`` resolves a Responses request's allowed effort set
through ``_supported_efforts_for_request`` (xAI Grok ceilings, per-model
``reasoning_efforts`` declarations from #164122, provider-profile vocabularies
such as ``CustomProfile`` #114249 and Ramp Router's catalog, else OpenAI's
codex ladder). ``_CodexCompletionsAdapter`` in ``agent/auxiliary_client.py``
(via ``_responses_fields_from_extra_body`` in ``agent/transports/codex.py``)
must share that exact resolution, and ``CodexAuxiliaryClient`` /
``AsyncCodexAuxiliaryClient`` must propagate ``_hermes_aux_effective_provider``
onto the wrapped ``_real_client`` that the adapter reads.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.auxiliary_client import (
    AsyncCodexAuxiliaryClient,
    CodexAuxiliaryClient,
    _CodexCompletionsAdapter,
    _tag_effective_provider,
    resolve_provider_client,
)
from agent.transports import get_transport
import agent.transports.codex  # registers codex_responses transport


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model:\n  default: test-model\n")
    return home


def _write_config(home, text: str) -> None:
    (home / "config.yaml").write_text(text)


def _aux_responses_kwargs(client, model: str, reasoning_cfg: dict) -> dict:
    adapter = (
        client.chat.completions._sync
        if isinstance(client, AsyncCodexAuxiliaryClient)
        else client.chat.completions
    )
    resp_kwargs, _, _ = adapter._build_responses_kwargs({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"reasoning": reasoning_cfg},
    })
    return resp_kwargs


class TestCustomProviderAuxiliaryResponsesVocabulary:
    @pytest.mark.parametrize("provider_arg", ["commandcode-responses", "custom:commandcode-responses"])
    @pytest.mark.parametrize("async_mode", [False, True])
    def test_named_custom_codex_responses_preserves_max_effort(
        self, _isolate_home, provider_arg, async_mode,
    ):
        """CustomProfile declares OPENAI_COMPAT_WIRE_EFFORTS (#114249): auxiliary
        Responses calls must preserve ``max`` just like the main transport."""
        _write_config(
            _isolate_home,
            "providers:\n"
            "  commandcode-responses:\n"
            "    base_url: https://api.commandcode.ai/provider/v1\n"
            "    api_key: test-key\n"
            "    api_mode: codex_responses\n",
        )
        client, model = resolve_provider_client(
            provider_arg,
            model="meta/muse-ember-1.1",
            async_mode=async_mode,
            api_mode="codex_responses",
        )
        assert isinstance(client, AsyncCodexAuxiliaryClient if async_mode else CodexAuxiliaryClient)
        assert getattr(client, "_hermes_aux_effective_provider", "") == "commandcode-responses"
        assert getattr(client._real_client, "_hermes_aux_effective_provider", "") == "commandcode-responses"

        resp_kwargs = _aux_responses_kwargs(client, model, {"enabled": True, "effort": "max"})
        assert resp_kwargs["reasoning"] == {"effort": "max", "summary": "auto"}

    @pytest.mark.parametrize("async_mode", [False, True])
    def test_auto_routed_custom_codex_responses_propagates_provider_and_preserves_max(
        self, _isolate_home, async_mode,
    ):
        """Auto-routed aux calls inheriting a custom codex_responses main runtime
        must propagate ``_hermes_aux_effective_provider`` onto ``_real_client``."""
        _write_config(
            _isolate_home,
            "model:\n"
            "  default: meta/muse-ember-1.1\n"
            "  provider: commandcode-responses\n"
            "  base_url: https://api.commandcode.ai/provider/v1\n"
            "providers:\n"
            "  commandcode-responses:\n"
            "    base_url: https://api.commandcode.ai/provider/v1\n"
            "    api_key: test-key\n"
            "    api_mode: codex_responses\n",
        )
        client, model = resolve_provider_client(
            "auto",
            async_mode=async_mode,
            main_runtime={
                "provider": "custom:commandcode-responses",
                "model": "meta/muse-ember-1.1",
                "base_url": "https://api.commandcode.ai/provider/v1",
                "api_key": "test-key",
                "api_mode": "codex_responses",
            },
            task="compression",
        )
        assert isinstance(client, AsyncCodexAuxiliaryClient if async_mode else CodexAuxiliaryClient)
        assert getattr(client, "_hermes_aux_effective_provider", "") == "custom:commandcode-responses"
        assert getattr(client._real_client, "_hermes_aux_effective_provider", "") == "custom:commandcode-responses"

        resp_kwargs = _aux_responses_kwargs(client, model, {"enabled": True, "effort": "max"})
        assert resp_kwargs["reasoning"] == {"effort": "max", "summary": "auto"}

    def test_user_declared_reasoning_efforts_clamps_unsupported_level(self, _isolate_home):
        """Per-model ``reasoning_efforts`` (#164122) must clamp unsupported levels
        (e.g. ``medium`` → ``low`` for ``[low, high]``) on auxiliary Responses calls."""
        _write_config(
            _isolate_home,
            "providers:\n"
            "  local-resp:\n"
            "    base_url: http://127.0.0.1:8081/v1\n"
            "    api_key: test-key\n"
            "    api_mode: codex_responses\n"
            "    models:\n"
            "      Qwen4-35B-A3B:\n"
            "        reasoning_efforts: [low, high]\n",
        )
        client, model = resolve_provider_client(
            "local-resp", model="Qwen4-35B-A3B", api_mode="codex_responses",
        )
        resp_kwargs = _aux_responses_kwargs(client, model, {"enabled": True, "effort": "medium"})
        main_kwargs = get_transport("codex_responses").build_kwargs(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            provider="local-resp",
            base_url=str(client.base_url),
            reasoning_config={"enabled": True, "effort": "medium"},
        )
        assert resp_kwargs["reasoning"]["effort"] == "low"
        assert resp_kwargs["reasoning"]["effort"] == main_kwargs["reasoning"]["effort"]

    def test_custom_provider_at_openai_origin_keeps_openai_ladder(self):
        """A custom profile pointed at api.openai.com must still follow OpenAI's
        official per-model ladder (never send ``max`` to gpt-5.5 or any reasoning to gpt-4o-mini)."""
        adapter = _CodexCompletionsAdapter(
            SimpleNamespace(
                base_url="https://api.openai.com/v1",
                _hermes_aux_effective_provider="custom:openai-mirror",
            ),
            "gpt-5.5",
        )
        kw_55, _, _ = adapter._build_responses_kwargs({
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "max"}},
        })
        assert kw_55["reasoning"] == {"effort": "xhigh", "summary": "auto"}

        kw_4o, _, _ = adapter._build_responses_kwargs({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "medium"}},
        })
        assert "reasoning" not in kw_4o


class TestProviderCatalogAuxiliaryResponsesVocabulary:
    @pytest.fixture
    def seeded_router(self, monkeypatch):
        from providers import get_provider_profile

        profile = get_provider_profile("router")
        assert profile is not None
        mod = sys.modules[type(profile).__module__]
        monkeypatch.setattr(mod, "_efforts_cache", {
            "grok-4.6": ["minimal", "low", "medium", "high", "xhigh"],
            "gpt-4.1-mini": [],
            "accounts/fireworks/models/kimi-k3": [
                "minimal", "low", "medium", "high", "xhigh", "max",
            ],
        })
        monkeypatch.setattr(mod, "_disk_checked", True)
        return profile

    def test_router_non_reasoning_model_omits_reasoning_field(self, seeded_router):
        """Catalog ``()`` verdict must strip ``reasoning`` & ``include`` on aux too."""
        adapter = _CodexCompletionsAdapter(
            SimpleNamespace(
                base_url="https://api.router.com/v1",
                _hermes_aux_effective_provider="router",
            ),
            "gpt-4.1-mini",
        )
        kw, _, _ = adapter._build_responses_kwargs({
            "model": "gpt-4.1-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "medium"}},
        })
        assert "reasoning" not in kw
        assert "include" not in kw

    def test_router_catalog_max_and_clamped_efforts_match_main_transport(self, seeded_router):
        for model, requested, expected in (
            ("accounts/fireworks/models/kimi-k3", "max", "max"),
            ("grok-4.6", "max", "xhigh"),
        ):
            adapter = _CodexCompletionsAdapter(
                SimpleNamespace(
                    base_url="https://api.router.com/v1",
                    _hermes_aux_effective_provider="router",
                ),
                model,
            )
            kw, _, _ = adapter._build_responses_kwargs({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"reasoning": {"enabled": True, "effort": requested}},
            })
            assert kw["reasoning"] == {"effort": expected, "summary": "auto"}, model

    def test_host_inferred_router_catalog_applies_to_custom_proxy(self, seeded_router):
        adapter = _CodexCompletionsAdapter(
            SimpleNamespace(
                base_url="https://api.router.com/v1",
                _hermes_aux_effective_provider="custom:my-proxy",
            ),
            "grok-4.6",
        )
        kw, _, _ = adapter._build_responses_kwargs({
            "model": "grok-4.6",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "max"}},
        })
        assert kw["reasoning"]["effort"] == "xhigh"


class TestXaiAuxiliaryResponsesVocabulary:
    @pytest.mark.parametrize(
        ("model", "requested", "expected"),
        [
            ("grok-4.5", "xhigh", "high"),
            ("grok-4.5", "max", "high"),
            ("grok-4.6", "xhigh", "xhigh"),
            ("grok-4.6", "max", "xhigh"),
        ],
    )
    def test_xai_grok_clamps_to_model_ceiling_without_summary(self, model, requested, expected):
        """Parity with main transport (#87279): older Grok tops out at ``high``,
        Grok 4.6 at ``xhigh``, and xAI takes ``{"effort": ...}`` without ``summary``."""
        adapter = _CodexCompletionsAdapter(
            SimpleNamespace(
                base_url="https://api.x.ai/v1",
                _hermes_aux_effective_provider="xai",
            ),
            model,
        )
        kw, _, _ = adapter._build_responses_kwargs({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": requested}},
        })
        assert kw["reasoning"] == {"effort": expected}
        assert kw["include"] == ["reasoning.encrypted_content"]

    def test_xai_non_effort_grok_omits_reasoning(self):
        adapter = _CodexCompletionsAdapter(
            SimpleNamespace(
                base_url="https://api.x.ai/v1",
                _hermes_aux_effective_provider="xai",
            ),
            "grok-2",
        )
        kw, _, _ = adapter._build_responses_kwargs({
            "model": "grok-2",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "high"}},
        })
        assert "reasoning" not in kw


class TestEffectiveProviderTaggingSafety:
    def test_tag_effective_provider_preserves_existing_when_overwrite_false_and_skips_auto(self):
        inner = SimpleNamespace(api_key="k", base_url="https://example.test/v1")
        wrapped = CodexAuxiliaryClient(inner, "m")
        _tag_effective_provider(wrapped, "actual", overwrite=True)
        _tag_effective_provider(wrapped, "custom", overwrite=False)
        assert wrapped._hermes_aux_effective_provider == "actual"
        assert inner._hermes_aux_effective_provider == "actual"

        inner2 = SimpleNamespace(api_key="k", base_url="https://example.test/v1")
        wrapped2 = CodexAuxiliaryClient(inner2, "m")
        _tag_effective_provider(wrapped2, "auto", overwrite=True)
        assert not hasattr(wrapped2, "_hermes_aux_effective_provider")
        assert not hasattr(inner2, "_hermes_aux_effective_provider")

    def test_magicmock_client_falls_back_cleanly_without_mock_provider_leak(self):
        real_client = MagicMock()
        real_client.base_url = "https://api.openai.com/v1"
        adapter = _CodexCompletionsAdapter(real_client, "gpt-5.5")
        kw, _, _ = adapter._build_responses_kwargs({
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hi"}],
            "extra_body": {"reasoning": {"enabled": True, "effort": "max"}},
        })
        assert kw["reasoning"] == {"effort": "xhigh", "summary": "auto"}
