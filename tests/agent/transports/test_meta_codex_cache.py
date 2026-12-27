"""Tests for Meta api.meta.ai prompt_cache_retention and transport plumbing."""


import pytest

from agent.transports import get_transport
from agent.transports.codex import _default_prompt_cache_retention_for_request


@pytest.fixture
def transport():
    import agent.transports.codex
    return get_transport("codex_responses")


class TestMetaRetention:

    def test_meta_retention_also_for_generic_model_name(self, transport):
        for model in ["muse-spark", "meta/muse-spark-1.2-2026-04-01", "gpt-5.4", ""]:
            kw = transport.build_kwargs(
                model=model,
                messages=[{"role": "user", "content": "Hi"}],
                tools=[],
                base_url="https://api.meta.ai/v1",
                session_id="sid",
            )
            assert kw.get("prompt_cache_retention") == "24h", f"model={model!r}"

    def test_meta_retention_helper_direct(self):
        assert _default_prompt_cache_retention_for_request("muse-spark-1.2", "https://api.meta.ai/v1") == "24h"
        assert _default_prompt_cache_retention_for_request("muse-spark-1.2", "https://API.META.AI/v1") == "24h"
        assert _default_prompt_cache_retention_for_request("muse-spark-1.2", "https://api.meta.ai:443/v1") == "24h"

    def test_meta_retention_override_wins(self, transport):
        kw = transport.build_kwargs(
            model="muse-spark-1.2",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            base_url="https://api.meta.ai/v1",
            session_id="sid",
            request_overrides={"prompt_cache_retention": "in_memory"},
        )
        assert kw.get("prompt_cache_retention") == "in_memory"
