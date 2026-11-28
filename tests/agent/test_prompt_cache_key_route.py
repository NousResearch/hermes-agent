"""``prompt_cache_key`` on a route whose endpoint documents it (Venice).

Venice documents ``prompt_cache_key`` for every model as a cache-routing hint: it keeps requests that
share a key on one provider and hands the key to providers that route by it. Most OpenAI-compatible
endpoints reject an unknown top-level field with a 400 instead of ignoring it, so the field is opt-in
per route (``prompt_caching.prompt_cache_key_routes``) and absent everywhere else.
"""

from __future__ import annotations

import re
from unittest.mock import patch

from agent.chat_completion_helpers import build_api_kwargs
from run_agent import AIAgent

_MSGS = [{"role": "system", "content": "Stable platform prompt. " * 400},
         {"role": "user", "content": "hello"}]
_BASE = "https://api.venice.ai/api/v1"
_KEY_SHAPE = re.compile(r"^pck_[0-9a-f]{24}$")


def _agent(session_id="sess-A"):
    return AIAgent(
        api_key="test-key", base_url=_BASE, model="deepseek-v4-1-flash-1017-uncensored",
        provider="venice", api_mode="chat_completions", quiet_mode=True,
        skip_context_files=True, skip_memory=True, session_id=session_id,
    )


def _configured(routes):
    return patch("hermes_cli.config.load_config_readonly",
                 return_value={"prompt_caching": {"prompt_cache_key_routes": routes}})


def test_a_declared_route_sends_a_content_addressed_key_per_conversation():
    with _configured({"venice": True}):
        first = build_api_kwargs(_agent("sess-A"), _MSGS)["prompt_cache_key"]
        again = build_api_kwargs(_agent("sess-A"), _MSGS)["prompt_cache_key"]
        other = build_api_kwargs(_agent("sess-B"), _MSGS)["prompt_cache_key"]
    assert _KEY_SHAPE.match(first), first
    assert first == again  # one conversation keeps one routing bucket
    assert first != other  # unrelated conversations do not concentrate on one bucket
    assert len(first) <= 64


def test_an_undeclared_route_sends_no_key():
    """The default: a strict OpenAI-compatible endpoint never sees the field."""
    for routes in ({}, {"venice": "yes"}, {"other": True}):
        with _configured(routes):
            assert "prompt_cache_key" not in build_api_kwargs(_agent("sess-A"), _MSGS), routes


def test_the_key_is_absent_when_the_config_section_is_malformed():
    for section in (None, [], "venice", {"prompt_cache_key_routes": ["venice"]}):
        with patch("hermes_cli.config.load_config_readonly",
                   return_value={} if section is None else {"prompt_caching": section}):
            assert "prompt_cache_key" not in build_api_kwargs(_agent("sess-A"), _MSGS), section
