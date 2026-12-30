"""``prompt_caching.openai_key_scope``: which conversations share one body ``prompt_cache_key``."""

from types import SimpleNamespace

import pytest

from agent.auxiliary_client import _CodexCompletionsAdapter, set_runtime_main
from agent.transports import get_transport

OPENAI, GATEWAY = "https://api.openai.com/v1", "https://litellm.example.com/v1"


def _responses(sid, url, system, model="gpt-5.4", **route):
    return get_transport("codex_responses").build_kwargs(
        model=model, tools=[], session_id=sid, base_url=url, **route,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": "Hi"}])


def _chat(sid, url, system):
    return get_transport("chat_completions").build_kwargs(
        model="gpt-5.4", session_id=sid, base_url=url, supports_prompt_cache_key=True,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": "Hi"}])


def _auxiliary(sid, url, system):
    set_runtime_main("openai", "gpt-5.4", session_id=sid)
    return _CodexCompletionsAdapter(SimpleNamespace(base_url=url), "gpt-5.4")._build_responses_kwargs(
        {"messages": [{"role": "system", "content": system}, {"role": "user", "content": "Hi"}]})[0]


@pytest.fixture
def set_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return lambda value: (tmp_path / "config.yaml").write_text(
        f"prompt_caching:\n  openai_key_scope: {value}\n", encoding="utf-8")


@pytest.mark.parametrize("build", [_responses, _chat, _auxiliary])
@pytest.mark.parametrize("url", [OPENAI, GATEWAY])
def test_install_scope_shares_one_key_between_sessions(set_scope, build, url):
    def key(sid, system="You are Hermes."):
        return build(sid, url, system)["prompt_cache_key"]

    assert key("alice") != key("bob")  # default: one key per conversation (#78941)
    set_scope("install")
    assert key("alice") == key("bob") != key("bob", "Another prompt.")


def test_install_scope_leaves_conversation_keyed_caches_alone(set_scope):
    """Codex matches inside the session id and xAI keeps one slot per key: a shared key only evicts there."""
    set_scope("install")
    codex = dict(url="https://chatgpt.com/backend-api/codex", is_codex_backend=True, provider="openai-codex")
    grok = dict(url="https://api.x.ai/v1", model="grok-4.6", is_xai_responses=True, provider="xai")
    for route in (codex, grok):
        a, b = (_responses(sid, system="You are Hermes.", **route) for sid in ("alice", "bob"))
        assert a["extra_headers"] != b["extra_headers"]
        assert (a.get("extra_body") or a)["prompt_cache_key"] != (b.get("extra_body") or b)["prompt_cache_key"]
