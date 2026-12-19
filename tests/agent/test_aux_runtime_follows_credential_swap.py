"""Same-turn auxiliary calls follow a credential-pool swap of the main agent.

The turn publishes the main runtime (``set_runtime_main``) once, at turn start, and ``auto``
auxiliary calls (smart approval, goal judge, plugin ``ctx.llm``) pin that runtime's key. When a
401 mid-turn makes the main loop refresh its pooled Anthropic OAuth login, the refresh revokes the
old access token and ``_swap_credential`` moves the agent to the new one. The published runtime
kept the old token, so for the rest of the turn every approval call sent a revoked token, matched
no pool entry, retried with the same pinned token and escalated to a human.

Real ``AIAgent``, real ``recover_auth_failure`` and the real auxiliary ladder, against a temp auth
store. The provider is a fake that answers the revoked token with Anthropic's real 401.
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import pytest

OLD, NEW, SPARE = "sk-ant-oat01-revoked-AAAA", "sk-ant-oat01-current-BBBB", "sk-ant-oat01-spare-CCCC"
OTHER = "sk-ant-oat01-other-route-DDDD"
MODEL = "claude-opus-5-5"
BASE_URL = "https://api.anthropic.com"


def _revoked_401() -> anthropic.AuthenticationError:
    body = {"type": "error", "error": {"type": "authentication_error", "message": "OAuth access token has been revoked."}}
    response = httpx.Response(401, request=httpx.Request("POST", f"{BASE_URL}/v1/messages"), json=body)
    return anthropic.AuthenticationError(f"Error code: 401 - {body}", response=response, body=body)


def _fake_sdk_client(token: str, sent: list) -> SimpleNamespace:
    """What ``build_anthropic_client`` returns, bound to one bearer: the revoked one gets the 401."""

    def create(**kwargs):
        sent.append(token)
        if token == OLD:
            raise _revoked_401()
        return anthropic.types.Message(
            id="msg_1", type="message", role="assistant", model=kwargs.get("model") or MODEL,
            content=[anthropic.types.TextBlock(type="text", text="APPROVE")], stop_reason="end_turn",
            stop_sequence=None, usage=anthropic.types.Usage(input_tokens=1, output_tokens=1))

    return SimpleNamespace(messages=SimpleNamespace(create=create), close=lambda: None)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    """The store after the main loop's refresh: the seat holds the new access token; a second seat is idle."""
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "fakehome"))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [
        {"id": seat, "label": seat, "auth_type": "api_key", "priority": priority, "source": "manual", "access_token": key}
        for priority, (seat, key) in enumerate([("seat", NEW), ("spare", SPARE)])
    ]}}))
    from agent.credential_pool import load_pool
    return load_pool("anthropic")


@pytest.fixture
def agent():
    from run_agent import AIAgent
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    a.api_mode, a.provider, a.model = "anthropic_messages", "anthropic", MODEL
    a.base_url = a._anthropic_base_url = BASE_URL
    a.api_key = a._anthropic_api_key = OLD
    a._anthropic_client = MagicMock()
    a._is_anthropic_oauth = True
    a._credential_pool_entry_id = "seat"
    return a


def test_approval_after_main_pool_refresh_sends_the_new_token(agent, pool, monkeypatch):
    """The field sequence: main 401 "expired", pool refresh, then a same-turn smart approval."""
    from agent import auxiliary_client as aux
    from agent.credential_auth_recovery import recover_auth_failure
    from agent.credential_pool import load_pool
    from agent.turn_context import _publish_runtime_main
    from run_agent import AIAgent

    sent: list = []
    aux.shutdown_cached_clients()
    monkeypatch.setattr(aux, "load_pool", load_pool)  # each aux lookup reads the store afresh, as in production
    monkeypatch.setattr("agent.anthropic_adapter.build_anthropic_client",
                        lambda token, base_url=None, **_kw: _fake_sdk_client(token, sent))
    refreshed = next(e for e in pool.entries() if e.id == "seat")
    try:
        _publish_runtime_main(agent)  # turn start: the runtime carries the token about to expire
        # Mid-turn 401 "expired": the main loop refreshes the seat (single use, revokes OLD) and swaps.
        with (
            patch.object(AIAgent, "_build_direct_anthropic_client", return_value=MagicMock()),
            patch.object(pool, "try_refresh_matching", return_value=refreshed),
            # Recovery asks the admission-aware variant first; this refresh is admitted.
            patch.object(pool, "try_refresh_matching_with_admission_status", return_value=(refreshed, None)),
        ):
            recovered, _ = recover_auth_failure(
                agent, pool, status_code=401, has_retried_429=False, error_context={},
                api_key_hint=OLD, credential_id="seat", rotate_and_swap=lambda *_a: False)
        assert recovered is True and agent.api_key == NEW

        # The same turn's smart-approval call (auxiliary task "approval" on auto -> main provider).
        response = aux.call_llm(task="approval", messages=[{"role": "user", "content": "rm -rf build/"}])
    finally:
        aux.clear_runtime_main()
        aux.shutdown_cached_clients()

    assert response.choices[0].message.content == "APPROVE"
    assert sent == [NEW]  # never the revoked generation


def test_swap_leaves_a_runtime_on_another_key_alone(agent):
    """Only a runtime that still carries the replaced key moves; one published with another key keeps it."""
    from agent import auxiliary_client as aux
    from run_agent import AIAgent

    entry = SimpleNamespace(id="seat", runtime_api_key=NEW, runtime_base_url=BASE_URL)
    try:
        aux.set_runtime_main("anthropic", MODEL, base_url=BASE_URL, api_key=OTHER)
        with patch.object(AIAgent, "_build_direct_anthropic_client", return_value=MagicMock()):
            assert agent._swap_credential(entry) is True
        assert aux._normalize_main_runtime(None)["api_key"] == OTHER
    finally:
        aux.clear_runtime_main()
