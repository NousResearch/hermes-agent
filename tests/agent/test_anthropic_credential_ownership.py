"""The key a native Anthropic session sends stays owned by its source through refreshes.

Review findings on the live-refresh change: an explicit launch key was replaced by
``ANTHROPIC_API_KEY`` in the first request-local client; a pool swap moved the agent but left
compression on the revoked token; an empty prepared pool key was installed; one 401 spent the same
Claude Code grant twice. Real ``AIAgent`` and real recovery seams; the refresh POST is a stand-in.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import pytest

from run_agent import AIAgent

MODEL = "claude-opus-5-5"
BASE_URL = "https://api.anthropic.com"
EXPLICIT = "sk-ant-api03-explicit-launch-key-AAAA"
ENV_KEY = "sk-ant-api03-ambient-env-key-BBBB"
OLD, NEW = "sk-ant-oat01-revoked-CCCC", "sk-ant-oat01-current-DDDD"
CC_ACCESS, CC_REFRESH = "sk-ant-oat01-claude-code-EEEE", "sk-ant-ort01-claude-code-EEEE"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "config.yaml").write_text(f"model:\n  default: {MODEL}\n  provider: anthropic\n")
    return tmp_path


def _agent(api_key: str) -> AIAgent:
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        return AIAgent(model=MODEL, provider="anthropic", base_url=BASE_URL, api_key=api_key,
                       api_mode="anthropic_messages", credential_pool=None,
                       quiet_mode=True, skip_context_files=True, skip_memory=True)


def _expired_401() -> anthropic.AuthenticationError:
    body = {"type": "error", "error": {"type": "authentication_error", "message": "OAuth access token has expired."}}
    response = httpx.Response(401, request=httpx.Request("POST", f"{BASE_URL}/v1/messages"), json=body)
    return anthropic.AuthenticationError(f"Error code: 401 - {body}", response=response, body=body)


def _recover_401(agent) -> bool:
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import recover_after_classification
    from agent.turn_retry_state import TurnRetryState
    error = _expired_401()
    classified = classify_api_error(error, provider="anthropic", model=MODEL)
    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        retry_now, _ = recover_after_classification(
            agent, error, classified, TurnRetryState(), status_code=401, error_context={}, messages=[], api_messages=[])
    return retry_now


def test_first_request_client_sends_the_explicit_launch_key(home, monkeypatch):
    """``--api-key`` / a session credential ref outranks ``ANTHROPIC_API_KEY`` on the very first request."""
    agent = _agent(EXPLICIT)
    agent._launch_api_key = EXPLICIT
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_KEY)
    built: list = []
    with patch("agent.anthropic_adapter.build_anthropic_client",
               side_effect=lambda token, *_a, **_k: built.append(token) or MagicMock()):
        agent._create_request_anthropic_client(reason="anthropic_stream_request")
    assert built == [EXPLICIT]
    assert agent.api_key == agent._anthropic_api_key == EXPLICIT


def test_ambient_key_still_follows_the_resolver_without_a_launch_key(home, monkeypatch):
    """Control: a session that never bound an explicit key keeps adopting the resolver's answer."""
    agent = _agent(EXPLICIT)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_KEY)
    with patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        agent._create_request_anthropic_client(reason="anthropic_stream_request")
    assert agent._anthropic_api_key == ENV_KEY


def test_pool_swap_moves_the_compression_route_off_the_revoked_token(home):
    """A reactive pool refresh swaps the agent; the summary call must carry the new token too."""
    agent = _agent(OLD)
    assert agent.context_compressor.api_key == OLD
    entry = SimpleNamespace(id="seat", runtime_api_key=NEW, runtime_base_url=BASE_URL)
    with patch.object(AIAgent, "_build_direct_anthropic_client", return_value=MagicMock()):
        assert agent._swap_credential(entry) is True
    assert agent.api_key == NEW
    assert agent.context_compressor.api_key == NEW

    sent: list = []

    def _call_llm(**kwargs):
        sent.append(kwargs["main_runtime"]["api_key"])
        raise RuntimeError("stop after dispatch")

    with patch("agent.compaction.context_compressor.call_llm", side_effect=_call_llm), pytest.raises(RuntimeError):
        agent.context_compressor._call_summary_llm([{"role": "system", "content": "s"},
                                                    {"role": "user", "content": "u"}], time.monotonic())
    assert sent == [NEW]


@pytest.mark.parametrize("prepared", ["", "   "])
def test_swap_refuses_an_empty_prepared_pool_key(home, prepared):
    """A profile whose exchange yields no key must not install an empty bearer; the agent is untouched."""
    agent = _agent(OLD)
    entry = SimpleNamespace(id="seat", runtime_api_key="raw-row-secret", runtime_base_url=BASE_URL)
    profile = SimpleNamespace(prepare_pool_entry=lambda _entry, _key: prepared)
    with (
        patch("providers.get_provider_profile", return_value=profile),
        patch.object(AIAgent, "_build_direct_anthropic_client", return_value=MagicMock()) as build,
    ):
        assert agent._swap_credential(entry) is False
    build.assert_not_called()
    assert agent.api_key == agent._anthropic_api_key == OLD


def test_swap_refuses_a_row_with_no_secret(home):
    agent = _agent(OLD)
    entry = SimpleNamespace(id="seat", runtime_api_key="", access_token="", runtime_base_url=BASE_URL)
    with patch.object(AIAgent, "_build_direct_anthropic_client", return_value=MagicMock()):
        assert agent._swap_credential(entry) is False
    assert agent.api_key == OLD


def _write_claude_code(home, *, expires_at_ms: int) -> None:
    path = home / "claude" / ".credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": CC_ACCESS, "refreshToken": CC_REFRESH, "expiresAt": expires_at_ms}}))


@pytest.mark.parametrize("expired", [True, False], ids=["clock-expired", "server-revoked"])
def test_one_401_spends_the_claude_code_grant_at_most_once(home, monkeypatch, expired):
    """Whichever step tries the refresh, one 401 makes at most one refresh POST for the same grant."""
    from agent import anthropic_credentials as AA
    agent = _agent(CC_ACCESS)  # built first: its tool probes are not part of the 401
    now = int(time.time() * 1000)
    _write_claude_code(home, expires_at_ms=now - 60_000 if expired else now + 3600_000)
    posts: list = []

    def _refresh(refresh_token, **_kwargs):
        posts.append(refresh_token)
        raise ConnectionError("token endpoint unreachable")  # transient: the grant is not marked dead

    monkeypatch.setattr(AA, "refresh_anthropic_oauth_pure", _refresh)
    assert _recover_401(agent) is False
    assert posts == [CC_REFRESH]
