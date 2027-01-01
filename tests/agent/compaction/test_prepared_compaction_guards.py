"""A background summary must not hold up a reply on a local single-GPU server.

It is skipped only mid-turn (origin ``tool-batch``) and only when the chat and its summaries both run locally.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes import prepared as pc
from agent.compaction.modes.prepared import PreparedCompaction
from agent.model_metadata import estimate_messages_tokens_rough
from hermes_constants import get_hermes_home


def _prose_messages(n_turns: int = 20, chars: int = 6_000) -> list[dict]:
    msgs: list[dict] = []
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"User {i}: " + (f"spec {i} " * (chars // 8))[:chars]})
        msgs.append({"role": "assistant", "content": f"Assistant {i}: " + (f"plan {i} " * (chars // 8))[:chars]})
    return msgs


class _StubCompressor(ContextCompressor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[int] = []

    def _generate_summary(
        self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False,
    ):
        self.calls.append(len(turns_to_summarize))
        return self._with_summary_prefix(f"Summary #{len(self.calls)}")


def _make_compressor(msgs: list[dict]) -> _StubCompressor:
    raw = estimate_messages_tokens_rough(msgs)
    threshold = int(raw / 0.94)
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=threshold * 2):
        cc = _StubCompressor(model="test/model", threshold_percent=0.50, quiet_mode=True)
        cc.context_length = threshold * 2
    cc.threshold_tokens = threshold
    cc.last_prompt_tokens = raw
    cc._session_id = "sess-guard"
    cc.prepared_compaction = PreparedCompaction()
    return cc


def _make_agent(
    cc: ContextCompressor,
    *,
    provider: str = "nous",
    requested_provider: str = "",
    base_url: str = "https://api.example/v1",
) -> SimpleNamespace:
    return SimpleNamespace(
        context_compressor=cc,
        compression_enabled=True,
        compression_checkpoint_required=False,
        api_mode="chat_completions",
        provider=provider,
        requested_provider=requested_provider,
        base_url=base_url,
        platform=None,
        _delegate_depth=0,
        _persist_disabled=False,
        _native_compaction_rejected=False,
    )


LOCAL = "http://127.0.0.1:1234/v1"
REMOTE = "https://gpu.example.com/v1"


def _prepares(*, provider="custom", requested="", base_url=LOCAL, aux=None, origin="tool-batch") -> bool:
    """Whether a pass starts, with ``auxiliary.compression`` read from a real config.yaml (JSON is YAML)."""
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "auxiliary": {"compression": aux or {}},
        "providers": {
            "local-summary": {"base_url": LOCAL, "default_model": "m"},
            "hosted-summary": {"base_url": REMOTE, "default_model": "m"},
        },
    }), encoding="utf-8")
    msgs = _prose_messages()
    cc = _make_compressor(msgs)
    agent = _make_agent(cc, provider=provider, requested_provider=requested, base_url=base_url)
    thread = pc.maybe_prepare(agent, msgs, origin=origin)
    if thread is not None:
        thread.join(5.0)
    assert len(cc.calls) == (thread is not None)
    return thread is not None


@pytest.mark.parametrize(("provider", "requested", "base_url", "prepares"), [
    # Names decide on any local port.
    *((name, "", "http://10.0.0.5:5555/v1", False)
      for name in ("ollama", "ollama-launch", "lmstudio", "lm-studio", "lm_studio", "llamacpp", "llama.cpp", "llama-cpp")),
    ("custom", "ollama", "http://10.0.0.5:11435/v1", False),
    ("custom", "llamacpp", "http://127.0.0.1:57676/v1", False),
    # Default ports.
    *(("custom", "", f"http://127.0.0.1:{port}/v1", False) for port in (11434, 1234, 8080, 9931, 18434)),
    ("custom", "", "http://192.168.1.25:11434/v1", False),
    # Hosted servers, local-looking or not, and a local API proxy.
    ("nous", "", "https://api.example/v1", True),
    ("custom", "", "https://gpu.example.com:8080/v1", True),
    ("custom", "", "https://gpu.example.com:11434/v1", True),
    ("custom", "ollama", "https://ollama.com/v1", True),
    ("custom", "", "http://127.0.0.1:4000/v1", True),
])
def test_mid_turn_summary_waits_only_for_a_local_chat_server(provider, requested, base_url, prepares):
    assert _prepares(provider=provider, requested=requested, base_url=base_url) is prepares


@pytest.mark.parametrize(("base_url", "aux", "prepares"), [
    (LOCAL, {"provider": "local-summary"}, False),
    (LOCAL, {"provider": "custom:local-summary"}, False),
    (LOCAL, {"provider": "custom"}, False),
    (LOCAL, {"provider": "ollama"}, False),
    (LOCAL, {"provider": "openrouter"}, True),
    (LOCAL, {"provider": "hosted-summary"}, True),
    (LOCAL, {"base_url": REMOTE, "api_key": "k"}, True),
    (LOCAL, {"base_url": REMOTE}, False),  # no key: the URL is ignored and summaries follow the chat
    (REMOTE, {"base_url": LOCAL, "api_key": "k"}, True),  # hosted chat, local summaries: nothing to compete for
])
def test_mid_turn_summary_follows_the_configured_summary_server(base_url, aux, prepares):
    assert _prepares(base_url=base_url, aux=aux) is prepares


def test_managed_llamacpp_on_any_port_waits():
    with patch("hermes_cli.local_runtime.capabilities.is_managed_provider", return_value=True):
        assert not _prepares(base_url="http://127.0.0.1:57676/v1")


def test_turn_end_still_prepares_on_a_local_server():
    assert _prepares(origin="turn-end")
