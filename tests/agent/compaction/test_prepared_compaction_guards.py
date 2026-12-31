"""Regression tests for local single-GPU prepared-compaction skip:
- local provider aliases on non-default ports (provider and requested_provider),
- managed llama.cpp runtime (is_managed_provider),
- local single-GPU loopback ports (:11434, :1234, :8080, :9931, :18434) and LAN :11434,
- remote positive controls (:8080, :1234, :9931) and loopback proxy (:4000),
- auxiliary.compression route override (remote aux runs; local aux skips).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes import prepared as pc
from agent.compaction.modes.prepared import PreparedCompaction
from agent.model_metadata import estimate_messages_tokens_rough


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


def test_local_single_gpu_aliases_ports_and_managed_runtime_skip_prepare():
    msgs = _prose_messages()
    # Non-default ports ensure provider/requested_provider alias matching is exercised directly (not via port).
    local_cases = [
        ("ollama", "", "http://10.0.0.5:11435/v1"),
        ("ollama-launch", "", "http://10.0.0.5:11435/v1"),
        ("lmstudio", "", "http://10.0.0.5:5555/v1"),
        ("lm-studio", "", "http://10.0.0.5:5555/v1"),
        ("lm_studio", "", "http://10.0.0.5:5555/v1"),
        ("llamacpp", "", "http://10.0.0.5:5555/v1"),
        ("llama.cpp", "", "http://10.0.0.5:5555/v1"),
        ("llama-cpp", "", "http://10.0.0.5:5555/v1"),
        # requested_provider carrying local aliases when resolved provider is "custom"
        ("custom", "ollama", "http://10.0.0.5:11435/v1"),
        ("custom", "lmstudio", "http://10.0.0.5:1234/v1"),
        ("custom", "llamacpp", "http://127.0.0.1:57676/v1"),
        # Loopback single-GPU default ports + LAN Ollama :11434
        ("custom", "", "http://127.0.0.1:11434/v1"),
        ("custom", "", "http://192.168.1.25:11434/v1"),
        ("custom", "", "http://localhost:1234/v1"),
        ("custom", "", "http://127.0.0.1:8080/v1"),
        ("custom", "", "http://127.0.0.1:9931/v1"),
        ("custom", "", "http://127.0.0.1:18434/v1"),
    ]
    with patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={}):
        for provider, req_provider, base_url in local_cases:
            cc = _make_compressor(msgs)
            agent = _make_agent(cc, provider=provider, requested_provider=req_provider, base_url=base_url)
            assert pc.maybe_prepare(agent, msgs, origin="turn-end") is None, (provider, req_provider, base_url)
            assert len(cc.calls) == 0

        # Managed llama.cpp server on an ephemeral port (provider="custom", empty requested_provider)
        cc_managed = _make_compressor(msgs)
        with patch("hermes_cli.local_runtime.capabilities.is_managed_provider", return_value=True):
            agent = _make_agent(cc_managed, provider="custom", base_url="http://127.0.0.1:57676/v1")
            assert pc.maybe_prepare(agent, msgs, origin="turn-end") is None
            assert len(cc_managed.calls) == 0


def test_remote_routes_loopback_proxy_and_remote_aux_still_prepare():
    msgs = _prose_messages()
    positive_cases = [
        ("nous", "", "https://api.example/v1"),
        # Remote servers on local-looking ports MUST NOT skip
        ("custom", "", "https://gpu.example.com:8080/v1"),
        ("custom", "", "https://gpu.example.com:1234/v1"),
        ("custom", "", "https://gpu.example.com:9931/v1"),
        # Loopback API proxy (LiteLLM / OpenShell on :4000) MUST NOT skip
        ("custom", "", "http://127.0.0.1:4000/v1"),
    ]
    with patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={}):
        for provider, req_provider, base_url in positive_cases:
            cc = _make_compressor(msgs)
            agent = _make_agent(cc, provider=provider, requested_provider=req_provider, base_url=base_url)
            t = pc.maybe_prepare(agent, msgs, origin="turn-end")
            assert t is not None, (provider, req_provider, base_url)
            t.join(5.0)
            assert len(cc.calls) == 1

    # Local chat with an explicit remote auxiliary.compression route MUST still prepare
    cc_remote_aux = _make_compressor(msgs)
    with patch(
        "agent.auxiliary_client._get_auxiliary_task_config",
        return_value={"provider": "openrouter", "model": "google/gemini-2.5-flash"},
    ):
        agent = _make_agent(cc_remote_aux, provider="lmstudio", base_url="http://127.0.0.1:1234/v1")
        t = pc.maybe_prepare(agent, msgs, origin="turn-end")
        assert t is not None
        t.join(5.0)
        assert len(cc_remote_aux.calls) == 1

    # Local chat with an explicit local auxiliary.compression route MUST skip
    cc_local_aux = _make_compressor(msgs)
    with patch(
        "agent.auxiliary_client._get_auxiliary_task_config",
        return_value={"provider": "ollama", "model": "qwen3:8b"},
    ):
        agent = _make_agent(cc_local_aux, provider="lmstudio", base_url="http://127.0.0.1:1234/v1")
        assert pc.maybe_prepare(agent, msgs, origin="turn-end") is None
        assert len(cc_local_aux.calls) == 0
