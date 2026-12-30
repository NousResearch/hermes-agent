"""Regression tests for prepared-compaction guards:
- local single-GPU backend skip (provider names and default local ports),
- overhead-preserving pre-summary tool-result prune waste gate (with checkpoint_required,
  large provider-vs-rough overhead, and prose controls).
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes import prepared as pc
from agent.compaction.modes.prepared import PreparedCompaction
from agent.model_metadata import estimate_messages_tokens_rough


def _tool_heavy_messages(n_rounds: int = 12, tool_chars: int = 14_000) -> list[dict]:
    msgs: list[dict] = [{"role": "user", "content": "Inspect the payment module."}]
    for i in range(n_rounds):
        cid = f"call_{i:02d}"
        msgs.append({
            "role": "assistant",
            "content": f"Reading file {i}.",
            "tool_calls": [{
                "id": cid,
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": f"mod_{i}.py"})},
            }],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": cid,
            "content": (f"def fn_{i}(x): return x + {i}\n" * (tool_chars // 26))[:tool_chars],
        })
    msgs.append({"role": "assistant", "content": "Done reading."})
    msgs.append({"role": "user", "content": "Propose a fix."})
    return msgs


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


def _make_compressor(msgs: list[dict], *, session_db: object = None, last_prompt_tokens: int | None = None) -> _StubCompressor:
    raw = estimate_messages_tokens_rough(msgs)
    prompt = last_prompt_tokens if last_prompt_tokens is not None else raw
    threshold = int(prompt / 0.94)
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=threshold * 2):
        cc = _StubCompressor(model="test/model", threshold_percent=0.50, quiet_mode=True)
        cc.context_length = threshold * 2
    cc.threshold_tokens = threshold
    cc.last_prompt_tokens = prompt
    cc.proactive_prune_tokens = int(threshold * 0.85)
    cc._session_id = "sess-guard"
    cc._session_db = session_db
    cc.prepared_compaction = PreparedCompaction()
    return cc


def _make_agent(cc: ContextCompressor, *, provider: str = "nous", base_url: str = "https://api.example/v1",
                checkpoint_required: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        context_compressor=cc,
        compression_enabled=True,
        compression_checkpoint_required=checkpoint_required,
        api_mode="chat_completions",
        provider=provider,
        base_url=base_url,
        platform=None,
        _delegate_depth=0,
        _persist_disabled=False,
        _native_compaction_rejected=False,
    )


def test_local_single_gpu_route_skips_speculative_prepare():
    msgs = _prose_messages()
    for provider, base_url in (
        ("ollama", "http://127.0.0.1:11434/v1"),
        ("llama.cpp", "http://127.0.0.1:8080/v1"),
        ("custom", "http://127.0.0.1:11434/v1"),
        ("custom", "http://127.0.0.1:8080/v1"),
        ("custom", "http://localhost:1234/v1"),
    ):
        cc = _make_compressor(msgs)
        assert pc.maybe_prepare(_make_agent(cc, provider=provider, base_url=base_url), msgs, origin="turn-end") is None
        assert len(cc.calls) == 0

    # Positive control: remote provider starts background pass
    cc_remote = _make_compressor(msgs)
    t = pc.maybe_prepare(_make_agent(cc_remote, provider="nous"), msgs, origin="turn-end")
    assert t is not None
    t.join(5.0)
    assert len(cc_remote.calls) == 1


def test_prune_waste_gate_skips_tool_heavy_and_preserves_controls():
    tool_msgs = _tool_heavy_messages()
    # Multi-turn tool-batch with prior completed turns' tool outputs -> skip redundant bg LLM
    cc_tool = _make_compressor(tool_msgs, session_db=object())
    assert pc.maybe_prepare(_make_agent(cc_tool), tool_msgs, origin="tool-batch") is None
    assert len(cc_tool.calls) == 0

    # Control 0: turn-end (manual /compress may splice it) -> MUST still run bg prepare
    cc_te = _make_compressor(tool_msgs, session_db=object())
    t_te = pc.maybe_prepare(_make_agent(cc_te), tool_msgs, origin="turn-end")
    assert t_te is not None
    t_te.join(5.0)
    assert len(cc_te.calls) == 1

    # Control 1: checkpoint_required suppresses proactive prune -> MUST still run bg prepare
    cc_ckpt = _make_compressor(tool_msgs, session_db=object())
    t_ckpt = pc.maybe_prepare(_make_agent(cc_ckpt, checkpoint_required=True), tool_msgs, origin="tool-batch")
    assert t_ckpt is not None
    t_ckpt.join(5.0)
    assert len(cc_ckpt.calls) == 1

    # Control 2: prose-heavy transcript (0% tool outputs) -> MUST still run bg prepare
    prose_msgs = _prose_messages()
    cc_prose = _make_compressor(prose_msgs, session_db=object())
    t_prose = pc.maybe_prepare(_make_agent(cc_prose), prose_msgs, origin="tool-batch")
    assert t_prose is not None
    t_prose.join(5.0)
    assert len(cc_prose.calls) == 1

    # Control 3: huge provider overhead (system prompt + tools dominate last_prompt_tokens)
    # so pruning tool_msgs reclaims <12% of threshold -> MUST still run bg prepare
    cc_overhead = _make_compressor(tool_msgs, session_db=object(), last_prompt_tokens=900_000)
    t_ov = pc.maybe_prepare(_make_agent(cc_overhead), tool_msgs, origin="tool-batch")
    assert t_ov is not None
    t_ov.join(5.0)
    assert len(cc_overhead.calls) == 1
