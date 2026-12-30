"""Regression tests for prepared-compaction guards:
- local single-GPU backend skip,
- pre-summary tool-result prune waste gate (with checkpoint_required and session-store controls),
- overflow prepared-summary splice reuse gated on the confirmed input window.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes import prepared as pc
from agent.compaction.modes.prepared import PreparedCompaction, PreparedSummary, prefix_identities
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
        # Shared mutable list survives copy.copy(compressor) in prepared worker passes.
        self.calls: list[int] = []

    def _generate_summary(
        self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False,
    ):
        self.calls.append(len(turns_to_summarize))
        return self._with_summary_prefix(f"Summary #{len(self.calls)}")


def _make_compressor(msgs: list[dict], *, session_db: object = None) -> _StubCompressor:
    raw = estimate_messages_tokens_rough(msgs)
    threshold = int(raw / 0.94)
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=threshold * 2):
        cc = _StubCompressor(model="test/model", threshold_percent=0.50, quiet_mode=True)
        cc.context_length = threshold * 2
    cc.threshold_tokens = threshold
    cc.last_prompt_tokens = raw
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


def test_prune_waste_gate_skips_tool_heavy_but_keeps_prose_and_checkpoint_controls():
    tool_msgs = _tool_heavy_messages()
    # With session store available, _project_instead_of_summary will absorb the 50% crossing -> skip bg LLM
    cc_tool = _make_compressor(tool_msgs, session_db=object())
    assert pc.maybe_prepare(_make_agent(cc_tool), tool_msgs, origin="turn-end") is None
    assert len(cc_tool.calls) == 0

    # Control 1: checkpoint_required suppresses proactive prune -> MUST still run bg prepare
    cc_ckpt = _make_compressor(tool_msgs, session_db=object())
    t_ckpt = pc.maybe_prepare(_make_agent(cc_ckpt, checkpoint_required=True), tool_msgs, origin="turn-end")
    assert t_ckpt is not None
    t_ckpt.join(5.0)
    assert len(cc_ckpt.calls) == 1

    # Control 2: prose-heavy transcript (0% tool outputs) -> MUST still run bg prepare
    prose_msgs = _prose_messages()
    cc_prose = _make_compressor(prose_msgs, session_db=object())
    t_prose = pc.maybe_prepare(_make_agent(cc_prose), prose_msgs, origin="turn-end")
    assert t_prose is not None
    t_prose.join(5.0)
    assert len(cc_prose.calls) == 1


def test_overflow_reuses_ready_prepared_summary_only_when_it_fits_confirmed_window():
    msgs = _prose_messages()
    cc = _make_compressor(msgs)
    working, _p, start, end = cc._plan_compaction_window(msgs)
    ready = PreparedSummary(
        session_id="sess-guard",
        compress_start=start,
        compress_end=end,
        identities=prefix_identities(working, end),
        summary=cc._with_summary_prefix("Prepared summary"),
        body="Prepared summary",
    )

    # Normal confirmed window (fits): splices without calling _generate_summary
    assert cc.prepared_compaction is not None
    cc.prepared_compaction._entry = ready
    out = cc.compress(msgs, current_tokens=cc.last_prompt_tokens, bypass_cooldown=True)
    assert len(cc.calls) == 0
    assert estimate_messages_tokens_rough(out) < cc.context_length

    # Tight confirmed window clamp (spliced tail exceeds confirmed window): refuses splice & runs inline summary
    cc2 = _make_compressor(msgs)
    assert cc2.prepared_compaction is not None
    cc2.prepared_compaction._entry = ready
    cc2.context_length = 8_000
    cc2.threshold_tokens = 4_000
    cc2.compaction_session.rebase(cc2.compaction_session.policy.__class__(
        enabled=True, context_length=8_000, threshold=4_000, tail_budget=2_000,
        protect_first_n=3, protect_last_n=5, max_attempts=3, abort_on_failure=False, input_window=8_000,
    ))
    cc2.compress(msgs, current_tokens=cc2.last_prompt_tokens, bypass_cooldown=True)
    assert len(cc2.calls) == 1
