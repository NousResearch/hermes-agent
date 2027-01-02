"""Hypothesis property tests for ``HandoffAndInflightMixin`` (zero mocks)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.assembly import HandoffAndInflightMixin
from agent.compaction.context_compressor import ContextCompressor


@given(
    body=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n.,-:", min_size=1, max_size=200),
)
def test_with_and_strip_summary_prefix_roundtrip(body: str):
    wrapped = HandoffAndInflightMixin._with_summary_prefix(body)
    assert HandoffAndInflightMixin._starts_with_summary_prefix(wrapped)
    stripped = HandoffAndInflightMixin._strip_summary_prefix(wrapped)
    assert stripped.strip() == body.strip()


@given(
    n_pairs=st.integers(min_value=0, max_value=6),
    orphan_tools=st.integers(min_value=0, max_value=4),
)
def test_sanitize_tool_pairs_leaves_no_orphan_tool_results(n_pairs: int, orphan_tools: int):
    msgs: list[dict] = [{"role": "user", "content": "start"}]
    for j in range(orphan_tools):
        msgs.append({"role": "tool", "tool_call_id": f"orphan_{j}", "content": "stale"})
    for i in range(n_pairs):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": f"res_{i}"})
    msgs.append({"role": "assistant", "content": "done"})

    c = ContextCompressor(model="test/model", config_context_length=32_000, protect_first_n=1, protect_last_n=2)
    cleaned = c._sanitize_tool_pairs(msgs)
    declared = {
        tc["id"]
        for m in cleaned
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    for m in cleaned:
        if m.get("role") == "tool":
            assert m.get("tool_call_id") in declared


@given(
    n_turns=st.integers(min_value=2, max_value=14),
    tail_budget=st.integers(min_value=200, max_value=4000),
)
def test_find_tail_cut_by_tokens_always_in_bounds(n_turns: int, tail_budget: int):
    c = ContextCompressor(model="test/model", config_context_length=32_000, protect_first_n=1, protect_last_n=2)
    c._tail_token_budget = tail_budget
    msgs: list[dict] = []
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"question {i} " + ("word " * 20)})
        msgs.append({"role": "assistant", "content": f"answer {i} " + ("reply " * 20)})
    cut = c._find_tail_cut_by_tokens(msgs, 1)
    assert 1 <= cut <= len(msgs)


@given(
    tool_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=24),
)
def test_tool_call_id_variants_returns_set_of_strings(tool_id: str):
    variants = HandoffAndInflightMixin._tool_call_id_variants({"id": tool_id})
    assert isinstance(variants, set)
    assert tool_id in variants


class _RecordingCompressor(ContextCompressor):
    """Real compressor whose summary-model seam records prompts without network."""

    def __init__(self, *args, reply: str = "## Goal\nCarry forward current rule.", **kwargs):
        super().__init__(*args, **kwargs)
        self.reply = reply
        self.prompts: list[list[dict]] = []

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.prompts.append(list(messages))
        return self.reply


def _handoff_row(compressor: ContextCompressor, body: str) -> dict:
    from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY

    return {
        "role": "assistant",
        "content": compressor._with_summary_prefix(body),
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }


def test_scan_window_handoffs_cold_restore_uses_only_latest_checkpoint():
    compressor = ContextCompressor(
        model="qwen4-swift", provider="custom", config_context_length=65_536, quiet_mode=True
    )
    transcript = [
        {"role": "system", "content": "System prompt"},
        _handoff_row(compressor, "## Constraints & Preferences\nSUPERSEDED-MARKER"),
        _handoff_row(compressor, "## Constraints & Preferences\nCURRENT-MARKER"),
        {"role": "user", "content": "What is the current rule?"},
    ]

    scan = compressor._scan_window_handoffs(transcript, 1, 3, transcript[1:3])

    assert scan.summary_indices == {1, 2}
    assert compressor._previous_summary == "## Constraints & Preferences\nCURRENT-MARKER"


def test_scan_window_handoffs_cold_restore_falls_back_to_latest_nonempty_checkpoint():
    compressor = ContextCompressor(
        model="test/model", provider="custom", config_context_length=65_536, quiet_mode=True
    )
    transcript = [
        {"role": "system", "content": "System prompt"},
        _handoff_row(compressor, "## Constraints & Preferences\nEARLIEST-MARKER"),
        _handoff_row(compressor, "## Constraints & Preferences\nPRIOR-NONEMPTY-MARKER"),
        _handoff_row(compressor, ""),
        {"role": "user", "content": "Continue"},
    ]

    scan = compressor._scan_window_handoffs(transcript, 1, 4, transcript[1:4])

    assert scan.summary_indices == {1, 2, 3}
    assert compressor._previous_summary == "## Constraints & Preferences\nPRIOR-NONEMPTY-MARKER"


def test_scan_window_handoffs_all_empty_checkpoints_keep_previous_summary_none():
    compressor = ContextCompressor(
        model="test/model", provider="custom", config_context_length=65_536, quiet_mode=True
    )
    transcript = [
        {"role": "system", "content": "System prompt"},
        _handoff_row(compressor, ""),
        _handoff_row(compressor, ""),
        {"role": "user", "content": "Continue"},
    ]

    scan = compressor._scan_window_handoffs(transcript, 1, 3, transcript[1:3])

    assert scan.summary_indices == {1, 2}
    assert compressor._previous_summary is None


def test_scan_window_handoffs_warm_cache_does_not_overwrite_previous_summary():
    compressor = ContextCompressor(
        model="test/model", provider="custom", config_context_length=65_536, quiet_mode=True
    )
    compressor._previous_summary = "## Constraints & Preferences\nWARM-CACHED-MARKER"
    transcript = [
        {"role": "system", "content": "System prompt"},
        _handoff_row(compressor, "## Constraints & Preferences\nSUPERSEDED-MARKER"),
        _handoff_row(compressor, "## Constraints & Preferences\nCURRENT-MARKER"),
        {"role": "user", "content": "Continue"},
    ]

    compressor._scan_window_handoffs(transcript, 1, 3, transcript[1:3])

    assert compressor._previous_summary == "## Constraints & Preferences\nWARM-CACHED-MARKER"


def test_compress_after_cold_restart_omits_superseded_checkpoint_from_summary_prompt():
    compressor = _RecordingCompressor(
        model="test/model",
        provider="custom",
        config_context_length=8_000,
        protect_first_n=1,
        protect_last_n=2,
        quiet_mode=True,
        reply="## Constraints & Preferences\nPOST-RESTART-SUMMARY",
    )
    compressor._tail_token_budget = 120
    filler = "context detail " * 30
    transcript = [
        {"role": "system", "content": "System prompt"},
        _handoff_row(compressor, "## Constraints & Preferences\nSUPERSEDED-MARKER"),
        _handoff_row(compressor, "## Constraints & Preferences\nCURRENT-MARKER"),
        {"role": "user", "content": f"Middle user request {filler}"},
        {"role": "assistant", "content": f"Middle assistant reply {filler}"},
        {"role": "user", "content": f"Later user request {filler}"},
        {"role": "assistant", "content": f"Later assistant reply {filler}"},
        {"role": "user", "content": "What is the current rule?"},
    ]

    compressed = compressor.compress(transcript, force=True)

    assert len(compressor.prompts) == 1
    prompt_text = "\n".join(str(m.get("content") or "") for m in compressor.prompts[0])
    assert "CURRENT-MARKER" in prompt_text
    assert "SUPERSEDED-MARKER" not in prompt_text
    assert "POST-RESTART-SUMMARY" in (compressor._previous_summary or "")
    assert "SUPERSEDED-MARKER" not in "\n".join(str(m.get("content") or "") for m in compressed)
