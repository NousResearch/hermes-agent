"""Tests for live session context breakdown."""

from unittest.mock import MagicMock, patch

from agent.context_breakdown import compute_session_context_breakdown

def _make_agent(
    *,
    stable: str = "identity and guidance",
    context: str = "",
    volatile: str = "timestamp line",
    tools: list | None = None,
    context_length: int = 200_000,
    last_prompt_tokens: int = 0,
):
    agent = MagicMock()
    agent.model = "openai/gpt-5.4"
    agent.tools = tools or [
        {"type": "function", "function": {"name": "terminal", "description": "run"}},
        {"type": "function", "function": {"name": "mcp_demo_tool", "description": "mcp"}},
        {"type": "function", "function": {"name": "delegate_task", "description": "spawn"}},
    ]
    agent._memory_store = None
    agent._memory_enabled = True
    agent._user_profile_enabled = True
    agent.context_compressor = MagicMock(
        context_length=context_length,
        last_prompt_tokens=last_prompt_tokens,
    )
    return agent, {"stable": stable, "context": context, "volatile": volatile}

def test_breakdown_includes_major_categories():
    stable = (
        "base guidance\n"
        "<available_skills>\n  demo:\n    - hello: hi\n</available_skills>"
    )
    context = "# Project Context\nFollow AGENTS.md"
    volatile = "Current time: now"
    history = [{"role": "user", "content": "hello there"}]
    agent, parts = _make_agent(stable=stable, context=context, volatile=volatile)

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    ids = {item["id"] for item in data["categories"]}
    assert {"system_prompt", "tool_definitions", "rules", "skills", "mcp", "subagent_definitions", "conversation"} <= ids
    assert data["context_max"] == 200_000
    assert data["estimated_total"] > 0

def test_context_used_never_exceeds_model_window():
    """Regression for #109760: anchor + appended-delta estimate can overshoot the window
    (355.8k / 262.1k); one prompt can never be larger than the model's context."""
    from agent.context_breakdown import context_usage_fields
    from agent.usage_anchor import capture_usage_anchor

    history = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "ok"}]
    agent, parts = _make_agent(context_length=262_144)
    agent._turn_base_usage_anchor = capture_usage_anchor(250_000, 1_000, history)
    history = history + [{"role": "user", "content": "x" * 800_000}]

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    assert data["context_source"] == "provider_usage_plus_estimate"
    assert data["context_used"] <= data["context_max"]
    assert data["context_percent"] == 100

    seeded = context_usage_fields(MagicMock(context_length=262_144, last_prompt_tokens=400_000,
                                            last_real_prompt_tokens=150_000))
    assert seeded["context_used"] <= seeded["context_max"]

def test_empty_transcript_still_reports_the_conversation_category():
    """Zero conversation tokens is a measurement, not an absence (#87903).

    A fresh session (or one whose first turn never completed) estimates the
    conversation at zero. Dropping the row there made "the transcript is empty"
    render identically to "the breakdown never measured it" — the Desktop
    Context usage panel hid Conversation until a turn completed. Structurally
    absent categories (mcp/memory/skills with nothing configured) stay dropped.
    """
    agent, parts = _make_agent(
        tools=[{"type": "function", "function": {"name": "terminal", "description": "run"}}]
    )
    history = []  # nothing said yet

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    categories = {item["id"]: item["tokens"] for item in data["categories"]}
    assert categories["conversation"] == 0
    # Optional surfaces with nothing configured are still omitted at zero —
    # "not configured" is exactly what their absence communicates.
    assert "mcp" not in categories
    assert "skills" not in categories

# ── /context renderers (pure functions over the payload) ────────────────────

from agent.context_breakdown import (
    render_context_breakdown_lines,
    render_context_grid,
)

def _payload(**overrides):
    base = {
        "categories": [
            {"id": "system_prompt", "label": "System prompt", "tokens": 10_000},
            {"id": "tool_definitions", "label": "Tool definitions", "tokens": 20_000},
            {"id": "skills", "label": "Skills", "tokens": 5_000},
            {"id": "conversation", "label": "Conversation", "tokens": 15_000},
        ],
        "context_max": 200_000,
        "context_percent": 25,
        "context_used": 50_000,
        "estimated_total": 50_000,
        "model": "openai/gpt-test",
    }
    base.update(overrides)
    return base

def test_grid_is_5x20_and_mostly_free():
    rows = render_context_grid(_payload())
    assert len(rows) == 5
    cells = " ".join(rows).split(" ")
    assert len(cells) == 100
    # 50k / 200k → 25 used cells, 75 free
    assert cells.count("·") == 75
    # Category glyphs proportional: 10k→5, 20k→10, 5k→2-3, 15k→7-8 cells
    assert cells.count("■") == 5
    assert cells.count("▣") == 10

def test_breakdown_lines_grid_toggle():
    with_grid = render_context_breakdown_lines(_payload(), grid=True)
    without = render_context_breakdown_lines(_payload(), grid=False)
    assert any("·" in line for line in with_grid[:5])
    assert not any("·" in line for line in without[:2])


def _memory_block(target: str, *entries: str) -> str:
    from tools.memory_tool_store import MemoryStore
    return MemoryStore()._render_block(target, list(entries))


def test_resumed_chat_counts_the_memory_its_stored_prompt_carries():
    """A resumed chat keeps its stored prompt (old memory) while the rebuilt agent's store loads the
    current files; the memory row must measure the blocks the chat sends, headers included, once."""
    from agent.context_breakdown import _chars_to_tokens
    old_mem, old_user = _memory_block("memory", "old note"), _memory_block("user", "likes tea")
    new_mem = _memory_block("memory", *(f"new note {i} " + "x" * 300 for i in range(5)))
    agent, parts = _make_agent(volatile=f"{new_mem}\n\nCurrent time: now")
    agent._memory_store = MagicMock()
    agent._memory_store.format_for_system_prompt.side_effect = lambda k: new_mem if k == "memory" else None
    stored = f"identity\n\n{old_mem}\n\n{old_user}\n\nCurrent time: then"
    agent._cached_system_prompt = stored

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        cats = {c["id"]: c["tokens"] for c in compute_session_context_breakdown(agent, [])["categories"]}
        agent._cached_system_prompt = None
        fresh = {c["id"]: c["tokens"] for c in compute_session_context_breakdown(agent, [])["categories"]}

    assert cats["memory"] == _chars_to_tokens(f"{old_mem}\n\n{old_user}")
    assert cats["system_prompt"] == fresh["system_prompt"]  # the rebuilt block is not counted twice
    assert fresh["memory"] == _chars_to_tokens(new_mem)  # no stored prompt: the store stands in
    assert stored == f"identity\n\n{old_mem}\n\n{old_user}\n\nCurrent time: then"


def test_stored_breakdown_splits_exact_memory_blocks_out_of_the_prompt():
    from agent.context_breakdown import _chars_to_tokens, stored_context_breakdown
    mem, user = _memory_block("memory", "note one", "note two"), _memory_block("user", "likes tea")
    prompt = f"identity\n\n{mem}\n\n{user}\n\nCurrent time: then"
    cats = {c["id"]: c["tokens"] for c in stored_context_breakdown(prompt, [], [])["categories"]}
    assert cats["memory"] == _chars_to_tokens(f"{mem}\n\n{user}")
    assert cats["system_prompt"] == _chars_to_tokens("identity\n\n\n\n\n\nCurrent time: then".strip())

    # A quoted second copy makes the block ambiguous: it stays inside system_prompt, never guessed.
    quoted = f"{prompt}\n\nexample:\n{mem}"
    cats = {c["id"]: c["tokens"] for c in stored_context_breakdown(quoted, [], [])["categories"]}
    assert cats["memory"] == _chars_to_tokens(user)
    assert cats["system_prompt"] == _chars_to_tokens(quoted.replace(user, "").strip())
