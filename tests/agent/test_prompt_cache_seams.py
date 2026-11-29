"""Context-engine cache seams: a breakpoint on the part an engine keeps stable across rewrites.

A context engine that replaces old turns with a summary layer rewrites the request after the
system prompt. Anthropic writes cache entries only at breakpoints and looks back at most 20 blocks from
each one, so with markers only on the system prompt and the last messages, nothing after the
system prompt survives a rewrite: everything is written again. An engine that keeps its layer
append-only registers the stable part as a seam; the planner marks it on every request, so the
next rewrite reads the old layer and writes only what follows it.

The ``_Cache`` below models the documented rules (writes at breakpoints, 20-position lookback,
prefix hashing), so the tests check the cost, not only where the markers land.
"""

import copy
import hashlib
import json

import pytest

from agent import prompt_cache_boundary
from agent.prompt_cache_boundary import clear_cache_seams, is_cache_seam, register_cache_seam
from agent.prompt_caching import (
    _count_cache_markers,
    apply_anthropic_cache_control,
    build_prompt_cache_plan,
    strip_anthropic_cache_control,
)

STATIC = "You are Hermes. " * 40
SYSTEM = STATIC + "Today is Sunday. Memory: short. " * 10
TOOLS = [{"name": "crumb", "description": "open a crumb", "input_schema": {"type": "object"}}]


@pytest.fixture(autouse=True)
def _isolated_registries():
    clear_cache_seams()
    with prompt_cache_boundary._lock:
        prompt_cache_boundary._prefixes.clear()
    yield
    clear_cache_seams()


def _segment(name: str, size: int) -> str:
    return f"[{name}] " + " ".join(f"{name}-crumb-{i}" for i in range(size))


def _turns(start: int, end: int) -> list[dict]:
    out: list[dict] = []
    for n in range(start, end):
        out.append({"role": "user", "content": f"question {n} " + "detail " * 50})
        out.append({"role": "assistant", "content": f"answer {n} " + "result " * 50})
    return out


def _rewritten(segments: list[str], first_kept: str, kept: list[dict]) -> list[dict]:
    """A summarising engine's output: system | [layer segments..., first kept user text] | kept turns."""
    layer = [{"type": "text", "text": s} for s in segments]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [*layer, {"type": "text", "text": first_kept}]}, *kept]


def _markers(messages: list[dict]) -> list[tuple[int, int | None]]:
    found = []
    for i, m in enumerate(messages):
        if "cache_control" in m:
            found.append((i, None))
        if isinstance(m.get("content"), list):
            found += [(i, j) for j, p in enumerate(m["content"]) if isinstance(p, dict) and "cache_control" in p]
    return found


class _Cache:
    """Anthropic's documented cache rules, small: entries are written only at breakpoints (one per
    prefix), a breakpoint reads the longest prefix whose entry lies within 20 positions at or before
    it, and the hash is cumulative (a changed block changes every later prefix)."""

    LOOKBACK = 20

    def __init__(self):
        self.entries: set[str] = set()

    @staticmethod
    def blocks(messages: list[dict], tools: list[dict] | None = None) -> list[tuple[str, bool]]:
        out = [(json.dumps({k: v for k, v in t.items() if k != "cache_control"}, sort_keys=True), "cache_control" in t)
               for t in tools or []]
        for m in messages:
            content = m.get("content")
            parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            for p in parts:
                out.append((m["role"] + ":" + p.get("text", ""), "cache_control" in p or "cache_control" in m))
        return out

    def send(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[int, int]:
        """(tokens read, tokens written) for one request; ~4 characters a token."""
        blocks = self.blocks(messages, tools)
        digests, h = [], hashlib.sha256()
        for text, _ in blocks:
            h.update(text.encode())
            digests.append(h.copy().hexdigest())
        sizes = [len(text) // 4 for text, _ in blocks]
        breakpoints = [i for i, (_, marked) in enumerate(blocks) if marked]
        read_to = -1
        for bp in breakpoints:
            for q in range(bp, max(-1, bp - self.LOOKBACK), -1):
                if digests[q] in self.entries:
                    read_to = max(read_to, q)
                    break
        last = breakpoints[-1] if breakpoints else -1
        for bp in breakpoints:
            self.entries.add(digests[bp])
        return sum(sizes[: read_to + 1]), sum(sizes[read_to + 1: last + 1])


# ── Registry ────────────────────────────────────────────────────────────────


def test_registry_matches_exact_text_only_and_ignores_blank():
    register_cache_seam("layer one")
    register_cache_seam("   ")
    assert is_cache_seam("layer one")
    assert not is_cache_seam("layer one ")
    assert not is_cache_seam("   ")
    assert not is_cache_seam(None)


def test_dict_has_no_hidden_bound_and_clear_forgets_every_key():
    # A plain dict: the caller owns the keys, so nothing is silently evicted.
    for n in range(80):
        register_cache_seam(f"seam {n}", owner=f"engine-{n % 2}")
    assert len(prompt_cache_boundary.CACHE_SEAMS) == 80
    assert is_cache_seam("seam 0")
    assert prompt_cache_boundary.CACHE_SEAMS["seam 79"] == "engine-1"
    clear_cache_seams()
    assert not is_cache_seam("seam 79")
    assert prompt_cache_boundary.CACHE_SEAMS == {}


# ── Layout ──────────────────────────────────────────────────────────────────


def test_without_seams_the_layout_is_unchanged():
    messages = _rewritten([_segment("a", 50)], "first kept", _turns(0, 3))
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC)
    assert _markers(planned) == [(0, 0), (0, 1), (6, 0), (7, 0)]


def test_seam_takes_one_rolling_marker_with_a_static_prefix():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    messages = _rewritten([seg], "first kept", _turns(0, 3))
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC)
    # static prefix, system end, the seam, the last message
    assert _markers(planned) == [(0, 0), (0, 1), (1, 0), (7, 0)]
    assert _count_cache_markers(planned, []) == 4


def test_without_a_static_prefix_two_rolling_markers_remain():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    planned = apply_anthropic_cache_control(_rewritten([seg], "first kept", _turns(0, 3)))
    assert _markers(planned) == [(0, 0), (1, 0), (6, 0), (7, 0)]


def test_the_latest_seams_win_and_the_budget_holds():
    segs = [_segment(n, 20) for n in "abcd"]
    for s in segs:
        register_cache_seam(s)
    planned = apply_anthropic_cache_control(_rewritten(segs, "first kept", _turns(0, 2)))
    assert _count_cache_markers(planned, []) == 4
    assert [(i, j) for i, j in _markers(planned) if i == 1] == [(1, 2), (1, 3)]  # c and d, not a and b


def test_a_seam_never_double_marks_the_last_block():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    messages = [{"role": "system", "content": SYSTEM}, *_turns(0, 2), {"role": "user", "content": seg}]
    planned = apply_anthropic_cache_control(messages)
    assert _count_cache_markers(planned, []) == 4
    assert _markers(planned) == [(0, 0), (3, 0), (4, 0), (5, 0)]  # the seam is the last block, marked once


def test_tool_results_never_carry_a_seam():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function",
                                                                       "function": {"name": "x", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": seg},
                {"role": "user", "content": "next"}]
    planned = apply_anthropic_cache_control(copy.deepcopy(messages), native_anthropic=True)
    clear_cache_seams()
    assert planned == apply_anthropic_cache_control(copy.deepcopy(messages), native_anthropic=True)  # the old layout


def test_native_tool_cache_layout_gives_the_seam_one_of_two_message_markers():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    plan = build_prompt_cache_plan(_rewritten([seg], "first kept", _turns(0, 3)), TOOLS, native_anthropic=True,
                                   static_system_prefix=STATIC, direct_native_tool_cache=True)
    assert "cache_control" in plan.tools[-1]
    assert _markers(plan.messages) == [(0, 0), (1, 0), (7, 0)]
    assert _count_cache_markers(plan.messages, plan.tools) == 4


def test_strip_keeps_a_seam_split_and_replanning_is_byte_identical():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    messages = _rewritten([seg], "first kept", _turns(0, 1))
    first = apply_anthropic_cache_control(copy.deepcopy(messages), static_system_prefix=STATIC)
    stripped = strip_anthropic_cache_control(copy.deepcopy(first))
    assert stripped[1]["content"] == messages[1]["content"]  # two parts, not joined into a string
    again = apply_anthropic_cache_control(stripped, static_system_prefix=STATIC)
    assert again == first


def test_planning_never_mutates_the_callers_messages():
    seg = _segment("a", 50)
    register_cache_seam(seg)
    messages = _rewritten([seg], "first kept", _turns(0, 2))
    before = copy.deepcopy(messages)
    apply_anthropic_cache_control(messages, static_system_prefix=STATIC)
    assert messages == before


# ── Cost across a rewrite ───────────────────────────────────────────────────


def _rewrite_cost(use_seams: bool) -> tuple[int, int]:
    """Write tokens of the request after a rewrite, and of a later steady request.

    Before: layer [a], kept turns 0..6. The rewrite appends segment b (summarising turns 0..2) and keeps
    turns 3..6 exact, so the kept turns move: that rewrite is the floor no layout avoids.
    """
    cache = _Cache()
    a, b = _segment("a", 400), _segment("b", 100)
    if use_seams:
        register_cache_seam(a)
    before = _rewritten([a], "first kept", _turns(0, 6))
    for extra in range(3):  # warm the cache between rewrites
        cache.send(apply_anthropic_cache_control(before + _turns(10, 10 + extra), static_system_prefix=STATIC))
    if use_seams:
        register_cache_seam(b)
    after = _rewritten([a, b], "first kept", _turns(3, 6))
    _, rewrite_write = cache.send(apply_anthropic_cache_control(copy.deepcopy(after), static_system_prefix=STATIC))
    _, steady_write = cache.send(apply_anthropic_cache_control(after + _turns(10, 11), static_system_prefix=STATIC))
    return rewrite_write, steady_write


def test_a_rewrite_with_a_seam_writes_only_what_follows_the_old_layer():
    plain_rewrite, plain_steady = _rewrite_cost(use_seams=False)
    seam_rewrite, seam_steady = _rewrite_cost(use_seams=True)
    a_tokens = len(_segment("a", 400)) // 4
    # Without a seam the old layer is written again; with it, it is read.
    assert plain_rewrite - seam_rewrite == pytest.approx(a_tokens, abs=2)
    # Between rewrites both read the whole prefix and write only the new turn.
    assert seam_steady == plain_steady
    assert seam_steady < seam_rewrite


def test_the_seam_entry_is_found_one_block_back_after_a_rewrite():
    """The old layer end was written while it was the seam; the new seam (end of b) is one block
    later, well inside the 20-position lookback, so the rewrite reads it without a fixed marker there."""
    cache = _Cache()
    a, b = _segment("a", 400), _segment("b", 100)
    register_cache_seam(a)
    cache.send(apply_anthropic_cache_control(_rewritten([a], "q", _turns(0, 4)), static_system_prefix=STATIC))
    register_cache_seam(b)
    after = apply_anthropic_cache_control(_rewritten([a, b], "q", _turns(2, 4)), static_system_prefix=STATIC)
    assert _markers(after) == [(0, 0), (0, 1), (1, 1), (len(after) - 1, 0)]  # b holds the seam, a does not
    read, _ = cache.send(after)
    sizes = [len(text) // 4 for text, _ in _Cache.blocks(after)]
    assert read == sum(sizes[:3])  # static prefix, system rest, segment a


# ── Built-in seam: a delegated child's brief ────────────────────────────────


def _child_request(brief: str, summary: str | None, kept: list[dict]) -> list[dict]:
    """A subagent's request: system | brief (pinned through compaction) | [summary] | turns."""
    head = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": brief}]
    return [*head, *([{"role": "assistant", "content": summary}] if summary else []), *kept]


@pytest.mark.parametrize("context", [None, "Repository layout and the failing test. " * 120])
def test_the_child_brief_is_registered_as_a_seam_by_default(context):
    from tools.delegate_tool_progress import child_task_message

    goal = "Fix the failing test."
    brief = child_task_message(goal, context)
    assert is_cache_seam(brief[: len(brief) - len(goal)] if context else brief)
    planned = apply_anthropic_cache_control(_child_request(brief, "summary", _turns(0, 3)),
                                            static_system_prefix=STATIC)
    content = planned[1]["content"]
    # The breakpoint sits on the context (shared by siblings) or, without one, on the goal; it is
    # there although the brief is outside the rolling window.
    assert "cache_control" in content[0]
    assert "".join(p["text"] for p in content) == brief
    assert _count_cache_markers(planned, []) <= 4
    restored = strip_anthropic_cache_control(copy.deepcopy(planned))
    assert restored[1]["content"] == brief


def _child_compaction_cost(register: bool) -> tuple[int, int]:
    """Write tokens of the request right after a child's compaction, and the brief's size."""
    from tools.delegate_tool_progress import child_task_message

    brief = child_task_message("Fix the failing test.", "Repository layout and the failing test. " * 120)
    if not register:
        clear_cache_seams()
    cache = _Cache()
    for n in range(1, 8):  # the child works: one exchange per request
        cache.send(apply_anthropic_cache_control(_child_request(brief, None, _turns(0, n)), static_system_prefix=STATIC))
    after = _child_request(brief, "summary of turns 0-4 " * 20, _turns(5, 7))
    _, written = cache.send(apply_anthropic_cache_control(after, static_system_prefix=STATIC))
    return written, len(brief) // 4


def test_a_child_compaction_reads_the_brief_instead_of_writing_it():
    plain, brief_tokens = _child_compaction_cost(register=False)
    seamed, _ = _child_compaction_cost(register=True)
    # Everything but the short TASK line is read: within 1% of the whole brief.
    assert brief_tokens * 0.99 <= plain - seamed <= brief_tokens


# ── The seam registry is a plain dict an engine writes directly ─────────────


def test_an_engine_replaces_a_dict_key_with_its_own_seam():
    """No plugin hook: an engine swaps a key in CACHE_SEAMS for its own stable text."""
    old = "an older summary layer " * 40
    new = "the replacement summary layer " * 40
    prompt_cache_boundary.CACHE_SEAMS[old] = "engine-v1"
    assert is_cache_seam(old)

    del prompt_cache_boundary.CACHE_SEAMS[old]
    prompt_cache_boundary.CACHE_SEAMS[new] = "engine-v2"
    assert not is_cache_seam(old)
    assert is_cache_seam(new)

    planned = apply_anthropic_cache_control(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": [{"type": "text", "text": new}, {"type": "text", "text": "volatile"}]}],
        static_system_prefix=STATIC,
    )
    assert "cache_control" in planned[1]["content"][0]
