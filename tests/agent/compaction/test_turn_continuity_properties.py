"""End-to-end properties for two compaction continuity promises (zero mocks).

Each case drives the shipped ``ContextCompressor.compress`` over a growing transcript. The only stand-in is
the summary model: ``_call_summary_llm`` answers with a fixed text (or raises, for a provider outage), so no
network call is made.

1. Every skill a compaction prunes from the middle is named by exactly one ``[SKILL_PRUNED: name]`` marker,
   however many times it was loaded there, with the summary model up or down (deterministic fallback).
2. When a mid-tool steer of the active turn sits in the kept tail, the turn's opening ask stays actionable
   too: both are a user row's own words after the summary, once each, with tool pairs whole and no summary
   row next to a same-role row.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.stubs import _skill_pruned_marker
from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from agent.prompt_builder import steer_user_row
from session_rules.turns import _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, COMPRESSED_SUMMARY_METADATA_KEY

Row = dict[str, Any]

_SYSTEM = "You are a coding agent. Use tools to inspect and change the repository."
_LARGE_CHARS = 14_000
_SETTINGS = settings(max_examples=12, deadline=None,
                     suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


class _ScriptedCompressor(ContextCompressor):
    """The shipped compressor; its one summary-model call returns ``reply`` or, when ``down``, raises."""

    reply: str = "## Goal\nContinue the user's current task."
    down: bool = False

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        if self.down:
            raise RuntimeError("summary provider unavailable (scripted outage)")
        return self.reply


def _compressor(context_length: int, *, down: bool = False, reply: str | None = None) -> _ScriptedCompressor:
    comp = _ScriptedCompressor(model="test-model", config_context_length=context_length, quiet_mode=True)
    comp.down = down
    if reply is not None:
        comp.reply = reply
    return comp


class _Ids:
    def __init__(self) -> None:
        self.n = 0

    def round(self, *calls: tuple[str, dict[str, Any]]) -> list[Row]:
        """One parallel tool round: the assistant tool-call row, then one large result per call."""
        tool_calls, results = [], []
        for name, args in calls:
            self.n += 1
            cid = f"call_{self.n}"
            tool_calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            head = f"# Skill: {args['name']}\n" if name == "skill_view" else f"{name} {cid}:\n"
            line = f"{cid} line of output for {name}\n"
            results.append({"role": "tool", "tool_call_id": cid,
                            "content": (head + line * (_LARGE_CHARS // len(line) + 1))[:_LARGE_CHARS]})
        return [{"role": "assistant", "content": "", "tool_calls": tool_calls}, *results]

    def terminal(self, count: int = 1) -> list[Row]:
        return self.round(*[("terminal", {"command": f"make step{self.n + i}"}) for i in range(count)])


def _text(row: Mapping[str, Any]) -> str:
    content = row.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _is_summary(row: Mapping[str, Any]) -> bool:
    return bool(row.get(COMPRESSED_SUMMARY_METADATA_KEY))


def _carried_text(row: Mapping[str, Any]) -> str:
    """A row's own words: for a row holding the summary, only the text outside it."""
    text = _text(row)
    if not _is_summary(row):
        return text
    before = text.split(_MERGED_SUMMARY_DELIMITER, 1)[0] if _MERGED_SUMMARY_DELIMITER in text else ""
    after = text.rpartition(_SUMMARY_END_MARKER)[2]
    return before + "\n" + after


def _check_tool_pairs(rows: Sequence[Mapping[str, Any]]) -> None:
    i = 0
    while i < len(rows):
        assert rows[i].get("role") != "tool", f"orphan tool row at {i}"
        ids = [tc["id"] for tc in rows[i].get("tool_calls") or []]
        j = i + 1
        while ids and j < len(rows) and rows[j].get("role") == "tool":
            j += 1
        assert sorted(str(r.get("tool_call_id")) for r in rows[i + 1:j]) == sorted(ids), f"round at {i} split"
        i = j


def _check_alternation(rows: Sequence[Mapping[str, Any]]) -> None:
    """No two adjacent assistant text replies, and no summary row beside a same-role visible row."""
    visible = [(i, row["role"]) for i, row in enumerate(rows)
               if row.get("role") not in ("tool", "system") and not (row["role"] == "assistant" and row.get("tool_calls"))]
    for (i, a), (j, b) in itertools.pairwise(visible):
        assert not (a == b == "assistant"), f"adjacent assistant replies at {i} and {j}"
        if a == b and (_is_summary(rows[i]) or _is_summary(rows[j])):
            raise AssertionError(f"summary row beside a same-role row at {i}, {j}")


# ---- 1. one marker per pruned skill ------------------------------------------------------------


@_SETTINGS
@given(loads=st.integers(min_value=1, max_value=4), down=st.booleans(), echoes=st.integers(min_value=0, max_value=3),
       context_length=st.sampled_from((32_000, 48_000)))
def test_a_skill_loaded_k_times_in_the_middle_is_marked_once(loads: int, down: bool, echoes: int,
                                                              context_length: int) -> None:
    """``loads`` skill_view loads of one skill sit in the compacted middle. The summary model is down
    (deterministic fallback: one Completed-Actions stub per load) or echoes the marker ``echoes`` times."""
    skill = "git-workflow"
    ids = _Ids()
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "hello"},
                       {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "load the skills"}]
    for _ in range(loads):
        rows += ids.round(("skill_view", {"name": skill}), ("terminal", {"command": "ls"}))
    rows.append({"role": "assistant", "content": "Loaded."})
    for t in range(8):
        rows += [{"role": "user", "content": f"turn {t}: fix the flaky deploy test"}, *ids.terminal(2),
                 {"role": "assistant", "content": f"Done with turn {t}."}]
    reply = "## Goal\nContinue.\n" + "\n".join([_skill_pruned_marker(skill)] * echoes)
    comp = _compressor(context_length, down=down, reply=reply)

    out = comp.compress(rows, force=True)

    assert any(_is_summary(row) for row in out), "nothing was compacted"
    still_loaded = any(tc["function"]["name"] == "skill_view" for row in out for tc in row.get("tool_calls") or [])
    assert not still_loaded, "the skill loads were kept, so nothing was pruned"
    marker = _skill_pruned_marker(skill)
    assert sum(_text(row).count(marker) for row in out) == 1, [_text(r).count(marker) for r in out]
    assert comp._last_summary_fallback_used is down


# ---- 2. the opening ask survives a later steer -------------------------------------------------


@_SETTINGS
@given(context_length=st.sampled_from((32_000, 48_000)), steer_round=st.integers(min_value=0, max_value=2),
       later_rounds=st.integers(min_value=6, max_value=10), down=st.booleans(), prior_turn=st.booleans())
def test_the_opening_ask_and_a_kept_steer_both_stay_actionable(context_length: int, steer_round: int,
                                                                later_rounds: int, down: bool,
                                                                prior_turn: bool) -> None:
    """One active turn: the ask, tool rounds, a mid-tool steer after round ``steer_round``, more rounds. The
    transcript is compacted whenever it crosses the threshold, as the turn loop would."""
    ask, steer = "fix the flaky deploy test", "also check the logs"
    ids = _Ids()
    comp = _compressor(context_length, down=down)
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}]
    if prior_turn:
        rows += [{"role": "user", "content": "read the readme"}, *ids.terminal(), {"role": "assistant", "content": "Read."}]
    rows.append({"role": "user", "content": ask})
    passes = 0
    for r in range(steer_round + 1 + later_rounds):
        rows += ids.terminal(3)
        if r == steer_round:
            rows.append(steer_user_row(steer))
        if estimate_messages_tokens_rough(rows) < comp.threshold_tokens:
            continue
        rows = comp.compress(rows, force=True)
        passes += 1
        _check_tool_pairs(rows)
        _check_alternation(rows)
        newest = max((i for i, row in enumerate(rows) if _is_summary(row)), default=None)
        assert newest is not None, "a compaction pass left no summary"
        carried = [_carried_text(row) for row in rows[newest:] if row.get("role") == "user"]
        for words in (ask, steer) if r >= steer_round else (ask,):
            count = sum(text.count(words) for text in carried)
            assert count == 1, f"after pass {passes}: {words!r} stands {count}x after the summary"
    assert passes, "the turn never crossed the threshold"
