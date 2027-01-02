"""Hypothesis property tests for ``agent.compaction.skills`` (zero mocks).

Conversations are generated from a list of events whose ground truth is known up front (which skill each
``skill_view`` loaded, whether it failed, which rows already carry a ``[SKILL_PRUNED: …]`` marker, which user
rows are skill scaffolds), then fed through the real helpers. Compaction is modelled with the same steps the
summarizer takes: collect the skills the compacted slice loses, re-inject their markers into the summary, and
replace the slice with one summary row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.attempt import _lean_recovery_stub
from agent.compaction.stubs import _extract_pruned_skill_names, _skill_pruned_marker
from agent.compaction.skills import (
    _PRUNED_SKILLS_SECTION_HEADING,
    _SKILL_PRUNE_RECENT_WINDOW,
    _build_anchor_index,
    _build_recovery_footer,
    _collect_ghosted_skill_names,
    _collect_protected_skill_names,
    _reinject_pruned_skill_markers,
    _skill_view_call_sites,
    _synthetic_user_row,
    skill_view_names_by_call_id,
)
from agent.skill_commands import skills_loaded_by_scaffold
from session_rules.turns import _SINGLE_SKILL_MARKER, _SKILL_INVOCATION_PREFIX, SUMMARY_PREFIX

Message = dict[str, Any]

# Skill names never contain the quote/bracket/comma characters the marker and scaffold formats delimit on.
_SKILL_NAMES = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789_-", min_size=1, max_size=16)
# Free text with no brackets or quotes, so it can never spell a marker or a scaffold header by accident.
_PLAIN_TEXT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 .\n-", min_size=0, max_size=80)


@dataclass(frozen=True)
class Event:
    """One generated conversation step. ``kind`` is chat_user, chat_assistant, load, marker, demoted or scaffold."""

    kind: str
    name: str = ""
    text: str = ""
    ok: bool = True

    def lost_skill(self) -> str | None:
        """Ground truth: the skill this event loses when it is compacted away, if any."""
        if self.kind in {"marker", "scaffold"} or (self.kind in {"load", "demoted"} and self.ok):
            return self.name
        return None

    @property
    def is_skill_view(self) -> bool:
        return self.kind in {"load", "marker", "demoted"}


def _skill_view_call(call_id: str, name: str) -> Message:
    args = json.dumps({"name": name})
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "skill_view", "arguments": args}}],
    }


def _scaffold_text(name: str, instruction: str) -> str:
    header = f'{_SKILL_INVOCATION_PREFIX}"{name}" skill, indicating they want you to follow its instructions. '
    return f"{header}{_SINGLE_SKILL_MARKER}\n\n# {name}\nDo the thing.\n\n{instruction}"


def _render(event: Event, call_id: str) -> list[Message]:
    """The transcript rows one event produces."""
    if event.kind == "chat_user":
        return [{"role": "user", "content": event.text or "hello"}]
    if event.kind == "chat_assistant":
        return [{"role": "assistant", "content": event.text or "ok"}]
    if event.kind == "scaffold":
        return [{"role": "user", "content": _scaffold_text(event.name, event.text)}]
    if event.kind == "load":
        body = (
            json.dumps({"success": False, "error": f"Skill '{event.name}' not found"})
            if not event.ok
            else f"# {event.name}\n\nStep one: read the docs.\nStep two: {event.text or 'apply them'}.\n"
        )
    elif event.kind == "marker":  # a stub an earlier prune already rewrote
        body = f"[skill_view] loaded {event.name} (5,000 chars) {_skill_pruned_marker(event.name)}"
    else:  # demoted: the lean-tail stub, with its reload notice unless the load had failed
        body = _lean_recovery_stub("skill_view", 5_000, "sess-1")
        body += f" {_skill_pruned_marker(event.name)}" if event.ok else ""
    tool_row = {"role": "tool", "tool_call_id": call_id, "tool_name": "skill_view", "content": body}
    return [_skill_view_call(call_id, event.name), tool_row]


@st.composite
def events(draw: st.DrawFn, min_size: int = 0, max_size: int = 14) -> list[Event]:
    names = draw(st.lists(_SKILL_NAMES, min_size=1, max_size=5, unique=True))
    name = st.sampled_from(names)
    event = st.one_of(
        st.builds(Event, kind=st.just("chat_user"), text=_PLAIN_TEXT),
        st.builds(Event, kind=st.just("chat_assistant"), text=_PLAIN_TEXT),
        st.builds(Event, kind=st.just("load"), name=name, text=_PLAIN_TEXT, ok=st.booleans()),
        st.builds(Event, kind=st.just("marker"), name=name),
        st.builds(Event, kind=st.just("demoted"), name=name, ok=st.booleans()),
        st.builds(Event, kind=st.just("scaffold"), name=name, text=_PLAIN_TEXT),
    )
    return draw(st.lists(event, min_size=min_size, max_size=max_size))


@dataclass(frozen=True)
class Conversation:
    events: list[Event]
    messages: list[Message]
    starts: list[int]  # message index where each event's rows begin; event boundaries are the legal cuts

    def cut_at(self, event_index: int) -> int:
        return self.starts[event_index] if event_index < len(self.events) else len(self.messages)


def build(evts: list[Event]) -> Conversation:
    messages: list[Message] = []
    starts: list[int] = []
    for i, event in enumerate(evts):
        starts.append(len(messages))
        messages += _render(event, f"call_{i}")
    return Conversation(evts, messages, starts)


@st.composite
def conversation_and_cut(draw: st.DrawFn) -> tuple[Conversation, int]:
    conv = build(draw(events(min_size=1)))
    return conv, draw(st.integers(min_value=0, max_value=len(conv.events)))


def _dedupe(names: list[str | None]) -> list[str]:
    return [n for n in dict.fromkeys(names) if n]


def compact(messages: list[Message], cut: int, base_summary: str) -> tuple[list[Message], list[str], str]:
    """Replace ``messages[:cut]`` with one summary row, as the summarizer does; returns (messages, lost, summary)."""
    lost = _collect_ghosted_skill_names(messages[:cut])
    summary = _reinject_pruned_skill_markers(base_summary, lost)
    return [{"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary}"}, *messages[cut:]], lost, summary


# --- generator sanity: the rendered rows mean what the events say ------------------------------------------


@given(name=_SKILL_NAMES, instruction=_PLAIN_TEXT)
def test_scaffold_rows_are_recognised_as_skill_loads(name: str, instruction: str) -> None:
    assert skills_loaded_by_scaffold(_scaffold_text(name, instruction)) == [name]


@given(evts=events())
def test_skill_view_call_parsers_agree_with_generated_calls(evts: list[Event]) -> None:
    conv = build(evts)
    expected_sites = [(conv.starts[i], e.name) for i, e in enumerate(evts) if e.is_skill_view]
    assert _skill_view_call_sites(conv.messages) == expected_sites
    expected_ids = {f"call_{i}": e.name for i, e in enumerate(evts) if e.is_skill_view}
    assert skill_view_names_by_call_id(conv.messages) == expected_ids


# --- every skill lost in a compacted slice gets exactly one marker, in first-seen order --------------------


@settings(deadline=None)
@given(case=conversation_and_cut(), base=_PLAIN_TEXT)
def test_every_lost_skill_gets_one_marker_in_order(case: tuple[Conversation, int], base: str) -> None:
    conv, event_cut = case
    cut = conv.cut_at(event_cut)
    expected = _dedupe([e.lost_skill() for e in conv.events[:event_cut]])

    _, lost, summary = compact(conv.messages, cut, base)

    assert lost == expected
    markers = [_skill_pruned_marker(name) for name in expected]
    assert all(summary.count(marker) == 1 for marker in markers)
    positions = [summary.index(marker) for marker in markers]
    assert positions == sorted(positions)
    assert _extract_pruned_skill_names(summary) == expected
    assert (_PRUNED_SKILLS_SECTION_HEADING in summary) == bool(expected)
    assert summary.startswith(base)


@settings(deadline=None)
@given(case=conversation_and_cut())
def test_skills_only_in_the_kept_tail_are_not_marked(case: tuple[Conversation, int]) -> None:
    conv, event_cut = case
    lost_before = {e.lost_skill() for e in conv.events[:event_cut]} - {None}
    kept_only = {e.name for e in conv.events[event_cut:] if e.name} - lost_before

    _, lost, summary = compact(conv.messages, conv.cut_at(event_cut), "")

    assert not kept_only & set(lost)
    assert not kept_only & set(_extract_pruned_skill_names(summary))


@given(name=_SKILL_NAMES)
def test_failed_skill_view_loses_nothing(name: str) -> None:
    conv = build([Event("load", name, ok=False), Event("demoted", name, ok=False)])
    assert _collect_ghosted_skill_names(conv.messages) == []


# --- active/protected skills follow the Phase-1 rule -------------------------------------------------------


@settings(deadline=None)
@given(evts=events(min_size=1, max_size=20), data=st.data())
def test_protected_skills_follow_the_recent_or_tail_rule(evts: list[Event], data: st.DataObject) -> None:
    conv = build(evts)
    total = len(conv.messages)
    boundary = data.draw(st.integers(min_value=-2, max_value=total + 2))
    threshold = min(max(0, total - _SKILL_PRUNE_RECENT_WINDOW), max(0, boundary))
    tail_user_texts = [
        m["content"].lower() for m in conv.messages[max(0, boundary):] if m["role"] == "user" and m["content"]
    ]
    sites = [(conv.starts[i], e.name.lower()) for i, e in enumerate(evts) if e.is_skill_view]

    protected = _collect_protected_skill_names(conv.messages, boundary)

    def mentioned(name: str) -> bool:
        # A mention is the whole skill name, not a substring of a longer
        # word: "digital" does not mention "git", "pdfs" does not
        # mention "pdf", "git-workflow" does not mention "git", and
        # "gitár" does not mention "git" — but CJK/kana flanks are
        # boundaries, so "请使用git继续" does mention "git".
        def flank(ch: str) -> bool:
            if ch in "_-":
                return True
            if not ch.isalnum():
                return False
            return not (
                "\u3040" <= ch <= "\u30ff"
                or "\u3400" <= ch <= "\u4dbf"
                or "\u4e00" <= ch <= "\u9fff"
                or "\uf900" <= ch <= "\ufaff"
                or "\U00020000" <= ch <= "\U0002fa1f"
            )

        for t in tail_user_texts:
            start = t.find(name)
            while start != -1:
                end = start + len(name)
                if (start == 0 or not flank(t[start - 1])) and (
                    end == len(t) or not flank(t[end])
                ):
                    return True
                start = t.find(name, start + 1)
        return False

    expected = {name for idx, name in sites if idx >= threshold or mentioned(name)}
    assert protected == expected
    # Anything loaded inside the recent window survives whatever the token boundary says.
    assert {name for idx, name in sites if idx >= total - _SKILL_PRUNE_RECENT_WINDOW} <= protected


@given(name=_SKILL_NAMES, filler=st.integers(min_value=_SKILL_PRUNE_RECENT_WINDOW, max_value=30))
def test_old_unmentioned_skill_is_not_protected_but_a_tail_mention_protects_it(name: str, filler: int) -> None:
    chat = [Event("chat_user", text="…"), Event("chat_assistant", text="…")] * filler
    old = build([Event("load", name), *chat])
    boundary = len(old.messages) - 2
    assert _collect_protected_skill_names(old.messages, boundary) == set()

    mentioned = build([Event("load", name), *chat, Event("chat_user", text=f"use {name.upper()} again")])
    assert _collect_protected_skill_names(mentioned.messages, len(mentioned.messages) - 1) == {name.lower()}


def test_tail_mention_must_be_the_whole_skill_name() -> None:
    chat = [Event("chat_user", text="continue"), Event("chat_assistant", text="done")] * 10
    cases = [
        ("git", "digital notes", False),
        ("git", "use GIT again", True),
        ("pdf", "export pdfs", False),
        ("pdf", "PDF, please", True),
        ("git", "use git-workflow again", False),
        ("git-workflow", "use git-workflow again", True),
        ("my_skill", "run my_skill2 please", False),
        ("git", "/git please", True),
        ("git", "gitár notes", False),
        ("git", "请使用git继续", True),
        ("git", "gitを使って", True),
    ]
    for name, text, keep in cases:
        rows = build([Event("load", name), *chat, Event("chat_user", text=text)]).messages
        protected = _collect_protected_skill_names(rows, len(rows) - 1)
        assert (name in protected) == keep, (name, text, protected)


def test_protected_skills_of_empty_transcript_is_empty() -> None:
    assert _collect_protected_skill_names([], 0) == set()


# --- markers are idempotent across repeated compactions ----------------------------------------------------


@settings(deadline=None)
@given(evts=events(min_size=1), data=st.data(), base=_PLAIN_TEXT)
def test_markers_are_idempotent_across_repeated_compactions(evts: list[Event], data: st.DataObject, base: str) -> None:
    conv = build(evts)
    messages, cut = conv.messages, conv.cut_at(data.draw(st.integers(min_value=0, max_value=len(evts))))
    messages, seen, summary = compact(messages, cut, base)
    for _ in range(data.draw(st.integers(min_value=1, max_value=4))):
        # Later cuts always include the previous summary row; the summarizer echoes the previous summary.
        cut = data.draw(st.integers(min_value=1, max_value=len(messages)))
        messages, lost, summary = compact(messages, cut, summary)
        assert lost[: len(seen)] == seen  # markers carried by the summary row keep their order
        seen = lost
        assert all(summary.count(_skill_pruned_marker(name)) == 1 for name in seen)
        assert _reinject_pruned_skill_markers(summary, seen) == summary

    # Compacting only the summary row again is a fixpoint.
    again, lost, same = compact(messages, 1, summary)
    assert (lost, same) == (seen, summary)
    assert again[0] == messages[0]


@given(
    summary=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n#.-", min_size=0, max_size=200),
    skills=st.lists(_SKILL_NAMES, min_size=0, max_size=6, unique=True),
)
def test_reinject_pruned_skill_markers_is_idempotent_and_complete(summary: str, skills: list[str]) -> None:
    once = _reinject_pruned_skill_markers(summary, skills)
    for name in skills:
        assert _skill_pruned_marker(name) in once
    assert _reinject_pruned_skill_markers(once, skills) == once


@given(
    base=_PLAIN_TEXT,
    repeats=st.lists(st.tuples(_SKILL_NAMES, st.integers(min_value=1, max_value=4)), min_size=1, max_size=4),
    lost=st.lists(_SKILL_NAMES, max_size=4, unique=True),
)
def test_reinject_leaves_one_marker_per_skill_however_often_it_was_marked(
    base: str, repeats: list[tuple[str, int]], lost: list[str],
) -> None:
    """A summary listing one stub per load of a skill (the deterministic fallback) keeps only the first marker."""
    stubs = [f"{i}. [skill_view] name={name} (5,000 chars) {_skill_pruned_marker(name)}"
             for i, (name, times) in enumerate(repeats) for _ in range(times)]
    summary = _reinject_pruned_skill_markers(base + "\n" + "\n".join(stubs), lost)
    for name in {name for name, _ in repeats} | set(lost):
        assert summary.count(_skill_pruned_marker(name)) == 1
    assert summary.startswith(base)
    for name in {name for name, _ in repeats}:  # a dropped repeat leaves its stub line in place
        assert summary.count(f"name={name} (5,000 chars)") == sum(times for n, times in repeats if n == name)


def test_a_paraphrased_marker_and_the_canonical_one_leave_one_canonical_marker() -> None:
    """A paraphrased marker (still naming the skill to reload) followed by the canonical one is one marker."""
    skill = "git-workflow"
    paraphrase = f"[SKILL_PRUNED: body dropped, reload with skill_view(name='{skill}') before continuing]"
    summary = _reinject_pruned_skill_markers(f"## Goal\nx\n- {paraphrase}\n- {_skill_pruned_marker(skill)}", [skill])
    assert summary.count(_skill_pruned_marker(skill)) == 1
    assert _extract_pruned_skill_names(summary) == [skill]
    assert summary.count("[SKILL_PRUNED:") == 1


def test_a_marker_repeated_in_the_task_snapshot_survives_snapshot_grounding() -> None:
    """The summarizer marks a skill in Historical Task Snapshot and again in Completed Actions. Grounding replaces
    the snapshot section, so the surviving marker must be the one outside it (zero-mock: the real compressor's
    summary path with its one model call answering a fixed text)."""
    from agent.compaction.context_compressor import ContextCompressor
    from session_rules.turns import HISTORICAL_TASK_HEADING

    skill = "git-workflow"
    marker = _skill_pruned_marker(skill)
    reply = (f"{HISTORICAL_TASK_HEADING}\nUser asked to fix it. {marker}\n\n"
             f"## Completed Actions\n1. loaded the skill {marker}\n")

    class _Scripted(ContextCompressor):
        def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
            return reply

    comp = _Scripted(model="test-model", config_context_length=100_000, quiet_mode=True)
    turns = [{"role": "user", "content": "fix the flaky test"},
             {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                 "name": "skill_view", "arguments": json.dumps({"name": skill})}}]},
             {"role": "tool", "tool_call_id": "c1", "content": marker}]
    summary = comp._generate_summary(turns)
    assert summary is not None
    assert summary.count(marker) == 1, summary


# --- lean-tail sections ------------------------------------------------------------------------------------


@given(
    session_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=32),
    region_len=st.integers(min_value=1, max_value=10_000),
)
def test_recovery_footer_contains_session_id_and_count(session_id: str, region_len: int) -> None:
    footer = _build_recovery_footer(session_id, region_len)
    assert session_id in footer
    assert str(region_len) in footer
    assert _build_recovery_footer("", region_len) == ""


@given(
    prefix=st.sampled_from(["[System:", "[CONTEXT", "[PRIOR CONTEXT", "[OUT-OF-BAND", "Cronjob Response:"]),
    body=st.text(max_size=60),
)
def test_synthetic_user_row_recognizes_known_scaffolding_prefixes(prefix: str, body: str) -> None:
    assert _synthetic_user_row(f"{prefix} {body}") is True
    assert _synthetic_user_row("   ") is True


def test_build_anchor_index_returns_str() -> None:
    out = _build_anchor_index([{"role": "user", "content": "See PR #176781 and /tmp/foo.py"}])
    assert isinstance(out, str)
