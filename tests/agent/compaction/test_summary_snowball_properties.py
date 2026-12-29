"""Hypothesis properties: iterative compaction summaries stay bounded and keep code-built sections code-owned (zero mocks).

The summary model is the only stand-in, answered through the ``_call_summary_llm`` seam (as in
``test_pipeline_invariants_properties``); everything else is the shipped ``ContextCompressor``. #169875 / #175354:
the previous summary went back to the summarizer with its code-built sections (anchor index, verbatim user
messages, recovery footer) under "PRESERVE all"; the model copied them, the "append only when the heading is
missing" guard then committed the copy instead of the region's own sections, and the copy grew every compaction.

1. The summarizer never receives a code-built section in the previous summary.
2. Whatever the summarizer writes (an echo of everything it read, a stale copy of a section), every committed
   summary holds each code-built section exactly once, built by code: it quotes the region's newest ask and no
   fabricated quote, and its size has a ceiling that does not depend on how many compactions ran. Holds for a
   reused compressor and for a fresh one per round that rehydrates the previous summary from the transcript.
3. The previous summary's anchors and opening brief are carried by code, so a summarizer that rewrites and drops
   them loses neither; the brief (longer than the per-message cap) survives every compaction whole. No other
   earlier quote is carried: the quotes stay as large as the region's own.
4. A rendered quote section parses back to the quotes it holds (round trip); an error anchor that holds the
   index's joiner comes back whole; stripping code-built sections keeps narrative and quoted headings.
"""

from __future__ import annotations

import functools
import re
import tempfile
from collections.abc import Callable
from typing import Any

import hermes_scope

from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.anchors import _LEAN_ANCHOR_BUDGET_CHARS, _LEAN_ANCHOR_HEADING, build_anchor_index
from agent.compaction.assembly import mark_rows_before_summary
from agent.compaction.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.compaction.skills import (
    _LEAN_OPENING_MESSAGE_MAX_CHARS,
    _LEAN_RECOVERY_HEADING,
    _LEAN_USER_MESSAGE_MAX_CHARS,
    _LEAN_USER_MESSAGES_BUDGET_CHARS,
    _LEAN_USER_MESSAGES_HEADING,
    _build_verbatim_user_section,
    carried_sections,
    without_code_built_sections,
)
from agent.compaction.summary import summary_output_cap
from session_rules.turns import _content_text_for_contains, is_compaction_summary_message

Row = dict[str, Any]
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
SETTINGS = settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])

HEADINGS = (_LEAN_ANCHOR_HEADING, _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)
_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=9)
_SENTENCE = st.lists(_WORD, min_size=1, max_size=10).map(" ".join)


def _isolated_home(test: Callable[..., None]) -> Callable[..., None]:
    """Each generated example in its own Hermes home: ``compress()`` archives under ``<home>/cache/pruned``."""

    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        with tempfile.TemporaryDirectory(prefix="summary-snowball-") as home, hermes_scope.push_state(home=home):
            test(*args, **kwargs)

    return run


# -- summarizer stand-ins --------------------------------------------------------------------------------


def _previous_block(source: str) -> str:
    """The PREVIOUS SUMMARY block of an iterative request ("" on a first compaction)."""
    if "PREVIOUS SUMMARY:\n" not in source:
        return ""
    return source.split("PREVIOUS SUMMARY:\n", 1)[1].split("\n\nNEW TURNS TO INCORPORATE:", 1)[0]


_STALE_SECTIONS = (
    f"\n\n{_LEAN_ANCHOR_HEADING}\nfiles: stale/never_seen.py\n"
    f"\n{_LEAN_USER_MESSAGES_HEADING}\n> STALE FABRICATED QUOTE\n> ## a user's own heading, quoted\n> STALE TAIL\n"
    f"\n{_LEAN_RECOVERY_HEADING}\nThe 999 compacted message(s) remain fully preserved in session history."
)


class EchoingCompressor(ContextCompressor):
    """The shipped compressor; the summary model copies everything it read as the previous summary, adds a
    stale copy of every code-built section when ``fabricate``, then writes a new paragraph."""

    fabricate = False
    rewrite_only = False  # a model that writes only fresh narrative (drops the previous sections)
    sources: list[str]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        source = _content_text_for_contains(messages[-1].get("content"))
        self.sources.append(source)
        previous = "" if self.rewrite_only else _previous_block(source)
        fabricated = _STALE_SECTIONS if self.fabricate else ""
        return f"{previous}{fabricated}\n\n## Goal\nround {len(self.sources)} work continues.".lstrip()


def _compressor(**flags: Any) -> EchoingCompressor:
    c = EchoingCompressor(model="test/model", threshold_percent=0.5, protect_first_n=1, protect_last_n=1,
                          quiet_mode=True, config_context_length=100_000, tail_mode="lean")
    c.sources = []
    c.on_session_start("summary-snowball")
    for key, value in flags.items():
        setattr(c, key, value)
    return c


# -- oracles (independent of the parser under test) ------------------------------------------------------


def _heading_count(text: str, heading: str) -> int:
    return len(re.findall(rf"(?m)^{re.escape(heading)}[ \t]*$", text))


def _section(text: str, heading: str) -> str:
    match = re.search(rf"(?ms)^{re.escape(heading)}[ \t]*$(.*?)(?=^## |\Z)", text)
    return match.group(1) if match else ""


def _ceiling(c: ContextCompressor) -> int:
    """A committed summary's size ceiling: prefix, the capped model body, the code-built section budgets (quote
    prefixes and labels at most double the quoted chars), and fixed scaffolding (snapshot, notes, footer)."""
    return (len(SUMMARY_PREFIX) + summary_output_cap(c.max_summary_tokens) + _LEAN_ANCHOR_BUDGET_CHARS
            + 2 * _LEAN_USER_MESSAGES_BUDGET_CHARS + 6_000)


def _round(i: int, ask: str, size: int) -> list[Row]:
    return [
        {"role": "user", "content": f"ask {i}: {ask} " + "y" * size},
        {"role": "assistant", "content": f"answer {i} touched src/round{i}/mod{i}.py and #9{i:03d}1"},
    ]


# -- 1 + 2: code-built sections are code-owned and the summary stays bounded ------------------------------


@SLOW
@given(asks=st.lists(_SENTENCE, min_size=2, max_size=7), size=st.sampled_from((40, 3_000, 9_000)),
       fabricate=st.booleans())
@_isolated_home
def test_iterative_compactions_keep_sections_code_owned_and_bounded(asks, size, fabricate):
    c = _compressor(fabricate=fabricate)
    for i, ask in enumerate(asks):
        summary = c._generate_summary(_round(i, ask, size))
        assert summary is not None
        assert not any(h in _previous_block(c.sources[-1]) for h in HEADINGS)
        assert [_heading_count(summary, h) for h in HEADINGS] == [1, 1, 1]
        quotes = _section(summary, _LEAN_USER_MESSAGES_HEADING)
        assert f"ask {i}: {ask}" in quotes
        # Carried: only the opening brief (round 0's ask); the earlier regions' other asks live in the narrative.
        assert re.findall(r"(?m)^> ask (\d+):", quotes) == [str(i), *(["0"] if i else [])]
        assert "STALE" not in summary and "stale/never_seen.py" not in summary
        assert "The 999 compacted message(s)" not in summary
        assert len(summary) <= _ceiling(c)


@st.composite
def _transcript_rounds(draw: st.DrawFn) -> list[list[Row]]:
    rounds = []
    for i in range(draw(st.integers(2, 5))):
        rows: list[Row] = []
        for j in range(draw(st.integers(3, 5))):
            rows += _round(i * 10 + j, draw(_SENTENCE), draw(st.sampled_from((40, 2_000, 6_000))))
        rounds.append(rows)
    return rounds


@SLOW
@given(rounds=_transcript_rounds(), fresh=st.booleans(), fabricate=st.booleans())
@_isolated_home
def test_compress_rounds_commit_one_bounded_copy_of_each_section(rounds, fresh, fabricate):
    # Through compress(): the previous summary comes back from the transcript's summary row. ``fresh`` builds a new
    # compressor every round, so it is rehydrated from that row only (a restart), never from compressor memory.
    c = _compressor(fabricate=fabricate)
    rows: list[Row] = [{"role": "system", "content": "sys"}]
    for i, new_rows in enumerate(rounds):
        if fresh and i:
            c = _compressor(fabricate=fabricate)
        rows = c.compress(rows + new_rows + [{"role": "user", "content": f"keep going {i}"}], force=True)
        summaries = [_content_text_for_contains(r.get("content")) for r in rows if is_compaction_summary_message(r)]
        assert len(summaries) == 1
        summary = summaries[0]
        if i:
            assert not any(h in _previous_block(c.sources[-1]) for h in HEADINGS)
        assert [_heading_count(summary, h) for h in HEADINGS] == [1, 1, 1]
        assert "STALE FABRICATED QUOTE" not in summary
        assert len(summary) <= _ceiling(c)


# -- 3: carry by code -----------------------------------------------------------------------------------


@SLOW
@given(brief_size=st.integers(_LEAN_USER_MESSAGE_MAX_CHARS + 1, _LEAN_OPENING_MESSAGE_MAX_CHARS - 100),
       newer=st.integers(2, 5), rewrite_only=st.booleans())
@_isolated_home
def test_opening_brief_and_previous_anchors_survive_every_compaction(brief_size, newer, rewrite_only):
    # Newer asks of the per-message cap each fill the 24K quote budget; the brief is longer than that cap.
    c = _compressor(rewrite_only=rewrite_only)
    brief = ("BRIEF must keep constraint alpha " * (brief_size // 33 + 1))[:brief_size].strip()
    c._generate_summary([{"role": "user", "content": brief}, {"role": "assistant", "content": "on it; see #77701"}])
    for i in range(newer):
        # Seven newer asks at the per-message cap overfill the quote budget: the brief keeps its reserved room.
        region = [row for j in range(7) for row in _round(i, f"next step {j}", _LEAN_USER_MESSAGE_MAX_CHARS)]
        summary = c._generate_summary(region)
        assert brief in _section(summary, _LEAN_USER_MESSAGES_HEADING)
        anchors = _section(summary, _LEAN_ANCHOR_HEADING)
        assert "#77701" in anchors and f"#9{i:03d}1" in anchors


@SETTINGS
@given(texts=st.lists(st.lists(_SENTENCE, min_size=1, max_size=3).map("\n".join), min_size=1, max_size=6, unique=True),
       old=st.integers(0, 6))
def test_quote_section_round_trips_through_the_carry_parser(texts, old):
    # Rows older than the previous summary render under the OLD label; the parser returns each quote with its label.
    rows = [{"role": "user", "content": t} for t in texts]
    marked = mark_rows_before_summary(rows[:old], {"role": "user", "content": "summary"}) + rows[old:]
    section = _build_verbatim_user_section(marked)
    carried = carried_sections("## Goal\nnarrative" + section)
    assert [(q.text, q.old) for q in carried.quotes] == [(t, i < old) for i, t in reversed(list(enumerate(texts)))]
    # Carried quotes rebuild the identical section.
    assert _build_verbatim_user_section([], carried=carried.quotes) == section


@SETTINGS
@given(older=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True),
       carried=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True),
       newer=st.lists(_SENTENCE, min_size=1, max_size=3, unique=True))
def test_carried_quotes_sit_between_older_and_newer_region_rows(older, carried, newer):
    # Region rows marked older than the previous summary predate its quotes; the other region rows are newer.
    older, carried, newer = ([f"{tag} {t}" for t in texts] for tag, texts in (("o", older), ("c", carried), ("n", newer)))
    previous = carried_sections(_build_verbatim_user_section([{"role": "user", "content": t} for t in carried]))
    region = mark_rows_before_summary([{"role": "user", "content": t} for t in older], {"role": "user", "content": "s"})
    region += [{"role": "user", "content": t} for t in newer]
    rebuilt = carried_sections(_build_verbatim_user_section(region, carried=previous.quotes))
    assert [q.text for q in rebuilt.quotes] == [*reversed(newer), *reversed(carried), *reversed(older)]


@SETTINGS
@given(names=st.lists(st.sampled_from(("ValueError", "KeyError", "ConnectionError", "Exception")), min_size=1, max_size=4),
       details=st.lists(st.lists(_WORD, min_size=1, max_size=3).map(", ".join), min_size=4, max_size=4))
def test_anchor_errors_with_the_joiner_survive_the_carry_whole(names, details):
    # build_anchor_index joins a category's values with ", ", which an error message may hold; the read side
    # (anchor_index_entries) must return each value whole, and a rebuild from the carried values lists it again.
    errors = list(dict.fromkeys(f"{name}: {detail}" for name, detail in zip(names, details)))
    index = build_anchor_index("\n".join(errors * 2))  # each listed with its (x2) count
    carried = carried_sections("## Goal\nnarrative" + index).anchors.splitlines()
    assert [e for e in carried if e in errors] == list(reversed(errors))  # ranked newest first on a tie
    rebuilt = carried_sections("## Goal\nn" + build_anchor_index("\n".join(carried))).anchors.splitlines()
    assert set(errors) <= set(rebuilt)


@SETTINGS
@given(narrative=st.lists(_SENTENCE, min_size=1, max_size=4).map("\n".join), after=_SENTENCE)
def test_stripping_code_built_sections_keeps_narrative_and_quoted_headings(narrative, after):
    quoted = f"> {_LEAN_ANCHOR_HEADING}"  # a quoted heading is content
    body = f"## Goal\n{narrative}\n{quoted}"
    text = body + _STALE_SECTIONS + f"\n## Critical Context\n{after}"
    stripped = without_code_built_sections(text)
    assert stripped == f"{body}\n\n## Critical Context\n{after}"
    assert without_code_built_sections(stripped) == stripped
    assert all(_heading_count(stripped, h) == 0 for h in HEADINGS)

