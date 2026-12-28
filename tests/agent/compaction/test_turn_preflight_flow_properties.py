"""Property tests for the turn preflight flow: the convergence guard, screenshot masking and the idle reference.

Zero mocks: real ``TurnCompactionGuard`` objects driven by generated tool rounds against an independent
reference model, and real transcripts for the pure helpers.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from agent.compaction.turn.preflight_flow import (
    MIN_LINE_CHARS,
    NOVEL_MIN_CHARS,
    NOVEL_MIN_FRACTION,
    PAUSE_STRIKES,
    TurnCompactionGuard,
    _mask_screenshot_paths,
    idle_reference_timestamp,
)


class _Host:
    """The one host surface the guard calls: ``_emit_warning``."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def _emit_warning(self, text: str) -> None:
        self.warnings.append(text)


# Plain-text tool lines: lowercase words, so no JSON, envelope, or repeat-read prefixes apply.
_words = st.text(alphabet="abcdefghij ", min_size=1, max_size=40)
_lines = st.lists(_words, min_size=0, max_size=8)
_rows = st.lists(_lines, min_size=0, max_size=3)


def _normalized(line: str) -> str:
    return " ".join(line.split())


def _tool_rows(rows: list[list[str]]) -> list[dict]:
    return [{"role": "tool", "content": "\n".join(lines)} for lines in rows]


class GuardMachine(RuleBasedStateMachine):
    """The guard against a reference: exact line sets instead of hashed fingerprints."""

    def __init__(self) -> None:
        super().__init__()
        self.guard = TurnCompactionGuard()
        self.host = _Host()
        self.seen: set[str] = set()
        self.novel = 0
        self.total = 0
        self.strikes = 0
        self.paused = False
        self.ever_paused = False

    @rule(rows=_rows, noise=st.lists(st.sampled_from(["assistant", "user", "system"]), max_size=2))
    def observe(self, rows: list[list[str]], noise: list[str]) -> None:
        self.guard.observe_tool_rows(_tool_rows(rows) + [{"role": role, "content": "x" * 80} for role in noise])
        for lines in rows:
            in_row: set[str] = set()
            for raw in lines:
                for part in raw.splitlines() or [raw]:
                    line = _normalized(part)
                    if len(line) < MIN_LINE_CHARS or line in in_row:
                        continue
                    in_row.add(line)
                    self.total += len(line)
                    if line not in self.seen:
                        self.novel += len(line)
                        self.seen.add(line)

    @rule(elective=st.booleans(), committed=st.booleans())
    def note(self, elective: bool, committed: bool) -> None:
        self.guard.note_compaction(self.host, elective=elective, committed=committed)
        if not elective or not committed:
            return
        if self.total < NOVEL_MIN_CHARS:
            self.novel = self.total = 0
            return
        progressed = self.novel >= NOVEL_MIN_CHARS and self.novel >= self.total * NOVEL_MIN_FRACTION
        self.novel = self.total = 0
        self.strikes = 0 if progressed else self.strikes + 1
        if self.strikes >= PAUSE_STRIKES:
            self.paused = True

    @invariant()
    def matches_reference(self) -> None:
        assert self.guard.strikes == self.strikes
        assert self.guard.paused == self.paused

    @invariant()
    def pause_is_sticky_and_warns_once(self) -> None:
        if self.ever_paused:
            assert self.guard.paused
        self.ever_paused = self.ever_paused or self.guard.paused
        assert len(self.host.warnings) == int(self.guard.paused)


GuardMachine.TestCase.settings = settings(max_examples=150, stateful_step_count=30, deadline=None)
TestGuardMachine = GuardMachine.TestCase


@settings(max_examples=150, deadline=None)
@given(rows=st.lists(st.lists(st.text(alphabet="klmnopqrst ", min_size=MIN_LINE_CHARS, max_size=60),
                              min_size=1, max_size=10), min_size=1, max_size=4))
def test_pure_re_reads_pause_after_exactly_pause_strikes_cycles(rows: list[list[str]]) -> None:
    """Re-reading the same output every cycle never counts as progress: once the first read is scored,
    each re-read cycle that carries enough output strikes, and the PAUSE_STRIKES-th one pauses."""
    guard, host = TurnCompactionGuard(), _Host()
    guard.observe_tool_rows(_tool_rows(rows))
    guard.note_compaction(host, elective=True)
    assert guard.strikes <= 1  # a first read repeating itself across rows can already strike
    first = guard.strikes
    # What one re-read cycle scores: each row's distinct lines (rows dedupe internally only).
    payload = sum(sum(len(line) for line in {_normalized(raw) for raw in lines} if len(line) >= MIN_LINE_CHARS)
                  for lines in rows)
    for cycle in range(1, PAUSE_STRIKES + 2):
        guard.observe_tool_rows(_tool_rows(rows))
        guard.note_compaction(host, elective=True)
        if payload < NOVEL_MIN_CHARS:
            assert guard.strikes == first and not guard.paused
        else:
            assert guard.strikes == first + cycle
    assert guard.paused == (payload >= NOVEL_MIN_CHARS)


@settings(max_examples=150, deadline=None)
@given(rows=_rows, elective=st.booleans())
def test_uncommitted_or_recovery_compactions_never_score(rows: list[list[str]], elective: bool) -> None:
    guard, host = TurnCompactionGuard(), _Host()
    for _ in range(PAUSE_STRIKES + 1):
        guard.observe_tool_rows(_tool_rows(rows))
        guard.note_compaction(host, elective=elective, committed=False)
        guard.note_compaction(host, elective=False, committed=True)
    assert (guard.strikes, guard.paused, host.warnings) == (0, False, [])


_path_text = st.lists(
    st.one_of(
        st.text(alphabet="abcxyz/._-", max_size=12),
        st.builds(lambda a, b, c: f"{a}screenshot{b}.png{c}", st.text(alphabet="ab/_-", max_size=6),
                  st.text(alphabet="ab/_-.", max_size=6), st.text(alphabet="ab/_-.png", max_size=6)),
        st.sampled_from([" ", "\n", '"', "'", "  "]),
    ),
    max_size=12,
).map("".join)


@settings(max_examples=300, deadline=None)
@given(text=_path_text)
def test_screenshot_masking_is_idempotent_and_keeps_separators(text: str) -> None:
    once = _mask_screenshot_paths(text)
    assert _mask_screenshot_paths(once) == once
    assert [c for c in once if c in " \n\"'"] == [c for c in text if c in " \n\"'"]
    if "screenshot" not in text.lower():
        assert once == text


_valid_ts = st.one_of(st.integers(1, 10**6), st.floats(1e-3, 1e6, allow_nan=False))
_invalid_ts = st.one_of(st.none(), st.booleans(), st.integers(-5, 0), st.floats(-5, 0), st.text(max_size=3))
_row = st.one_of(
    st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant", "tool"]), "timestamp": _valid_ts}),
    st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant", "tool"])},
                          optional={"timestamp": _invalid_ts}),
    st.none(), st.text(max_size=3),
)
_rows_with_ts = st.lists(_row, max_size=12)


def _reference_newest(messages: list, end: int) -> float | None:
    valid = [float(m["timestamp"]) for m in messages[:end] if isinstance(m, dict)
             and type(m.get("timestamp")) in (int, float) and m["timestamp"] > 0]
    return max(valid) if valid else None


@st.composite
def _transcript_and_turn(draw):
    messages = draw(_rows_with_ts)
    idx = draw(st.one_of(st.none(), st.integers(-3, len(messages) + 2)))
    return messages, idx


@settings(max_examples=300, deadline=None)
@given(case=_transcript_and_turn(), tail=_rows_with_ts)
def test_idle_reference_is_the_newest_valid_timestamp_before_the_turn(case, tail: list) -> None:
    messages, idx = case
    end = idx if isinstance(idx, int) and idx >= 0 else len(messages)
    got = idle_reference_timestamp(messages, idx)
    assert got == _reference_newest(messages, end)
    if isinstance(idx, int) and 0 <= idx <= len(messages):
        # Rows after this turn's user message never move the reference.
        assert idle_reference_timestamp(messages + tail, idx) == got
