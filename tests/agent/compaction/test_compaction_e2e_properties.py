"""End-to-end property harness for compaction: zero mocks, real SQLite, both compaction paths.

Random multi-turn conversations (parallel tool rounds of mixed output sizes, ``skill_view`` loads, mid-tool
steers, provider overflow errors that state a context window, ``/new`` resets) are played turn by turn through
one ``CompactionSession`` driving the real ``ContextCompressor``:

* **live/sync**: ``before_request`` admits a pass and ``CompactionSession.run`` summarizes inline;
* **background/instant**: ``prepared_compaction.maybe_prepare`` runs a real ``PreparedCompaction`` pass on a
  worker thread at each tool batch and turn end, and the next admitted pass splices that summary.

Every committed pass is written in place to a real store from ``open_persistence``; each example gets its own
``TemporaryDirectory`` (seeded from a pristine schema copy), so no writable database state crosses examples.
The only stand-in is the summary model: ``_call_summary_llm`` calls a tiny deterministic summarizer, so no
network call is made. Six invariants are checked after every turn and every compaction:

1. tool-pair integrity   2. role alternation   3. current ask verbatim
4. monotonicity          5. no double-fire     6. skill and session durability
"""

from __future__ import annotations

import functools
import itertools
import json
import shutil
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule, run_state_machine_as_test

from agent.compaction.assembly import AFTER_SUMMARY_LABEL, BEFORE_SUMMARY_LABEL
from agent.compaction.conversation_compression_archive import commit_compaction
from agent.compaction.guard import GuardSnapshot, Trigger
from agent.compaction.prepared_compaction import (
    PREPARE_BAND_RATIO,
    PreparedCompaction,
    forget_for_agent,
    maybe_prepare,
)
from agent.compaction.session import CompactionOutcome, CompactionReport, CompactionSession, ContextEngineAdapter
from agent.compaction.stubs import _skill_pruned_marker
from agent.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from agent.prompt_builder import steer_user_row
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import (
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
    stamp_message_uid,
)
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

Row = dict[str, Any]

_SYSTEM = "You are a coding agent. Use tools to inspect and change the repository."
_SKILLS = ("git-workflow", "pytest-runner", "deploy-checklist")
_TOOLS = ("terminal", "read_file", "search_files")
_OUTPUT_CHARS = {"small": 160, "medium": 2_400, "large": 14_000}
_BEFORE_SUMMARY_KEY = "_before_previous_summary"  # summarizer-window copies only; must never reach output rows
_THREAD_JOIN_SECONDS = 20.0


# -- the summary model ------------------------------------------------------------------------------------


@dataclass
class SummarizerScript:
    """The deterministic summary model. ``fail`` makes every call raise (a provider outage)."""

    fail: bool = False
    calls: int = 0

    def __call__(self, prompt: Sequence[Mapping[str, Any]]) -> str:
        self.calls += 1
        if self.fail:
            raise RuntimeError("summary provider unavailable (scripted outage)")
        return (
            "## Goal\nContinue the user's current task.\n"
            f"## Progress\nCondensed {len(prompt)} summarizer prompt rows deterministically."
        )


class DeterministicCompressor(ContextCompressor):
    """The shipped compressor, with its single summary-model call answered by ``summarizer``."""

    summarizer: Callable[[Sequence[Mapping[str, Any]]], str]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        return self.summarizer(messages)


@dataclass
class HostAgent:
    """The attributes the turn loop's ``maybe_prepare`` hook reads off the agent that owns the compressor."""

    context_compressor: DeterministicCompressor
    session_id: str
    compression_enabled: bool = True
    platform: str = "cli"
    api_mode: str = "chat_completions"
    provider: str = ""
    base_url: str = ""
    api_key: str = ""
    _persist_disabled: bool = False
    _delegate_depth: int = 0
    _oneshot_session: bool = False
    codex_responses_native_compaction: bool = False


# -- per-example store ------------------------------------------------------------------------------------


_TEMPLATE_DIRS: list[tempfile.TemporaryDirectory[str]] = []  # alive for the process; read-only after creation


@functools.cache
def _pristine_store() -> Path:
    """A freshly migrated, never-written ``state.db``; examples copy it so each opens a private store fast."""
    holder = tempfile.TemporaryDirectory(prefix="compaction-e2e-template-")
    _TEMPLATE_DIRS.append(holder)
    home = Path(holder.name)
    store = open_persistence(profile_scope(home=home), eager=True)
    store.close()
    return home / "state.db"


# -- conversation generators ------------------------------------------------------------------------------


@dataclass(frozen=True)
class CallSpec:
    tool: str
    size: str
    skill: str | None = None


@dataclass(frozen=True)
class RoundSpec:
    calls: tuple[CallSpec, ...]
    steer: str | None = None


@dataclass(frozen=True)
class TurnSpec:
    ask: str
    rounds: tuple[RoundSpec, ...]
    overflow_window: int | None = None  # the provider rejects this turn's first request, stating this window
    summarizer_down: bool | None = False  # None keeps whatever the summary model's state already is
    reset_after: bool = False  # the user types /new after this turn


_words = st.lists(st.sampled_from(("fix", "the", "flaky", "deploy", "test", "cache", "router", "schema", "logs",
                                   "retry", "config", "parser", "build", "migration")), min_size=3, max_size=8)
_sentences = _words.map(" ".join)
_calls = st.one_of(
    st.builds(CallSpec, tool=st.sampled_from(_TOOLS), size=st.sampled_from(tuple(_OUTPUT_CHARS))),
    st.builds(CallSpec, tool=st.just("skill_view"), size=st.just("large"), skill=st.sampled_from(_SKILLS)),
)
_rounds = st.builds(
    RoundSpec,
    calls=st.lists(_calls, min_size=1, max_size=3).map(tuple),
    steer=st.one_of(st.none(), st.none(), st.none(), _sentences),
)
_turns = st.builds(
    TurnSpec,
    ask=_sentences,
    rounds=st.lists(_rounds, min_size=0, max_size=3).map(tuple),
    overflow_window=st.one_of(*([st.none()] * 5), st.integers(min_value=8_000, max_value=160_000)),
    summarizer_down=st.sampled_from((False,) * 7 + (True,)),
    reset_after=st.sampled_from((False,) * 7 + (True,)),
)
conversations = st.lists(_turns, min_size=1, max_size=6)
context_windows = st.sampled_from((32_000, 48_000, 64_000))
# After the warm-up has a prepared pass running, the first turn neither resets nor fails the summary model
# (either would throw the prepared summary away before any compaction could splice it); later turns draw
# from the full strategy, overflows, outages and /new included.
_first_prepared_turn = st.builds(
    TurnSpec, ask=_sentences, rounds=st.lists(_rounds, min_size=1, max_size=3).map(tuple),
)
background_conversations = st.tuples(_first_prepared_turn, st.lists(_turns, min_size=0, max_size=3)).map(
    lambda parts: [parts[0], *parts[1]],
)
# Closes every background example: three large outputs always carry the prompt over the threshold.
_CLOSING_TURN = TurnSpec("now run the whole test suite", (RoundSpec((CallSpec("terminal", "large"),) * 3),))


# -- invariants on a transcript ---------------------------------------------------------------------------


def _text(row: Mapping[str, Any]) -> str:
    content = row.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _call_ids(row: Mapping[str, Any]) -> list[str]:
    return [str(tc.get("id")) for tc in row.get("tool_calls") or [] if isinstance(tc, dict)]


def _visible_role(row: Mapping[str, Any]) -> str | None:
    """The role a strict alternation template counts: tool rows and tool-call rows are exempt."""
    role = row.get("role")
    if role in ("tool", "system") or (role == "assistant" and row.get("tool_calls")):
        return None
    return str(role)


def _is_summary(row: Mapping[str, Any]) -> bool:
    return bool(row.get(COMPRESSED_SUMMARY_METADATA_KEY))


def _is_standalone_summary(row: Mapping[str, Any]) -> bool:
    """A summary row of its own (not one folded into a carried tail row)."""
    return _is_summary(row) and _text(row).rstrip().endswith(_SUMMARY_END_MARKER)


def _model_text(row: Mapping[str, Any]) -> str:
    """The row's text as the model reads it: its ``api_content`` sidecar when set, else its content."""
    sidecar = row.get("api_content")
    return sidecar if isinstance(sidecar, str) and sidecar else _text(row)


def _carried_text(row: Mapping[str, Any]) -> str:
    """The row's own words as the model reads them (its ``api_content`` sidecar when set): for a tail row the
    summary was merged into, the text outside the summary."""
    text = _model_text(row)
    if not _is_summary(row):
        return text
    after = text.split(_SUMMARY_END_MARKER, 1)[1] if _SUMMARY_END_MARKER in text else ""
    before = text.split(_MERGED_SUMMARY_DELIMITER, 1)[0] if _MERGED_SUMMARY_DELIMITER in text else ""
    return before + "\n" + after


def check_tool_pairs(rows: Sequence[Mapping[str, Any]], *, before: Sequence[Mapping[str, Any]] = ()) -> None:
    """Invariant 1: each tool-call row is followed at once by exactly its results, no tool row is orphaned,
    and a parallel round from *before* survives whole or not at all."""
    i = 0
    while i < len(rows):
        row = rows[i]
        if row.get("role") == "tool":
            raise AssertionError(f"orphan tool row at {i}: {row.get('tool_call_id')!r}")
        ids = _call_ids(row) if row.get("role") == "assistant" else []
        if ids:
            results = []
            j = i + 1
            while j < len(rows) and rows[j].get("role") == "tool":
                results.append(str(rows[j].get("tool_call_id")))
                j += 1
            assert sorted(results) == sorted(ids), f"round at {i} calls {ids} but is followed by results {results}"
            i = j
            continue
        i += 1
    surviving = {cid for row in rows for cid in _call_ids(row)}
    for row in before:
        ids = set(_call_ids(row))
        if ids and ids & surviving:
            assert ids <= surviving, f"parallel round {sorted(ids)} was split: only {sorted(ids & surviving)} kept"


def check_role_alternation(rows: Sequence[Mapping[str, Any]]) -> None:
    """Invariant 2: no two adjacent assistant text replies, no standalone summary next to a same-role row, and
    no summarizer-only before-summary marker in the output."""
    visible = [(i, role) for i, row in enumerate(rows) if (role := _visible_role(row)) is not None]
    for (i, a), (j, b) in itertools.pairwise(visible):
        assert not (a == b == "assistant"), f"adjacent assistant replies at rows {i} and {j}"
        for idx, other_idx, other in ((i, j, b), (j, i, a)):
            if _is_standalone_summary(rows[idx]):
                assert rows[idx]["role"] != other, f"summary row {idx} sits next to same-role row {other_idx}"
    for i, row in enumerate(rows):
        assert _BEFORE_SUMMARY_KEY not in row, f"row {i} leaked the internal before-summary key"
        text = _text(row)
        assert BEFORE_SUMMARY_LABEL not in text and AFTER_SUMMARY_LABEL not in text, f"row {i} leaked a label"


def check_current_asks(rows: Sequence[Mapping[str, Any]], asks: Sequence[str], *, strict: bool = False) -> None:
    """Invariant 3: the active turn's newest user words (its ask, or the latest mid-tool steer) stay actionable:
    verbatim as a user row's own words at or after the newest summary, never only quoted inside it. Every
    earlier ask or steer of the turn survives verbatim somewhere (a carried row, or the summary's verbatim
    user quotes). See ``test_original_ask_survives_a_later_steer`` for the stricter form."""
    if not asks:
        return
    summaries = [i for i, row in enumerate(rows) if _is_summary(row)]
    start = summaries[-1] if summaries else 0
    carried = [_carried_text(row) for row in rows[start:] if row.get("role") == "user"]
    for ask in asks if strict else asks[-1:]:
        assert any(ask in text for text in carried), f"current user words not actionable: {ask[:80]!r}"
    everything = "\n".join(_model_text(row) for row in rows)
    for ask in asks:
        assert ask in everything, f"user words of the active turn lost: {ask[:80]!r}"


def _skill_loads(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """``skill name -> [tool-call id, ...]`` for every ``skill_view`` call in *rows*."""
    loads: dict[str, list[str]] = {}
    for row in rows:
        for tc in row.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "skill_view":
                loads.setdefault(json.loads(fn.get("arguments") or "{}").get("name", ""), []).append(str(tc["id"]))
    return loads


def check_skill_markers(
    rows: Sequence[Mapping[str, Any]], before: Sequence[Mapping[str, Any]], pruned_earlier: set[str],
) -> None:
    """Invariant 6a: every skill pruned from the middle in this session, in this pass or any earlier one, is
    named by exactly one ``[SKILL_PRUNED: name]`` marker while no load of it is back in the transcript, and
    no row names a skill twice, the deterministic fallback summary (summary model down) included. Updates
    *pruned_earlier* with the skills this pass pruned."""
    live = _skill_loads(rows)
    pruned_now = {skill for skill in _skill_loads(before) if skill not in live}
    pruned_earlier |= pruned_now
    output = "\n".join(_text(row) for row in rows)
    for skill in pruned_earlier | set(live):
        marker = _skill_pruned_marker(skill)
        if skill not in live:
            count = output.count(marker)
            when = "in this pass" if skill in pruned_now else "by an earlier pass"
            assert count == 1, f"skill {skill!r} pruned {when}, marked {count}x"
        # A kept load whose body the tail demoted carries its own marker; no row names a skill twice.
        for i, row in enumerate(rows):
            assert _text(row).count(marker) <= 1, f"row {i} marks skill {skill!r} more than once"


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a stored row must keep: role, text, the result's call id, and each call's id, name and arguments."""
    calls = tuple(
        (str(tc.get("id")), (tc.get("function") or {}).get("name"), (tc.get("function") or {}).get("arguments"))
        for tc in row.get("tool_calls") or [] if isinstance(tc, dict)
    )
    return (row.get("role"), _text(row).strip(), row.get("tool_call_id"), calls)


# -- the harness ------------------------------------------------------------------------------------------


class Conversation:
    """One chat: a private store, the shipped compressor, one ``CompactionSession``, the live rows."""

    def __init__(self, context_length: int, *, prepare_ahead: bool, strict_asks: bool = False) -> None:
        self.strict_asks = strict_asks
        self._dir = tempfile.TemporaryDirectory(prefix="compaction-e2e-")
        home = Path(self._dir.name)
        shutil.copyfile(_pristine_store(), home / "state.db")
        self.db = open_persistence(profile_scope(home=home), eager=True)
        self.summarizer = SummarizerScript()
        self.comp = DeterministicCompressor(model="test-model", config_context_length=context_length, quiet_mode=True)
        self.comp.summarizer = self.summarizer
        if prepare_ahead:
            self.comp.prepared_compaction = PreparedCompaction()
        self.initial_policy = self.comp.policy
        self.session = CompactionSession(self.initial_policy)
        self.engine = ContextEngineAdapter(self.comp)
        self.mono = 1_000.0
        self.sessions = 0
        self.n_calls = 0
        self.compactions: list[CompactionReport] = []
        self.triggers: list[Trigger] = []
        self.splices = 0
        self.windows: list[int] = [self.session.policy.context_length]
        self._start_session()

    # -- lifecycle ----------------------------------------------------------------------------------------

    def _start_session(self) -> None:
        self.sessions += 1
        self.sid = f"e2e-{self.sessions}"
        seed_session(self.db, self.sid, "cli", model="test-model")
        self.comp.bind_session_state(session_db=self.db, session_id=self.sid, persistence=self.db)
        self.agent = HostAgent(self.comp, self.sid)
        self.rows: list[Row] = [{"role": "system", "content": _SYSTEM}]
        self.asks: list[str] = []
        self.pruned_skills: set[str] = set()  # every skill a pass of this session pruned from the middle

    def close(self) -> None:
        state = self.comp.prepared_compaction
        if state is not None:
            state.discard("test teardown", "session_boundary")
        self.db.close()
        self._dir.cleanup()

    def new_session(self) -> None:
        """``/new``: the host forgets the prepared summary, resets the compressor and the session latches."""
        forget_for_agent(self.agent)
        self.comp.on_session_reset()
        self.session.reset()
        check_reset(self)
        self._start_session()

    # -- the turn loop ------------------------------------------------------------------------------------

    def _append(self, *rows: Row) -> None:
        # Like the live agent, a message's uid is minted once onto its dict before the first write, so a later
        # compaction rewrite carries the same identity and a reload can dedupe it.
        for row in rows:
            stamp_message_uid(row)
        self.rows.extend(rows)
        seed_messages(self.db, self.sid, *rows)

    def _tokens(self) -> int:
        return estimate_messages_tokens_rough(self.rows)

    def warm_to_prepare_band(self) -> None:
        """Completed one-round turns until the prompt sits inside the prepare band, below the threshold; each
        turn is smaller than the band, so the prompt cannot jump past it. The
        turn-end hook of the turn that lands in the band starts the prepared pass (with prepared-compaction
        state), over a window of earlier turns big enough for its summary to be worth splicing."""
        threshold = self.comp.threshold_tokens
        band_floor = int(threshold * (1 - PREPARE_BAND_RATIO))
        # Medium outputs keep each turn (~2K tokens) under the narrowest band (12% of 27K) and give the window
        # enough rows that it extends past the head and the 20-row recent floor.
        medium = RoundSpec((CallSpec("search_files", "medium"),) * 3)
        part = 0
        while self._tokens() < band_floor:
            part += 1
            self.play(TurnSpec(f"read part {part} of the repository before changing anything", (medium,)))
        assert not self.compactions and self._tokens() < threshold, "warm-up overshot the prepare band"

    def play(self, turn: TurnSpec) -> None:
        if turn.summarizer_down is not None:
            self.summarizer.fail = turn.summarizer_down
        user = {"role": "user", "content": turn.ask}
        self.asks = [turn.ask]
        self._append(user)
        overflow = turn.overflow_window
        for spec in turn.rounds:
            self.request(overflow)
            overflow = None
            self._append(*self._round(spec))
            if spec.steer is not None:
                self.asks.append(spec.steer)
                self._append(steer_user_row(spec.steer))
            self.prepare("tool-batch")
            self.check()
        self.request(overflow)
        self._append({"role": "assistant", "content": f"Done with: {turn.ask}"})
        self.prepare("turn-end")
        self.check()
        if turn.reset_after:
            self.new_session()

    def _round(self, spec: RoundSpec) -> list[Row]:
        calls, results = [], []
        for call in spec.calls:
            self.n_calls += 1
            cid = f"call_{self.sessions}_{self.n_calls}"
            args = {"name": call.skill} if call.skill else {"path": f"src/module_{self.n_calls}.py"}
            calls.append({"id": cid, "type": "function", "function": {"name": call.tool, "arguments": json.dumps(args)}})
            head = f"# Skill: {call.skill}\n" if call.skill else f"{call.tool} {cid}:\n"
            line = f"{cid} line of output for {call.tool}\n"
            body = (head + line * (_OUTPUT_CHARS[call.size] // len(line) + 1))[: _OUTPUT_CHARS[call.size]]
            results.append({"role": "tool", "tool_call_id": cid, "content": body})
        return [{"role": "assistant", "content": "", "tool_calls": calls}, *results]

    def prepare(self, origin: str) -> None:
        """The turn loop's prepared-compaction hook, then wait for its pass (it summarizes on a worker thread)."""
        thread = maybe_prepare(self.agent, self.rows, origin=origin)
        if isinstance(thread, threading.Thread):
            thread.join(_THREAD_JOIN_SECONDS)
            assert not thread.is_alive(), "prepared-compaction pass did not finish"

    def request(self, overflow_window: int | None) -> None:
        """One model request: the elective check, or a provider overflow that states a window."""
        self.mono += 5.0
        tokens = self._tokens()
        if overflow_window is not None:
            before = self.session.policy.context_length
            message = (f"This model's maximum context length is {overflow_window} tokens. However, your messages "
                       f"resulted in {max(tokens, overflow_window + 1)} tokens.")
            policy, decision = self.session.on_overflow(message, tokens, now_monotonic=self.mono, now_wall=self.mono)
            check_window_shrinks(before, policy.context_length, overflow_window)
            self.windows.append(policy.context_length)
            assert decision.reason is None or not decision.reason.startswith("cooldown"), decision
            if decision.allow:
                self.compact(Trigger.OVERFLOW)
        else:
            decision = self.session.before_request(tokens, now_monotonic=self.mono, now_wall=self.mono)
            if decision.allow:
                self.compact(Trigger.PRE_API)
        # The provider answered: its prompt count is what the prepared-compaction band reads.
        self.comp.update_from_response({"prompt_tokens": self._tokens(), "completion_tokens": 50})

    def compact(self, trigger: Trigger) -> None:
        before = [dict(row) for row in self.rows]
        before_tokens = estimate_messages_tokens_rough(before)
        state = self.comp.prepared_compaction
        spliced_before = state.spliced_attempt_id if state is not None else None
        report = self.session.run(self.rows, trigger=trigger, engine=self.engine, now_monotonic=self.mono,
                                  now_wall=self.mono)
        self.compactions.append(report)
        self.triggers.append(trigger)
        if report.changed:
            telemetry = self.comp._last_compression_telemetry or {}
            if telemetry.get("prepared_summary") or (state is not None and state.spliced_attempt_id != spliced_before):
                self.splices += 1
            # The system prompt is the host's, rebuilt per request: like production, never store it as a row.
            commit_compaction(None, self.db, self.sid, [row for row in report.messages if row.get("role") != "system"])
            self.rows = report.messages
            check_monotonic(report, before_tokens, estimate_messages_tokens_rough(self.rows))
            check_tool_pairs(self.rows, before=before)
            check_skill_markers(self.rows, before, self.pruned_skills)
        else:
            assert [_row_key(r) for r in report.messages] == [_row_key(r) for r in before], "refused pass changed rows"
        check_no_double_fire(self, report)
        self.check()

    # -- invariants on the whole conversation -------------------------------------------------------------

    def check(self) -> None:
        check_tool_pairs(self.rows)
        check_role_alternation(self.rows)
        check_current_asks(self.rows, self.asks, strict=self.strict_asks)
        check_store_matches(self)
        for older, newer in itertools.pairwise(self.windows):
            assert newer <= older, f"stated window grew: {self.windows}"


def check_window_shrinks(before: int, after: int, stated: int) -> None:
    """Invariant 4b: a stated window is adopted only when smaller; the window never grows."""
    assert after <= before, f"on_overflow grew the window {before} -> {after}"
    assert after == min(before, stated), f"stated {stated} over {before} gave {after}"


def check_monotonic(report: CompactionReport, before_tokens: int, after_tokens: int) -> None:
    """Invariant 4a: a committed pass never leaves more estimated tokens than it replaced."""
    assert report.after_tokens <= report.before_tokens, report
    assert after_tokens <= before_tokens, f"committed pass grew the transcript {before_tokens} -> {after_tokens}"


def check_no_double_fire(chat: Conversation, report: CompactionReport) -> None:
    """Invariant 5: after a committed pass the elective check stays quiet until the threshold is crossed again;
    after a cooldown arm it stays quiet at any size, while an overflow still bypasses the cooldown."""
    session = chat.session
    probe = CompactionSession(session.policy)  # query a copy: the live latches stay exactly as the pass left them
    probe.guard_snapshot = session.guard_snapshot
    now = chat.mono
    after = estimate_messages_tokens_rough(report.messages)
    if report.changed and after < session.policy.threshold:
        decision = probe.before_request(after, now_monotonic=now, now_wall=now)
        assert not decision.allow, f"compaction re-fired right after a committed pass ({after} tokens)"
    if report.outcome in (CompactionOutcome.FALLBACK, CompactionOutcome.ABORTED):
        assert session.guard_snapshot.summary_failure_cooldown_until > now, "failed summary armed no cooldown"
        decision = probe.before_request(max(after, session.policy.threshold) * 4, now_monotonic=now, now_wall=now)
        assert not decision.allow, "elective compaction re-fired inside the summary cooldown"
        overflow = probe.evaluate_guard(Trigger.OVERFLOW, now_monotonic=now, now_wall=now)
        assert overflow.reason is None or not overflow.reason.startswith("cooldown"), overflow


def check_store_matches(chat: Conversation) -> None:
    """Invariant 6b: the store's active rows are exactly the live rows after the host's system prompt, which is
    never stored (a stored system row is a divergence)."""
    stored = [_row_key(row) for row in conversation(chat.db, chat.sid)]
    live = [_row_key(row) for row in chat.rows[1:]]
    assert chat.rows[0].get("role") == "system", "the live transcript lost its system prompt"
    assert stored == live, f"store diverged from the live transcript ({len(stored)} vs {len(live)} rows)"


def check_reset(chat: Conversation) -> None:
    """Invariant 6c: ``reset`` wipes every latch, counter and learned window; the prepared state is empty."""
    session = chat.session
    assert session.guard_snapshot == GuardSnapshot(), f"reset kept latches: {session.guard_snapshot}"
    assert session.compaction_count == 0 and session.last_prompt_tokens == 0, "reset kept counters"
    assert session.policy is chat.initial_policy, "reset kept a learned window"
    state = chat.comp.prepared_compaction
    if state is not None:
        assert not state.has_running_pass() and state._entry is None and state._pending is None
    huge = session.policy.threshold * 4
    probe = CompactionSession(session.policy)
    probe.guard_snapshot = session.guard_snapshot
    assert probe.before_request(huge, now_monotonic=chat.mono, now_wall=chat.mono).allow, "a latch survived reset"
    chat.windows = [session.policy.context_length]


def _play(context_length: int, turns: Sequence[TurnSpec], *, prepare_ahead: bool) -> Conversation:
    chat = Conversation(context_length, prepare_ahead=prepare_ahead)
    try:
        for turn in turns:
            chat.play(turn)
    finally:
        chat.close()
    return chat


_E2E_SETTINGS = settings(
    max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# -- property tests ---------------------------------------------------------------------------------------


@_E2E_SETTINGS
@given(context_length=context_windows, turns=conversations)
def test_live_sync_compaction_holds_every_invariant(context_length: int, turns: list[TurnSpec]) -> None:
    _play(context_length, turns, prepare_ahead=False)


def test_background_prepared_compaction_holds_every_invariant() -> None:
    """Each example warms the chat into the prepare band (a real background pass starts), plays generated turns
    and a closing turn that crosses the threshold, so the admitted pass can splice the prepared summary."""
    splices: list[int] = []

    @_E2E_SETTINGS
    @given(context_length=context_windows, turns=background_conversations)
    def run(context_length: int, turns: list[TurnSpec]) -> None:
        chat = Conversation(context_length, prepare_ahead=True)
        try:
            chat.warm_to_prepare_band()
            for turn in (*turns, _CLOSING_TURN):
                chat.play(turn)
        finally:
            chat.close()
        splices.append(chat.splices)

    run()
    spliced = sum(1 for count in splices if count)
    assert spliced * 2 >= len(splices), f"only {spliced} of {len(splices)} examples spliced a prepared summary"


def _heavy_turns(n: int, *, skill_first: bool = True) -> list[TurnSpec]:
    turns = []
    for t in range(n):
        calls = [CallSpec("skill_view", "large", _SKILLS[0])] if skill_first and t == 1 else []
        calls += [CallSpec("terminal", "large"), CallSpec("read_file", "large")]
        turns.append(TurnSpec(ask=f"turn {t}: fix the flaky deploy test", rounds=(
            RoundSpec(tuple(calls)), RoundSpec((CallSpec("search_files", "medium"),), steer=f"also check logs {t}"),
        )))
    return turns


def test_background_pass_is_adopted_and_spliced() -> None:
    """The background path really runs: a prepared summary is spliced by a later admitted pass."""
    chat = _play(48_000, _heavy_turns(6), prepare_ahead=True)
    assert chat.splices >= 1, [r.outcome for r in chat.compactions]
    assert any(r.outcome is CompactionOutcome.COMPACTED for r in chat.compactions)


def test_live_path_compacts_and_marks_the_pruned_skill() -> None:
    """The live path really runs, and a skill loaded early is pruned from the middle with one marker."""
    chat = Conversation(32_000, prepare_ahead=False)
    try:
        for turn in _heavy_turns(6):
            chat.play(turn)
        assert chat.splices == 0
        assert any(r.outcome is CompactionOutcome.COMPACTED for r in chat.compactions)
        assert sum(_text(r).count(_skill_pruned_marker(_SKILLS[0])) for r in chat.rows) == 1
    finally:
        chat.close()


def test_pruned_skill_marker_survives_a_second_compaction() -> None:
    """A skill pruned by one pass, and never reloaded, keeps its single marker through the next passes."""
    chat = Conversation(32_000, prepare_ahead=False)
    try:
        for turn in _heavy_turns(8):
            chat.play(turn)
        marker = _skill_pruned_marker(_SKILLS[0])
        committed = [r for r in chat.compactions if r.changed]
        assert len(committed) >= 2, [r.outcome for r in chat.compactions]
        assert _SKILLS[0] in chat.pruned_skills and _SKILLS[0] not in _skill_loads(chat.rows)
        first_marked = next(i for i, r in enumerate(committed) if any(marker in _text(row) for row in r.messages))
        assert first_marked < len(committed) - 1, "the skill was not pruned before the last pass"
        assert sum(_text(row).count(marker) for row in chat.rows) == 1
    finally:
        chat.close()


def test_summary_outage_arms_cooldown_and_overflow_still_recovers() -> None:
    """A failed summary commits behind the fallback and arms the cooldown; the overflow that follows fires
    through that cooldown and itself commits a recovery pass."""
    chat = Conversation(32_000, prepare_ahead=False)
    try:
        for turn in _heavy_turns(6, skill_first=False):
            chat.play(TurnSpec(turn.ask, turn.rounds, summarizer_down=True))
        assert CompactionOutcome.FALLBACK in [r.outcome for r in chat.compactions]
        assert chat.session.guard_snapshot.summary_failure_cooldown_until > chat.mono + 5.0, "no cooldown armed"
        seen = len(chat.compactions)
        chat.play(TurnSpec("now finish the migration", (RoundSpec((_LARGE,)),), overflow_window=20_000,
                           summarizer_down=True))
        final = list(zip(chat.triggers[seen:], chat.compactions[seen:], strict=True))
        assert final and final[0][0] is Trigger.OVERFLOW, final
        recovery = final[0][1]
        assert recovery.changed and recovery.outcome is CompactionOutcome.FALLBACK, recovery
        assert recovery.after_tokens < recovery.before_tokens
        assert chat.windows[-1] == 20_000
    finally:
        chat.close()


_LARGE = CallSpec("terminal", "large")
_GIT_SKILL = CallSpec("skill_view", "large", "git-workflow")


@pytest.mark.parametrize("context_length", [32_000, 48_000])
def test_original_ask_survives_a_later_steer(context_length: int) -> None:
    rounds = (RoundSpec((_LARGE, _LARGE), steer="also check the logs"), *([RoundSpec((_LARGE,) * 3)] * 4))
    chat = Conversation(context_length, prepare_ahead=False, strict_asks=True)
    try:
        chat.play(TurnSpec("fix the flaky deploy test", rounds))
    finally:
        chat.close()


_REPLY_LEAD = "Done with: "  # the scripted assistant's closing reply quotes the ask
_LIVE_ONLY_SURFACES = frozenset({"desktop /messages active", "session.history"})


def _assert_shown_once(chat: Conversation, words: Sequence[str]) -> None:
    """Every user-visible transcript read of the session after a reload (session history and resume through the
    TUI projection, the desktop pages, the CLI resume recap, the timeline) shows each of *words* exactly once."""
    from tests.agent.test_compaction_inflight_restatement_display import _surface_texts

    for surface, texts in _surface_texts(chat.db, chat.sid).items():
        shown = [" ".join(text.split()) for text in texts if not text.startswith(_REPLY_LEAD)]
        counts = [sum(text.count(w) for text in shown) for w in words]
        # The active page holds only the live rows, so a compacted message is missing there, never doubled.
        expected = [min(c, 1) for c in counts] if surface in _LIVE_ONLY_SURFACES else [1] * len(words)
        assert counts == expected, (surface, list(words), counts, shown)


@pytest.mark.parametrize("context_length", [32_000, 48_000])
def test_a_correcting_steer_is_restated_with_the_ask_it_corrects(context_length: int) -> None:
    """Ask "fix and push", steer "do not push", later steer "also check lint": whenever a pass restates the ask,
    the correction comes back with it (never the instruction alone), all three stay actionable once each and
    in the order the user sent them, and a reload through the store shows each user message exactly once."""
    ask, correction, later = "fix and push", "do not push", "also check lint"
    rounds = (RoundSpec((_LARGE, _LARGE), steer=correction), RoundSpec((_LARGE,) * 3),
              RoundSpec((_LARGE, _LARGE), steer=later), *([RoundSpec((_LARGE,) * 3)] * 4))
    chat = Conversation(context_length, prepare_ahead=False, strict_asks=True)
    orig_compact = chat.compact

    def compact(trigger: Trigger) -> None:
        orig_compact(trigger)
        start = max(i for i, row in enumerate(chat.rows) if _is_summary(row))
        carried = "\n".join(_carried_text(row) for row in chat.rows[start:] if row.get("role") == "user")
        sent = [words for words in (ask, correction, later) if words in chat.asks]
        assert [carried.count(words) for words in sent] == [1] * len(sent), (sent, carried[-600:])
        assert sorted(sent, key=carried.index) == sent, "restated out of order"
        _assert_shown_once(chat, sent)

    chat.compact = compact  # type: ignore[method-assign]
    try:
        chat.play(TurnSpec(ask, rounds))
        assert chat.compactions, "the turn never compacted"
    finally:
        chat.close()


@pytest.mark.parametrize("context_length", [32_000, 48_000])
def test_reload_after_a_steered_compaction_shows_each_user_message_once(context_length: int) -> None:
    rounds = (RoundSpec((_LARGE, _LARGE), steer="also check the logs"), *([RoundSpec((_LARGE,) * 3)] * 4))
    chat = Conversation(context_length, prepare_ahead=False, strict_asks=True)
    try:
        chat.play(TurnSpec("read the readme", (RoundSpec((_LARGE,)),)))
        chat.play(TurnSpec("fix the flaky deploy test", rounds))
        assert chat.compactions, "the turn never compacted"
        _assert_shown_once(chat, ("read the readme", "fix the flaky deploy test", "also check the logs"))
    finally:
        chat.close()


def test_fallback_summary_marks_each_pruned_skill_once() -> None:
    turns = [TurnSpec("load the skills", (RoundSpec((_LARGE,) * 3), RoundSpec((_GIT_SKILL, _LARGE)),
                                         RoundSpec((_GIT_SKILL, _LARGE)))),
             *[TurnSpec(t.ask, t.rounds, summarizer_down=True) for t in _heavy_turns(5, skill_first=False)]]
    chat = Conversation(48_000, prepare_ahead=False)
    try:
        for turn in turns:
            chat.play(turn)
        fallback = [r for r in chat.compactions if r.outcome is CompactionOutcome.FALLBACK]
        assert fallback, [r.outcome for r in chat.compactions]
        marker = _skill_pruned_marker("git-workflow")
        assert max(_text(row).count(marker) for row in chat.rows) == 1
    finally:
        chat.close()


# -- state machine ----------------------------------------------------------------------------------------


@dataclass
class MachineLedger:
    """What the state-machine runs actually did, so the test can prove every path was exercised."""

    rules: dict[str, int]
    splices: dict[bool, int]
    compactions: int = 0
    resets_after_compaction: int = 0
    outage_passes: int = 0


class CompactionChatMachine(RuleBasedStateMachine):
    """Interleaved turns, overflows, outages and ``/new`` on one chat, live or background. Every run opens on a
    chat warmed into the prepare band, so the first turn compacts and the other rules act on real state."""

    ledger = MachineLedger(rules={}, splices={})
    chat: Conversation

    def _ran(self, rule_name: str) -> None:
        self.ledger.rules[rule_name] = self.ledger.rules.get(rule_name, 0) + 1

    @initialize(context_length=context_windows, prepare_ahead=st.booleans())
    def open_chat(self, context_length: int, prepare_ahead: bool) -> None:
        self.chat = Conversation(context_length, prepare_ahead=prepare_ahead)
        self.chat.warm_to_prepare_band()

    @rule(turn=_turns)
    def user_turn(self, turn: TurnSpec) -> None:
        self._ran("user_turn")
        seen = len(self.chat.compactions)
        self.chat.play(TurnSpec(turn.ask, turn.rounds, turn.overflow_window, summarizer_down=None))
        if self.chat.summarizer.fail:
            self.ledger.outage_passes += len(self.chat.compactions) - seen

    @rule(ask=_sentences, stated=st.integers(min_value=8_000, max_value=160_000))
    def provider_overflow(self, ask: str, stated: int) -> None:
        """A new user message whose very first request the provider rejects, stating a window."""
        self._ran("provider_overflow")
        self.chat.play(TurnSpec(ask, (), overflow_window=stated, summarizer_down=None))

    @rule()
    def slash_new(self) -> None:
        self._ran("slash_new")
        if self.chat.compactions:
            self.ledger.resets_after_compaction += 1
        self.chat.new_session()
        self.chat.check()

    @rule(down=st.booleans())
    def summary_model(self, down: bool) -> None:
        self._ran("summary_model")
        self.chat.summarizer.fail = down  # held across later turns: play() keeps it (summarizer_down=None)

    @invariant()
    def transcript_holds(self) -> None:
        if hasattr(self, "chat"):
            self.chat.check()

    def teardown(self) -> None:
        if hasattr(self, "chat"):
            self.chat.close()
            prepared = self.chat.comp.prepared_compaction is not None
            self.ledger.splices[prepared] = self.ledger.splices.get(prepared, 0) + self.chat.splices
            self.ledger.compactions += len(self.chat.compactions)


def test_compaction_chat_state_machine() -> None:
    """Run the machine, then prove each rule ran on real state and both compaction paths were exercised."""
    CompactionChatMachine.ledger = ledger = MachineLedger(rules={}, splices={})
    run_state_machine_as_test(CompactionChatMachine, settings=settings(
        max_examples=8, stateful_step_count=6, deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    ))
    assert set(ledger.rules) == {"user_turn", "provider_overflow", "slash_new", "summary_model"}, ledger
    assert ledger.compactions and ledger.resets_after_compaction and ledger.outage_passes, ledger
    assert set(ledger.splices) == {False, True} and ledger.splices[True] >= 1, ledger
    assert ledger.splices[False] == 0, ledger
