"""Zero-mock Hypothesis properties: dated summaries, idle-compaction guards, the overflow warning, lost save acks."""

# == Round 2, worker d: dated summaries, idle-compaction guards, the blocked-overflow warning, lost save acks ==
#
# Replaces, with zero-mock properties:
#   * tests/agent/test_context_compressor_temporal_anchoring.py (deleted; patched ``hermes_time.now`` and
#     ``call_llm``);
#   * the four tests of tests/agent/test_idle_compaction_lock_and_guards.py (deleted; its ``_prep_idle_agent`` /
#     ``_run_prologue`` helpers now live in tests/agent/test_idle_compaction_reference.py, their only user);
#   * tests/agent/test_turn_context_overflow_warning.py (deleted; drove ``build_turn_context`` with ``_FakeAgent``
#     and pinned the estimate and the preflight gate with ``patch``);
#   * tests/agent/test_turn_input_saved_before_compaction.py (deleted; patched the store's ``append_batch`` /
#     ``read_transcript`` to commit a save and then raise).
#
# Every agent example builds a real ``AIAgent`` routed to a loopback ``FakeLLMServer`` (one module-scoped server,
# reset per example) with the real ``ContextCompressor`` the agent builds from its own ``config.yaml`` and a private
# real SQLite store (a copy of a pristine migrated ``state.db``) inside its own ``TemporaryDirectory``, bound with
# ``bind_profile_scope``. Turns run through ``AIAgent.run_conversation``; nothing in production is patched.
#
# Stand-ins, each at a boundary:
#   * the model server and the summariser behind it (network): scripted answers carrying the provider usage a turn
#     reports, and a summary for every summary request (auto-title requests answered at once);
#   * a host log pipeline that raises (logging boundary): ``_d_FailingLogSink``, a ``logging.Filter`` on the
#     ``hermes_time`` logger. A zone name the database does not hold (``HERMES_TIMEZONE``) makes the real clock log
#     its fallback warning, and the raising sink turns that into an exception out of ``hermes_time.now()``: the
#     clock failure, reached with no patched clock (a zone database entry cannot make ``datetime.now`` raise);
#   * another process sharing the session (process boundary): the compression lease it holds, the summary-failure
#     cooldown and the anti-thrash strike count it recorded are written through the real store API, the same rows a
#     second agent or a restarted process leaves behind;
#   * ``_d_Engine``, a real ``ContextEngine`` plugin subclass that implements only ``should_compress`` (plugin);
#   * a ``pre_llm_call`` callback in the real plugin manager's hook table that adds context (plugin);
#   * SQLite's own connection hooks on the store's writer connection (``set_trace_callback`` /
#     ``set_progress_handler``; ``database.journal_mode: delete`` keeps reads on that connection): an interrupt
#     raised as a COMMIT returns, after it committed, is a save whose acknowledgement was lost (a real
#     ``OperationalError`` with the row durable), and an interrupted read is a store that cannot answer.
#
# Properties:
#   D1. The summary prompt carries the temporal-anchoring rule dated in the configured zone (server-local for a zone
#       the database does not hold); when the clock raises the rule is omitted, the structured template is still
#       sent and the summary still comes back.
#   D2. The idle trigger fires once after the idle window (with its idle status line before the compaction) and is a
#       strict no-op for the turn whenever a guard says no: a lease another holder owns (left untouched), a recorded
#       summary-failure cooldown, a tripped anti-thrash breaker, or a transcript that has not grown since the last
#       pass produced it. A no-op means no summary request, no rotation, the history sent as it was and this turn's
#       ask anchored and saved once.
#   D3. Over the threshold while a cooldown blocks compression, the turn warns exactly once per block (later blocked
#       turns stay quiet); once the cooldown lapses while still over the threshold the turn compresses and re-arms
#       the warning, so the next block warns again. A tripped breaker is reported by the turn-start gate itself.
#       Under the threshold a live cooldown never warns, even when the gate runs its full estimate.
#   D4. A plugin engine's default ``should_compress_info`` is ``(should_compress(tokens), None)``.
#   D5. The blocked-overflow warning reaches a DM verbatim on every gateway platform.
#   D6. A first save of the turn's input that committed but raised is read back before anything else is written:
#       every summary request finds the input saved exactly once, a store that cannot answer that read makes turn
#       start skip, and the turn ends with one row carrying the plugin's context.
#
# Covered elsewhere (cited, not duplicated): the ``stall_interrupted`` backoff a cancelled summary records after
# the idle window (tests/agent/test_compression_stall_deterministic_fallback.py, deleted) is
# ``test_c3_stall_interrupt_backoff`` in tests/agent/compaction/test_compaction_d6d_properties/
# test_commit_fence_and_stall.py; its deterministic ladder is in test_compaction_d6b_attempt_storage_properties.py.

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
import zoneinfo
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import HISTORICAL_TASK_HEADING, ContextCompressor
from agent.compaction.conversation_compression import (
    CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE,
    IDLE_COMPACTION_STATUS_TEMPLATE,
)
from agent.context_engine import ContextEngine
from agent.runtime_scope import bind_profile_scope
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session

_d_SID = "r2-d-session"
_d_MARK = "summarization agent creating a context checkpoint"
_d_SUMMARY = "## Goal\nKeep going.\n## Progress\nEarlier turns were condensed. " + "detail " * 40
_d_ANCHOR = "TEMPORAL ANCHORING: The current date is "
_d_WARN_PREFIX = CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.split("{", 1)[0]
_d_IDLE_PREFIX = IDLE_COMPACTION_STATUS_TEMPLATE.split("{", 1)[0]
# Agent examples run real turns against a real store; shrinking would replay dozens of them, so a failure reports
# the first falsifying example unshrunk. Every edge cell is a parameter or a pinned ``@example``.
_d_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_d_SLOW = settings(max_examples=2, deadline=None, phases=_d_PHASES,
                   suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])


@pytest.fixture(scope="module")
def d_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(scope="module")
def d_pristine() -> Iterator[Path]:
    """A freshly migrated, never-written ``state.db``; each example copies it into its own directory."""
    with tempfile.TemporaryDirectory(prefix="r2-d-template-") as tmp:
        open_persistence(profile_scope(home=Path(tmp)), eager=True).close()
        yield Path(tmp) / "state.db"


@pytest.fixture
def d_srv(d_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    """Explicit (never autouse): run from a private cwd; each example writes its own home."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return d_llm


# -- harness ---------------------------------------------------------------------------------------------------


def _d_aux(record: dict[str, Any]) -> Text:
    """The summariser: a summary for a summary request, an immediate title for anything else."""
    text = json.dumps(record["body"].get("messages", ""))
    return Text(_d_SUMMARY) if _d_MARK in text.lower() else Text("A title")


def _d_summary_requests(srv: FakeLLMServer) -> list[dict[str, Any]]:
    return [b for b in srv.aux_requests() if _d_MARK in json.dumps(b.get("messages", "")).lower()]


def _d_config(compression: str, extra: str = "") -> str:
    return ("compression:\n  prepare_ahead: false\n" + compression
            + "auxiliary:\n  title_generation:\n    enabled: false\n" + extra)


@dataclass
class _d_Chat:
    srv: FakeLLMServer
    db: Any
    agent: Any
    statuses: list[tuple[str, str]] = field(default_factory=list)

    def turn(self, ask: str, history: list[dict[str, Any]], *answers: Text) -> dict[str, Any]:
        self.srv.requests.clear()
        self.statuses.clear()
        self.srv.push(*answers)
        return self.agent.run_conversation(ask, conversation_history=history, task_id=_d_SID)

    def warnings(self) -> list[str]:
        return [text for kind, text in self.statuses if kind == "warn" and text.startswith(_d_WARN_PREFIX)]


@contextmanager
def _d_chat(srv: FakeLLMServer, pristine: Path, compression: str, *, prior: Any = None,
            extra: str = "") -> Iterator[_d_Chat]:
    """A real agent on the loopback with a private store; ``prior(db)`` writes what another process left behind."""
    from run_agent import AIAgent

    srv.reset(aux=_d_aux)
    with tempfile.TemporaryDirectory(prefix="r2-d-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        write_hermes_home(home, srv.base_url, extra_config=_d_config(compression, extra))
        shutil.copyfile(pristine, home / "state.db")
        with bind_profile_scope(home):
            db = open_persistence(profile_scope(home=home), eager=True)
            try:
                seed_session(db, _d_SID, "cli")
                if prior is not None:
                    prior(db)
                chat = _d_Chat(srv, db, None)
                chat.agent = AIAgent(
                    base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model=MODEL_ID,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                    session_id=_d_SID, persistence=db,
                    status_callback=lambda kind, text: chat.statuses.append((kind, str(text))),
                )
                yield chat
                chat.agent.close()
            finally:
                db.close()


_d_WORDS = st.tuples(
    st.sampled_from(["deploy", "schema", "billing", "router", "cache", "parser", "ledger", "queue"]),
    st.integers(min_value=0, max_value=9_999),
).map(lambda t: f"{t[0]} {t[1]}")


def _d_rows(n: int, words: str, chars: int, *, stamp: float | None = None) -> list[dict[str, Any]]:
    """``n`` alternating rows of about ``chars`` characters; ``stamp`` dates the newest row (one second apart)."""
    rows = []
    for i in range(n):
        row: dict[str, Any] = {"role": "user" if i % 2 == 0 else "assistant",
                               "content": f"{i}: " + " ".join([words] * max(1, chars // (len(words) + 1)))}
        if stamp is not None:
            row["timestamp"] = stamp - (n - 1 - i)
        rows.append(row)
    return rows


def _d_reported_usage(body: dict[str, Any]) -> int:
    return len(json.dumps(body.get("messages", []))) // 4


def _d_contents(messages: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [(m["role"], m.get("content")) for m in messages if m.get("role") in ("user", "assistant")]


# -- D1. temporal anchoring --------------------------------------------------------------------------------------


class _d_FailingLogSink(logging.Filter):
    """A host log pipeline that raises on every record it is handed."""

    def filter(self, record: logging.LogRecord) -> bool:
        raise OSError("log pipeline unavailable")


@contextmanager
def _d_zone(name: str, *, log_fails: bool) -> Iterator[None]:
    """``HERMES_TIMEZONE`` names ``name`` for the block; ``log_fails`` breaks the clock's warning log."""
    import hermes_time

    previous = os.environ.get("HERMES_TIMEZONE")
    log = logging.getLogger("hermes_time")
    sink = _d_FailingLogSink()
    os.environ["HERMES_TIMEZONE"] = name
    hermes_time.reset_cache()
    if log_fails:
        log.addFilter(sink)
    try:
        yield
    finally:
        log.removeFilter(sink)
        if previous is None:
            os.environ.pop("HERMES_TIMEZONE", None)
        else:
            os.environ["HERMES_TIMEZONE"] = previous
        hermes_time.reset_cache()


# Real IANA zones spanning the date line (+14:00 to -12:00, with half- and quarter-hour offsets).
_d_REAL_ZONES = ["UTC", "Pacific/Kiritimati", "Etc/GMT+12", "Asia/Kolkata", "America/St_Johns", "Asia/Kathmandu",
                 "Australia/Lord_Howe", "Europe/Berlin", "America/Los_Angeles", "Pacific/Chatham"]
# Names the zone database does not hold: the clock logs a warning and falls back to server-local time.
_d_BAD_ZONES = st.integers(min_value=0, max_value=10**6).map(lambda i: f"Nowhere/Zone{i}")
_d_PAIRS = st.lists(st.tuples(_d_WORDS, _d_WORDS), min_size=2, max_size=5)
_d_PINNED_PAIRS = [("deploy 1", "done 1"), ("deploy 2", "done 2")]


@settings(max_examples=12, deadline=None, phases=_d_PHASES,
          suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(zone=st.one_of(st.sampled_from(_d_REAL_ZONES), _d_BAD_ZONES), log_fails=st.booleans(), pairs=_d_PAIRS)
@example(zone="Nowhere/Zone0", log_fails=True, pairs=_d_PINNED_PAIRS)  # the clock raises: the rule is omitted
@example(zone="Nowhere/Zone1", log_fails=False, pairs=_d_PINNED_PAIRS)  # server-local fallback: still dated
@example(zone="Pacific/Kiritimati", log_fails=True, pairs=_d_PINNED_PAIRS)  # a healthy zone never logs
@example(zone="Etc/GMT+12", log_fails=False, pairs=_d_PINNED_PAIRS)
def test_d1_the_summary_prompt_dates_completed_work_or_omits_the_rule_when_the_clock_fails(
    d_srv, zone, log_fails, pairs,
):
    turns = []
    for ask, answer in pairs:
        turns += [{"role": "user", "content": f"do {ask}"}, {"role": "assistant", "content": f"did {answer}"}]
    known = zone in _d_REAL_ZONES
    d_srv.reset(aux=_d_aux)
    with tempfile.TemporaryDirectory(prefix="r2-d-home-", ignore_cleanup_errors=True) as tmp:
        write_hermes_home(Path(tmp), d_srv.base_url, extra_config=_d_config(""))
        with bind_profile_scope(Path(tmp)), _d_zone(zone, log_fails=log_fails):
            compressor = ContextCompressor(model=MODEL_ID, base_url=d_srv.base_url, api_key="sk-fake-e2e",
                                           provider="custom", quiet_mode=True, config_context_length=100_000)

            def today() -> str:
                local = datetime.now(zoneinfo.ZoneInfo(zone)) if known else datetime.now().astimezone()
                return local.strftime("%Y-%m-%d")

            before = today()
            summary = compressor._generate_summary(turns)
            after = today()

    [request] = _d_summary_requests(d_srv)  # compaction was never blocked by the clock
    assert summary and "Earlier turns were condensed" in summary
    prompt = "\n".join(str(m.get("content")) for m in request["messages"])
    assert HISTORICAL_TASK_HEADING in prompt  # the structured template is intact either way
    if log_fails and not known:
        assert "TEMPORAL ANCHORING" not in prompt
        return
    dated = prompt.split(_d_ANCHOR, 1)[1][:10]
    assert dated in {before, after}, (zone, dated, before, after)
    assert f"on {dated}." in prompt  # the worked example is dated the same day


# -- D2. idle compaction and the compression guards --------------------------------------------------------------

_d_IDLE_CONFIG = "  threshold_tokens: 20000\n  idle_compact_after_seconds: {idle}\n"
_d_ASK = "hello again after the break"


def _d_hold_lease(db: Any) -> None:
    assert db.coordination.try_acquire_compression_lock(session_id=_d_SID, holder="pid:other:holder") is True


def _d_cooldown(db: Any) -> None:
    db.messages.record_compression_cooldown(_d_SID, time.time() + 900, "summary model rate-limited")


def _d_breaker(db: Any) -> None:
    db.lineage.set_compression_ineffective_count(_d_SID, 2)


_d_PRIOR = {"fires": None, "lease": _d_hold_lease, "cooldown": _d_cooldown, "breaker": _d_breaker,
            "not_grown": None, "recent": None}


@pytest.mark.parametrize("guard", list(_d_PRIOR))
@_d_SLOW
@given(n=st.integers(min_value=17, max_value=22).map(lambda k: 2 * k), words=_d_WORDS, idle=st.integers(min_value=60, max_value=7_200),
       extra=st.integers(min_value=1, max_value=86_400))
@example(n=34, words="pinned 1", idle=60, extra=1)
def test_d2_idle_trigger_fires_once_and_any_guard_makes_it_a_strict_noop(d_srv, d_pristine, guard, n, words, idle,
                                                                         extra):
    gap = idle + extra if guard != "recent" else max(1, idle - 45)
    with _d_chat(d_srv, d_pristine, _d_IDLE_CONFIG.format(idle=idle), prior=_d_PRIOR[guard]) as chat:
        # The provider reports what it was sent, so the next turn's pressure starts from real usage.
        d_srv.prompt_tokens_fn = _d_reported_usage
        compressor = chat.agent.context_compressor
        history = _d_rows(n, words, 1_400, stamp=time.time() - gap)
        if guard == "not_grown":
            first = chat.turn("first ask", history, Text("first answer"))
            assert len(_d_summary_requests(d_srv)) == 1
            # Precondition: what the pass produced is above the theoretical floor, so only the "has not grown" rule
            # (the last pass's output plus a floor) can stop the next idle resume.
            floor = compressor.threshold_tokens * compressor.summary_target_ratio
            assert compressor.last_compression_rough_tokens > floor
            assert d_srv.main_requests() and _d_reported_usage(d_srv.main_requests()[-1]) > floor
            history = [dict(m, timestamp=time.time() - gap) for m in first["messages"]]
        result = chat.turn(_d_ASK, history, Text("answer after the break"))
        summaries = _d_summary_requests(d_srv)
        idle_lines = [text for kind, text in chat.statuses if text.startswith(_d_IDLE_PREFIX)]
        if guard == "fires":
            assert len(summaries) == 1
            [line] = idle_lines
            assert chat.statuses[0] == ("lifecycle", line), chat.statuses  # announced before the compaction
            assert idle + extra <= int(line[len(_d_IDLE_PREFIX):].split("s", 1)[0]) <= idle + extra + 60
            assert len(result["messages"]) < len(history) + 2
            return
        assert summaries == [], guard
        assert chat.agent.session_id == _d_SID
        if guard == "lease":
            assert chat.db.coordination.get_compression_lock_holder(session_id=_d_SID) == "pid:other:holder"
        if guard in ("not_grown", "recent"):
            assert idle_lines == []
        # The turn ran on its history unchanged, with this turn's ask anchored as the live user row.
        assert _d_contents(result["messages"]) == [*_d_contents(history), ("user", _d_ASK),
                                                   ("assistant", "answer after the break")]
        [sent] = d_srv.main_requests()
        assert _d_contents(sent["messages"]) == [*_d_contents(history), ("user", _d_ASK)]
        assert [m["content"] for m in conversation(chat.db, _d_SID) if m["role"] == "user"].count(_d_ASK) == 1


# -- D3. the blocked-overflow warning ----------------------------------------------------------------------------

_d_THRESHOLD = 40_000


def _d_arm(db: Any, seconds: float) -> None:
    db.messages.record_compression_cooldown(_d_SID, time.time() + seconds, "summary model rate-limited")


@_d_SLOW
@given(words=_d_WORDS, n=st.integers(min_value=18, max_value=22).map(lambda k: 2 * k),
       blocked_turns=st.integers(min_value=1, max_value=2), lapse=st.floats(min_value=1.0, max_value=1.6))
@example(words="pinned 1", n=40, blocked_turns=2, lapse=1.0)
def test_d3_a_blocked_overflow_warns_once_per_block_and_rearms_only_once_compression_ran(
    d_srv, d_pristine, words, n, blocked_turns, lapse,
):
    over = _d_THRESHOLD + 10_000  # provider usage the answers report: over the threshold, inside the window
    with _d_chat(d_srv, d_pristine, f"  threshold_tokens: {_d_THRESHOLD}\n") as chat:
        chat.turn("prime", [], Text("primed", prompt_tokens=over))
        history = _d_rows(n, words, 5_000)
        _d_arm(chat.db, lapse)
        deadline = time.monotonic() + lapse
        warned: list[str] = []
        for i in range(blocked_turns):
            chat.turn(f"blocked {i}", history, Text("still here", prompt_tokens=over))
            assert _d_summary_requests(d_srv) == []
            warned += chat.warnings()
        [warning] = warned  # exactly one warning for the whole block, however many turns it spans
        assert "(cooldown:" in warning
        # The cooldown lapses while the context is still over the threshold: this turn compresses and re-arms.
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.2)  # health: allow HX013 -- the real persisted cooldown must lapse on the wall clock
        chat.turn("after the cooldown", history, Text("compacted", prompt_tokens=over))
        assert len(_d_summary_requests(d_srv)) >= 1
        assert chat.warnings() == []
        # A new block over the threshold warns again.
        _d_arm(chat.db, 900)
        chat.turn("blocked again", history, Text("still here", prompt_tokens=over))
        assert _d_summary_requests(d_srv) == []
        [again] = chat.warnings()
        assert "(cooldown:" in again


@_d_SLOW
@given(words=_d_WORDS, n=st.integers(min_value=18, max_value=22).map(lambda k: 2 * k),
       turns=st.integers(min_value=1, max_value=2))
@example(words="pinned 1", n=36, turns=2)
def test_d3_a_tripped_breaker_over_the_threshold_warns_at_turn_start_once(d_srv, d_pristine, words, n, turns):
    """The anti-thrash breaker (two ineffective compactions on record) is a block only the turn-start gate reports
    on a tool-free turn: the warning is named ``ineffective`` and is not repeated while the block holds."""
    over = _d_THRESHOLD + 10_000
    with _d_chat(d_srv, d_pristine, f"  threshold_tokens: {_d_THRESHOLD}\n", prior=_d_breaker) as chat:
        chat.turn("prime", [], Text("primed", prompt_tokens=over))
        history = _d_rows(n, words, 5_000)
        warned: list[str] = []
        for i in range(turns):
            chat.turn(f"blocked {i}", history, Text("still here", prompt_tokens=over))
            assert _d_summary_requests(d_srv) == []
            warned += chat.warnings()
        [warning] = warned
        assert "(ineffective)" in warning


@_d_SLOW
@given(words=_d_WORDS, n=st.integers(min_value=13, max_value=20).map(lambda k: 2 * k),
       usage=st.integers(min_value=100, max_value=30_000))
@example(words="pinned 1", n=40, usage=30_000)
def test_d3_a_live_cooldown_under_the_threshold_never_warns(d_srv, d_pristine, words, n, usage):
    """More rows than the protected head and tail, so the turn-start gate runs its full estimate, yet under the
    threshold: the live cooldown blocks nothing worth a warning."""
    with _d_chat(d_srv, d_pristine, f"  threshold_tokens: {_d_THRESHOLD}\n") as chat:
        chat.turn("prime", [], Text("primed", prompt_tokens=usage))
        _d_arm(chat.db, 900)
        assert chat.agent.context_compressor.get_active_compression_failure_cooldown()
        compressor = chat.agent.context_compressor
        assert n > compressor.protect_first_n + compressor.protect_last_n + 1  # precondition: the gate estimates
        chat.turn("under the threshold", _d_rows(n, words, 1_500), Text("fine", prompt_tokens=usage))
        assert chat.warnings() == [] and _d_summary_requests(d_srv) == []


# -- D4. a plugin engine's default reason ------------------------------------------------------------------------


class _d_Engine(ContextEngine):
    """A plugin engine that implements only ``should_compress`` and records what it was asked."""

    def __init__(self, verdict: bool) -> None:
        self.verdict = verdict
        self.asked: list[int | None] = []

    @property
    def name(self) -> str:
        return "r2-d-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        self.asked.append(prompt_tokens)
        return self.verdict

    def compress(self, messages, current_tokens=None, focus_topic=None):
        return messages


@given(verdict=st.booleans(), tokens=st.one_of(st.none(), st.integers(min_value=0, max_value=10**7)))
def test_d4_a_plugin_engines_default_reason_delegates_to_should_compress(verdict, tokens):
    engine = _d_Engine(verdict)
    assert engine.should_compress_info(tokens) == (verdict, None)
    assert engine.asked == [tokens]


# -- D5. the warning reaches a DM --------------------------------------------------------------------------------


@given(platform=st.sampled_from(sorted({"telegram", "discord", "whatsapp", "whatsapp_cloud", "slack", "signal",
                                        "mattermost", "matrix", "email", "api_server", "webhook", "msgraph_webhook",
                                        "bluebubbles", "relay", "local"})),
       tokens=st.integers(min_value=1, max_value=10**7), threshold=st.integers(min_value=1, max_value=10**7),
       reason=st.one_of(st.integers(min_value=0, max_value=10**5).map(lambda s: f"cooldown:{s}"),
                        st.just("ineffective"), st.integers(min_value=0, max_value=10**5).map(
                            lambda s: f"structural_backoff:{s}")))
def test_d5_the_blocked_overflow_warning_reaches_a_dm_verbatim(platform, tokens, threshold, reason):
    from gateway.config import Platform
    from gateway.run import _prepare_gateway_status_message

    warning = CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.format(tokens=tokens, threshold=threshold, reason=reason)
    assert _prepare_gateway_status_message(Platform(platform), "warn", warning, "dm") == warning


# -- D6. an input save whose acknowledgement was lost ------------------------------------------------------------
#
# SQLite checks the progress handler once more as a statement returns: an interrupt raised there by a COMMIT whose
# program already committed reaches the caller as ``OperationalError: interrupted`` with the rows durable, which is
# exactly a save that committed while its acknowledgement was lost. ``_d_commit_steps`` finds, against the linked
# SQLite through the store's own ``_execute_write``, the progress period at which that happens.

_d_LIVE = "LIVE ASK"
_d_DELETE_JOURNAL = "database:\n  journal_mode: delete\n  synchronous: 'off'\n"  # reads share the writer connection


@contextmanager
def _d_interrupt(conn: Any, steps: int, *, arm: Any) -> Iterator[list[str]]:
    """Interrupt, once each, every statement ``arm(sql)`` names; yields the interrupted statements."""
    fired: list[str] = []
    pending: list[str] = []

    def trace(sql: str) -> None:
        pending[:] = [sql] if arm(sql) else []

    def progress() -> int:
        if pending:
            fired.append(pending.pop())
            return 1
        return 0

    conn.set_trace_callback(trace)
    conn.set_progress_handler(progress, steps)
    try:
        yield fired
    finally:
        conn.set_progress_handler(None, steps)
        conn.set_trace_callback(None)


def _d_commit_steps() -> int:
    """The smallest progress period at which an interrupted COMMIT has already committed."""
    import sqlite3

    from tests.fixtures.storage_holder import raw_holder

    with tempfile.TemporaryDirectory(prefix="r2-d-probe-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)), eager=True)
        try:
            holder = raw_holder(store)
            holder._execute_write(lambda c: c.execute("CREATE TABLE r2d_probe(x)"))
            for steps in range(1, 64):
                with _d_interrupt(holder._conn, steps, arm=lambda sql: sql.lstrip().upper().startswith("COMMIT")):
                    try:
                        holder._execute_write(lambda c, n=steps: c.execute("INSERT INTO r2d_probe VALUES (?)", (n,)))
                        raised = False
                    except sqlite3.OperationalError as exc:
                        raised = "interrupted" in str(exc)
                with sqlite3.connect(holder.db_path) as other:
                    landed = other.execute("SELECT count(*) FROM r2d_probe WHERE x = ?", (steps,)).fetchone()[0]
                if raised and landed:
                    return steps
        finally:
            store.close()
    raise AssertionError("the linked SQLite never committed an interrupted COMMIT")


@pytest.fixture(scope="module")
def d_commit_steps() -> int:
    return _d_commit_steps()


@contextmanager
def _d_pre_llm_call(callback: Any) -> Iterator[None]:
    """Register ``callback`` as the only ``pre_llm_call`` plugin hook for the block (the real hook table)."""
    from hermes_cli import plugins

    hooks = plugins.get_plugin_manager()._hooks
    previous = hooks.get("pre_llm_call")
    hooks["pre_llm_call"] = [callback]
    try:
        yield
    finally:
        if previous is None:
            hooks.pop("pre_llm_call", None)
        else:
            hooks["pre_llm_call"] = previous


def _d_saved(path: Path) -> int:
    """Active user rows holding the live ask, as an independent reader of the file sees them."""
    import sqlite3

    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT count(*) FROM messages WHERE active = 1 AND role = 'user' AND content LIKE ?",
                            (f"%{_d_LIVE}%",)).fetchone()[0]


@pytest.mark.parametrize("unreadable", [False, True], ids=["ack_lost", "ack_lost_unreadable"])
@_d_SLOW
@given(rows=st.integers(min_value=13, max_value=16).map(lambda k: 2 * k), words=_d_WORDS)
@example(rows=30, words="pinned 1")
def test_d6_a_save_whose_acknowledgement_was_lost_is_never_summarized_unsaved_nor_written_twice(
    d_srv, d_pristine, d_commit_steps, unreadable, rows, words,
):
    """The turn's first save of its input commits but raises. Its outcome is read back before anything else is
    written; while that read fails too, turn start skips. Every summary request finds the input saved exactly once,
    and the turn ends with one row carrying the plugin's context."""
    from persistence.conversation.messages import ConversationRequest
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages

    with _d_chat(d_srv, d_pristine, "", extra=_d_DELETE_JOURNAL) as chat:
        path = Path(raw_holder(chat.db).db_path)
        seed_messages(chat.db, _d_SID, *_d_rows(rows, words, 3_000))
        saved_at_summary: list[int] = []

        def aux(record: dict[str, Any]) -> Text:
            if _d_MARK in json.dumps(record["body"].get("messages", "")).lower():
                saved_at_summary.append(_d_saved(path))
            return _d_aux(record)

        d_srv.set_aux_responder(aux)
        history = conversation(chat.db, _d_SID, ConversationRequest(repair_alternation=True))
        chat.turn("prime", history, Text("primed", prompt_tokens=200_000))  # the next turn compacts first
        saved_at_summary.clear()
        state = {"insert": False, "commit_lost": False, "reads_to_fail": 1 if unreadable else 0}

        def arm(sql: str) -> bool:
            head = sql.lstrip().upper()
            if state["commit_lost"]:  # the next read of the transcript fails once (``ack_lost_unreadable``)
                if state["reads_to_fail"] and head.startswith("SELECT") and "FROM MESSAGES" in head:
                    state["reads_to_fail"] -= 1
                    return True
                return False
            if head.startswith("INSERT INTO MESSAGES") and _d_LIVE in sql:
                state["insert"] = True
            elif head.startswith("COMMIT") and state["insert"]:
                state["commit_lost"] = True  # this COMMIT lands, then raises
                return True
            return False

        history = conversation(chat.db, _d_SID, ConversationRequest(repair_alternation=True))
        with _d_pre_llm_call(lambda **_kw: {"context": "PLUGIN"}), \
                _d_interrupt(raw_holder(chat.db)._conn, d_commit_steps, arm=arm) as fired:
            chat.turn(_d_LIVE, history, Text("answer", prompt_tokens=5_000))

        assert state["commit_lost"] and fired[0].lstrip().upper().startswith("COMMIT")
        if unreadable:
            assert len(fired) == 2 and fired[1].lstrip().upper().startswith("SELECT")
        assert saved_at_summary and saved_at_summary == [1] * len(saved_at_summary), saved_at_summary
        [row] = [r for r in transcript_rows(chat.db, _d_SID) if r["content"] == _d_LIVE]
        assert "PLUGIN" in (row["api_content"] or "")
