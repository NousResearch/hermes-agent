"""Zero-mock properties for the gateway's compaction controls.

Every behaviour runs through the real production objects: a ``GatewayRunner`` shell carrying a real
``SessionStore`` (its profile ``state.db`` under the isolated ``HERMES_HOME``), the real compression
lock rows in that store, real in-place attestations (``attest_in_place_fenced``/``withdraw``), the
real ``config.yaml`` reads for the turn-hold budget and context engine, real ``AIAgent`` objects and
the real gateway handlers (``hold_for_inflight_compression``, ``_read_compression_lock``,
``_handle_active_session_busy_message``, ``_handle_message``, ``_handle_compress_command``).

Stand-ins, only at process/network boundaries:

* ``FakeLLMServer``: a loopback HTTP model, so ``/compress`` reaches the real summarizer client.
* ``_RecordingAdapter``: a real ``BasePlatformAdapter`` subclass whose ``send`` records the text
  instead of reaching a chat platform.
* A user context-engine plugin written into ``$HERMES_HOME/plugins``: a third-party engine that
  implements only the ``ContextEngine`` ABC, loaded through the real plugin discovery.
* ``_spy_thread`` wraps the real lock-holder read on one store instance, records the thread it ran
  on, and delegates (call-through; the answer is the real one).

Budgets are real seconds kept small; assertions compare against them with poll-sized slack.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from agent.compaction.conversation_compression import _compression_lock_holder
from agent.compaction.persistence import locks as attestation
from gateway import run_compression_hold as hold_mod
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fakes.fake_llm_provider import FakeLLMServer, Text

_SEQ = itertools.count()
_FAST = 0.15  # a hold that proceeds at once returns well inside one poll
_SLACK = 0.08


def _home() -> Path:
    return Path(os.environ["HERMES_HOME"])


def _write_config(**sections: Any) -> None:
    """The profile's real config.yaml (JSON is valid YAML)."""
    (_home() / "config.yaml").write_text(json.dumps(sections), encoding="utf-8")


def _model_config(base_url: str, **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model": {"provider": "custom", "base_url": base_url, "default": "fake-model", "context_length": 128000},
        "agent": {"api_max_retries": 1},
        "telemetry": {"shared_metrics": {"enabled": False, "send": False, "offer_version": OFFER_VERSION}},
    }
    cfg.update(extra)
    return cfg


@contextlib.contextmanager
def _env(**values: str):
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class _RecordingAdapter(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)
        self.sent: list[str] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {}


class _Gateway:
    """One real runner shell over a real session store and its state.db, closed on exit."""

    def __init__(self, sessions_dir: Path) -> None:
        self.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")})
        self.store = SessionStore(sessions_dir=sessions_dir, config=self.config)
        self.source = SessionSource(platform=Platform.TELEGRAM, chat_id=f"chat-{next(_SEQ)}", chat_type="dm",
                                    user_id="7001")
        self.entry = self.store.get_or_create_session(self.source)
        self.adapter = _RecordingAdapter()
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.session_store = self.store
        runner.config = self.config
        runner.adapters = {Platform.TELEGRAM: self.adapter}
        # The constructor's own config-driven initialisation steps (no platform connects, no daemons).
        runner._init_runtime_settings()
        runner._init_lifecycle_state()
        runner._init_runtime_caches()
        runner._init_registries_and_clocks()
        runner._init_session_db()
        self.runner = runner

    @property
    def key(self) -> str:
        return self.entry.session_key

    @property
    def coordination(self):
        return self.store.persistence.coordination

    def acquire(self, holder: str, ttl: float = 60.0) -> bool:
        return self.coordination.try_acquire_compression_lock(session_id=self.entry.session_id, holder=holder,
                                                              ttl_seconds=ttl)

    def release(self, holder: str) -> None:
        self.coordination.release_compression_lock(session_id=self.entry.session_id, holder=holder)

    def close(self) -> None:
        self.runner._shutdown_executor(drain_timeout=5)
        self.store.close_all_db_handles()
        self.runner.close_all_session_db_handles()


@contextlib.contextmanager
def _gateway():
    """A runner serving the test's profile home (gateway config reads follow the bound home)."""
    token = set_hermes_home_override(_home())
    try:
        with tempfile.TemporaryDirectory() as sessions:
            gw = _Gateway(Path(sessions))
            try:
                yield gw
            finally:
                gw.close()
    finally:
        reset_hermes_home_override(token)


def _new_holder(attested: bool) -> str:
    holder = _compression_lock_holder(object())
    if attested:
        attestation.attest_in_place_fenced(holder, attestation.lease_bound(120))
    return holder


def _ledger(runner) -> dict:
    return vars(runner).get("_compression_hold_spent", {})


# --- the per-attempt credit ledger -------------------------------------------------------------

_spans = st.lists(
    st.tuples(st.integers(0, 2), st.floats(0, 50, allow_nan=False), st.floats(0.01, 10, allow_nan=False)),
    min_size=1, max_size=12,
)


@settings(max_examples=60, deadline=None)
@given(spans=_spans, attested=st.sets(st.integers(0, 2)))
def test_ledger_charges_each_instant_once_and_only_to_attested_holders(spans, attested):
    """``note_turn_hold_observed``: one entry per session for the newest attested holder; a span
    adds only its part past the entry's frontier, so no instant is charged twice; an unattested
    holder (rotating, another process's, withdrawn) is never charged."""
    holders = [_new_holder(i in attested) for i in range(3)]
    runner = GatewayRunner.__new__(GatewayRunner)
    model: tuple[str, float, float] | None = None  # holder, seconds, frontier
    covered: list[tuple[float, float]] = []
    try:
        for idx, start, length in spans:
            holder, end = holders[idx], start + length
            hold_mod.note_turn_hold_observed(runner, "k", holder, start, end)
            if idx not in attested:
                continue
            if model is None or model[0] != holder:
                model, covered = (holder, length, end), [(start, end)]
            else:
                fresh = max(0.0, end - max(start, model[2]))
                model, covered = (holder, model[1] + fresh, max(model[2], end)), [*covered, (start, end)]
        entry = _ledger(runner).get("k")
        if model is None:
            assert entry is None
            return
        assert entry.holder == model[0] and entry.until == pytest.approx(model[2])
        assert entry.seconds == pytest.approx(model[1])
        union = 0.0
        frontier = float("-inf")
        for lo, hi in sorted(covered):
            union += max(0.0, hi - max(lo, frontier))
            frontier = max(frontier, hi)
        assert 0.0 <= entry.seconds <= union + 1e-9  # never more than the time actually observed
    finally:
        for holder in holders:
            attestation.withdraw(holder)


@settings(max_examples=25, deadline=None)
@given(start=st.one_of(st.none(), st.booleans(), st.text(max_size=3), st.floats(10, 20)), end=st.floats(0, 10))
def test_ledger_ignores_unknown_or_empty_spans(start, end):
    """An unknown acquisition time, a non-number or an empty/negative span charges nothing."""
    holder = _new_holder(True)
    runner = GatewayRunner.__new__(GatewayRunner)
    try:
        hold_mod.note_turn_hold_observed(runner, "k", holder, start, end)
        hold_mod.note_turn_hold_observed(runner, "", holder, end - 1, end)  # no session key
        hold_mod.note_turn_hold_observed(runner, "k2", None, end - 1, end)  # unknown holder
        assert _ledger(runner) == {}
    finally:
        attestation.withdraw(holder)


@settings(max_examples=6, deadline=None)
@given(overflow=st.integers(1, 9))
def test_ledger_stays_bounded_and_evicts_the_oldest_session(overflow):
    cap = hold_mod._SPENT_LEDGER_MAX
    holder = _new_holder(True)
    runner = GatewayRunner.__new__(GatewayRunner)
    try:
        for i in range(cap + overflow):
            hold_mod.note_turn_hold_observed(runner, f"s{i}", holder, 0.0, 1.0)
        ledger = _ledger(runner)
        assert len(ledger) == cap
        assert all(f"s{i}" not in ledger for i in range(overflow))
        assert f"s{cap + overflow - 1}" in ledger
    finally:
        attestation.withdraw(holder)


# --- the fresh-turn hold over a real state.db lock ---------------------------------------------

_COVERAGE: dict[str, int] = {}


def _hit(name: str) -> None:
    _COVERAGE[name] = _COVERAGE.get(name, 0) + 1


class _FreshTurnHold:
    """Turns held behind a real compression lock row while attempts come and go.

    Model: an attested in-place attempt is charged once; after one turn waited a full budget behind
    it, later turns on the same attempt proceed at once. A clear lock always proceeds at once and
    drops the entry. Every other holder (never attested, or withdrawn) holds every turn the full
    budget and is never recorded. A displaced turn (stale generation) is dropped and commits nothing.
    """

    def __init__(self) -> None:
        self._sessions = tempfile.TemporaryDirectory()
        self.budget = 0.3
        _write_config(compression={"hygiene_max_turn_hold_seconds": self.budget})
        self._token = set_hermes_home_override(_home())
        self.gw = _Gateway(Path(self._sessions.name))
        self.generation = self.gw.runner._begin_session_run_generation(self.gw.key)
        self.holder: str | None = None
        self.attested = False
        self.observed: dict[str, float] = {}  # holder -> seconds a full turn waited behind it
        self.minted: list[str] = []

    def close(self) -> None:
        if self.holder is not None:
            self.gw.release(self.holder)
        for holder in self.minted:
            attestation.withdraw(holder)
        self.gw.close()
        self._sessions.cleanup()
        reset_hermes_home_override(self._token)

    def _hold(self, generation: int | None = None) -> tuple[bool, float]:
        t0 = time.monotonic()
        ok = asyncio.run(hold_mod.hold_for_inflight_compression(
            self.gw.runner, self.gw.key, self.generation if generation is None else generation))
        return ok, time.monotonic() - t0

    def compression_starts(self, attested):
        if self.holder is not None:
            return
        holder = _new_holder(attested)
        self.minted.append(holder)
        assert self.gw.acquire(holder)
        self.holder, self.attested = holder, attested
        _hit("start-attested" if attested else "start-rotating")

    def compression_commits(self):
        if self.holder is None:
            return
        self.gw.release(self.holder)
        self.holder, self.attested = None, False
        _hit("commit")

    def attestation_withdrawn(self):
        if self.holder is None or not self.attested:
            return
        attestation.withdraw(self.holder)
        self.attested = False
        _hit("withdraw")

    def budget_edited(self, budget):
        if self.holder is None:
            return
        self.budget = budget
        _write_config(compression={"hygiene_max_turn_hold_seconds": budget})
        _hit("budget-edit")

    def fresh_turns(self, turns):
        for _ in range(turns):
            self._fresh_turn()

    def _fresh_turn(self):
        ok, waited = self._hold()
        assert ok is True
        assert waited <= self.budget + 1.0, "a turn's own wait is capped at the budget"
        if self.holder is None:
            assert waited < _FAST, waited
            assert self.gw.key not in _ledger(self.gw.runner), "a clear lock leaves no attempt to charge"
            _hit("clear")
            return
        if not self.attested:
            assert waited >= self.budget - _SLACK, waited
            entry = _ledger(self.gw.runner).get(self.gw.key)
            assert entry is None or entry.holder in self.observed, "a never-attested holder is never charged"
            _hit("full-unattested")
            return
        owed = self.budget - self.observed.get(self.holder, 0.0)
        if owed <= 0:
            assert waited < _FAST, (waited, self.observed)
            _hit("spent")
        else:
            assert waited >= owed - _SLACK - hold_mod._POLL_SECONDS * (owed < self.budget), (waited, owed)
            _hit("full-attested" if owed >= self.budget else "partial")
        self.observed[self.holder] = max(self.observed.get(self.holder, 0.0), self.budget)

    def displaced_turn(self):
        before = _ledger(self.gw.runner).get(self.gw.key)
        self.generation = self.gw.runner._begin_session_run_generation(self.gw.key)
        ok, waited = self._hold(self.generation - 1)
        assert ok is False and waited < self.budget + 1.0
        after = _ledger(self.gw.runner).get(self.gw.key)
        # A displaced turn commits no wait of its own: at most its read proves the earlier turn's
        # pending tail for the same holder.
        if before is None:
            assert after is None, "a displaced turn must commit nothing"
        else:
            proven = before.seconds + max(0.0, before.pending_to - before.until)
            assert after.holder == before.holder and after.seconds <= proven + 1e-6, (before, after)
        _hit("displaced")

    def ledger_names_only_an_attested_attempt(self):
        entry = _ledger(self.gw.runner).get(self.gw.key)
        assert entry is None or entry.holder in self.observed


_OPS = st.one_of(
    st.tuples(st.just("compression_starts"), st.booleans()),
    st.tuples(st.just("fresh_turns"), st.integers(1, 3)),
    st.tuples(st.just("fresh_turns"), st.integers(1, 3)),
    st.tuples(st.just("compression_commits")),
    st.tuples(st.just("attestation_withdrawn")),
    st.tuples(st.just("budget_edited"), st.sampled_from([0.3, 0.6])),
    st.tuples(st.just("displaced_turn")),
)


@settings(max_examples=18, deadline=None)
@given(first=st.booleans(), ops=st.lists(_OPS, min_size=2, max_size=6))
@example(first=True, ops=[("budget_edited", 0.6), ("fresh_turns", 2), ("budget_edited", 0.3), ("fresh_turns", 1)])
@example(first=True, ops=[("fresh_turns", 1), ("attestation_withdrawn",), ("fresh_turns", 1),
                          ("compression_commits",), ("fresh_turns", 1)])
@example(first=True, ops=[("fresh_turns", 1), ("compression_commits",), ("compression_starts", True),
                          ("fresh_turns", 2)])
@example(first=False, ops=[("fresh_turns", 2), ("displaced_turn",)])
def test_fresh_turn_hold_charges_each_attested_attempt_once(first, ops):
    """Turns held behind a real compression lock row while attempts start, commit, withdraw and the
    configured budget changes; see :class:`_FreshTurnHold` for the model."""
    machine = _FreshTurnHold()
    try:
        machine.compression_starts(first)
        machine.fresh_turns(1)
        steps = {"compression_starts": machine.compression_starts, "fresh_turns": machine.fresh_turns,
                 "compression_commits": machine.compression_commits,
                 "attestation_withdrawn": machine.attestation_withdrawn,
                 "budget_edited": machine.budget_edited, "displaced_turn": machine.displaced_turn}
        for name, *args in ops:
            steps[name](*args)
            machine.ledger_names_only_an_attested_attempt()
    finally:
        machine.close()


def test_fresh_turn_hold_model_reaches_every_branch():
    """Runs after the property above (file order): the generated runs reached every branch."""
    for name in ("start-attested", "start-rotating", "commit", "withdraw", "clear", "full-unattested",
                 "full-attested", "spent", "partial", "displaced", "budget-edit"):
        assert _COVERAGE.get(name, 0) > 0, (name, _COVERAGE)


@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(commits=st.booleans())
def test_fresh_message_starts_its_turn_only_after_the_compression_commits(llm, commits):
    """A message arriving while the session is idle but a compression still holds the lock: the real
    ``_handle_message`` turn waits, so the model first sees the request once the lock row is gone
    (a commit inside the budget), or after the budget runs out with the compression still going."""
    budget = 10.0 if commits else 0.4
    _write_config(**_model_config(llm.base_url, compression={"hygiene_max_turn_hold_seconds": budget},
                                  auxiliary={"title_generation": {"enabled": False}}))
    with _env(TELEGRAM_ALLOWED_USERS="7001"), _gateway() as gw:
        holder_at_request: list[str | None] = []

        def answer(_record):
            holder_at_request.append(gw.coordination.get_compression_lock_holder(session_id=gw.entry.session_id))
            return Text("TURN_REPLY")

        llm.reset(script=answer)
        holder = _new_holder(False)
        assert gw.acquire(holder)

        async def message():
            if commits:
                asyncio.get_running_loop().call_later(0.4, gw.release, holder)
            started = time.monotonic()
            reply = await asyncio.wait_for(gw.runner._handle_message(MessageEvent(
                text="follow-up after the turn ended", message_type=MessageType.TEXT, source=gw.source,
                message_id=f"m{next(_SEQ)}")), 60)
            return reply, time.monotonic() - started

        try:
            reply, elapsed = asyncio.run(message())
        finally:
            gw.release(holder)
        assert reply == "TURN_REPLY"
        assert holder_at_request[:1] == [None if commits else holder], holder_at_request
        if not commits:
            assert elapsed >= budget - _SLACK


# --- the typed lock read -----------------------------------------------------------------------

_holder_text = st.text(alphabet="abcdefghij-:=0123456789", min_size=1, max_size=24)


def _spy_thread(gw: _Gateway, seen: list[int]) -> None:
    coordination = gw.coordination
    real = coordination.get_compression_lock_holder

    def recorded(**kwargs):
        seen.append(threading.get_ident())
        return real(**kwargs)

    coordination.get_compression_lock_holder = recorded


@settings(max_examples=20, deadline=None)
@given(holder=st.one_of(st.none(), st.just(""), _holder_text), known_key=st.booleans())
def test_lock_read_names_the_live_holder_off_the_event_loop(holder, known_key):
    """``_read_compression_lock``: held exactly when a live row names a non-empty holder, with that
    holder; an unknown session key reads clear. The blocking store read never runs on the loop."""
    with _gateway() as gw:
        if holder is not None:
            assert gw.acquire(holder)
        assert gw.store.persistence.coordination is gw.coordination
        seen: list[int] = []
        _spy_thread(gw, seen)
        key = gw.key if known_key else f"agent:main:telegram:dm:missing-{next(_SEQ)}"

        async def read():
            return threading.get_ident(), await gw.runner._read_compression_lock(key), \
                await gw.runner._session_has_compression_in_flight(key)

        loop_thread, lock, flag = asyncio.run(read())
        expected = hold_mod.CompressionLockRead(True, holder) if holder and known_key else hold_mod.CompressionLockRead(False)
        assert lock == expected and flag is expected.active
        if known_key:
            assert seen and loop_thread not in seen
        if holder:
            gw.release(holder)


def test_lock_read_without_a_session_store_is_clear():
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store = None
    assert asyncio.run(runner._read_compression_lock("k")) == hold_mod.CompressionLockRead(False)
    assert asyncio.run(runner._session_has_compression_in_flight("k")) is False


def test_unreadable_lock_table_reads_as_an_unidentified_active_lock():
    """A store that fails the holder read is treated as a held lock with no named holder, so no
    turn interrupts a possible rotation and no credit is ever charged on it."""
    with _gateway() as gw:
        with contextlib.closing(sqlite3.connect(_home() / "state.db")) as raw:
            raw.execute("DROP TABLE compression_locks")
            raw.commit()
        assert asyncio.run(gw.runner._read_compression_lock(gw.key)) == hold_mod.CompressionLockRead(True)


# --- busy follow-ups: interrupt demoted to queue while compression holds -----------------------


def _agent(base_url: str, gw: _Gateway):
    from run_agent import AIAgent

    return AIAgent(base_url=base_url, api_key="sk-fake", provider="custom", model="fake-model", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                   session_id=gw.entry.session_id, persistence=gw.store.persistence)


async def _follow_up(gw: _Gateway, path: str) -> None:
    event = MessageEvent(text="still there?", message_type=MessageType.TEXT, source=gw.source,
                         message_id=f"m{next(_SEQ)}")
    if path == "busy-handler":
        assert await gw.runner._handle_active_session_busy_message(event, gw.key) is True
    else:
        await gw.runner._handle_message(event)


def _queued_text(gw: _Gateway) -> str | None:
    pending = gw.adapter._pending_messages.get(gw.key)
    return None if pending is None else pending.text


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(path=st.sampled_from(["busy-handler", "priority"]), held=st.booleans(),
       mode=st.sampled_from(["interrupt", "queue"]))
def test_busy_follow_up_never_interrupts_a_compressing_session(llm, path, held, mode):
    """A follow-up to a running turn interrupts only in interrupt mode with no compression lock
    held; while one is held it is queued (never lost) and the running agent keeps going."""
    _write_config(**_model_config(llm.base_url))
    with _env(TELEGRAM_ALLOWED_USERS="7001"), _gateway() as gw:
        gw.runner._busy_input_mode = mode
        gw.runner._busy_text_mode = "interrupt"  # the legacy text knob defers to the input mode
        agent = _agent(llm.base_url, gw)
        gw.runner._running_agents = {gw.key: agent}
        gw.runner._session_state(gw.key).turn.started_ts = time.time() - 120  # past any follow-up grace
        holder = _new_holder(False)
        if held:
            assert gw.acquire(holder)
        try:
            asyncio.run(_follow_up(gw, path))
        finally:
            gw.release(holder)
        interrupted = agent.is_interrupted
        assert interrupted is (mode == "interrupt" and not held)
        if not interrupted:
            assert _queued_text(gw) == "still there?"
        if held and mode == "interrupt" and path == "busy-handler":
            assert any("Compressing context" in text for text in gw.adapter.sent), gw.adapter.sent


@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(path=st.sampled_from(["busy-handler", "priority"]))
def test_busy_follow_up_with_an_unanswered_lock_check_is_queued(llm, path):
    """A decision probe that cannot answer within its timeout (its pool is saturated) is not a
    clear lock: interrupt mode still demotes to queue."""
    _write_config(**_model_config(llm.base_url))
    with _env(TELEGRAM_ALLOWED_USERS="7001"), _gateway() as gw:
        gw.runner._busy_input_mode = gw.runner._busy_text_mode = "interrupt"
        agent = _agent(llm.base_url, gw)
        gw.runner._running_agents = {gw.key: agent}
        gw.runner._session_state(gw.key).turn.started_ts = time.time() - 120
        pool = gw.runner._get_or_create_pool("_compression_decision_executor")
        release = threading.Event()
        parked = threading.Barrier(pool._max_workers + 1)

        def park():
            parked.wait(5)
            release.wait(30)

        for _ in range(pool._max_workers):
            pool.submit(park)
        parked.wait(5)
        try:
            asyncio.run(_follow_up(gw, path))
        finally:
            release.set()
        assert agent.is_interrupted is False
        assert _queued_text(gw) == "still there?"


# --- /compress ---------------------------------------------------------------------------------

_ENGINE = '''
import json, os
from agent.context_engine import ContextEngine


class AbcOnlyEngine(ContextEngine):
    """Implements only the ContextEngine ABC: no ContextCompressor helpers."""

    @property
    def name(self):
        return "abc_only_engine"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        with open(os.path.join(os.environ["HERMES_HOME"], "abc_only_engine.jsonl"), "a") as log:
            log.write(json.dumps({"count": len(messages), "focus": focus_topic}) + "\\n")
        return [messages[0], {"role": "assistant", "content": "ENGINE_SUMMARY"}, *messages[-2:]]


def register(ctx):
    ctx.register_context_engine(AbcOnlyEngine())
'''


def _install_engine() -> Path:
    plugin = _home() / "plugins" / "abc_only_engine"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "__init__.py").write_text(_ENGINE, encoding="utf-8")
    return _home() / "abc_only_engine.jsonl"


def _seed_history(gw: _Gateway, exchanges: int) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for i in range(exchanges):
        call = f"call_{i}"
        history += [
            {"role": "user", "content": f"question {i} " + "lorem ipsum dolor " * 120},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": call, "type": "function", "function": {"name": "todo", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call, "content": f"TOOL_OUTPUT_{i} " + "x " * 80},
            {"role": "assistant", "content": f"answer {i} " + "sit amet " * 120},
        ]
    for message in history:
        gw.store.append_to_transcript(gw.entry.session_id, message)
    return history


_focus = st.one_of(st.none(), st.sampled_from(["database migrations", "the deploy plan", "auth tokens"]))


@settings(max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(engine=st.sampled_from(["compressor", "abc_only_engine"]), focus=_focus, auto=st.booleans(),
       exchanges=st.integers(5, 7))
def test_compress_command_runs_the_sessions_engine_with_its_focus(llm, engine, focus, auto, exchanges):
    """``/compress [focus]`` compresses the chat's own session even with automatic compaction off,
    hands the focus to whichever engine the profile configures (the built-in compressor's summary
    request, or a plugin engine that implements only the ABC), and keeps the chat's session key,
    platform and session id."""
    log = _install_engine()
    log.unlink(missing_ok=True)
    llm.reset()
    _write_config(**_model_config(llm.base_url, compression={"enabled": auto, "in_place": True},
                                  context={"engine": engine},
                                  auxiliary={"title_generation": {"enabled": False}}))
    with _gateway() as gw:
        history = _seed_history(gw, exchanges)
        text = "/compress" + (f" {focus}" if focus else "")
        reply = asyncio.run(gw.runner._handle_compress_command(
            MessageEvent(text=text, source=gw.source, message_id=f"m{next(_SEQ)}")))
        assert "failed" not in reply.lower(), reply
        assert reply.startswith("🗜️ Compressed"), reply
        after = gw.store.get_or_create_session(gw.source)
        assert (after.session_key, after.session_id, after.platform) == (gw.key, gw.entry.session_id,
                                                                         Platform.TELEGRAM)
        transcript = gw.store.load_transcript(after.session_id)
        if engine == "abc_only_engine":
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            assert calls == [{"count": len(history), "focus": focus}]
            assert any(m.get("content") == "ENGINE_SUMMARY" for m in transcript)
            assert llm.aux_requests() == []
        else:
            requests = json.dumps(llm.aux_requests())
            assert len(llm.aux_requests()) == 1
            assert (focus is not None and focus in requests) or focus is None
            for other in ("database migrations", "the deploy plan", "auth tokens"):
                if other != focus:
                    assert other not in requests


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(command=st.sampled_from(["/compress --preview", "/compress --dry-run", "/compress --preview here 2",
                                "/compress --aggressive --dry-run"]))
def test_compress_preview_reports_without_summarizing_or_writing(llm, command):
    llm.reset()
    _write_config(**_model_config(llm.base_url, auxiliary={"title_generation": {"enabled": False}}))
    with _gateway() as gw:
        history = _seed_history(gw, 4)
        before = gw.store.load_transcript(gw.entry.session_id)
        reply = asyncio.run(gw.runner._handle_compress_command(
            MessageEvent(text=command, source=gw.source, message_id=f"m{next(_SEQ)}")))
        assert "no changes made" in reply.lower(), reply
        assert gw.store.load_transcript(gw.entry.session_id) == before and len(before) == len(history)
        assert llm.aux_requests() == [] and llm.main_requests() == []
        if "here 2" in command:
            assert "last 2 exchange" in reply
        if "--aggressive" in command:
            assert "--aggressive is not supported" in reply
