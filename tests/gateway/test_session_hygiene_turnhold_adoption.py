"""Regression tests for #97963 — hygiene turn-hold must not burn a
watermark-fenced compression attempt.

The 10s ``hygiene_max_turn_hold_seconds`` budget (#92318) releases the
arriving user turn while a thinking summary model is still streaming its
reasoning prefix. Before the fix, that release ALWAYS cancelled the commit
fence, so 100% of the summary attempt (including the full thinking prefix)
was discarded on every turn — auto-compression permanently failed for any
deployment whose summary model thinks longer than the hold.

The fix decouples the turn from the compression: when the worker's commit is
watermark-fenced (rows appended after compression start survive its commit
verbatim as concurrent tail), the detached worker KEEPS its commit admission
and the summary is adopted at its own watermark-fenced commit boundary. The
turn is still released at the same budget — the invariant pinned by
``test_session_hygiene_turn_hold_budget_abandons_streaming_wait`` (#90845)
is untouched (that test's worker is NOT watermark-fenced and still takes the
cancel path).
"""

import asyncio
import importlib
import sys
import threading
import time
import types
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent import compression_lock_attestation
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource
from tests.waiting import async_wait_until


def _make_history(n_messages: int, content_size: int = 100) -> list:
    history = []
    content = "x" * content_size
    for i in range(n_messages):
        role = "user" if i % 2 == 0 else "assistant"
        history.append({"role": role, "content": content, "timestamp": f"t{i}"})
    return history


class _CaptureAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(
            PlatformConfig(enabled=True, token="fake-token"), Platform.TELEGRAM
        )
        self.sent = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append({"chat_id": chat_id, "content": content})
        return SendResult(success=True, message_id="x")

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


def _write_turnhold_config(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "compression:\n"
        "  enabled: true\n"
        "  hygiene_timeout_seconds: 60\n"
        "  hygiene_total_ceiling_seconds: 600\n"
        "  hygiene_max_turn_hold_seconds: 0.3\n"
        "  hygiene_failure_cooldown_seconds: 120\n"
    )


def _build_runner(gateway_run, adapter, fake_db):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake-token")
        }
    )
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key="agent:main:telegram:dm:12345",
        session_id="sess-97963",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner.session_store.load_transcript.return_value = _make_history(
        6, content_size=400
    )
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.append_to_transcript = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = SimpleNamespace(_db=fake_db)
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._run_agent = AsyncMock(
        return_value={
            "final_response": "ok",
            "messages": [],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 0,
        }
    )
    return runner


def _install_handle(monkeypatch, gateway_run, handle):
    """The runner's storage interface handle: the hygiene agent's store; cooldown and failure-streak writes land on it."""
    handle.messages.read_compression_cooldown.return_value = None
    monkeypatch.setattr(gateway_run.GatewayRunner, "persistence", handle)
    return handle


def _make_event():
    return MessageEvent(
        text="hello",
        source=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="12345",
            chat_type="dm",
            user_id="12345",
        ),
        message_id="1",
    )


def _install_fakes(monkeypatch, gateway_run, tmp_path, agent_cls):
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = agent_cls
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"}
    )
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_args, **_kwargs: 100,
    )


async def _drain_deferred(runner, timeout=10.0):
    tasks = getattr(runner, "_deferred_agent_cleanup_tasks", None) or set()
    if tasks:
        await asyncio.wait_for(
            asyncio.gather(*list(tasks), return_exceptions=True), timeout
        )


_SESSION_KEY = "agent:main:telegram:dm:12345"


def _hygiene_agent(*, fenced, commits, holder=None, acquire_gate=None, in_place=True):
    """Fake hygiene agent whose summary streams (progress, no commit) until ``ev.release`` is set.

    ``fenced`` marks the watermark fence the way real compress_context does right after capturing the
    active-row watermark; a fenced ``in_place`` attempt also attests its holder as real compress_context
    does, and withdraws it when the attempt ends. A rotating attempt (``in_place=False``) is fenced
    but never attested. ``acquire_gate`` delays the durable lock acquisition until the test sets it.
    Every wait is bounded so a failing assertion never strands the executor thread.
    """
    ev = SimpleNamespace(**{n: threading.Event() for n in (
        "lock_wanted", "started", "release", "committed", "closed", "done")})

    class _Agent:
        last_instance = None
        events = ev

        def __init__(self, **kwargs):
            self.session_id = kwargs.get("session_id", "sess-97963")
            self._session_db = kwargs.get("persistence")
            self._last_compaction_in_place = False
            self.context_compressor = SimpleNamespace(
                bind_session_state=MagicMock(),
                _last_compress_aborted=False,
                _last_aux_model_failure_model=None,
            )
            self.shutdown_memory_provider = MagicMock()
            self.close = MagicMock(side_effect=ev.closed.set)
            type(self).last_instance = self

        def _compress_context(self, messages, *_args, commit_fence=None, **_kwargs):
            try:
                if fenced and commit_fence is not None:
                    commit_fence.mark_commit_watermark_fenced()
                ev.lock_wanted.set()
                if acquire_gate is not None:
                    acquire_gate.wait(10)
                if holder is not None:
                    self._active_compression_lock_acquired_at = time.monotonic()
                    self._active_compression_lock_holder = holder
                    if fenced and in_place:
                        compression_lock_attestation.attest_in_place_fenced(
                            holder, compression_lock_attestation.lease_bound(300.0))
                ev.started.set()
                if commit_fence is not None:
                    commit_fence.touch_progress()  # thinking-model shape: progress, no commit yet
                if not ev.release.wait(20) or not commits:
                    return (messages, None)
                if commit_fence is not None and not commit_fence.begin_commit():
                    return (messages, None)
                try:
                    self._session_db.archive_and_compact(
                        self.session_id, [{"role": "assistant", "content": "summary"}], watermark=6)
                    self._last_compaction_in_place = True
                    ev.committed.set()
                    return ([{"role": "assistant", "content": "summary"}], None)
                finally:
                    if commit_fence is not None:
                        commit_fence.finish_commit()
            finally:
                if holder is not None:
                    compression_lock_attestation.withdraw(holder)
                ev.done.set()

    return _Agent


def _setup(monkeypatch, tmp_path, agent_cls):
    fake_db = MagicMock()
    fake_db.get_compression_failure_cooldown.return_value = None
    gateway_run = importlib.import_module("gateway.run")
    _write_turnhold_config(tmp_path)
    _install_fakes(monkeypatch, gateway_run, tmp_path, agent_cls)
    adapter = _CaptureAdapter()
    runner = _build_runner(gateway_run, adapter, fake_db)
    handle = _install_handle(monkeypatch, gateway_run, fake_db)
    return adapter, runner, handle


async def _thread_event(event, timeout=5):
    assert await asyncio.wait_for(asyncio.to_thread(event.wait, timeout), timeout + 1)


@pytest.mark.asyncio
async def test_turn_hold_keeps_admission_and_adopts_watermark_fenced_summary(monkeypatch, tmp_path):
    """A watermark-fenced worker keeps its commit admission at turn-hold
    expiry; its late summary is ADOPTED (committed), not discarded — while
    the turn itself is still released at the budget (#90845 invariant).
    """
    acquire_lock = threading.Event()
    agent_cls = _hygiene_agent(fenced=True, commits=True, holder="hyg-holder", acquire_gate=acquire_lock)
    ev = agent_cls.events
    adapter, runner, handle = _setup(monkeypatch, tmp_path, agent_cls)

    turn = asyncio.ensure_future(asyncio.wait_for(runner._handle_message(_make_event()), timeout=15))
    try:
        # The durable lock is acquired only after the turn's hygiene wait began: the wait before it
        # must not be charged to this holder.
        await _thread_event(ev.lock_wanted)
    finally:
        acquire_lock.set()
    result = await turn
    # #90845/#92318 invariant intact: the turn is released at the budget while the summary still runs.
    assert result == "ok"
    assert ev.started.is_set() and not ev.committed.is_set()
    assert runner._run_agent.await_count == 1
    # The keep-admission branch charged this attempt only from the stamp taken after acquisition.
    charged = runner._compression_hold_spent[_SESSION_KEY]
    assert charged.holder == "hyg-holder"
    assert 0 < charged.seconds <= charged.until - agent_cls.last_instance._active_compression_lock_acquired_at

    # (b) NO retry-after was armed while the attempt is still running —
    # arming it would block the agent-side preflight from adopting the
    # finished summary ("same-session cooldown active", #97963).
    assert not handle.messages.record_compression_cooldown.called, (
        "keep-admission path must not arm the retry-after while the detached attempt is still running"
    )

    # The detached worker finishes late; its commit is ADMITTED (adoption), not refused.
    ev.release.set()
    await _thread_event(ev.committed)
    # The commit went through the watermark-fenced path (concurrent tail rows survive the compaction).
    handle.archive_and_compact.assert_called_once()
    assert handle.archive_and_compact.call_args.kwargs.get("watermark") == 6

    await _drain_deferred(runner)
    await _thread_event(ev.closed)
    agent_cls.last_instance.close.assert_called_once()

    # Successful adoption resets the hygiene failure streak and never advances it.
    assert not handle.coordination.increment_hygiene_failure_streak.called
    assert handle.coordination.reset_hygiene_failure_streak.called
    sent = [m["content"] for m in adapter.sent]
    assert any("deferred" in c.lower() or "still streaming" in c.lower() for c in sent), (
        f"turn-hold must send deferral notice, got: {sent}"
    )


@pytest.mark.asyncio
async def test_rotating_turn_hold_charges_no_credit(monkeypatch, tmp_path):
    """A watermark-fenced but rotating hygiene attempt keeps admission as before, yet earns no
    credit: its commit reads the tail ceiling before the parent flush, so a later turn released
    early could append rows the child never receives. The next fresh turn waits its full budget."""
    agent_cls = _hygiene_agent(fenced=True, commits=False, holder="rotating-holder", in_place=False)
    ev = agent_cls.events
    _adapter, runner, _handle = _setup(monkeypatch, tmp_path, agent_cls)

    assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=15) == "ok"
    assert ev.started.is_set() and not ev.done.is_set()  # still running when the turn was released
    assert _SESSION_KEY not in getattr(runner, "_compression_hold_spent", {})
    ev.release.set()
    await _thread_event(ev.done)
    await _drain_deferred(runner)


@pytest.mark.asyncio
async def test_turn_hold_kept_admission_arms_flat_retry_only_when_nothing_commits(monkeypatch, tmp_path):
    """If the kept-admission worker ends WITHOUT committing (summary failed
    / attempt superseded), the flat non-escalating retry-after is restored so
    sustained traffic does not spawn-and-abandon a compressor every turn —
    but only AFTER the attempt truly ended, and without touching the streak.
    """
    agent_cls = _hygiene_agent(fenced=True, commits=False)
    ev = agent_cls.events
    _adapter, runner, handle = _setup(monkeypatch, tmp_path, agent_cls)
    cooldown = handle.messages.record_compression_cooldown

    assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=15) == "ok"
    assert ev.started.is_set()
    # While the attempt still runs: no cooldown, so preflight adoption stays possible.
    assert not cooldown.called

    ev.release.set()
    await _thread_event(ev.done)
    await _drain_deferred(runner)
    await async_wait_until(lambda: cooldown.called, what="done-callback restored the retry-after")
    # Nothing committed → flat retry-after restored (spacing), streak intact.
    _sid, retry_at, reason = cooldown.call_args[0][:3]
    assert retry_at - time.time() <= 120, "retry-after must stay flat (~60s)"
    assert "turn-hold" in (reason or "")
    assert not handle.coordination.increment_hygiene_failure_streak.called, (
        "turn-hold deferral must never advance the failure streak"
    )


@pytest.mark.asyncio
async def test_turn_hold_without_watermark_fence_still_cancels(monkeypatch, tmp_path):
    """A worker whose commit is NOT watermark-fenced (no session_db /
    watermark capture failed) must still be cancelled at turn-hold expiry —
    a late unfenced commit could clobber newer turns. Never worse than the
    status quo. (Complements the pinned #90845 test, which exercises the
    same path through the public surface.)
    """
    agent_cls = _hygiene_agent(fenced=False, commits=True, holder="unfenced-holder")
    ev = agent_cls.events
    _adapter, runner, handle = _setup(monkeypatch, tmp_path, agent_cls)

    assert await asyncio.wait_for(runner._handle_message(_make_event()), timeout=15) == "ok"
    assert ev.started.is_set()
    # The cancel path charges nothing: the next fresh turn keeps its full budget.
    assert _SESSION_KEY not in getattr(runner, "_compression_hold_spent", {})

    ev.release.set()
    await _thread_event(ev.done)  # the worker reached its fence and returned
    await _drain_deferred(runner)
    # The unfenced late commit was refused — discard as before the fix.
    handle.archive_and_compact.assert_not_called()
    # Legacy path still records the flat retry-after immediately.
    assert handle.messages.record_compression_cooldown.called
    assert not handle.coordination.increment_hygiene_failure_streak.called


@pytest.mark.asyncio
async def test_turn_hold_deferred_adoption_resets_last_prompt_tokens_after_turn_finishes(
    monkeypatch, tmp_path
):
    """Issue #160944 (Order B): when the concurrent uncompressed turn finishes before
    the watermark-fenced worker commits, deferred adoption must reset last_prompt_tokens
    to 0 on both session_entry and session_store so the next turn does not re-compress."""
    fake_db = MagicMock()
    worker_started = threading.Event()
    release_worker = threading.Event()
    committed = threading.Event()

    class FencedLateCommitAgent:
        def __init__(self, **kwargs):
            self.session_id = kwargs.get("session_id", "sess-97963")
            self._session_db = kwargs.get("persistence")
            self._last_compaction_in_place = False
            self.context_compressor = SimpleNamespace(
                bind_session_state=MagicMock(),
                _last_compress_aborted=False,
                _last_aux_model_failure_model=None,
            )
            self.shutdown_memory_provider = MagicMock()
            self.close = MagicMock()

        def _compress_context(self, messages, *_args, commit_fence=None, **_kwargs):
            if commit_fence is not None:
                commit_fence.mark_commit_watermark_fenced()
            worker_started.set()
            _spin_started = time.monotonic()
            while not release_worker.is_set():
                if time.monotonic() - _spin_started > 20:
                    return (messages, None)
                if commit_fence is not None:
                    commit_fence.touch_progress()
                time.sleep(0.01)
            if commit_fence is not None and not commit_fence.begin_commit():
                return (messages, None)
            try:
                self._session_db.archive_and_compact(
                    self.session_id,
                    [{"role": "assistant", "content": "summary"}],
                    watermark=6,
                )
                self._last_compaction_in_place = True
                committed.set()
                return ([{"role": "assistant", "content": "summary"}], None)
            finally:
                if commit_fence is not None:
                    commit_fence.finish_commit()

    gateway_run = importlib.import_module("gateway.run")
    _write_turnhold_config(tmp_path)
    _install_fakes(monkeypatch, gateway_run, tmp_path, FencedLateCommitAgent)

    adapter = _CaptureAdapter()
    runner = _build_runner(gateway_run, adapter, fake_db)
    session_entry = runner.session_store.get_or_create_session.return_value
    session_entry.last_prompt_tokens = 111_027

    def _apply_update(_key, last_prompt_tokens=None, **_kw):
        if last_prompt_tokens is not None:
            session_entry.last_prompt_tokens = last_prompt_tokens

    runner.session_store.update_session.side_effect = _apply_update
    runner._run_agent = AsyncMock(
        return_value={
            "final_response": "ok",
            "messages": [],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 112_029,
        }
    )
    _install_handle(monkeypatch, gateway_run, fake_db)

    result = await asyncio.wait_for(runner._handle_message(_make_event()), timeout=15)
    assert result == "ok"
    assert session_entry.last_prompt_tokens == 112_029

    # Worker commits after the concurrent turn already persisted 112_029.
    release_worker.set()
    await asyncio.wait_for(asyncio.to_thread(committed.wait, 5), timeout=6)
    await _drain_deferred(runner)
    await asyncio.sleep(0.05)

    assert session_entry.last_prompt_tokens == 0, (
        "deferred hygiene adoption must reset stale last_prompt_tokens to 0"
    )
    reset_calls = [
        c
        for c in runner.session_store.update_session.call_args_list
        if c.kwargs.get("last_prompt_tokens") == 0
    ]
    assert reset_calls, "deferred adoption must persist last_prompt_tokens=0 to session_store"


@pytest.mark.asyncio
async def test_turn_hold_deferred_adoption_during_turn_prevents_stale_token_overwrite(
    monkeypatch, tmp_path
):
    """Issue #160944 (Order A): when the watermark-fenced worker commits while the
    concurrent uncompressed turn is still running, run_turn_persistence must not overwrite
    last_prompt_tokens back to the stale pre-compression count."""
    fake_db = MagicMock()
    worker_started = threading.Event()
    release_worker = threading.Event()
    committed = threading.Event()

    class FencedInTurnCommitAgent:
        def __init__(self, **kwargs):
            self.session_id = kwargs.get("session_id", "sess-97963")
            self._session_db = kwargs.get("persistence")
            self._last_compaction_in_place = False
            self.context_compressor = SimpleNamespace(
                bind_session_state=MagicMock(),
                _last_compress_aborted=False,
                _last_aux_model_failure_model=None,
            )
            self.shutdown_memory_provider = MagicMock()
            self.close = MagicMock()

        def _compress_context(self, messages, *_args, commit_fence=None, **_kwargs):
            if commit_fence is not None:
                commit_fence.mark_commit_watermark_fenced()
            worker_started.set()
            _spin_started = time.monotonic()
            while not release_worker.is_set():
                if time.monotonic() - _spin_started > 20:
                    return (messages, None)
                if commit_fence is not None:
                    commit_fence.touch_progress()
                time.sleep(0.01)
            if commit_fence is not None and not commit_fence.begin_commit():
                return (messages, None)
            try:
                self._session_db.archive_and_compact(
                    self.session_id,
                    [{"role": "assistant", "content": "summary"}],
                    watermark=6,
                )
                self._last_compaction_in_place = True
                committed.set()
                return ([{"role": "assistant", "content": "summary"}], None)
            finally:
                if commit_fence is not None:
                    commit_fence.finish_commit()

    gateway_run = importlib.import_module("gateway.run")
    _write_turnhold_config(tmp_path)
    _install_fakes(monkeypatch, gateway_run, tmp_path, FencedInTurnCommitAgent)

    adapter = _CaptureAdapter()
    runner = _build_runner(gateway_run, adapter, fake_db)
    session_entry = runner.session_store.get_or_create_session.return_value
    session_entry.last_prompt_tokens = 111_027

    def _apply_update(_key, last_prompt_tokens=None, **_kw):
        if last_prompt_tokens is not None:
            session_entry.last_prompt_tokens = last_prompt_tokens

    runner.session_store.update_session.side_effect = _apply_update

    async def _run_agent_while_worker_commits(*_args, **_kwargs):
        release_worker.set()
        await asyncio.wait_for(asyncio.to_thread(committed.wait, 5), timeout=6)
        # Let the done_callback run before this uncompressed turn finishes.
        await asyncio.sleep(0.05)
        return {
            "final_response": "ok",
            "messages": [],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 112_029,
        }

    runner._run_agent = AsyncMock(side_effect=_run_agent_while_worker_commits)
    _install_handle(monkeypatch, gateway_run, fake_db)

    result = await asyncio.wait_for(runner._handle_message(_make_event()), timeout=15)
    assert result == "ok"
    await _drain_deferred(runner)

    assert session_entry.last_prompt_tokens == 0, (
        "concurrent uncompressed turn must not overwrite deferred adoption's token reset "
        f"with stale pre-compression tokens (got {session_entry.last_prompt_tokens})"
    )
