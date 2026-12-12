"""``last_prompt_tokens`` must not outlive the transcript it was measured on.

Session hygiene trusts ``SessionEntry.last_prompt_tokens`` as the "actual" size of the stored
transcript. A hygiene summary that commits after the turn-hold released the turn replaces that
transcript outside any turn, so the figure the last turn stored describes rows that are no longer
active. Trusting it makes the next turn compact the fresh summary again. A turn that was already
running on the old transcript when the summary committed writes the same stale figure at its end.

The gateway-flow tests drive ``_handle_message`` over a mocked store whose transcript generation
moves when the fake compaction commits; the store tests pin the generation tag on a real database.
"""

import asyncio
import importlib
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.conversation_compression_archive import commit_compaction
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_session_hygiene_turnhold_adoption import (
    _CaptureAdapter,
    _build_runner,
    _drain_deferred,
    _install_fakes,
    _install_handle,
    _make_event,
    _make_history,
)

# ``_install_fakes`` pins the model context to 100 tokens, so hygiene compacts from 85 tokens up.
OVER_THRESHOLD = 95
UNDER_THRESHOLD = 40
SUMMARY = [
    {"role": "user", "content": "summary"},
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "next"},
    {"role": "assistant", "content": "ok"},
]


def _write_config(tmp_path, turn_hold_seconds):
    (tmp_path / "config.yaml").write_text(
        "compression:\n"
        "  enabled: true\n"
        "  hygiene_timeout_seconds: 60\n"
        "  hygiene_total_ceiling_seconds: 600\n"
        f"  hygiene_max_turn_hold_seconds: {turn_hold_seconds}\n"
        "  hygiene_failure_cooldown_seconds: 120\n"
    )


class _Harness:
    """One session: a runner whose mocked store tracks the transcript and its generation, and a
    hygiene agent whose commit replaces both. ``hold_worker`` keeps the summary streaming past the
    turn-hold budget (deferred adoption); without it the summary commits inside the budget."""

    def __init__(self, monkeypatch, tmp_path, *, history, hold_worker):
        self.history = history
        self.generation = 1
        self.compress_calls = 0
        self.release_worker = threading.Event()
        self.committed = threading.Event()
        if not hold_worker:
            self.release_worker.set()
        harness = self

        class HygieneAgent:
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
                harness.compress_calls += 1
                if commit_fence is not None:
                    commit_fence.mark_commit_watermark_fenced()
                spin_started = time.monotonic()
                while not harness.release_worker.is_set():
                    if time.monotonic() - spin_started > 20:
                        return (messages, None)
                    if commit_fence is not None:
                        commit_fence.touch_progress()
                    time.sleep(0.01)
                if commit_fence is not None and not commit_fence.begin_commit():
                    return (messages, None)
                try:
                    self._session_db.archive_and_compact(self.session_id, SUMMARY)
                    self._last_compaction_in_place = True
                    return (list(SUMMARY), None)
                finally:
                    if commit_fence is not None:
                        commit_fence.finish_commit()
                    harness.committed.set()

        def archive_and_compact(*_args, **_kwargs):
            # A compaction archives every active row and inserts the compacted set under new ids.
            self.history = list(SUMMARY)
            self.generation += 10

        fake_db = MagicMock()
        fake_db.get_compression_failure_cooldown.return_value = None
        fake_db.archive_and_compact.side_effect = archive_and_compact

        gateway_run = importlib.import_module("gateway.run")
        _write_config(tmp_path, 0.3 if hold_worker else 30)
        _install_fakes(monkeypatch, gateway_run, tmp_path, HygieneAgent)
        self.runner = _build_runner(gateway_run, _CaptureAdapter(), fake_db)
        _install_handle(monkeypatch, gateway_run, fake_db)

        store = self.runner.session_store
        self.entry = store.get_or_create_session.return_value
        store.load_transcript.side_effect = lambda _sid: list(self.history)
        store.transcript_generation.side_effect = lambda _sid: self.generation
        store.update_session.side_effect = self._update_session
        self.stored_prompt_tokens = []
        self.agent_reports(0)

    def _update_session(self, _session_key, last_prompt_tokens=None, **_kwargs):
        if last_prompt_tokens is not None:
            self.entry.last_prompt_tokens = last_prompt_tokens
            self.stored_prompt_tokens.append(last_prompt_tokens)

    def agent_reports(self, last_prompt_tokens, before_return=None):
        async def run_agent(*_args, **_kwargs):
            if before_return is not None:
                await before_return()
            return {
                "final_response": "ok", "messages": [], "tools": [], "history_offset": 0,
                "last_prompt_tokens": last_prompt_tokens,
            }

        self.runner._run_agent = AsyncMock(side_effect=run_agent)

    async def turn(self):
        assert await asyncio.wait_for(self.runner._handle_message(_make_event()), timeout=15) == "ok"

    async def let_deferred_summary_commit(self):
        self.release_worker.set()
        assert await asyncio.to_thread(self.committed.wait, 10)
        await _drain_deferred(self.runner)
        # The future's done-callback runs on the loop after the worker returns.
        for _ in range(100):
            if self.runner.persistence.coordination.reset_hygiene_failure_streak.called:
                return
            await asyncio.sleep(0.02)
        raise AssertionError("deferred hygiene commit was never adopted")


@pytest.mark.asyncio
async def test_deferred_commit_drops_the_figure_measured_before_it(monkeypatch, tmp_path):
    """The turn that was released at the turn-hold budget stores the size of the old transcript.
    The summary then commits; the next turn must size the compacted transcript, not reuse that
    figure and compact the summary again."""
    h = _Harness(monkeypatch, tmp_path, history=_make_history(6, content_size=400), hold_worker=True)
    h.agent_reports(OVER_THRESHOLD)

    await h.turn()
    assert h.compress_calls == 1
    assert h.entry.last_prompt_tokens == OVER_THRESHOLD
    await h.let_deferred_summary_commit()

    assert h.entry.last_prompt_tokens == 0
    h.agent_reports(UNDER_THRESHOLD)
    await h.turn()
    assert h.compress_calls == 1, "hygiene compacted the freshly compacted transcript again"
    assert h.entry.last_prompt_tokens == UNDER_THRESHOLD


@pytest.mark.asyncio
async def test_figure_reloaded_from_before_a_commit_is_not_trusted(monkeypatch, tmp_path):
    """The reset in the commit callback only reaches the in-memory entry. An entry that still
    carries the old figure (the gateway restarted before the next save) is caught at turn start,
    because the transcript generation no longer matches the one the figure was measured on."""
    h = _Harness(monkeypatch, tmp_path, history=_make_history(6, content_size=400), hold_worker=True)
    h.agent_reports(OVER_THRESHOLD)
    await h.turn()
    await h.let_deferred_summary_commit()

    h.entry.last_prompt_tokens = OVER_THRESHOLD
    h.agent_reports(UNDER_THRESHOLD)
    await h.turn()
    assert h.compress_calls == 1, "hygiene trusted a figure measured before the compaction"


@pytest.mark.asyncio
async def test_turn_running_across_a_deferred_commit_does_not_store_its_figure(monkeypatch, tmp_path):
    """A turn that started on the old transcript and ends after the summary committed measured
    rows that are no longer active. Its end-of-turn write must not put that figure back."""
    h = _Harness(monkeypatch, tmp_path, history=_make_history(6, content_size=400), hold_worker=True)
    h.agent_reports(OVER_THRESHOLD, before_return=h.let_deferred_summary_commit)

    await h.turn()
    assert h.compress_calls == 1
    assert h.stored_prompt_tokens == [0]
    assert h.entry.last_prompt_tokens == 0

    h.agent_reports(UNDER_THRESHOLD)
    await h.turn()
    assert h.compress_calls == 1, "hygiene compacted the freshly compacted transcript again"


@pytest.mark.asyncio
async def test_figure_stays_actual_when_nothing_was_compacted(monkeypatch, tmp_path):
    """No compaction between two turns: the provider figure is still the token source, even when
    the rough estimate of the same transcript is far below the threshold."""
    h = _Harness(monkeypatch, tmp_path, history=list(SUMMARY), hold_worker=False)
    h.agent_reports(OVER_THRESHOLD)

    await h.turn()
    assert h.compress_calls == 0
    assert h.stored_prompt_tokens == [OVER_THRESHOLD]

    h.history = h.history + SUMMARY  # appended rows keep the generation
    await h.turn()
    assert h.compress_calls == 1, "hygiene ignored the provider-reported prompt size"


@pytest.mark.asyncio
async def test_inline_adoption_keeps_the_figure_of_the_turn_that_follows_it(monkeypatch, tmp_path):
    """Hygiene that commits within the turn-hold budget hands the compacted transcript to the same
    turn, so that turn's figure describes the new generation and is stored as before."""
    h = _Harness(monkeypatch, tmp_path, history=_make_history(6, content_size=400), hold_worker=False)
    h.entry.last_prompt_tokens = OVER_THRESHOLD
    h.agent_reports(UNDER_THRESHOLD)

    await h.turn()
    assert h.compress_calls == 1
    assert h.runner._run_agent.await_args.kwargs["history"] == SUMMARY
    assert h.stored_prompt_tokens == [UNDER_THRESHOLD]

    await h.turn()
    assert h.compress_calls == 1


def _seeded_store(tmp_path, count):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    entry = store.get_or_create_session(
        SessionSource(platform=Platform.TELEGRAM, chat_id="generation", user_id="u"))
    db = store._persistence_for_session_id(entry.session_id)
    for index in range(count):
        seed_messages(db, entry.session_id, {
            "role": "user" if index % 2 == 0 else "assistant", "content": f"message {index}"})
    return store, db, entry.session_id


def test_transcript_generation_survives_appends_and_changes_on_compaction(tmp_path):
    store, db, sid = _seeded_store(tmp_path, 6)
    generation = store.transcript_generation(sid)
    assert generation > 0
    watermark = db.messages.active_watermark(sid).last_active

    seed_messages(db, sid, {"role": "user", "content": "arrived during the summary"})
    assert store.transcript_generation(sid) == generation

    # Watermark-fenced commit: the row above the watermark is carried over as concurrent tail.
    commit_compaction(None, db, sid, [{"role": "assistant", "content": "summary"}], watermark=watermark)
    compacted = store.transcript_generation(sid)
    assert compacted > generation
    assert [m["content"] for m in store.load_transcript(sid)] == ["summary", "arrived during the summary"]

    seed_messages(db, sid, {"role": "assistant", "content": "reply"})
    assert store.transcript_generation(sid) == compacted


def test_transcript_generation_changes_when_only_named_rows_are_compacted(tmp_path):
    store, db, sid = _seeded_store(tmp_path, 6)
    generation = store.transcript_generation(sid)
    covered = list(db.messages.active_message_ids(sid))[:4]

    commit_compaction(
        None, db, sid, [{"role": "assistant", "content": "summary"}], covered_ids=covered, unresolved_held=[])

    assert store.transcript_generation(sid) > generation


def test_transcript_generation_is_unknown_for_an_empty_transcript(tmp_path):
    store, _db, sid = _seeded_store(tmp_path, 0)
    assert store.transcript_generation(sid) == 0


def test_prompt_tokens_generation_round_trips_and_defaults_to_unknown():
    entry = SessionEntry(
        session_key="agent:main:telegram:dm:1", session_id="sid", created_at=datetime.now(),
        updated_at=datetime.now(), last_prompt_tokens=1200, prompt_tokens_generation=41,
    )
    data = entry.to_dict()
    assert SessionEntry.from_dict(data).prompt_tokens_generation == 41

    del data["prompt_tokens_generation"]
    assert SessionEntry.from_dict(data).prompt_tokens_generation == 0
