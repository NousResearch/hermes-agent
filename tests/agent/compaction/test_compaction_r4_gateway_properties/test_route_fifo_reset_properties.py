"""Zero-mock properties: the logical FIFO, overflow resets and route heals across a compression.

Every example opens a fresh ``HERMES_HOME`` (its own ``TemporaryDirectory``, a real ``config.yaml``, the
process home override and ``HERMES_HOME`` both pointed at it, cwd inside it) and closes its stores with
``persistence_assembly.close_stores_under``. The objects are the production ones: a full ``GatewayRunner``
with ``initialize_session_authority`` (its drains run for real: no scheduling knob is turned off), a real
``SessionStore`` over real SQLite and real ``AIAgent`` turns against a loopback model.

Properties:

1. Native FIFO identity (Discord DM). Every admission of a route names its logical owner; a compression that
   publishes a child and advances the route while the first turn runs leaves the queue on that owner: the drain
   executes every message in admission order, every admission ends ``terminal``, a ``TurnRunner`` built on the
   continuation publishes to the owner, an exact redelivery is the same admission, and a later message joins the
   same FIFO. The turn the compression rotated stores its result whole (``_compressed``, the continuation's
   session id, the runner's proven turn boundary); the others store only their own suffix.
2. Overflow reset: after ``k`` overflow rotations the display and the paged transcript (any page size) read every
   earlier message in order while the model reads only the newest session; a user reset (local, after any number
   of overflow rotations) and a messaging ``/new`` stay cleared.
3. Route heal: a stale route naming a subagent worker (marked with ``_delegate_from`` or not) whose run compressed
   through ``h`` hops heals to the chat's own session; ``f`` failed owner reopens (a real SQLite failure) each
   raise with the route left on the worker, then the next message heals it; a worker the chat adopted keeps its
   compression tip; a named profile's worker is checked in that profile's store.

Stand-ins, each at a boundary:

* ``FakeLLMServer``: the loopback model for the FIFO's turns; its responder holds the first turn's model call on
  an ``Event`` so the compression lands while that turn runs (the order a real slow model gives).
* ``_DiscordOutbox``: the real ``DiscordAdapter`` with only ``send`` replaced by a recorder (no Discord API).
* The split is the production store publication (``db.lineage.publish_compression_child``) plus
  ``SessionStore.advance_compression_session``; the overflow turns are settled through the store's admissions
  API (``admit``/``claim``/``settle``), the result shape a compression-exhausted turn stores.
* The stale worker route is written into the real store's route table (``_entries`` + ``_save``), the shape a
  capture without ``switch_session`` leaves; the failed reopen is a ``TEMP TRIGGER ... RAISE(FAIL)`` on the
  store's writer connection, dropped after the scheduled failures.
* Identical prompts are kept distinct per example: the lineage display read folds identical rows of successive
  segments into one generation, which is that read's rule, not the overflow property under test.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore
from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import close_stores_under
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until

Row = dict[str, Any]


def _slow(examples: int) -> settings:
    """Loopback cells: no shrinking, no deadline, few examples."""
    return settings(max_examples=examples, deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate],
                    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_ACTOR_CAPS = frozenset({"session:create", "session:read", "session:submit", "session:control"})


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


# --- per-example profile -----------------------------------------------------------------------


@contextlib.contextmanager
def _env(**values: str):
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)


@contextlib.contextmanager
def _profile(base_url: str = "http://127.0.0.1:9/v1", **sections: Any):
    """A fresh profile home with a real config.yaml (JSON is valid YAML), bound for this example only."""
    with tempfile.TemporaryDirectory(prefix="r4w3-", ignore_cleanup_errors=True) as tmp:
        home, cwd = Path(tmp) / "home", Path(tmp) / "cwd"
        home.mkdir()
        cwd.mkdir()
        config = {"model": {"provider": "custom", "base_url": base_url, "default": "fake-model",
                            "context_length": 128000},
                  "agent": {"api_max_retries": 1},
                  "telemetry": {"shared_metrics": {"enabled": False, "send": False, "offer_version": OFFER_VERSION}},
                  "auxiliary": {"title_generation": {"enabled": False}},
                  "platform_toolsets": {"discord": ["todo"], "cli": []},
                  "database": {"synchronous": "off"},  # durability is not under test; fsync is per-example cost
                  **sections}
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        (home / ".env").write_text("OPENAI_API_KEY=sk-fake-e2e\n", encoding="utf-8")
        token, previous = set_hermes_home_override(home), os.getcwd()
        os.chdir(cwd)
        try:
            with _env(HERMES_HOME=str(home), DISCORD_ALLOWED_USERS="42"):
                yield home
        finally:
            os.chdir(previous)
            reset_hermes_home_override(token)
            close_stores_under(home)


def _runtime_cls():
    from plugins.platforms.discord.adapter import DiscordAdapter

    class _DiscordOutbox(DiscordAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None, **_kw):
            return SendResult(success=True, message_id="1")

    return _DiscordOutbox


async def _native_runtime():
    """A full runner + session authority serving one Discord DM through the real adapter wiring."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority

    runner = GatewayRunner(GatewayConfig())
    adapter = _runtime_cls()(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    return runner, authority, adapter.build_source(chat_id="42", chat_type="dm", user_id="42")


def _close(runner) -> None:
    """Stop the runner's executors and close its handles before the example's home goes away."""
    runner._shutdown_executor(drain_timeout=1)
    runner.session_store.close_all_db_handles()
    runner.close_all_session_db_handles()


async def _admit(runner, authority, event):
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home

    with native_callback(runner, event, get_hermes_home()):
        return await authority.admit_native(event)


def _user_text(record: dict) -> str:
    users = [m for m in record["body"]["messages"] if m.get("role") == "user"]
    content = users[-1]["content"] if users else ""
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content).split("\n\n[System note")[0]


def _stored(db, admission_id: str) -> dict:
    return db.admissions.settled_result(admission_id=admission_id).result["result"]


def _row_texts(messages) -> list:
    return [m.get("content") for m in messages if isinstance(m, dict)]


async def _local_chat(cwd: Path):
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    user = SessionActor("uid:1000", "default", _ACTOR_CAPS, "native")
    ref = create_local_session(authority, user, {"request_id": "chat", "source": "gui", "cwd": str(cwd),
                                                 "model": "fixture", "toolsets": []})
    return runner, authority, user, ref


# --- 1. native FIFO identity across a compression --------------------------------------------


@_slow(2)
@example(before=2, third=True, retry=0)
@given(before=st.integers(1, 3), third=st.booleans(), retry=st.integers(0, 2))
def test_native_fifo_stays_on_the_logical_owner_across_a_compression(llm, before, third, retry):
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    retry %= before
    names = [f"msg{i}" for i in range(before)]
    gate, seen = threading.Event(), []

    def answer(record):
        seen.append(_user_text(record))
        if len(seen) == 1:
            gate.wait(30)  # the first turn is still running while the compression lands
        return Text(f"reply to {seen[-1]}")

    llm.reset(script=answer)
    with _profile(llm.base_url):
        async def scenario():
            runner, authority, source = await _native_runtime()
            db = authority.persistence
            events = [MessageEvent(text=name, source=source, message_id=name) for name in names]
            receipts = [await _admit(runner, authority, event) for event in events]
            key = runner.session_store._generate_session_key(source)
            parent = runner.session_store.peek_session_id(key)
            assert {r.ref.session_id for r in receipts} == {parent}
            await async_wait_until(lambda: seen, timeout=30, what="first turn reached the model")

            child = parent + "-child"
            db.lineage.publish_compression_child(parent, CompressionChild(session_id=child, source="discord"),
                                                 [NewMessage.from_live({"role": "user", "content": "summary"})],
                                                 require_compression_lease=False)
            assert runner.session_store.advance_compression_session(key, parent, child) is not None
            assert runner.session_store.peek_session_id(key) == child
            ctx = TurnContext(session_id=child, session_key=key, source=source)
            assert TurnRunner(runner, ctx)._approval_owner[1] == parent  # execution callbacks reach the owner
            gate.set()

            def settled(count):
                rows = db.admissions.list(session_id=parent, pending_only=False)
                return len(rows) == count and all(r.status == "terminal" for r in rows) and rows

            rows = await async_wait_until(lambda: settled(before), timeout=60, what="FIFO drained")
            assert [r.request_id for r in rows] == names
            assert seen == names, seen
            first = _stored(db, receipts[0].admission_id)
            assert first["_compressed"] is True and first["session_id"] == child
            idx = first["current_turn_user_idx"]
            assert first["messages"][idx]["content"] == names[0] and first["current_turn_message_uid"]
            assert _row_texts(first["messages"])[-1] == f"reply to {names[0]}"
            for name, receipt in zip(names[1:], receipts[1:]):
                later = _stored(db, receipt.admission_id)
                assert later["_messages_are_turn_suffix"] is True and name not in _row_texts(later["messages"])
                assert _row_texts(later["messages"])[-1] == f"reply to {name}"

            again = await _admit(runner, authority, events[retry])
            assert again.admission_id == receipts[retry].admission_id
            if third:
                receipt = await _admit(runner, authority, MessageEvent(text="third", source=source,
                                                                       message_id="third"))
                assert receipt.ref.session_id == parent
                rows = await async_wait_until(lambda: settled(before + 1), timeout=60, what="third drained")
                assert [r.request_id for r in rows] == [*names, "third"]
            assert seen == names + (["third"] if third else []), seen
            _close(runner)

        asyncio.run(scenario())


# --- 2. overflow reset ---------------------------------------------------------------------------


def _texts(messages) -> list:
    return [m.content for m in messages]


def _ran_out_of_room(authority, owner: str, session_id: str) -> None:
    """Settle a turn of *owner* that ran in *session_id* and could not be compressed to fit its model."""
    admissions = authority.persistence.admissions
    admissions.admit(epoch=authority.epoch, principal_id="uid:1000", session_id=owner,
                     request_id=f"overflow-{session_id}", payload={"text": "is it done?"})
    turn = admissions.claim(epoch=authority.epoch, session_id=owner)
    admissions.settle(epoch=authority.epoch, admission_id=turn.admission_id, generation=turn.generation,
                      outcome="failed", result={"result": {"session_id": session_id, "failed": True,
                                                           "compression_exhausted": True}})


async def _overflow(runner, authority, ref, rotations: list[str]):
    store, live = authority.persistence, authority.sessions[ref.session_id]
    entry = runner.session_store.lookup_by_session_key(live.route)
    for prompt in rotations:
        _ran_out_of_room(authority, ref.session_id, entry.session_id)
        entry = await runner._hmwa_rotate_exhausted_session(entry, live.route, live.source)
        seed_messages(store, entry.session_id, {"role": "user", "content": prompt})
    return entry


_prompts = st.lists(st.sampled_from(["continue", "and now?", "go on", "next"]), max_size=3, unique=True)


@_slow(4)
@example(prior=2, prompts=["continue", "and now?"], page=1)
@example(prior=1, prompts=[], page=2)
@given(prior=st.integers(1, 4), prompts=_prompts, page=st.integers(1, 3))
def test_an_overflow_rotated_chat_reads_its_history_but_the_model_starts_fresh(prior, prompts, page):
    prior_rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"earlier {i}"} for i in range(prior)]
    with _profile() as home:
        async def scenario():
            runner, authority, _user, ref = await _local_chat(home.parent / "cwd")
            store = authority.persistence
            seed_messages(store, ref.session_id, *prior_rows)
            entry = await _overflow(runner, authority, ref, prompts)
            shown = [r["content"] for r in prior_rows] + prompts
            opened = store.messages.read_resume_with_prefix(entry.session_id)
            assert _texts(opened.display) == shown
            assert _texts(opened.model) == (prompts[-1:] if prompts else shown)
            pages, cursor = [], None
            while True:
                got = store.messages.read_transcript_page(entry.session_id, TranscriptRead(
                    view=TranscriptView.DISPLAY, latest=True, limit=page, before_cursor=cursor,
                    include_lineage=True))
                pages = [*_texts(got.rows), *pages]
                if (cursor := got.next_cursor) is None:
                    break
            assert pages == shown
            _close(runner)

        asyncio.run(scenario())


@_slow(4)
@example(surface="local", prompts=[])
@example(surface="messaging", prompts=[])
@given(surface=st.sampled_from(["local", "messaging"]), prompts=_prompts)
def test_a_chat_its_user_reset_stays_cleared(surface, prompts):
    from gateway.session_mutations import mutate_session

    with _profile() as home:
        async def scenario():
            runner, authority, user, ref = await _local_chat(home.parent / "cwd")
            store = authority.persistence
            if surface == "local":
                seed_messages(store, ref.session_id, {"role": "user", "content": "the thesis"})
                entry = await _overflow(runner, authority, ref, prompts)
                _ran_out_of_room(authority, ref.session_id, entry.session_id)  # stayed; its user then cleared it
                row = store.sessions.get(ref.session_id)
                reset = await mutate_session(authority, user, ref, {
                    "session_id": ref.session_id, "request_id": "reset", "expected_revision": row.runtime_revision,
                    "expected_generation": row.runtime_generation, "operation": "reset", "payload": {}})
                fresh = reset["target_session_id"]
            else:
                source = SessionSource(Platform.TELEGRAM, "42", user_id="7", chat_type="dm")
                entry = runner.session_store.get_or_create_session(source)
                seed_messages(store, entry.session_id, {"role": "user", "content": "the thesis"},
                              *({"role": "user", "content": p} for p in prompts))
                fresh = runner.session_store.reset_session(entry.session_key).session_id
            seed_messages(store, fresh, {"role": "user", "content": "something else"})
            assert _texts(store.messages.read_resume_conversations(fresh).display) == ["something else"]
            assert _texts(store.messages.read_resume_with_prefix(fresh).display) == ["something else"]
            _close(runner)

        asyncio.run(scenario())


# --- 3. route heal ---------------------------------------------------------------------------------

_SOURCE = SessionSource(platform=Platform.TELEGRAM, user_id="1", chat_id="1", chat_type="dm")


def _compress_chain(db, sid: str, hops: int, model_config: dict) -> str:
    """``hops`` real compression publications from *sid*, each under its own lock; returns the tip."""
    base = sid
    for hop in range(hops):
        tip, holder = f"{base}-c{hop + 1}", f"holder-{hop}"
        assert db.coordination.try_acquire_compression_lock(session_id=sid, holder=holder, ttl_seconds=60)
        db.lineage.publish_compression_child(
            sid, CompressionChild(session_id=tip, source="subagent", system_prompt="p", model_config=model_config),
            [NewMessage.from_live({"role": "user", "content": "summary"})], compression_lock_holder=holder)
        sid = tip
    return sid


def _stale_route(store, entry, worker: str) -> None:
    with store._lock:  # the capture: the route names the worker, written without switch_session
        store._entries[entry.session_key] = replace(entry, session_id=worker)
        store._save()


@settings(max_examples=12, deadline=None)
@example(marked=False, hops=1)
@example(marked=True, hops=1)
@given(marked=st.booleans(), hops=st.integers(1, 3))
def test_a_worker_that_compressed_under_a_stale_route_never_keeps_the_chat(marked, hops):
    with _profile() as home:
        store = SessionStore(home / "sessions", GatewayConfig())
        db = store.persistence
        try:
            entry = store.get_or_create_session(_SOURCE)
            parent = entry.session_id
            seed_messages(db, parent, {"role": "user", "content": "host apps on the cluster"})
            worker = parent + "-worker"
            config = {"_delegate_from": parent} if marked else {}
            seed_session(db, worker, "subagent", parent_session_id=parent, model_config=config)
            _stale_route(store, entry, worker)
            tip = _compress_chain(db, worker, hops, config)
            assert db.sessions.get(tip).created_source == "subagent"
            assert store.get_or_create_session(_SOURCE).session_id == parent
            assert store.peek_session_id(entry.session_key) == parent
        finally:
            db.close()


@settings(max_examples=8, deadline=None)
@example(failures=1, hops=1)
@given(failures=st.integers(1, 3), hops=st.integers(1, 2))
def test_a_failed_owner_reopen_is_retried_from_the_worker(failures, hops):
    """The route a marked worker took over goes back to its chat once the owner row reopens; each failed
    reopen (a real SQLite failure on the owner's row) raises with the route still on the worker."""
    with _profile() as home:
        store = SessionStore(home / "sessions", GatewayConfig())
        db = store.persistence
        try:
            entry = store.get_or_create_session(_SOURCE)
            owner = entry.session_id
            worker = owner + "-worker"
            seed_session(db, worker, "subagent", parent_session_id=owner, model_config={"_delegate_from": owner})
            assert store.switch_session(entry.session_key, worker) is not None  # ends the owner row
            raw_holder(db)._execute_write(lambda conn: conn.execute(  # the pre-adoption takeover
                "UPDATE sessions SET model_config = json_remove(model_config, '$._chat_adopted') WHERE id = ?",
                (worker,)))
            _compress_chain(db, worker, hops, {})
            conn = raw_holder(db)._conn
            conn.execute("CREATE TEMP TRIGGER r4_reopen_fails BEFORE UPDATE ON sessions WHEN OLD.id = "
                         f"'{owner}' BEGIN SELECT RAISE(FAIL, 'store busy'); END")
            try:
                for _ in range(failures):
                    with pytest.raises(Exception, match="store busy"):
                        store.get_or_create_session(_SOURCE)
                    assert store.peek_session_id(entry.session_key) == worker
            finally:
                conn.execute("DROP TRIGGER r4_reopen_fails")
            assert store.get_or_create_session(_SOURCE).session_id == owner
            assert db.sessions.get(owner).ended_at is None
        finally:
            db.close()


@settings(max_examples=6, deadline=None)
@example(hops=1)
@given(hops=st.integers(1, 3))
def test_a_worker_the_chat_adopted_keeps_its_compression_tip(hops):
    with _profile() as home:
        store = SessionStore(home / "sessions", GatewayConfig())
        db = store.persistence
        try:
            entry = store.get_or_create_session(_SOURCE)
            worker = entry.session_id + "-worker"
            seed_session(db, worker, "subagent", parent_session_id=entry.session_id)
            assert store.switch_session(entry.session_key, worker) is not None
            tip = _compress_chain(db, worker, hops, {"_chat_adopted": True})
            assert store.get_or_create_session(_SOURCE).session_id == tip
        finally:
            db.close()


def test_a_named_profiles_worker_tip_is_checked_in_that_profiles_store():
    """The tip is not in the route index yet, so only the route key names the store that holds it."""
    from hermes_cli.profiles import get_profile_dir

    with _profile() as home, _env(HERMES_BASE_HOME=str(home)):
        profile = get_profile_dir("alpha")
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n")
        store = SessionStore(home / "sessions", GatewayConfig(multiplex_profiles=True))
        source = replace(_SOURCE, profile="alpha")
        try:
            entry = store.get_or_create_session(source)
            db = store._persistence_for_key(entry.session_key)
            assert db is not None and db is not store.persistence
            parent = entry.session_id
            seed_messages(db, parent, {"role": "user", "content": "host apps on the cluster"})
            worker = parent + "-worker"
            seed_session(db, worker, "subagent", parent_session_id=parent)
            _stale_route(store, entry, worker)
            _compress_chain(db, worker, 1, {})
            assert store.get_or_create_session(source).session_id == parent
        finally:
            store.close_all_db_handles()


