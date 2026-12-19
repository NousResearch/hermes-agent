"""Gateway owner of cache-expiry compaction (``run_watchers``): each due idle chat is compacted in
its own background job under the chat's profile scope, holding the session authority's claim gate
so no turn starts on the history being replaced, and a detached Desktop conversation (cached agent,
no routing entry of its own) is resolved through its live conversation."""

import asyncio
import contextlib
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionEntry, SessionSource
from gateway.config import Platform
from gateway.session_authority import LiveSession
from tests.waiting import async_wait_until

HISTORY = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(6)]


def _source(chat_id="c1", detached_route=None):
    return SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u1", chat_type="dm",
                         detached_route=detached_route)


def _entry(key, session_id, source):
    now = datetime.now()
    return SessionEntry(session_key=key, session_id=session_id, created_at=now, updated_at=now,
                        origin=source, platform=source.platform, chat_type=source.chat_type)


class _Store:
    """The SessionStore surface the watcher and ``route_entry`` read."""

    def __init__(self, entries):
        self.entries = entries

    def lookup_by_session_key(self, key):
        return self.entries.get(key)

    def load_transcript(self, session_id):
        return list(HISTORY)

    def _named_profile_for_key(self, key):
        return None  # standalone gateway: every key is the launch profile's

    def _persistence_for_key(self, key):
        return None  # no store: a detached entry starts from its key alone

    def _lazy(self, name, factory):
        return self.__dict__.setdefault(name, factory())


class _Edge:
    """The warmer surface the owners read: ``claim_edge`` answers *action* and records each claim."""

    def __init__(self, action="compact"):
        self.action, self.claims = action, []

    def claim_edge(self, *, releasing=False, now=None):
        self.claims.append(releasing)
        return self.action


class _Authority:
    def __init__(self, runner):
        self.runner, self.sessions, self.profile_id = runner, {}, "default"

    def logical_owner(self, session_id):
        return session_id


@pytest.fixture
def make_runner(monkeypatch):
    from gateway.run import GatewayRunner

    runners = []

    def make(entries, keys, *, authority=False):
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        runner.session_store = _Store(entries)
        runner.session_authority = _Authority(runner) if authority else None
        runner._agent_cache = {key: (SimpleNamespace(session_id=entries[key].session_id if key in entries
                                                     else key.rsplit(":", 1)[-1], _prompt_cache_warmer=_Edge()),
                                     "sig") for key in keys}
        runner._agent_cache_lock = threading.Lock()
        runner.compacted = []
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        for task in list(getattr(runner, "_background_tasks", ())):
            task.cancel()


async def _compact_and_settle(runner):
    """One scan, then every compaction job it started (they are background tasks)."""
    await runner._compact_idle_sessions_before_cache_expiry()
    await asyncio.gather(*getattr(runner, "_background_tasks", ()), return_exceptions=True)


@pytest.mark.asyncio
async def test_archive_after_claim_skips_cache_expiry_summary(make_runner):
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    runner = make_runner({"k1": _entry("k1", "s1", _source())}, ["k1"])
    agent = runner._agent_cache["k1"][0]
    slots = runner.__dict__["_cache_expiry_slots"] = asyncio.Semaphore(0)

    async def compress(*args, **kwargs):
        runner.compacted.append(True)

    runner._run_manual_compression = compress
    with open_persistence(profile_scope(), eager=True) as store:
        store.sessions.create(NewSession(session_id="s1", source="telegram"))
        agent._session_db = agent.persistence = store
        await runner._compact_idle_sessions_before_cache_expiry()
        assert agent._prompt_cache_warmer.claims == [False]
        store.sessions.set_archived("s1", True)
        slots.release()
        await asyncio.gather(*runner._background_tasks)
    assert runner.compacted == []


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["compact", "idle"])
@pytest.mark.parametrize("archived", [False, True])
async def test_archive_during_agent_setup_stops_the_summary(make_runner, monkeypatch, caplog, tmp_path,
                                                           action, archived):
    """Real AIAgent, store and compression core; only the summary LLM call is stubbed."""
    import logging
    from unittest.mock import patch

    import agent.turn_context_compaction as tcc
    from gateway import run_watchers
    from run_agent import AIAgent
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(tcc, "_codex_native_auto_compaction", lambda agent: False)
    monkeypatch.setattr(tcc, "idle_compaction_admission", lambda *a: object())
    monkeypatch.setattr(tcc, "idle_reference_timestamp", lambda *a: 1.0)
    monkeypatch.setattr(run_watchers, "idle_policy_seconds", lambda agent: 60)
    monkeypatch.setattr(run_watchers, "has_buffered_input", lambda runner, key: False)
    store = storage_handle(tmp_path)
    seed_session(store, "s1", "telegram", model="test/model")
    seed_messages(store, "s1", *(
        {"role": role, "content": f"{role} message {i} " + "context " * 200}
        for i in range(10) for role in ("user", "assistant")))

    def real_agent():
        built = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=store, session_id="s1", skip_context_files=True,
                        skip_memory=True)
        built.compression_in_place = True
        built.context_compressor.tail_token_budget = 10
        return built

    builder = real_agent()
    entry = _entry("k1", "s1", _source())
    runner = make_runner({"k1": entry}, ["k1"])
    runner.session_store.load_transcript = lambda session_id: [
        {"role": role, "content": f"{role} message {i} " + "context " * 200}
        for i in range(10) for role in ("user", "assistant")]
    live_agent = runner._agent_cache["k1"][0]
    live_agent._session_db = live_agent.persistence = store
    persisted = []

    async def build(session_id, model, runtime_kwargs):
        if archived:
            store.sessions.set_archived("s1", True)
        return builder

    async def persist(*args, **kwargs):
        persisted.append(True)

    async def in_executor(func):
        return await asyncio.to_thread(func)

    async def cleanup(*args, **kwargs):
        pass

    runner._session_key_for_source = lambda source: "k1"
    runner._resolve_session_agent_runtime = lambda **kwargs: ("test/model", {"api_key": "test-key"})
    runner._resolve_session_reasoning_config = lambda **kwargs: None
    runner._build_manual_compression_agent = build
    runner._persist_manual_compression = persist
    runner._run_in_executor_with_context = in_executor
    runner._cached_agent_for = lambda *args, **kwargs: None
    runner._evict_cached_agent = lambda key: None
    runner._cleanup_agent_resources_off_loop = cleanup
    caplog.set_level(logging.INFO, logger="gateway.run")
    with patch.object(builder.context_compressor, "_generate_summary", return_value="SUMMARY") as summary:
        await runner._compact_before_cache_expiry("k1", live_agent, asyncio.Semaphore(1),
                                                  run_watchers.IDLE_ACTION if action == "idle" else action)
    builder.close()
    lines = [record.getMessage() for record in caplog.records]
    assert summary.call_count == (0 if archived else 1), lines
    assert persisted == ([] if archived else [True]), lines
    assert any("Automatic compaction skipped, session archived" in line for line in lines) is archived, lines
    if archived:
        assert not any("Cache-expiry compaction: session" in line for line in lines), lines
        assert not any("Background idle compaction: session" in line for line in lines), lines


@pytest.mark.asyncio
async def test_standalone_gateway_compacts_inside_the_launch_profile_scope(make_runner):
    """``multiplex_profiles`` off still binds the launch scope: once a hosted room flips the
    credential guard, an unscoped summary would fail closed on every credential read."""
    runner = make_runner({"k1": _entry("k1", "s1", _source())}, ["k1"])
    scope = []

    @contextlib.contextmanager
    def launch_scope():
        scope.append("entered")
        yield
        scope.append("exited")

    runner._standalone_launch_scope = launch_scope

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append((entry.session_id, trigger, list(scope)))
    runner._run_manual_compression = compress

    await _compact_and_settle(runner)

    assert runner.compacted == [("s1", "cache_expiry", ["entered"])]
    assert scope == ["entered", "exited"]


@pytest.mark.asyncio
async def test_a_turn_claim_waits_for_the_compaction_holding_the_claim_gate(make_runner):
    """A message arriving mid-summary must not start a reply on the old history while the summary
    replaces it: the authority's FIFO claim takes ``claim_gate``, which the compaction holds."""
    runner = make_runner({"k1": _entry("k1", "s1", _source())}, ["k1"], authority=True)
    live = runner.session_authority.sessions["s1"] = LiveSession(_source(), "k1")
    release, order = asyncio.Event(), []

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        order.append("summary started")
        await release.wait()
        order.append("summary committed")
    runner._run_manual_compression = compress

    scan = asyncio.create_task(runner._compact_idle_sessions_before_cache_expiry())
    await async_wait_until(lambda: order == ["summary started"], timeout=5)

    async def claim():
        async with live.claim_gate:
            order.append("turn claimed")
    claimer = asyncio.create_task(claim())
    await asyncio.sleep(0)
    assert order == ["summary started"]  # the claim is parked behind the compaction
    release.set()
    await asyncio.wait_for(claimer, timeout=5)
    assert order == ["summary started", "summary committed", "turn claimed"]
    await asyncio.wait_for(scan, timeout=5)


@pytest.mark.asyncio
async def test_a_slow_summary_neither_delays_another_chat_nor_holds_up_the_scan(make_runner):
    """A summary may run for minutes: the next due chat starts at once (it would otherwise go cold
    before its turn) and the scan returns to its cadence."""
    entries = {"slow": _entry("slow", "s-slow", _source("c1")), "fast": _entry("fast", "s-fast", _source("c2"))}
    runner = make_runner(entries, ["slow", "fast"])
    never = asyncio.Event()

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append(entry.session_id)
        if entry.session_id == "s-slow":
            await never.wait()
    runner._run_manual_compression = compress

    await asyncio.wait_for(runner._compact_idle_sessions_before_cache_expiry(), timeout=5)
    await async_wait_until(lambda: sorted(runner.compacted) == ["s-fast", "s-slow"], timeout=5)
    # The slow chat's job is still in flight: the next pass never compacts it a second time.
    await asyncio.wait_for(runner._compact_idle_sessions_before_cache_expiry(), timeout=5)
    await async_wait_until(lambda: runner.compacted.count("s-fast") == 2, timeout=5)
    assert runner.compacted.count("s-slow") == 1
    never.set()


@pytest.mark.asyncio
async def test_a_detached_desktop_conversation_without_a_routing_entry_is_compacted(make_runner):
    """A detached conversation has a cached agent but no store entry: its live conversation names
    the entry, so the window the scan already claimed is not wasted."""
    key = "agent:main:detached:s-det"
    runner = make_runner({}, [key], authority=True)
    runner.session_authority.sessions["s-det"] = LiveSession(_source(detached_route=key), key)

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append((entry.session_key, entry.session_id))
    runner._run_manual_compression = compress

    await _compact_and_settle(runner)

    assert runner.compacted == [(key, "s-det")]


@pytest.mark.asyncio
async def test_a_job_queued_behind_a_summary_skips_a_key_that_new_rerouted(make_runner):
    """The claim and the warm window belong to the chat the job was queued for: when ``/new``
    re-routes the key while the job waits for a slot, the new chat is not compacted."""
    runner = make_runner({"k1": _entry("k1", "s-old", _source())}, ["k1"])

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append(entry.session_id)
    runner._run_manual_compression = compress
    runner.session_store.entries["k1"] = _entry("k1", "s-new", _source())  # /new before the slot

    await _compact_and_settle(runner)

    assert runner.compacted == []


@pytest.mark.asyncio
async def test_running_chat_is_not_claimed_by_the_scan(make_runner):
    runner = make_runner({"k1": _entry("k1", "s1", _source())}, ["k1"])
    claims = runner._agent_cache["k1"][0]._prompt_cache_warmer.claims
    runner._session_state("k1").turn.agent = object()
    assert runner._cache_expiry_due_keys() == []
    assert claims == []
    runner._session_state("k1").turn.agent = None
    assert len(runner._cache_expiry_due_keys()) == 1
    assert len(claims) == 1


@pytest.mark.asyncio
async def test_summary_slots_bound_parallel_work_without_dropping_queued_chats(make_runner):
    entries = {f"k{i}": _entry(f"k{i}", f"s{i}", _source(f"c{i}")) for i in range(4)}
    runner = make_runner(entries, list(entries))
    release = asyncio.Event()

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append(entry.session_id)
        await release.wait()
    runner._run_manual_compression = compress
    try:
        await runner._compact_idle_sessions_before_cache_expiry()
        await async_wait_until(lambda: len(runner.compacted) >= 3, timeout=5)
        # Give the fourth job an event-loop turn to reach the same semaphore.
        await asyncio.sleep(0)
        assert len(runner.compacted) == 3
        assert len(runner._cache_expiry_jobs) == 4
    finally:
        release.set()
        await asyncio.gather(*getattr(runner, "_background_tasks", ()), return_exceptions=True)
    assert sorted(runner.compacted) == ["s0", "s1", "s2", "s3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["already_running", "started_during_read", "short_history"])
async def test_claimed_job_rechecks_running_state_and_minimum_history(make_runner, state):
    entry = _entry("k1", "s1", _source())
    runner = make_runner({"k1": entry}, ["k1"])
    loaded = []

    async def load(session_id):
        loaded.append(session_id)
        if state == "started_during_read":
            runner._session_state("k1").turn.agent = object()
        return HISTORY[:2] if state == "short_history" else list(HISTORY)

    async def compress(*args, **kwargs):
        runner.compacted.append("unexpected")
    runner._async_session_store = SimpleNamespace(_store=runner.session_store, load_transcript=load)
    runner._run_manual_compression = compress
    if state == "already_running":
        runner._session_state("k1").turn.agent = object()
    agent = runner._agent_cache["k1"][0]
    await runner._compact_claimed_session("k1", entry, agent)
    assert runner.compacted == []
    assert loaded == ([] if state == "already_running" else ["s1"])


@pytest.mark.asyncio
async def test_cold_claim_offloads_instead_of_requesting_a_summary(make_runner, monkeypatch):
    import agent.turn_proactive_prune as prune

    entry = _entry("k1", "s1", _source())
    runner = make_runner({"k1": entry}, ["k1"])
    agent = runner._agent_cache["k1"][0]
    agent._prompt_cache_warmer.action = "offload"
    offloads = []

    def offload(live_agent, history, session_id):
        offloads.append((live_agent is agent, history == HISTORY, session_id))
        return history

    async def compress(*args, **kwargs):
        runner.compacted.append("unexpected")
    monkeypatch.setattr(prune, "offload_cold_history", offload)
    runner._run_manual_compression = compress
    await _compact_and_settle(runner)
    assert offloads == [(True, True, "s1")]
    assert runner.compacted == []


@pytest.mark.asyncio
async def test_the_edge_watcher_looks_again_before_the_last_keep_alive_runs_out(make_runner, monkeypatch):
    """The edge is due when the next keep-alive would have gone out, ~50 s before a 5m entry ends: the
    gateway must look again inside that margin, or the chat is summarised after its cache died and a
    message in between pays the whole cold prompt (the 300 s housekeeping pass compacted 7 min late)."""
    import gateway.run_watchers as watchers
    from agent.prompt_cache_lifecycle.warmer import cache_warming_delay_s

    runner = make_runner({"k1": _entry("k1", "s1", _source())}, ["k1"])
    edge = runner._agent_cache["k1"][0]._prompt_cache_warmer
    edge.action, runner._running, sleeps = None, True, []  # keep-alives still running on the first scan

    async def sleep(_runner, seconds):
        sleeps.append(seconds)
        edge.action = "compact"  # the budget ran out during this wait
        await asyncio.sleep(0)
    monkeypatch.setattr(watchers, "_interruptible_sleep", sleep)

    async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
        runner.compacted.append(trigger)
        runner._running = False
    runner._run_manual_compression = compress

    await asyncio.wait_for(runner._cache_edge_watcher(), timeout=5)
    await asyncio.gather(*getattr(runner, "_background_tasks", ()), return_exceptions=True)
    assert runner.compacted == ["cache_expiry"]
    assert sleeps and max(sleeps) < 300 - (cache_warming_delay_s(300) or 300)


def test_an_off_turn_compaction_moves_the_viewers_context_meter():
    """The cache edge compacts with no viewer turn running: the frame it publishes must move the
    attached CLI's bar to the compacted size (and cold), priced with the session's own tools, or the
    bar keeps showing the old 481K."""
    from agent.context_breakdown import context_display_source
    from agent.conversation_compression_manual import estimate_request_tokens
    from agent.usage_anchor import anchored_context_tokens
    from gateway.session_usage import publish_compacted_context
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.gateway_connection import GatewayConnection
    from tui_gateway.contracts.events import SessionUsagePayload

    published = []
    live = LiveSession(_source(), "k1")
    live.event_stream = SimpleNamespace(publish=lambda sid, payload, *, event_type: published.append(
        (sid, payload, event_type)))
    window = SimpleNamespace(context_length=1_000_000)
    own = SimpleNamespace(_cached_system_prompt="s" * 8000, tools=None, context_compressor=window)
    throwaway = SimpleNamespace(_cached_system_prompt="", tools=[{"name": "t" * 40_000}], context_compressor=window)
    other = LiveSession(_source(), "k1")  # the conversation a /resume mid-summary routed the key to
    other.event_stream = SimpleNamespace(publish=lambda *a, **k: published.append(("wrong chat", a)))
    # The stored transcript the size prices: its newest active row and the model calls the store counted.
    stored = {"api_call_count": 12, "newest": 40}
    persistence = SimpleNamespace(
        lineage=SimpleNamespace(tip=lambda sid: sid),
        sessions=SimpleNamespace(get=lambda sid: SimpleNamespace(as_session_row=lambda: stored)),
        messages=SimpleNamespace(active_watermark=lambda sid: SimpleNamespace(last_active=stored["newest"])))
    authority = SimpleNamespace(sessions={"root": live, "resumed": other}, profile_id="default", persistence=persistence,
                                agent=lambda ref: own, logical_owner=lambda sid: {"s-old": "root"}.get(sid, sid))
    runner = SimpleNamespace(session_store=_Store({}), session_authority=authority,
                             _cache_expiry_route=lambda key: (authority, None, "resumed"))
    compacted = [{"role": "user", "content": "summary " * 500}, {"role": "assistant", "content": "ok"}]

    publish_compacted_context(runner, "k1", "s-old", throwaway, compacted)()
    publish_compacted_context(runner, "k1", "s-old", throwaway, compacted)()  # a second compaction counts again

    assert [entry[0] for entry in published] == ["root", "root"] and getattr(other, "compression_count", 0) == 0
    (sid, payload, kind), second = published[0], published[1][1]
    assert (sid, kind) == ("root", "session.usage")
    SessionUsagePayload.model_validate(payload)
    viewer = GatewayAgent(connection=GatewayConnection(connect=None), session_id="local-viewer")
    viewer.context_compressor.last_prompt_tokens, viewer.prompt_cache_warm_until = 481_213, 9e9
    # The viewer still holds the pre-compaction transcript: an ask, a large tool result, a reply.
    viewer._session_messages = [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                                                            "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 120_000},
        {"role": "assistant", "content": "done"}]
    repaints = []
    viewer.usage_update_callback = lambda: repaints.append(viewer.context_compressor.last_prompt_tokens)
    viewer.apply_session_usage(payload)
    assert viewer.context_compressor.last_prompt_tokens == estimate_request_tokens(own, compacted)
    assert repaints == [estimate_request_tokens(own, compacted)]  # the idle bar redraws with it
    # What the status bar shows: the frame's figure, marked estimated, never re-derived over the old rows.
    assert anchored_context_tokens(viewer._session_messages, viewer._turn_base_usage_anchor) is None
    assert context_display_source(viewer.context_compressor) == "local_estimate"
    viewer.apply_session_usage(dict(payload))  # an identical session.stats refresh, no message sent
    assert anchored_context_tokens(viewer._session_messages, viewer._turn_base_usage_anchor) is None
    # A viewer attaching later (a resume) paints the snapshot's compacted reading before any frame.
    connection = GatewayConnection(connect=None)
    connection.state("late-viewer").info = {"usage": {"context_used": 5_000, "context_max": 1_000_000,
                                                      "context_source": "local_estimate", "compressions": 3}}
    late = GatewayAgent(connection=connection, session_id="late-viewer")
    assert (late.context_compressor.last_prompt_tokens, late.context_compressor.compression_count) == (5_000, 3)
    assert context_display_source(late.context_compressor) == "local_estimate"
    assert viewer.context_compressor.context_length == 1_000_000
    assert viewer.prompt_cache_warm_until == 0.0
    assert (payload["compression_count"], second["compression_count"]) == (1, 2)
    # An eviction-triggered compaction: the cache already released the session's agent, the job holds it.
    from gateway.session_usage import compacted_context
    released = SimpleNamespace(_cached_system_prompt="s" * 8000, tools=None, session_api_calls=12,
                               context_compressor=SimpleNamespace(context_length=1_000_000, compression_count=5))
    authority.agent = lambda ref: None
    send = publish_compacted_context(runner, "k1", "s-old", throwaway, compacted, released)
    ref = SimpleNamespace(session_id="root")
    # Recorded before the frame goes out (the caller sends it after evicting the old agent).
    assert compacted_context(authority, ref, live, None)["context_tokens"] == estimate_request_tokens(released, compacted)
    send()
    third = published[-1][1]
    assert (third["compression_count"], third["context_tokens"]) == (6, estimate_request_tokens(released, compacted))
    # session.stats / a resume answer that size, not 0, only while it prices the stored transcript.
    assert compacted_context(authority, ref, live, released) == {}  # a resident agent that measured answers itself
    stored["api_call_count"] = 13  # a turn on any surface (messaging included) measured it
    assert compacted_context(authority, ref, live, None) == {}
    publish_compacted_context(runner, "k1", "s-old", throwaway, compacted, released)
    stored["newest"] = 31  # a rewind retired rows the size counted
    assert compacted_context(authority, ref, live, None) == {}
    stored["newest"] = 40  # and the record is gone for good, not revived by later rows
    assert compacted_context(authority, ref, live, None) == {}
    # A newer compaction's record, published while an older read is checking the store, survives it.
    publish_compacted_context(runner, "k1", "s-old", throwaway, compacted, released)
    newer = {"mark": ("root", 50, 13), "stats": {"context_tokens": 1}}
    watermark = persistence.messages.active_watermark

    def racing_read(sid):
        live.compacted_context = newer
        return SimpleNamespace(last_active=31)  # the older record's check fails
    persistence.messages.active_watermark = racing_read
    assert compacted_context(authority, ref, live, None) == {} and live.compacted_context is newer
    persistence.messages.active_watermark = watermark
