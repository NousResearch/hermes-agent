"""Background idle compaction (``compression.idle_compact_after_seconds``) on every route (#97390).

The housekeeping tick compacts a cached chat once its idle policy has passed, without waiting for the
next message, also where no prompt-cache keep-alive runs (local models, custom endpoints): the chat's
cached agent has no warmer there, so the cache edge never claims it. It runs the cache-edge job (one per
key, the claim gate, the manual-compression pipeline) with the ``idle`` trigger, once per idle stretch,
and only when the turn-start idle gates admit the stored transcript. A channel override sets or
disables the policy for one channel.
"""

import asyncio
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource

BIG_HISTORY = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "word " * 400,
                "timestamp": time.time() - 3600} for i in range(12)]
SMALL_HISTORY = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}",
                  "timestamp": time.time() - 3600} for i in range(6)]


KEY = "agent:main:telegram:dm:c1"  # the session key of ``_source()``


def _source(chat_id="c1"):
    return SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u1", chat_type="dm")


class _Store:
    def __init__(self, entries, history):
        self.entries, self.history = entries, history

    def lookup_by_session_key(self, key):
        return self.entries.get(key)

    def load_transcript(self, session_id):
        return list(self.history)

    def _named_profile_for_key(self, key):
        return None

    def _persistence_for_key(self, key):
        return None

    def _lazy(self, name, factory):
        return self.__dict__.setdefault(name, factory())


def _idle_agent(session_id, *, idle_after=120, idle_for=600.0):
    """A cached agent on a route without keep-alives (no ``_prompt_cache_warmer``)."""
    compressor = SimpleNamespace(threshold_tokens=2_000, summary_target_ratio=0.2, last_compression_rough_tokens=0,
                                 awaiting_real_usage_after_compression=False,
                                 get_active_compression_failure_cooldown=lambda: None)
    return SimpleNamespace(session_id=session_id, compression_enabled=True,
                           compression_idle_compact_after_seconds=idle_after,
                           _last_activity_ts=time.time() - idle_for, context_compressor=compressor,
                           _cached_system_prompt="SYSTEM", _usage_anchor=None, tools=None, api_mode="chat_completions")


@pytest.fixture
def make_runner():
    from gateway.run import GatewayRunner

    runners = []

    def make(agent, history=BIG_HISTORY):
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        now = datetime.now()
        entry = SessionEntry(session_key=KEY, session_id=agent.session_id, created_at=now, updated_at=now,
                             origin=_source(), platform=Platform.TELEGRAM, chat_type="dm")
        runner.session_store = _Store({KEY: entry}, history)
        runner.session_authority = None
        runner._agent_cache = {KEY: (agent, "sig")}
        runner._agent_cache_lock = threading.Lock()
        runner.compacted = []

        async def compress(source, entry, history, request, *, trigger=None, session_agent=None):
            runner.compacted.append((entry.session_id, trigger))
            return "Compressed"
        runner._run_manual_compression = compress
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        for task in list(getattr(runner, "_background_tasks", ())):
            task.cancel()


async def _scan(runner):
    await runner._compact_idle_sessions_before_cache_expiry()
    await asyncio.gather(*getattr(runner, "_background_tasks", ()), return_exceptions=True)


@pytest.mark.asyncio
async def test_an_idle_chat_without_keep_alives_compacts_in_the_background_once(make_runner):
    """Past its policy the chat is compacted by the tick (no message needed), and only once per idle
    stretch: the next tick leaves it alone until the chat has new activity."""
    agent = _idle_agent("s1")
    runner = make_runner(agent)

    await _scan(runner)
    await _scan(runner)

    assert runner.compacted == [("s1", "idle")]


@pytest.mark.asyncio
async def test_a_due_idle_policy_is_not_preempted_by_the_cache_edge_offload(make_runner):
    """A route with a warmer claims ``offload`` once its cache window is over; a chat whose idle
    policy is due on that tick is compacted on it, not one housekeeping interval later."""
    agent = _idle_agent("s1")
    agent._prompt_cache_warmer = SimpleNamespace(claim_edge=lambda *, releasing=False: "offload")
    runner = make_runner(agent)

    await _scan(runner)

    assert runner.compacted == [("s1", "idle")]


@pytest.mark.asyncio
async def test_an_evicted_idle_chat_compacts_at_release(make_runner):
    """The idle-TTL sweep runs before the scan in the same tick: a chat due at its eviction is
    compacted by the release job rather than lost with the agent."""
    agent = _idle_agent("s1")
    runner = make_runner(agent)
    runner._agent_cache.clear()

    await runner._compact_then_release_job(KEY, agent)

    assert runner.compacted == [("s1", "idle")]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["policy off", "not idle long enough", "below the floor", "input buffered",
                                  "codex compacts its own thread"])
async def test_the_background_run_leaves_the_chat_alone(make_runner, case):
    agent = _idle_agent("s1", idle_after=0 if case == "policy off" else 120,
                        idle_for=30.0 if case == "not idle long enough" else 600.0)
    if case == "codex compacts its own thread":
        agent.api_mode, agent.codex_app_server_auto_compaction = "codex_app_server", "native"
    runner = make_runner(agent, SMALL_HISTORY if case == "below the floor" else BIG_HISTORY)
    if case == "input buffered":
        # Batches are keyed by the adapter's own batch key (here with a sender suffix), not the session key.
        runner.adapters = {Platform.TELEGRAM: SimpleNamespace(
            _pending_text_batches={"telegram:c1:from:u1": SimpleNamespace(source=_source())})}

    await _scan(runner)

    assert runner.compacted == []


@pytest.mark.asyncio
async def test_input_that_arrives_while_the_job_waits_for_a_slot_cancels_it(make_runner):
    """The claim checked the adapters, but a job may wait behind other summaries: input buffered
    by the time it runs must not be summarised past."""
    from gateway.run_watchers_idle import IDLE_ACTION

    agent = _idle_agent("s1")
    runner = make_runner(agent)
    runner.adapters = {Platform.TELEGRAM: SimpleNamespace(_pending_messages={KEY: object()})}

    await runner._compact_claimed_session(KEY, runner.session_store.entries[KEY], agent, IDLE_ACTION)

    assert runner.compacted == []


def test_a_channel_override_sets_or_disables_the_idle_policy_for_that_channel_only():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig.from_dict({"platforms": {"discord": {"enabled": True, "channel_overrides": {
        "quiet": {"idle_compact_after_seconds": 0},
        "eager": {"idle_compact_after_seconds": "60"},
        "other": {"model": "some/model"},
    }}}})
    user_config = {"compression": {"idle_compact_after_seconds": 1800}}

    def policy(chat_id, cfg=user_config):
        source = SessionSource(platform=Platform.DISCORD, chat_id=chat_id, user_id="u1", chat_type="group")
        return runner._idle_compact_after_for_source(source, cfg)

    assert policy("quiet") == 0
    assert policy("eager") == 60
    assert policy("other") == 1800
    assert policy("unlisted") == 1800
    assert policy("eager", {}) == 60  # the channel turns it on where the global key is off


def _turn_start_idle_summaries(agent) -> list:
    """The summaries the turn-start idle check (``_idle_compaction``) runs for *agent*, an hour idle."""
    from agent.turn_context_compaction import CompactionOutcome, _idle_compaction

    summaries = []
    agent.__dict__.update(
        context_compressor=SimpleNamespace(
            threshold_tokens=1_000, context_length=200_000, summary_target_ratio=0.2, protect_first_n=1,
            protect_last_n=1, last_prompt_tokens=5_000, last_compression_rough_tokens=0,
            awaiting_real_usage_after_compression=False, should_compress=lambda _tokens: True),
        compression_enabled=True, _last_activity_ts=time.time() - 3600, model="m", session_id="s1",
        max_compression_attempts=3, _compression_feasibility_checked=True,
        _emit_status=lambda _msg: None, _safe_print=lambda *_a: None,
        _compress_context=lambda *a, **k: summaries.append(k.get("trigger")) or (a[0], a[1]),
    )
    agent.__dict__.setdefault("compression_idle_compact_after_seconds", 60)
    messages = [{"role": "user", "content": "x" * 4_000}, {"role": "assistant", "content": "y" * 4_000},
                {"role": "user", "content": "current ask"}]
    _idle_compaction(agent, CompactionOutcome(messages=messages, active_system_prompt="sys",
                                              conversation_history=None, current_turn_user_idx=2),
                     "sys", "current ask", "task")
    return summaries


def test_the_first_turn_after_a_restart_leaves_idle_compaction_to_the_background_run():
    """A turn on a freshly built agent ran the turn-start idle summary in front of the user's message:
    the first turn after a restart (no cached agent, so the background run never saw the chat) and the
    turn after a background run evicted the cached agent (#161519). A gateway turn leaves idle compaction
    to the background run; a turn no gateway built (CLI) keeps the turn-start check."""
    from gateway.session_execution import GatewaySessionAgentMixin

    turn = GatewaySessionAgentMixin.__new__(GatewaySessionAgentMixin)
    turn._runner = SimpleNamespace(
        _agent_config_signature=lambda *a, **k: "sig", _extract_cache_busting_config=lambda cfg: (),
        _agent_cache={}, _agent_cache_lock=threading.Lock(), _enforce_agent_cache_cap=lambda: None,
        _idle_compact_after_for_source=lambda source, cfg: 60)
    turn._ctx = SimpleNamespace(source=_source(), session_key=KEY, session_id="s1", user_config={}, enabled_toolsets=[],
                                interim_assistant_messages_enabled=False)
    turn._skip_context_files = lambda platform_key: False
    turn._cached_sid_is_dead = lambda lock, cache: (None, False)
    turn._current_message_count = lambda: 3
    turn._build_fresh_agent = lambda *a: SimpleNamespace()
    agent, reused = turn._resolve_turn_agent({"model": "m", "runtime": {}}, "telegram", None, 10, None, {})

    assert not reused
    assert _turn_start_idle_summaries(agent) == []
    assert _turn_start_idle_summaries(SimpleNamespace()) == ["idle"]
