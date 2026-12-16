"""sys-8xces5 — /loop wakeup injection is idempotent per (session, tick index, payload digest).

Regression for the lane-b73cc5 incident: the gateway watcher's fire path wrapped
admit_route_wake/handle_message in try/except and called ``abandon_tick()`` on ANY exception.
When the raise came AFTER the prompt had persisted as a role=user turn, the rollback re-fired
the same '#N' prompt every pass — five byte-identical wakeup turns in one session.
"""

import time
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli import loops

SID = "sid-coalesce-loop"
SESSION_KEY = "agent:main:discord:channel:coalesce"


@pytest.fixture
def loop_env(tmp_path, monkeypatch):
    from hermes_cli.goals import manager as goals

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    goals._get_session_db()  # pre-warm; see test_loop_command.py for why
    # No session authority -> admit_route_wake returns False -> the adapter path is exercised.
    import gateway.session_authorities

    monkeypatch.setattr(gateway.session_authorities, "active_authority", lambda runner: None)
    yield home
    goals._DB_CACHE.clear()


class _FakeStore:
    """Transcript-backed dedupe ledger: ``turns`` is what the landed-check reads."""

    def __init__(self):
        self.turns = []
        self.entry = SimpleNamespace(session_id=SID)

    def lookup_by_session_key(self, key):
        return self.entry

    def load_transcript(self, session_id):
        return list(self.turns)


class _Adapter:
    """handle_message persists the prompt then raises (the incident shape) when ``fail`` is set."""

    def __init__(self, store, fail="after"):
        self.store = store
        self.fail = fail

    async def handle_message(self, event):
        if self.fail == "before":
            raise RuntimeError("injection boom (pre-persist)")
        self.store.turns.append({"role": "user", "content": event.text})
        if self.fail == "after":
            raise RuntimeError("injection boom (post-persist)")


class _LabelingAdapter(_Adapter):
    """A shared-thread relay's shape: the persisted turn carries the sender label AHEAD of the
    payload ('[Alice] [/loop wakeup #1, ...]'), so the landed probe's digest must tolerate it
    or every post-persist raise duplicates (review on sys-8xces5)."""

    async def handle_message(self, event):
        if self.fail == "before":
            raise RuntimeError("injection boom (pre-persist)")
        self.store.turns.append({"role": "user", "content": f"[Alice] {event.text}"})
        if self.fail == "after":
            raise RuntimeError("injection boom (post-persist)")


def _make_runner(store, adapter):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="t")})
    runner.session_store = store
    runner.adapters = {Platform.DISCORD: adapter}
    runner._running_agents = {}
    runner._adapters_for_profile = lambda profile: {Platform.DISCORD: adapter}
    runner._build_process_event_source = lambda evt: SimpleNamespace(
        platform=Platform.DISCORD, chat_id=evt["chat_id"], chat_type=evt["chat_type"],
        thread_id=evt["thread_id"] or None, user_id=evt["user_id"], user_name=evt["user_name"],
    )
    runner._session_key_for_source = lambda source: SESSION_KEY
    async def _no_publish(source, *, only_if_present=False):
        return None

    runner._publish_local_control = _no_publish
    # The revived-route gates main's _loop_wakeup_fire_one consults: the fake adapter is the
    # delivery adapter and the saved sender stays authorized; no Relay priming in this fake.
    runner._delivery_adapter_for = lambda source: adapter
    runner._revived_sender_authorized = lambda source, kind, sid: True
    runner._prime_revived_route = lambda adapter, source: None

    async def _exec(fn, *args):
        return fn(*args)

    runner._run_in_executor_with_context = _exec
    return runner


def _set_loop(prompt="poll CI", **overrides):
    state = loops.LoopState(prompt=prompt, interval_seconds=60,
                            route={"platform": "discord", "chat_id": "chat-coalesce"})
    state.next_due_at = time.time() - 1
    for k, v in overrides.items():
        setattr(state, k, v)
    loops.save_loop(SID, state)


async def _watcher_pass(runner):
    await GatewayRunner._loop_wakeup_fire_one(
        runner, SID, loops.load_loop(SID), time.time(), set())


def _wakeup_turns(store, tick):
    return [t for t in store.turns if f"[/loop wakeup #{tick}" in t["content"]]


# ──────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_post_persist_raise_lands_once_across_five_watcher_passes(loop_env):
    """The incident: persist-then-raise on every pass used to duplicate '#1' five times."""
    store = _FakeStore()
    runner = _make_runner(store, _Adapter(store, fail="after"))
    _set_loop()

    for _ in range(5):
        await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0  # rolled back with the landed stamp — live, not wedged
    assert state.awaiting_response is False
    assert state.landed_tick == 1  # the coalesce marker is stamped for cross-surface re-fires


@pytest.mark.asyncio
async def test_viewer_rollback_of_landed_tick_coalesces_the_refire(loop_env):
    """After a landed post-persist raise, a bare abandon (viewer/RPC surface) rolls the tick
    back; the next fire re-claims index #1 WITHOUT injecting a second role=user turn."""
    store = _FakeStore()
    runner = _make_runner(store, _Adapter(store, fail="after"))
    _set_loop()
    await _watcher_pass(runner)
    assert len(_wakeup_turns(store, 1)) == 1

    loops.LoopManager(session_id=SID).abandon_tick()  # viewer "roll it back" (no payload)
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False
    state.next_due_at = time.time() - 1
    loops.save_loop(SID, state)

    for _ in range(3):
        await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1  # coalesced: no re-injection
    state = loops.load_loop(SID)
    assert state.ticks_fired == 1 and state.awaiting_response is False  # claim released: loop live
    assert state.landed_tick == 0  # marker consumed by the coalesce


@pytest.mark.asyncio
async def test_pre_persist_failure_still_rolls_back_and_recovers_the_tick(loop_env):
    """Genuine pre-persist failures keep the old rollback (the tick is not burned); once the
    injection path recovers, the SAME index fires exactly once."""
    store = _FakeStore()
    adapter = _Adapter(store, fail="before")
    runner = _make_runner(store, adapter)
    _set_loop()

    for _ in range(2):
        await _watcher_pass(runner)

    assert store.turns == []
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False

    state.next_due_at = time.time() - 1  # interval elapsed
    loops.save_loop(SID, state)
    adapter.fail = None  # injection path recovers
    await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1
    state = loops.load_loop(SID)
    assert state.ticks_fired == 1 and state.awaiting_response is True


@pytest.mark.asyncio
async def test_relay_labelled_persist_lands_once_across_five_watcher_passes(loop_env):
    """Review fix (sys-8xces5): a shared-thread relay stores '[Alice] <payload>'. The landed
    probe digests the raw payload, so the label must be stripped before comparing — otherwise a
    post-persist raise in a shared thread lands UNPROVED, rolls back, and re-duplicates the
    exact '#N' turn this PR exists to prevent (five identical turns, the incident shape)."""
    store = _FakeStore()
    runner = _make_runner(store, _LabelingAdapter(store, fail="after"))
    _set_loop()

    for _ in range(5):
        await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1  # the labelled turn is the one that landed
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False
    assert state.landed_tick == 1  # proven landed THROUGH the label — stamped, not blind-rolled-back


@pytest.mark.asyncio
async def test_re_set_loop_pre_persist_failure_rolls_back_despite_stale_identical_turn(loop_env):
    """Review fix (sys-8xces5): the landed probe is attempt-scoped. A re-set loop restarts at
    '#1', so the OLD loop's byte-identical '#1' turn sits in the transcript tail; a pre-persist
    failure must roll the tick back, NOT false-land on that stale turn and wedge
    awaiting_response (persisted, so the wedge would survive restarts)."""
    store = _FakeStore()
    adapter = _Adapter(store, fail="after")
    runner = _make_runner(store, adapter)
    _set_loop()
    await _watcher_pass(runner)  # old loop: '#1' persists, then raise -> landed
    assert len(_wakeup_turns(store, 1)) == 1

    loops.LoopManager(session_id=SID).clear()
    _set_loop()  # re-set the same prompt: fresh state, ticks_fired back to 0
    adapter.fail = "before"  # genuine pre-persist failure this time
    await _watcher_pass(runner)

    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False  # rolled back, not burned
    assert state.landed_tick == 0  # and NOT false-landed on the stale '#1'
    assert len(_wakeup_turns(store, 1)) == 1  # the stale turn is still the only one


@pytest.mark.asyncio
async def test_slash_wakeup_pre_persist_failure_skips_the_landed_probe(loop_env):
    """Review fix (sys-8xces5): a slash wakeup is the SAME raw command every tick, so the digest
    cannot distinguish attempts at all — the probe is skipped for slash wakeups and any raise
    rolls the tick back, even with a byte-identical '/recap' user turn in the tail."""
    store = _FakeStore()
    store.turns.append({"role": "user", "content": "/recap"})  # a past /recap command turn
    runner = _make_runner(store, _Adapter(store, fail="before"))
    _set_loop(prompt="/recap")

    await _watcher_pass(runner)

    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False
    assert state.landed_tick == 0
    assert store.turns == [{"role": "user", "content": "/recap"}]


@pytest.mark.asyncio
async def test_landed_probe_executor_raise_still_abandons_the_tick(loop_env):
    """Review fix (sys-8xces5): the landed-probe executor await must not share suppress() with
    abandon_tick. If the probe call itself raises (pool shut down), abandon_tick must still run
    with landed=False — otherwise awaiting_response persists True and wedges the loop, the exact
    wedge class this PR exists to eliminate. Worst case is one duplicate, never a wedge."""
    store = _FakeStore()
    runner = _make_runner(store, _Adapter(store, fail="after"))  # persist, then raise
    real_exec = runner._run_in_executor_with_context

    async def _flaky(fn, *args):
        from gateway import run_goals
        if fn is run_goals._loop_wakeup_prompt_landed:
            raise RuntimeError("executor pool shut down")
        return await real_exec(fn, *args)

    runner._run_in_executor_with_context = _flaky
    _set_loop()
    await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1  # prompt persisted before the raise
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False  # rolled back, not wedged
    assert state.landed_tick == 0  # probe unprovable -> blind rollback


@pytest.mark.asyncio
async def test_snapshot_executor_raise_still_abandons_the_tick(loop_env):
    """Review fix (sys-8xces5): the pre-injection snapshot await sits AFTER fire_tick persisted
    awaiting_response=True but OUTSIDE the try/except that calls abandon_tick. An executor raise
    there (e.g. 'cannot schedule new futures after shutdown') must degrade to snapshot=-1 so the
    later raise still reaches abandon_tick — otherwise the persisted True wedges the loop forever
    (manual /loop resume only), the same wedge class test_landed_probe_executor_raise guards."""
    store = _FakeStore()
    runner = _make_runner(store, _Adapter(store, fail="after"))  # persist, then raise
    real_exec = runner._run_in_executor_with_context

    async def _flaky(fn, *args):
        from gateway import run_goals
        if fn is run_goals._loop_wakeup_transcript_len:
            raise RuntimeError("cannot schedule new futures after shutdown")
        return await real_exec(fn, *args)

    runner._run_in_executor_with_context = _flaky
    _set_loop()
    await _watcher_pass(runner)

    assert len(_wakeup_turns(store, 1)) == 1  # prompt persisted before the raise
    state = loops.load_loop(SID)
    assert state.ticks_fired == 0 and state.awaiting_response is False  # abandoned, not wedged
    assert state.landed_tick == 0  # snapshot unmeasurable -> blind rollback, never a coalesce stamp


@pytest.mark.asyncio
async def test_coalesced_last_tick_reports_the_finish_through_the_watcher(loop_env):
    """Review fix (sys-8xces5): when the coalesced re-fire is the LAST allowed tick, the release
    completes the loop inside fire_tick and swallows complete_tick's '✓ Loop finished' one-liner.
    The watcher must deliver it — a silent flip to done reads as a dead session."""
    store = _FakeStore()
    runner = _make_runner(store, _Adapter(store, fail="after"))
    notices = []

    async def _notice(source, message, *, run_generation=None):
        notices.append(message)

    runner._defer_goal_status_notice_after_delivery = _notice
    _set_loop(times=1)
    await _watcher_pass(runner)  # inject, persist, raise -> rolled back WITH the landed stamp

    loops.LoopManager(session_id=SID).abandon_tick()  # viewer rollback, same index
    state = loops.load_loop(SID)
    state.next_due_at = time.time() - 1
    loops.save_loop(SID, state)
    await _watcher_pass(runner)  # coalesced re-fire completes the loop here

    assert len(_wakeup_turns(store, 1)) == 1  # still one persisted turn for '#1'
    state = loops.load_loop(SID)
    assert state.status == "done" and state.ticks_fired == 1
    assert notices == ["✓ Loop finished — ran 1/1 times."]


class TestLoopManagerCoalesce:
    """Shared-manager surface (covers the CLI/TUI firers and the viewer RPC too)."""

    def test_landed_abandon_then_refire_reclaims_without_reinjecting(self, loop_env):
        _set_loop()
        mgr = loops.LoopManager(session_id=SID)
        msg1 = mgr.fire_tick()
        assert msg1 and "[/loop wakeup #1" in msg1

        mgr.abandon_tick(msg1)  # driver: raised after persist
        state = loops.load_loop(SID)
        assert state.ticks_fired == 0 and state.awaiting_response is False  # live, tick left due
        assert state.landed_tick == 1 and state.landed_digest == loops.wakeup_payload_digest(msg1)

        mgr.abandon_tick()  # rollback of the landed tick (same index re-renders)
        mgr.state.next_due_at = time.time() - 1  # interval elapsed
        loops.save_loop(SID, mgr.state)
        mgr.refresh()  # the tick lifecycle is compare-and-set on the stored row: re-read it

        assert mgr.fire_tick() is None  # coalesced — no second '#1' prompt
        state = loops.load_loop(SID)
        assert state.ticks_fired == 1 and state.awaiting_response is False  # left rolled back
        assert state.landed_tick == 0

    def test_coalesced_refire_of_last_allowed_tick_enforces_the_times_cap(self, loop_env):
        """Review fix (sys-8xces5): the --times/max_ticks caps live ONLY in complete_tick. A
        manual awaiting_response release let the coalesced re-fire of the LAST allowed tick keep
        the loop active — one run past the user's cap, where the pre-fix duplicate path stopped
        on time. The coalesce must go through complete_tick."""
        _set_loop(times=1)
        mgr = loops.LoopManager(session_id=SID)
        msg1 = mgr.fire_tick()
        assert msg1 and "[/loop wakeup #1" in msg1

        mgr.abandon_tick(msg1)  # raised after persist: rolled back WITH the landed stamp
        mgr.state.next_due_at = time.time() - 1
        loops.save_loop(SID, mgr.state)
        mgr.refresh()  # CAS lifecycle: the direct store write replaces the row the manager read

        assert mgr.fire_tick() is None  # coalesced claim
        state = loops.load_loop(SID)
        assert state.status == "done"  # cap enforced at the coalesce, not one tick later
        assert state.ticks_fired == 1 and state.awaiting_response is False
        decision = mgr.last_coalesce_decision
        assert decision is not None and decision["status"] == "done"
        assert decision["message"] == "✓ Loop finished — ran 1/1 times."  # surfaced, not swallowed

    def test_plain_abandon_reuses_index_when_nothing_persisted(self, loop_env):
        _set_loop()
        mgr = loops.LoopManager(session_id=SID)
        msg1 = mgr.fire_tick()
        mgr.abandon_tick()  # pre-persist failure: rollback unchanged
        state = loops.load_loop(SID)
        assert state.ticks_fired == 0 and state.awaiting_response is False
        mgr.state.next_due_at = time.time() - 1  # interval elapsed
        loops.save_loop(SID, mgr.state)
        mgr.refresh()  # CAS lifecycle: re-read the row before the next claim
        assert mgr.fire_tick() == msg1  # same index, not blocked — nothing ever landed

    def test_old_state_rows_without_landed_fields_round_trip(self, loop_env):
        """Missing landed keys in persisted JSON cast to the zero defaults (old rows, new code)."""
        import json

        data = json.loads(loops.LoopState(prompt="p").to_json())
        data.pop("landed_tick")
        data.pop("landed_digest")
        state = loops.LoopState.from_json(json.dumps(data))
        assert state.landed_tick == 0 and state.landed_digest == ""
