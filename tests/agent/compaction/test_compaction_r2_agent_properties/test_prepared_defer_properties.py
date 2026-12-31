"""Zero-mock Hypothesis properties: deferring compaction behind a running prepared pass.

Replaces ``tests/agent/test_prepared_compaction_defer.py`` (foreground compression skips its wait while a matching
prepared-compaction pass is still running, #175172's full-wire fit guard re-checks the assembled request, the output
cap is reused only for the settings it was sent with, and Codex Persistent updates are priced).

Real owners throughout: ``AIAgent`` on a loopback ``FakeLLMServer``, its real ``ContextCompressor`` and
``PreparedCompaction`` (the pass runs on the real ``compaction-prepare`` thread), the real preflight, post-tool and
pre-API gates, ``RequestDeferred`` and the real SQLite store (``open_persistence`` in a per-example temp dir).
Configuration reaches production through the isolated ``$HERMES_HOME/config.yaml``. No ``unittest.mock``, no
``patch``, no source reading; the one ``monkeypatch.setattr`` of production code is listed with the stand-ins.

Stand-ins, each at a boundary:
  * the summary model (network): the loopback aux responder answers session-title requests at once and holds every
    summary request on a test-owned ``threading.Event``, so a prepared pass stays "still running" until released;
  * the release-on-wait observer: a ``logging.Handler`` on ``agent.compaction.modes.prepared`` that releases the held
    summary when production logs "waiting for the running pass" (a turn that must wait gets its summary, and the test
    learns that it waited);
  * ``defer_probe``, a real user plugin loaded by plugin discovery (plugin boundary): an ``llm_request`` middleware
    that rewrites the payload's output cap as a control file in ``$HERMES_HOME`` says, and a ``pre_api_request``
    hook; both log to a file the test reads back;
  * ``agent.compaction.turn.deferral._MAX_WAITS`` is 0 for the full-wire guard property, so the refused turn returns
    its deferral instead of waiting for the running pass and sending again (that wait is pinned in
    ``tests/agent/compaction/test_prepared_and_fence_state_machine_properties.py``).

Properties:
  1. A turn over the threshold whose request plus the next output cap fits the window is sent while the matching
     pass is still running, without its summary; the next turn adopts that summary and exactly one summary request
     is ever made. A request that does not fit (configured cap or the route's own default cap) is compacted at turn
     start, waiting for the pass and sending its summary; it never ends as ``compression_deferred``.
  2. Full-wire guard: when request middleware pushes the assembled payload over the window (first attempt or a
     rebuilt retry), the turn ends as a soft ``compression_deferred`` before any send effect (no provider request
     for it, no ``pre_api_request`` hook), refunds the attempt and still saves the user's input. A below-threshold
     turn arms no deferral and its middleware-inflated request is sent.
  3. Post-tool path: a matching running pass defers the post-tool compaction (no attempt spent, no wait) only when
     the request fits with the system prompt, prefill and ephemeral prompt counted; otherwise the turn compacts
     once, taking the running pass's summary.
  4. Pricing prices what the route sends, never what history merely carries, and never mutates history: display
     metadata, ``api_content`` sidecars, Codex replay items and ``extra_body`` tools that replace large top-level
     tools defer; OpenRouter reasoning replay and ``extra_body`` tools that add a large schema do not; the scheduler
     (``defer_for_running_prepared``) and the send-time check (``deferred_request_fits``) agree.
  5. Output-cap reuse (state machine): the noted cap is reused only while the route settings it was sent with are
     unchanged (model, ``max_tokens``, ``request_overrides`` incl. in-place edits) and no one-shot cap is pending;
     middleware lowering the cap of one request never lowers the noted cap; a one-shot request notes nothing.
  6. Codex Persistent pricing: on an official Codex OAuth route with Persistent selected, a cached account catalog's
     updates count against the window exactly when they are sent (an ``extra_body`` input override that drops them
     adds nothing), an unknown/expired catalog never fits, and the projection asks for exactly the window the
     send-time check asks for the request dispatch builds.
  7. A post-tool jump with nothing running never defers: a recoverable tool-result projection that brings the
     request back under the threshold replaces the rows without a summary, otherwise the turn compacts inline once;
     no background pass is started either way.

Observation only (no stand-in): the agent's real ``status_callback`` records which gate compacted.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import logging
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule, run_state_machine_as_test

from agent.compaction.modes import prepared as pc
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.waiting import wait_until

_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_SLOW = settings(max_examples=4, deadline=None, phases=_PHASES, derandomize=True,
                 suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_WINDOW = 64_000
_SESSIONS = itertools.count()
_SUMMARY_MARK = "REAL-PREPARED-SUMMARY"
_PLUGIN = "defer_probe"
_PLUGIN_SOURCE = '''
import json, os
from pathlib import Path


def _home():
    return Path(os.environ["HERMES_HOME"])


def _log(kind, data):
    with open(_home() / "defer_probe.log", "a", encoding="utf-8") as f:
        f.write(json.dumps([kind, data]) + "\\n")


def on_request(request, **_kw):
    path = _home() / "defer_probe.json"
    ctl = json.loads(path.read_text()) if path.exists() else {}
    ctl["calls"] = ctl.get("calls", 0) + 1
    path.write_text(json.dumps(ctl))
    _log("mw", ctl["calls"])
    if ctl["calls"] < ctl.get("from_call", 1):
        return None
    if ctl.get("extra_body_cap") is not None:
        return {"request": {**request, "extra_body": {"max_tokens": ctl["extra_body_cap"]}}}
    if ctl.get("max_tokens") is not None:
        return {"request": {**request, "max_tokens": ctl["max_tokens"]}}
    return None


def register(ctx):
    ctx.register_middleware("llm_request", on_request)
    ctx.register_hook("pre_api_request", lambda **_kw: _log("pre_api_request", 1))
'''


def _rows(n: int, tag: str = "history") -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "message_uid": f"{tag}-uid-{i}",
             "content": f"{tag}-msg-{i}-" + "alpha beta gamma delta " * 35} for i in range(n)]


# -- the loopback world --------------------------------------------------------------------------------------------


class _World:
    """The loopback server, the held summary gate, the plugin's control file and the release-on-wait observer."""

    def __init__(self, srv: FakeLLMServer, home: Path) -> None:
        self.srv, self.home = srv, home
        self.gate = threading.Event()
        self.waited: list[bool] = []
        self.statuses: list[str] = []
        self.summaries = 0
        self._lock = threading.Lock()

    def aux(self, record: dict[str, Any]) -> Any:
        if "You name chat sessions" in json.dumps(record["body"].get("messages")):
            return Text("Session title")
        with self._lock:
            self.summaries += 1
        self.gate.wait(30)
        return Text(f"## Goal\nKeep going.\n## Progress\n{_SUMMARY_MARK} of the earlier turns.")

    def reset(self, main: Any = None) -> None:
        self.gate.clear()
        self.waited.clear()
        self.statuses.clear()
        self.summaries = 0
        self.srv.reset(script=main, aux=self.aux)
        self.control({})
        (self.home / "defer_probe.log").write_text("", encoding="utf-8")

    def status(self, _kind: str, message: str, *_args: Any, **_kw: Any) -> None:
        self.statuses.append(str(message))

    def control(self, ctl: dict[str, Any]) -> None:
        (self.home / "defer_probe.json").write_text(json.dumps(ctl), encoding="utf-8")

    def plugin_log(self) -> list[str]:
        return [json.loads(line)[0] for line in (self.home / "defer_probe.log").read_text().splitlines() if line]


class _ReleaseOnWait(logging.Handler):
    def __init__(self, world: _World) -> None:
        super().__init__(logging.INFO)
        self.world = world

    def emit(self, record: logging.LogRecord) -> None:
        if "waiting for the running pass" in record.getMessage():
            self.world.waited.append(True)
            self.world.gate.set()


@pytest.fixture(scope="module")
def defer_server() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def world(defer_server: FakeLLMServer, hermes_home: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_World]:
    from agent import auxiliary_client
    from hermes_cli.plugins import discover_plugins

    plugin = hermes_home.path / "plugins" / _PLUGIN
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: {_PLUGIN}\nversion: '0.1.0'\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_PLUGIN_SOURCE, encoding="utf-8")
    hermes_home.point_to_llm(defer_server, extra_config={
        "model": {"context_length": _WINDOW},
        "agent": {"api_max_retries": 3},
        "compression": {"enabled": True, "prepare_ahead": True},
        "auxiliary": {"compression": {"provider": "custom", "base_url": defer_server.base_url, "model": MODEL_ID,
                                      "api_key": "sk-fake-test"}},
        "plugins": {"enabled": [_PLUGIN]},
    })
    discover_plugins(force=True)
    monkeypatch.chdir(tmp_path)
    auxiliary_client.shutdown_cached_clients()
    w = _World(defer_server, hermes_home.path)
    w.reset()
    log = logging.getLogger("agent.compaction.modes.prepared")
    handler, level = _ReleaseOnWait(w), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        yield w
    finally:
        w.gate.set()
        log.removeHandler(handler)
        log.setLevel(level)
        auxiliary_client.shutdown_cached_clients()


@contextlib.contextmanager
def _agent(world: _World, **route: Any) -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` with a private real store; on exit the held pass is released and drained."""
    from run_agent import AIAgent

    kwargs = {"base_url": world.srv.base_url, "provider": "custom", "model": MODEL_ID, **route}
    with tempfile.TemporaryDirectory(prefix="defer-store-", ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        agent = None
        try:
            sid = f"defer-{next(_SESSIONS)}"
            seed_session(store, sid, "cli")
            agent = AIAgent(session_id=sid, status_callback=world.status, api_key="sk-fake-test", quiet_mode=True,
                            skip_context_files=True, skip_memory=True,
                            enabled_toolsets=["todo"], persistence=store, **kwargs)
            agent.save_trajectories = False
            yield agent, store
        finally:
            world.gate.set()
            if agent is not None:
                prepared = agent.context_compressor.prepared_compaction
                wait_until(lambda: prepared._pending is None, timeout=30, what="prepared pass to drain")
                agent.close()
            store.close()


class _Main:
    """Main-turn responder: answers ``Text`` with the next scripted prompt-token count (or a scripted error) and
    records, per request, whether the held summary had been released and whether the summary rode along."""

    def __init__(self, world: _World) -> None:
        self.world = world
        self.script: list[Any] = []
        self.seen: list[dict[str, bool]] = []

    def __call__(self, record: dict[str, Any]) -> Any:
        self.seen.append({"released": self.world.gate.is_set(),
                          "summary": _SUMMARY_MARK in json.dumps(record["body"].get("messages"))})
        item = self.script.pop(0) if self.script else 100
        return item if isinstance(item, Error) else Text(f"reply {len(self.seen)}", prompt_tokens=item)


def _start_turn_pass(world: _World, agent: Any, prompt_tokens: int) -> tuple[_Main, dict[str, Any]]:
    """Turn 0 reports ``prompt_tokens`` (in the preparation band or over the threshold): the real turn end starts
    the pass, whose summary request the loopback holds."""
    main = _Main(world)
    world.reset(main)
    main.script.append(prompt_tokens)
    first = agent.run_conversation("turn 0", conversation_history=_rows(24))
    assert first["completed"], first
    pending = agent.context_compressor.prepared_compaction._pending
    assert pending is not None, "the turn end started no prepared pass"
    wait_until(lambda: world.summaries == 1, timeout=10, what="the pass's summary request")
    return main, first


# -- 1. a fitting turn skips the wait, an unfitting one takes the running summary ----------------------------------


@_SLOW
@example(route="custom", fits=True)
@example(route="custom", fits=False)
@example(route="nvidia", fits=True)
@example(route="nvidia", fits=False)
@given(route=st.sampled_from(["custom", "nvidia"]), fits=st.booleans())
def test_p1_fitting_turn_skips_the_wait_and_unfitting_turn_takes_the_running_summary(world: _World, route: str,
                                                                                     fits: bool) -> None:
    # ``custom`` carries a configured cap; ``nvidia`` (no ``max_tokens``) the route profile's own default cap.
    extra = {"max_tokens": 8_192} if route == "custom" else {"provider": "nvidia"}
    with _agent(world, **extra) as (agent, _store):
        cc = agent.context_compressor
        cap = cc.max_tokens
        assert isinstance(cap, int) and cap > 0, "the route sends an output cap"
        threshold = cc.threshold_tokens
        tokens = threshold + 200 if fits else _WINDOW - cap + 500
        assert tokens >= threshold
        main, first = _start_turn_pass(world, agent, tokens)
        assert agent._noted_output_reserve[1] == cap, "turn 0 noted the cap its request carried"
        main.script.append(tokens + 300 if fits else 3_000)  # a compacted request reads small: no next pass yet
        second = agent.run_conversation("turn 1 " + "payload " * 200, conversation_history=first["messages"])
        assert second["completed"] and not second.get("compression_deferred"), second
        sent = main.seen[-1]
        if fits:
            assert sent == {"released": False, "summary": False}, "the fitting turn waited on the running pass"
            assert world.waited == [] and pc.is_deferred_prepared_active(agent)
            assert not any(k in s for s in world.statuses for k in ("Preflight compression", "Pre-API compression"))
            world.gate.set()
            wait_until(lambda: cc.prepared_compaction._pending is None, what="the pass to publish")
            assert not pc.is_deferred_prepared_active(agent), "a finished pass is nothing to wait for"
            main.script.append(1_500)
            third = agent.run_conversation("turn 2 adopts", conversation_history=second["messages"])
            assert third["completed"] and main.seen[-1]["summary"], "the next compaction adopts the pass's summary"
        else:
            assert world.waited == [True] and sent == {"released": True, "summary": True}, sent
            # Decided at turn start: the unfitting request is never left for a later gate to catch.
            assert any("Preflight compression" in s for s in world.statuses), world.statuses
        assert world.summaries == 1, "the running pass was reused, never summarised twice"


# -- 2. the full-wire guard ----------------------------------------------------------------------------------------


@_SLOW
@example(phase="first", cap=_WINDOW)
@example(phase="retry", cap=_WINDOW)
@example(phase="below", cap=_WINDOW)
@given(phase=st.sampled_from(["first", "retry", "below"]), cap=st.sampled_from([_WINDOW, 3 * _WINDOW]))
def test_p2_wire_guard_refuses_an_unfit_payload_before_any_send_effect(world: _World, monkeypatch: pytest.MonkeyPatch,
                                                                      phase: str, cap: int) -> None:
    monkeypatch.setattr("agent.compaction.turn.deferral._MAX_WAITS", 0)  # the refusal itself, not the wait after it
    with _agent(world) as (agent, store):
        threshold = agent.context_compressor.threshold_tokens
        below = phase == "below"
        main, first = _start_turn_pass(world, agent, int(threshold * 0.95) if below else threshold + 200)
        sent_before = len(main.seen)
        world.control({"extra_body_cap": cap, "from_call": 2 if phase == "retry" else 1})
        (world.home / "defer_probe.log").write_text("", encoding="utf-8")
        if phase == "retry":
            main.script.append(Error(429, "transient", retry_after=0.05))
        main.script.append(threshold + 500)
        ask = "turn 1 short" if below else "turn 1 " + "payload " * 200
        result = agent.run_conversation(ask, conversation_history=first["messages"])
        sent = len(main.seen) - sent_before
        log = world.plugin_log()
        if below:
            assert result["completed"] and not result.get("compression_deferred"), result
            assert sent == 1 and not pc.is_deferred_prepared_active(agent), "a below-threshold turn armed a deferral"
            return
        assert result.get("compression_deferred") is True and not result.get("failed"), result
        assert sent == (1 if phase == "retry" else 0), "the oversized attempt reached the provider"
        assert result["api_calls"] == 0 if phase == "first" else result["api_calls"] >= 1
        assert log.count("mw") == (2 if phase == "retry" else 1)
        assert log.count("pre_api_request") == (1 if phase == "retry" else 0), "a send effect ran for the refused attempt"
        saved = [str(m.get("content")).strip() for m in conversation(store, agent.session_id)]
        assert ask.strip() in saved, "the refused turn's input was not saved"
        assert world.waited == [] and world.summaries == 1


# -- 3. the post-tool path ------------------------------------------------------------------------------------------


def _held_pass(world: _World, agent: Any, rows: list[dict[str, Any]], tokens: int) -> None:
    """Start the real pass over ``rows`` with ``tokens`` of real usage reported (no turn needed)."""
    cc = agent.context_compressor
    cc._session_id = agent.session_id
    cc.update_from_response({"prompt_tokens": tokens, "completion_tokens": 5, "total_tokens": tokens + 5})
    assert pc.maybe_prepare(agent, rows, origin="tool-batch") is not None
    wait_until(lambda: world.summaries == 1, timeout=10, what="the pass's summary request")


@_SLOW
@example(overflow=None, over=200)
@example(overflow="system", over=200)
@example(overflow="prefill", over=200)
@example(overflow="ephemeral", over=200)
@given(overflow=st.sampled_from([None, "system", "prefill", "ephemeral"]), over=st.integers(1, 3_000))
def test_p3_post_tool_path_defers_only_a_request_that_fits_with_every_prompt_part(world: _World, overflow: Any,
                                                                                  over: int) -> None:
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard, compress_after_tool_results

    world.reset()
    with _agent(world) as (agent, _store):
        rows = [{"role": "system", "content": "sys"}, *_rows(30)]
        _held_pass(world, agent, rows, agent.context_compressor.threshold_tokens + over)
        pc.note_output_reserve(agent, 1_024)
        large = "context " * 40_000  # alone over the window
        if overflow == "prefill":
            agent.prefill_messages = [{"role": "user", "content": large}]
        elif overflow == "ephemeral":
            agent.ephemeral_system_prompt = large
        verdict = compress_after_tool_results(
            agent, messages=list(rows), system_message="sys", user_message="run tool",
            active_system_prompt=large if overflow == "system" else "sys", conversation_history=list(rows),
            compression_attempts=0, max_compression_attempts=3, final_response=None, turn_exit_reason="",
            current_turn_user_idx=1, effective_task_id="post-tool", turn_compaction_guard=TurnCompactionGuard(),
        )
        assert not verdict.end_turn
        deferred = overflow is None
        assert verdict.compression_attempts == int(not deferred)
        assert pc.is_deferred_prepared_active(agent) is deferred
        assert world.waited == ([] if deferred else [True]), "only an unfitting request waits for the pass"
        assert world.summaries == 1, "the running pass was reused, never summarised inline"


# -- 4. pricing what the route sends ------------------------------------------------------------------------------

_PRICING_CASES = ["display", "sidecar", "replay", "tools", "override", "router", "anthropic", "codex"]


@_SLOW
@example(case="router")
@example(case="override")
@example(case="tools")
@example(case="sidecar")
@given(case=st.sampled_from(_PRICING_CASES))
def test_p4_pricing_counts_what_the_route_sends_without_mutating_history(world: _World, case: str) -> None:
    from agent.turn_api_request import deferred_request_fits
    from agent.turn_context import build_api_messages

    world.reset()
    with _agent(world, provider="openrouter", base_url="https://openrouter.ai/api/v1", model="openai/gpt-4.1") as (agent, _s):
        rows = [{"role": "system", "content": "You are helpful."}, *_rows(24)]
        cc = agent.context_compressor
        cc.context_length, cc.threshold_tokens = _WINDOW, 20_000
        large = "content " * 60_000  # alone over the window
        if case in ("tools", "override"):
            huge = copy.deepcopy(agent.tools)
            huge[0]["function"]["description"] = large
            agent.request_overrides = {"extra_body": {"tools": huge if case == "override" else copy.deepcopy(agent.tools)}}
            if case == "tools":
                agent.tools = huge
        elif case == "sidecar":
            rows[1].update(content=large, api_content="short")
        else:
            agent.api_mode = {"anthropic": "anthropic_messages", "codex": "codex_responses"}.get(case, agent.api_mode)
            rows[2].update({
                "router": {"reasoning_details": [{"type": "reasoning.text", "text": large}]},
                "replay": {"codex_reasoning_items": [{"type": "reasoning", "encrypted_content": large}]},
            }.get(case, {"display_metadata": {"diff": large}}))
        before = copy.deepcopy(rows)
        _held_pass(world, agent, rows, 19_000)
        pc.note_output_reserve(agent, 1_024)
        pressure = 20_500
        expected = case not in ("router", "override")
        assert pc.defer_for_running_prepared(agent, rows, pressure) is expected
        assert pc.is_deferred_prepared_active(agent) is expected
        assert rows == before, "pricing stamped or rewrote history"
        agent._current_turn_timestamp = 0
        outgoing, _ = build_api_messages(agent, rows, current_turn_user_idx=None, ext_prefetch_cache=None,
                                         plugin_user_context=None, active_system_prompt=None)
        assert deferred_request_fits(agent, agent._build_api_kwargs(outgoing), pressure) is expected
        assert world.summaries == 1


# -- 5. the output cap is reused only for the settings it was sent with ---------------------------------------------

_HUGE = 3 * _WINDOW


class OutputCapReuse(RuleBasedStateMachine):
    """Model: ``noted`` is the settings tuple and cap of the last request that noted one; ``one_shot`` a pending
    one-shot cap. The deferral reuses the cap only while ``noted`` matches the live settings and no one-shot waits."""

    world: _World

    def __init__(self) -> None:
        super().__init__()
        self.stack = contextlib.ExitStack()

    @initialize()
    def start(self) -> None:
        self.agent, _store = self.stack.enter_context(_agent(self.world, max_tokens=1_024))
        self.rows = [{"role": "system", "content": "You are helpful."}, *_rows(24)]
        self.main = _Main(self.world)
        self.world.reset(self.main)
        _held_pass(self.world, self.agent, self.rows, int(self.agent.context_compressor.threshold_tokens * 0.95))
        self.pending = self.agent.context_compressor.prepared_compaction._pending
        self.model_name, self.max_tokens, self.override, self.one_shot = MODEL_ID, 1_024, None, None
        self.noted: tuple[Any, int] | None = None
        _FIRED.add("start")

    def teardown(self) -> None:
        self.stack.close()

    def _settings(self) -> tuple[Any, ...]:
        return (self.model_name, self.max_tokens, self.override)

    def _planned(self) -> int:
        return max(self.max_tokens, self.override or 0)

    @rule(lower=st.booleans())
    def send(self, lower: bool) -> None:
        self.world.control({"max_tokens": 16} if lower else {})
        result = self.agent.run_conversation("hello", conversation_history=[])
        assert result["completed"], result
        _FIRED.add("send-lowered" if lower else ("send-one-shot" if self.one_shot is not None else "send"))
        if self.one_shot is None:  # a one-shot request notes nothing; middleware lowers only that request
            self.noted = (self._settings(), self._planned())
        self.one_shot = None

    @rule(name=st.sampled_from([MODEL_ID, "another/model"]))
    def switch_model(self, name: str) -> None:
        self.agent.model = self.model_name = name
        _FIRED.add("model")

    @rule(cap=st.sampled_from([1_024, _HUGE]))
    def set_max_tokens(self, cap: int) -> None:
        self.agent.max_tokens = self.max_tokens = cap
        _FIRED.add("max_tokens")

    @rule(cap=st.sampled_from([None, 4_096, 8_192]))
    def set_override(self, cap: Any) -> None:
        self.agent.request_overrides = {} if cap is None else {"extra_body": {"max_tokens": cap}}
        self.override = cap
        _FIRED.add("override")

    @precondition(lambda self: self.override is not None)
    @rule()
    def edit_override_in_place(self) -> None:
        self.override = 8_192 if self.override == 4_096 else 4_096
        self.agent.request_overrides["extra_body"]["max_tokens"] = self.override
        _FIRED.add("override-in-place")

    @rule(cap=st.sampled_from([None, 16, 4_096]))
    def set_one_shot(self, cap: Any) -> None:
        self.agent._ephemeral_max_output_tokens = self.one_shot = cap
        _FIRED.add("one-shot")

    @invariant()
    def deferral_reuses_only_a_matching_cap(self) -> None:
        self.agent._deferred_prepared_pass = None
        pressure = self.agent.context_compressor.threshold_tokens + 200
        expected = (self.one_shot is None and self.noted is not None and self.noted[0] == self._settings()
                    and self.noted[1] < _WINDOW // 4)
        assert pc.defer_for_running_prepared(self.agent, self.rows, pressure) is expected, (
            self.noted, self._settings(), self.one_shot)
        _FIRED.add(f"defers-{expected}")
        self.agent._deferred_prepared_pass = None
        assert self.agent.context_compressor.prepared_compaction._pending is self.pending, "the pass was dropped"


_FIRED: set[str] = set()


def test_p5_output_cap_is_reused_only_for_the_settings_it_was_sent_with(world: _World) -> None:
    _FIRED.clear()
    OutputCapReuse.world = world
    run_state_machine_as_test(OutputCapReuse, settings=settings(
        max_examples=5, stateful_step_count=10, deadline=None, phases=_PHASES, derandomize=True,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture]))
    assert {"send", "model", "override", "one-shot", "defers-True", "defers-False"} <= _FIRED, _FIRED


# -- 6. Codex Persistent updates are priced as they are sent --------------------------------------------------------

_CODEX_URL = "https://chatgpt.com/backend-api/codex"
_CODEX_KEY = "test-key-1234567890"
_CODEX_MODEL = "gpt-6.3-astra"


def _codex_agent() -> Any:
    """A real direct Codex OAuth agent with Persistent selected. Nothing is sent: pricing and the send-time check
    run on the request the agent builds."""
    from run_agent import AIAgent

    agent = AIAgent(api_key=_CODEX_KEY, base_url=_CODEX_URL, provider="openai-codex", api_mode="codex_responses",
                    model=_CODEX_MODEL, reasoning_config={"enabled": True, "effort": "persistent"}, quiet_mode=True,
                    skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
    agent.codex_responses_native_compaction = False
    agent._current_turn_timestamp = 0
    return agent


def _codex_body(agent: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from agent.turn_context import build_api_messages

    outgoing, _ = build_api_messages(agent, rows, current_turn_user_idx=None, ext_prefetch_cache=None,
                                     plugin_user_context=None, active_system_prompt=None)
    return agent._build_api_kwargs(outgoing)


def _smallest_window(agent: Any, fits: Any) -> int:
    """The smallest model window in which ``fits()`` admits the request (both checks are monotone in it)."""
    low, high = 1, 4_000_000
    cc = agent.context_compressor
    while low < high:
        cc.context_length = mid = (low + high) // 2
        if fits():
            high = mid
        else:
            low = mid + 1
    return low


@settings(_SLOW, max_examples=6)
@example(size=6_000, catalog="fresh", override=False, measured=True)
@example(size=6_000, catalog="fresh", override=True, measured=True)
@example(size=6_000, catalog="fresh", override=False, measured=False)
@example(size=6_000, catalog="fresh", override=True, measured=False)
@example(size=6_000, catalog="expired", override=False, measured=False)
@example(size=6_000, catalog="absent", override=True, measured=True)
@given(size=st.sampled_from([40, 1_500, 6_000]), catalog=st.sampled_from(["fresh", "expired", "absent"]),
       override=st.booleans(), measured=st.booleans())
def test_p6_codex_persistent_updates_count_exactly_when_they_are_sent(hermes_home: Any, size: int, catalog: str,
                                                                      override: bool, measured: bool) -> None:
    """Two identical chats each send a first Persistent request (dispatch adds the catalog's updates) and record
    its reading. For the next request, the window the projection (``projected_request_fits``) asks for is the window
    the send-time check (``deferred_request_fits``) asks for the request dispatch really builds on the twin."""
    from agent import codex_persistent_turn as cpt
    from agent import codex_service_tiers as tiers
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.model_metadata import _codex_oauth_token_fingerprint
    from agent.turn_api_request import deferred_request_fits, projected_request_fits, sent_body

    key = _codex_oauth_token_fingerprint(_CODEX_KEY, _CODEX_URL)
    reserve = 1_024
    rows = [{"role": "system", "content": "You are helpful."}, *_rows(24)]
    tiers._catalogs.pop(key, None)
    agents: list[Any] = []
    try:
        tiers.remember_catalog(key, [{"slug": _CODEX_MODEL, "model_messages": {
            "persistent_instructions": "Persist. " * size, "persistent_turn_budget": {
                "instructions": "Work until done. " * 40, "deadline_template": "Deadline: {{ deadline }}.",
                "budget_seconds": 86_400, "refresh_interval_seconds": 43_200}}}])
        agents[:] = agent, twin = _codex_agent(), _codex_agent()
        for chat in agents:  # the first request went out and was answered
            first = _codex_body(chat, rows[:-2])
            cpt.request_accepted(chat)
            read = estimate_request_context_tokens([first["input"]])
            chat.context_compressor.update_from_response(
                {"prompt_tokens": read, "completion_tokens": 5, "total_tokens": read + 5})
            cpt.reading_recorded(chat)
        updates = [item for item in first["input"] if item.get("role") == "developer"]
        assert updates, "dispatch added no Persistent updates"
        if override:  # an ``extra_body`` input override that sends the rows without the updates
            for chat in agents:
                chat.request_overrides = {"extra_body": {"input": [i for i in first["input"] if i not in updates]}}
        pressure = read + 300 if measured else 1_000
        if measured:  # the provider's reading of the request before this one
            for chat in agents:
                chat.context_compressor.update_from_response(
                    {"prompt_tokens": pressure, "completion_tokens": 5, "total_tokens": pressure + 5})
        if catalog == "expired":  # dispatch reads it again: its texts may come back longer
            tiers._catalogs[key] = tiers._catalogs[key]._replace(fetched_at=0)
        elif catalog == "absent":
            tiers._catalogs.pop(key, None)
        if catalog != "fresh":
            agent.context_compressor.context_length = 4_000_000
            assert projected_request_fits(agent, rows, None, pressure, reserve) is False, "unknown updates fit"
            return
        payload = {**_codex_body(twin, rows), "max_output_tokens": reserve}  # what dispatch builds
        carried = [i for i in sent_body(payload)["input"] if i.get("role") == "developer"]
        assert bool(carried) is not override, "the override did not decide what the wire carries"
        sent_needs = _smallest_window(twin, lambda: deferred_request_fits(twin, payload, pressure))
        priced_needs = _smallest_window(agent, lambda: projected_request_fits(agent, rows, None, pressure, reserve))
        assert priced_needs == sent_needs, (priced_needs, sent_needs)
    finally:
        for chat in agents:
            chat.close()
        tiers._catalogs.pop(key, None)


# Rare orderings, played through the same machine (its invariant checked after every step).
_P5_SCHEDULES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "nothing sent yet, then a send": [("send", {"lower": False})],
    "a plugin lowers one request's cap": [("set_max_tokens", {"cap": _HUGE}), ("send", {"lower": True}),
                                         ("set_max_tokens", {"cap": 1_024}), ("send", {"lower": False})],
    "a one-shot after a switch notes nothing": [("send", {"lower": False}), ("switch_model", {"name": "another/model"}),
                                                ("set_one_shot", {"cap": 16}), ("send", {"lower": False}),
                                                ("send", {"lower": False})],
    "an override edited in place": [("set_override", {"cap": 4_096}), ("send", {"lower": False}),
                                    ("edit_override_in_place", {}), ("send", {"lower": False})],
    "a pending one-shot hides the noted cap": [("send", {"lower": False}), ("set_one_shot", {"cap": 4_096}),
                                               ("set_one_shot", {"cap": None})],
}


@pytest.mark.parametrize("name", list(_P5_SCHEDULES))
def test_p5_output_cap_reuse_schedule(world: _World, name: str) -> None:
    OutputCapReuse.world = world
    machine = OutputCapReuse()
    methods = vars(OutputCapReuse)
    try:
        methods["start"](machine)
        methods["deferral_reuses_only_a_matching_cap"](machine)
        for step, kwargs in _P5_SCHEDULES[name]:
            methods[step](machine, **kwargs)
            methods["deferral_reuses_only_a_matching_cap"](machine)
    finally:
        machine.teardown()


# -- 7. a post-tool jump with nothing running compacts now and starts no pass ---------------------------------------


@settings(_SLOW, max_examples=2)
@example(prunable=True, over=200)
@example(prunable=False, over=200)
@given(prunable=st.booleans(), over=st.integers(50, 1_500))
def test_p7_post_tool_jump_without_a_running_pass_compacts_now_and_starts_no_pass(world: _World, prunable: bool,
                                                                                   over: int) -> None:
    """Nothing is running: the turn never defers behind a pass it would have to start. A recoverable projection
    that brings the request back under the threshold replaces the rows (no summary); otherwise the turn compacts
    inline exactly once (one summary, on this thread). Either way no background pass is left behind."""
    from agent.compaction.context_accounting import anchored_context_tokens, capture_usage_anchor
    from agent.compaction.turn.preflight_flow import TurnCompactionGuard, compress_after_tool_results

    world.reset()
    world.gate.set()  # an inline summary answers at once
    with _agent(world) as (agent, _store):
        cc = agent.context_compressor
        cc._session_id = agent.session_id
        call = {"id": "call-old", "type": "function", "function": {"name": "todo", "arguments": "{}"}}
        old = [{"role": "assistant", "content": "", "tool_calls": [call]},
               {"role": "tool", "tool_call_id": "call-old", "content": "listing line\n" * 6_000}] if prunable else []
        rows = [{"role": "system", "content": "sys"}, *_rows(4, "head"), *old, *_rows(26)]
        prompt = cc.threshold_tokens + over
        anchor = capture_usage_anchor(prompt, 0, rows)
        assert anchored_context_tokens(rows, anchor) == prompt
        agent._usage_anchor = anchor
        cc.update_from_response({"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5})
        pc.note_output_reserve(agent, 1_024)
        verdict = compress_after_tool_results(
            agent, messages=list(rows), system_message="sys", user_message="run tool", active_system_prompt="sys",
            conversation_history=list(rows), compression_attempts=0, max_compression_attempts=3, final_response=None,
            turn_exit_reason="", current_turn_user_idx=len(rows) - 2, effective_task_id="jump",
            turn_compaction_guard=TurnCompactionGuard(),
        )
        assert not verdict.end_turn and not pc.is_deferred_prepared_active(agent)
        assert verdict.compression_attempts == int(not prunable) == world.summaries, (prunable, world.summaries)
        if prunable:
            assert len(verdict.messages) == len(rows) and verdict.messages != rows, "the projection did not commit"
        prepared = cc.prepared_compaction
        assert prepared._pending is None and prepared._entry is None, "a background pass was left behind"
