"""Investigation-only witness: real gateway cache/build + agent loop, inert SDK I/O.

This is provider-neutral core coverage, NOT execution of the DirectSDK plugin.
The primary emits a synthetic subscription-shaped 429 carrying an absolute reset.
Only ancillary gateway lifecycle/services are inert; eviction, cache lookup,
construction, error parsing, failover, turn admission and SDK serialization run.
"""
import copy
import json
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from run_agent import AIAgent

EPOCH = 1_900_000_000.0
RESET = EPOCH + 3600
URL = "http://inert.invalid/v1"
BACKUP = {"provider": "custom", "model": "backup-model", "base_url": URL,
          "api_key": "fixture-only", "api_mode": "chat_completions"}


@pytest.fixture
def harness(monkeypatch, tmp_path):
    from hermes_cli.config import atomic_config_write, get_config_path
    import hermes_time
    import time

    atomic_config_write(get_config_path(), {"model": {"context_length": 128000},
                        "agent": {"max_turns": 5}, "api_max_retries": 1,
                        "auxiliary": {"title_generation": {"enabled": False}}})
    now = [EPOCH]
    mono = [500.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: mono[0])
    calls = []
    reset = [RESET]
    primary_ok = [False]
    error_message = ["Subscription usage limit reached"]

    def reply(request):
        payload = json.loads(request.content)
        calls.append(copy.deepcopy(payload))
        if payload["model"] == "primary-model" and not primary_ok[0]:
            # Match DirectSDK's public scalar spelling: error.body['resets_at'].
            # This remains a synthetic HTTP SDK error, not plugin execution.
            return httpx.Response(429, json={"resets_at": reset[0],
                "message": error_message[0]})
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        wire = "".join("data: " + json.dumps({"id": "fixture", "object": "chat.completion.chunk",
                     "created": 0, "model": payload["model"], **chunk}) + "\n\n" for chunk in chunks)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=(wire + "data: [DONE]\n\n").encode())

    clients = []

    def new_client(*args, **kwargs):
        # Production legitimately closes/rebuilds clients after a 429. Each
        # construction must get a fresh inert transport, not the closed fake.
        client = openai.OpenAI(api_key="fixture-only", base_url=URL, max_retries=0,
                              http_client=httpx.Client(transport=httpx.MockTransport(reply)))
        clients.append(client)
        return client

    monkeypatch.setattr("agent.process_bootstrap.OpenAI", new_client)
    monkeypatch.setattr("agent.auxiliary_client.resolve_provider_client", lambda *a, **k: (new_client(), k.get("model", "backup-model")))
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **k: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", lambda *a, **k: {})
    agents = []

    def construct(**kwargs):
        kwargs.update(skip_memory=True, load_soul_identity=False, skip_background_review=True)
        agent = AIAgent(**kwargs)
        agent.compression_enabled = False
        agents.append(agent)
        return agent

    stores = []

    def owner():
        from persistence_assembly import open_persistence, profile_scope
        store = open_persistence(profile_scope())
        store.ready()
        stores.append(store)
        runner = object.__new__(GatewayRunner)
        runner.session_store = SimpleNamespace(persistence=store)
        runner._agent_cache = OrderedDict()
        runner._agent_cache_lock = threading.Lock()
        runner._prefill_messages = None
        assert runner.persistence is store
        runner._refresh_fallback_model = lambda: [BACKUP]
        runner._extract_cache_busting_config = lambda cfg: {}
        runner._enforce_agent_cache_cap = lambda: None
        runner._init_cached_agent_for_turn = lambda *a: None
        runner._idle_compact_after_for_source = lambda *a: None
        runner._peek_session_state = lambda key: None
        runner._running_agent_ids = lambda: set()
        runner._spawn_release_thread = MagicMock()  # teardown only, real cache pop still runs
        source = SimpleNamespace(platform=Platform.TELEGRAM, user_id="synthetic", user_id_alt=None,
            user_name=None, chat_id="synthetic", chat_name=None, chat_type="dm", thread_id=None)
        ctx = SimpleNamespace(source=source, user_config={}, AIAgent=construct,
            enabled_toolsets=[], disabled_toolsets=[], session_id="synthetic-cooldown",
            session_key="agent:fixture:telegram:synthetic", _interrupt_depth=0,
            interim_assistant_messages_enabled=False, agent_holder=[None], result_holder=[None])
        turn = TurnRunner(runner, ctx)
        return runner, ctx, turn

    route = {"model": "primary-model", "runtime": {"provider": "custom", "base_url": URL,
             "api_key": "fixture-only", "api_mode": "chat_completions"}}

    def resolve(turn):
        return turn._resolve_turn_agent(route, "telegram", "Stable fixture system prefix", 5, None, {})

    def run(agent, *, history=None, message="hello"):
        before = len(calls)
        result = agent.run_conversation(message, conversation_history=history or [])
        assert result.get("final_response") == "ok", result
        assert not result.get("failed"), result
        return result, [p["model"] for p in calls[before:]]

    yield SimpleNamespace(owner=owner, resolve=resolve, run=run, calls=calls, now=now, mono=mono,
                          reset=reset, primary_ok=primary_ok, error_message=error_message)
    for agent in agents:
        agent.close()
    for client in clients:
        client.close()
    for store in stores:
        store.close()


@pytest.mark.parametrize("boundary", ["same-agent", "successful-fallback-eviction", "fresh-owner", "at-reset"])
def test_primary_not_called_before_known_reset(harness, boundary):
    h = harness
    runner, ctx, turn = h.owner()
    first, reused = h.resolve(turn)
    assert reused is False
    result, first_routes = h.run(first)
    assert "primary-model" in first_routes and first_routes[-1] == "backup-model"
    assert first._fallback_activated is True
    assert first._rate_limited_until == 4100.0
    first_fallback = copy.deepcopy([p for p in h.calls if p["model"] == "backup-model"][-1])
    ctx.agent_holder[0], ctx.result_holder[0] = first, result
    h.now[0] += 10
    h.mono[0] += 10
    if boundary == "successful-fallback-eviction":
        runner._run_agent_evict_on_fallback(ctx)
        assert ctx.session_key not in runner._agent_cache  # observes actual release behavior
        second, reused = h.resolve(turn)
        assert reused is False and second is not first
    elif boundary == "fresh-owner":
        runner.session_store.persistence.close()
        runner, ctx, turn = h.owner()  # fresh owner, reopen the same on-disk profile store
        second, reused = h.resolve(turn)
        assert reused is False and second is not first
    else:
        if boundary == "at-reset":
            h.now[0], h.mono[0] = RESET, 4100.0
        second, reused = h.resolve(turn)
        assert reused is True and second is first
    _, second_routes = h.run(second, history=result["messages"], message="continue")
    second_fallback = [p for p in h.calls if p["model"] == "backup-model"][-1]
    # Actual SDK JSON: the previously sent request's messages remain a prefix
    # as a real assistant/user exchange is appended. Not cache/billing proof.
    assert first_fallback["messages"] == second_fallback["messages"][:len(first_fallback["messages"])]
    assert first_fallback.get("tools") == second_fallback.get("tools")
    print(json.dumps({"boundary": boundary, "first_routes": first_routes,
        "second_routes": second_routes, "before_reset": h.now[0] < RESET,
        "fallback_message_prefix_and_tools_equal": True}))
    assert second_routes.count("primary-model") == (1 if boundary == "at-reset" else 0), (
        f"EARLY PRIMARY ATTEMPT after {boundary}: {second_routes}; now={h.now[0]}, reset={RESET}")


def test_unknown_reset_survives_rebuild_then_probes_at_five_minutes(harness):
    h = harness
    h.reset[0] = None
    runner, ctx, turn = h.owner()
    first, _ = h.resolve(turn)
    result, routes = h.run(first)
    assert routes == ["primary-model", "backup-model"]
    assert first._rate_limited_until == 800.0
    ctx.agent_holder[0], ctx.result_holder[0] = first, result
    runner._run_agent_evict_on_fallback(ctx)
    h.now[0], h.mono[0] = EPOCH + 299, 799.0
    second, _ = h.resolve(turn)
    _, routes = h.run(second)
    assert routes == ["backup-model"]
    h.now[0], h.mono[0] = EPOCH + 300, 800.0
    h.primary_ok[0] = True
    _, routes = h.run(second)
    assert routes == ["primary-model"]


def test_held_entries_skipped_and_all_held_or_disabled_sends_nothing(harness):
    h = harness
    runner, _ctx, turn = h.owner()
    extra = {**BACKUP, "model": "extra-backup"}
    runner._refresh_fallback_model = lambda: [BACKUP, extra]
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    owner.holds.record(owner.primary, RESET)
    owner.holds.record(owner.candidate(BACKUP, 0), RESET)
    _, routes = h.run(agent)
    assert routes == ["extra-backup"]
    owner.holds.record(owner.candidate(extra, 1), RESET)
    before = len(h.calls)
    result = agent.run_conversation("hello")
    assert result.get("failed") and "All permitted" in result["final_response"]
    assert len(h.calls) == before
    runner._apply_fallback_chain_to_agent(agent, None)
    result = agent.run_conversation("hello")
    assert result.get("failed") and "All permitted" in result["final_response"]
    assert len(h.calls) == before


def test_built_agent_rechecks_shared_hold_at_actual_execution(harness, monkeypatch):
    from agent.fallback.holds import EntryHolds
    from hermes_cli.plugins import _delivery_manager

    h = harness
    runner, _ctx, turn = h.owner()
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    other_owner = EntryHolds(runner.persistence.state_meta)

    def middleware(request, next_call):
        other_owner.record(owner.current(agent), RESET)
        return next_call(request)

    # Readiness/turn admission has already happened when this middleware runs.
    monkeypatch.setitem(_delivery_manager()._middleware, "llm_execution", [middleware])
    result = agent.run_conversation("hello")
    assert result.get("failed")
    assert h.calls == []


def test_reorder_keeps_serving_entry_and_disabling_revokes_it(harness):
    h = harness
    runner, _ctx, turn = h.owner()
    extra = {**BACKUP, "model": "extra-backup"}
    runner._refresh_fallback_model = lambda: [BACKUP, extra]
    agent, _ = h.resolve(turn)
    h.run(agent)
    serving = agent._cooldown_entry_id
    runner._apply_fallback_chain_to_agent(agent, [extra, BACKUP])
    _, routes = h.run(agent)
    assert routes == ["backup-model"] and agent._cooldown_entry_id == serving
    assert agent._fallback_index == 2
    runner._apply_fallback_chain_to_agent(agent, None)
    before = len(h.calls)
    result = agent.run_conversation("continue")
    assert result.get("failed")
    assert "no fallback configured" in result["final_response"]
    assert str(int(RESET)) not in result["final_response"]
    assert len(h.calls) == before


@pytest.mark.parametrize("after_reset", [False, True])
def test_gateway_runtime_resume_preserves_primary_not_serving_fallback(harness, after_reset):
    from persistence.gateway.routing import resume_route
    from tests.fixtures.storage_seed import seed_session

    h = harness
    runner, ctx, turn = h.owner()
    store = runner.persistence
    seed_session(store, ctx.session_id, "telegram", model="primary-model")
    first, _ = h.resolve(turn)
    result, _ = h.run(first)
    runner._sync_session_model_from_agent(ctx.session_id, first)
    row = store.sessions.get(ctx.session_id)
    model, route = resume_route(row.model_config, model=row.model)
    assert model == "primary-model", "serving fallback must not become resumed primary"
    assert row.model == "backup-model"  # serving/billing metadata is still accurate
    assert "api_key" not in json.dumps(row.model_config)
    store.close()
    runner, ctx, turn = h.owner()
    h.now[0], h.mono[0] = ((RESET, 4100.0) if after_reset else (EPOCH + 10, 510.0))
    resumed = {"model": model, "runtime": {"provider": route.provider,
               "base_url": route.base_url, "api_mode": route.api_mode, "api_key": "fixture-only"}}
    second, _ = turn._resolve_turn_agent(resumed, "telegram", "Stable fixture system prefix", 5, None, {})
    _, routes = h.run(second, history=result["messages"], message="continue")
    assert routes.count("primary-model") == int(after_reset)


def _restart_phase(phase, home):
    """Two independent interpreters execute real gateway/agent paths over one DB."""
    import os
    import inspect
    import socket
    from pathlib import Path
    mp = pytest.MonkeyPatch()
    def deny_network(*args, **kwargs):
        raise AssertionError("Restart test must not reach network")
    mp.setattr(socket, "getaddrinfo", deny_network)
    gen = inspect.unwrap(harness)(mp, Path(home))
    h = next(gen)
    try:
        _runner, _ctx, turn = h.owner()
        if phase == "read":
            h.now[0], h.mono[0] = EPOCH + 10, 50.0  # different monotonic origin
        agent, reused = h.resolve(turn)
        assert not reused
        _, routes = h.run(agent)
        assert routes == (["primary-model", "backup-model"] if phase == "write" else ["backup-model"])
        print("RESTART_RECEIPT=" + json.dumps({"pid": os.getpid(), "phase": phase, "routes": routes}))
    finally:
        try:
            next(gen)
        except StopIteration:
            pass
        mp.undo()


def test_real_two_interpreter_restart_keeps_hold(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    home = tmp_path / "restart-home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "HERMES_HOME": str(home / "profile"),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    receipts = []
    code = ("import sys; from tests.gateway.test_durable_primary_cooldown_witness import _restart_phase; "
            "_restart_phase(sys.argv[1], sys.argv[2])")
    for phase in ("write", "read"):
        process = subprocess.run([sys.executable, "-B", "-c", code, phase, str(home)],
                                 cwd=Path(__file__).parents[2], env=env, text=True,
                                 capture_output=True, timeout=60, check=False)
        assert process.returncode == 0, process.stdout + process.stderr
        receipt = next(line for line in process.stdout.splitlines() if line.startswith("RESTART_RECEIPT="))
        receipts.append(json.loads(receipt.split("=", 1)[1]))
    assert receipts[0]["pid"] != receipts[1]["pid"]
    print(json.dumps({"two_process_restart": receipts}))
