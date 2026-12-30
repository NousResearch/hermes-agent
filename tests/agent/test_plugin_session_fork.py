"""Plugin session forks (``ctx.fork_session``, ``agent/plugin_session_fork.py``).

Plugins load through real discovery from a temp ``HERMES_HOME``. The lease, gating and
lifecycle rules run against a scripted stand-in fork (``build_cache_parity_fork`` patched);
the end-to-end tests run a real turn whose plugin forks the real session agent from
``post_llm_call`` and lets the fork call the plugin's own tool.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

import hermes_cli.plugins as plugins_mod
from agent import background_review, plugin_session_fork, review_idle_queue, side_question_lease
from agent.side_question_lease import issue_side_question_token
from hermes_cli.plugins import PluginContext

CAP = "llm.session_fork"
PLUGIN = "wisdom"


def _install_plugin(name: str, *, declares: bool, body: str = "def register(ctx):\n    pass\n") -> None:
    plugin_dir = Path(os.environ["HERMES_HOME"]) / "plugins" / name
    plugin_dir.mkdir(parents=True)
    manifest = {"name": name, **({"capabilities": [CAP]} if declares else {})}
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(body, encoding="utf-8")


def _load(enabled: list[str], granted: list[str]) -> plugins_mod.PluginManager:
    entries = {name: {"granted_capabilities": [CAP]} for name in granted}
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": enabled, "entries": entries}}), encoding="utf-8")
    plugins_mod._plugin_manager = plugins_mod.PluginManager()
    plugins_mod.discover_plugins(force=True)
    return plugins_mod.get_plugin_manager()


def _ctx(manager, name: str = PLUGIN) -> PluginContext:
    return PluginContext(manager._plugins[name].manifest, manager)


class _Agent(SimpleNamespace):
    """A stand-in parent (leases and fork runs hold their parent weakly)."""


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {}}}}


def _agent(turn_id="turn-1", **overrides):
    return _Agent(**{
        "_persist_disabled": False, "_cached_system_prompt": "sys", "_cached_system_prompt_static": None,
        "tools": [_tool("cw_offer"), _tool("terminal")], "session_id": "sess", "_current_turn_id": turn_id,
        "model": "m", "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
        "api_mode": "chat_completions", "reasoning_config": None, **overrides,
    })


class _FakeFork:
    """What ``build_cache_parity_fork`` hands the worker: runs ``script`` as its turn."""

    def __init__(self, script):
        self._script = script
        self._review_input_token_budget = 1000
        self.started = threading.Event()
        self.interrupted = threading.Event()
        self.seen: dict = {}

    def interrupt(self, message=None):
        self.interrupted.set()

    def run_conversation(self, user_message, conversation_history=None):
        from agent.plugin_session_fork import current_turn_origin
        from tools.terminal_tool import _get_approval_callback

        self.seen = {"prompt": user_message, "origin": current_turn_origin(),
                     "approval": _get_approval_callback(), "budget": self._review_input_token_budget}
        self.started.set()
        return self._script(self)


@pytest.fixture
def forks(monkeypatch):
    """Patch the fork builder; ``forks.script`` decides what the next fork's turn does."""
    state = SimpleNamespace(built=[], released=[], script=lambda fork: {"final_response": "done", "messages": []})

    def _build(parent, task_cfg, *, max_iterations, write_origin, cache_fork_tag=None):
        fork = _FakeFork(state.script)
        state.built.append({"fork": fork, "task_cfg": task_cfg, "max_iterations": max_iterations,
                            "write_origin": write_origin, "cache_fork_tag": cache_fork_tag})
        return fork, {}, False

    def _release(parent, fork, *, task, session_id=None):
        state.released.append({"task": task, "session_id": session_id})
        return {}

    monkeypatch.setattr(background_review, "build_cache_parity_fork", _build)
    monkeypatch.setattr(background_review, "release_cache_parity_fork", _release)
    yield state
    side_question_lease._leases.clear()


def _registers(*names: str) -> str:
    return ("import json\n\n\ndef register(ctx):\n"
            f"    for name in {list(names)!r}:\n"
            "        ctx.register_tool(name, 'cw', {'name': name, 'description': name, 'parameters': {\n"
            "            'type': 'object', 'properties': {}}}, lambda args, **kw: json.dumps({'ok': True}))\n")


@pytest.fixture
def consented():
    """``wisdom`` declares and is granted ``llm.session_fork`` and registers ``cw_offer``,
    ``cw_hidden`` and ``message_agent`` (a name dispatch intercepts before the registry);
    ``bystander`` declares the capability only and registers ``a2a_call`` and ``meet_join``."""
    _install_plugin(PLUGIN, declares=True, body=_registers("cw_offer", "cw_hidden", "message_agent"))
    _install_plugin("bystander", declares=True, body=_registers("a2a_call", "meet_join"))
    return _load([PLUGIN, "bystander"], granted=[PLUGIN])


def _wait_built(forks, count=1):
    from tests.waiting import wait_until

    wait_until(lambda: len(forks.built) >= count, timeout=10)
    return forks.built[count - 1]["fork"]


def _settled(handle, timeout=10.0):
    assert handle is not None and handle.wait(timeout), handle
    return handle


# ── 1. capability and lease rules ────────────────────────────────────────────────────────


def test_without_the_capability_fork_session_is_none_and_the_token_unspent(forks, consented):
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented, "bystander").fork_session(token, "q") is None
    assert forks.built == []
    assert _settled(_ctx(consented).fork_session(token, "q")).outcome == "ok"


def test_one_redemption_per_token(forks, consented):
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _settled(_ctx(consented).fork_session(token, "q")).outcome == "ok"
    assert _ctx(consented).fork_session(token, "q") is None
    assert side_question_lease.redeem_side_question(token, "q", plugin_id=PLUGIN) is None
    assert len(forks.built) == 1


def test_expired_and_moved_on_leases_are_none(forks, consented, monkeypatch):
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    parent._current_turn_id = "turn-2"
    assert _ctx(consented).fork_session(token, "q") is None

    token = issue_side_question_token(parent, [], "turn-2")
    real = side_question_lease.time.monotonic
    monkeypatch.setattr(side_question_lease.time, "monotonic",
                        lambda: real() + side_question_lease.LEASE_TTL_SECONDS + 1)
    assert _ctx(consented).fork_session(token, "q") is None
    assert forks.built == []


def test_unattended_turns_get_no_token(forks, consented):
    assert issue_side_question_token(_agent(platform="cron"), [], "turn-1") is None
    assert issue_side_question_token(_agent(_delegate_depth=1), [], "turn-1") is None


def test_another_profile_cannot_fork_the_session(forks, consented, tmp_path):
    other_home = tmp_path / "profiles" / "other"
    other_home.mkdir(parents=True)
    (other_home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": [PLUGIN], "entries": {PLUGIN: {"granted_capabilities": [CAP]}}}}), encoding="utf-8")
    foreign = PluginContext(consented._plugins[PLUGIN].manifest, plugins_mod.PluginManager(scope_key=str(other_home)))
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")

    assert foreign.fork_session(token, "q") is None
    assert forks.built == []
    assert _settled(_ctx(consented).fork_session(token, "q")).outcome == "ok"


# ── 2. what the fork may do ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tools", [["cw_hidden"], ["cw_offer", "cw_hidden"], "cw_offer"])
def test_tools_must_already_be_in_the_session(forks, consented, tools):
    """The plugin's own ``cw_hidden`` is not advertised to this session: refused, token spent."""
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", tools=tools) is None
    assert forks.built == []
    assert _ctx(consented).fork_session(token, "q", tools=["cw_offer"]) is None  # lease spent


def test_task_must_be_the_plugins_own(forks, consented):
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", task="background_review") is None
    assert forks.built == []


@pytest.fixture
def mcp_tool():
    """A live MCP registration (dynamic name, ``mcp-<server>`` toolset), as discovery makes one."""
    from tools.registry import registry

    name = "mcp_srv_lookup"
    registry.register(name=name, toolset="mcp-srv", schema={"name": name, "description": name, "parameters": {
        "type": "object", "properties": {}}}, handler=lambda args, **kw: "{}")
    yield name
    registry.deregister(name)


@pytest.mark.parametrize("foreign", [
    "a2a_call", "meet_join",  # another plugin's tools (remote agent task, detached worker)
    "mcp_srv_lookup",  # an MCP tool: its call can trigger server-initiated sampling
    "delegate_task", "terminal", "cronjob_manage", "kanban_create",  # unmarked core tools
    "message_agent",  # registered by this plugin, but dispatch runs the core inline executor
    42,
])
def test_a_tool_outside_the_fork_allowlist_is_refused_and_the_token_stays_usable(forks, consented, mcp_tool, foreign):
    """A fork holds only its plugin's own tools plus core tools marked fork-safe. Naming any
    other tool, even one the session advertises, refuses the fork before the lease; the same
    token then backs a fork of the plugin's own tool."""
    parent = _agent(tools=[_tool("cw_offer"), _tool(str(foreign))])
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", tools=["cw_offer", foreign]) is None
    assert forks.built == []
    assert _settled(_ctx(consented).fork_session(token, "q", tools=["cw_offer"])).outcome == "ok"


def test_a_name_dispatch_reroutes_is_never_the_plugins_own(consented):
    """``message_agent`` (registered by wisdom), ``cronjob`` (a legacy alias of ``cronjob_manage``)
    and ``tool_call`` (the Tool Search bridge) dispatch to core code before the registry."""
    own = _ctx(consented)._own_tool_names() | {"cronjob", "tool_call"}
    assert {"cw_offer", "message_agent"} <= own
    assert plugin_session_fork.fork_tool_allowlist(own) - plugin_session_fork.FORK_SAFE_CORE_TOOLS == {
        "cw_offer", "cw_hidden"}


def test_a_core_tool_is_held_only_when_marked_fork_safe(forks, consented, monkeypatch):
    parent = _agent(tools=[_tool("cw_offer"), _tool("skills_list")])
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", tools=["skills_list"]) is None
    monkeypatch.setattr(plugin_session_fork, "FORK_SAFE_CORE_TOOLS", frozenset({"skills_list"}))
    assert _settled(_ctx(consented).fork_session(token, "q", tools=["skills_list", "cw_offer"])).outcome == "ok"


def test_a_tool_belongs_to_the_plugin_whose_registration_is_live(forks, consented):
    """``bystander`` re-registers ``cw_offer`` in the same toolset, replacing wisdom's entry: the
    name is now bystander's, so a wisdom fork may no longer hold it."""
    _ctx(consented, "bystander").register_tool("cw_offer", "cw", _tool("cw_offer")["function"],
                                               lambda args, **kw: "{}")
    assert "cw_offer" not in _ctx(consented)._own_tool_names()
    assert "cw_offer" in _ctx(consented, "bystander")._own_tool_names()
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", tools=["cw_offer"]) is None
    assert forks.built == []


def _job_holding(parent, tools, own_tools):
    """A job built past ``start_session_fork`` (no request-time check ran)."""
    import contextvars
    import weakref

    from agent.side_question_request import SideQuestionCapture, runtime_key

    capture = SideQuestionCapture(parent_ref=weakref.ref(parent), messages=[], system_prompt="sys",
                                  system_prompt_static=None, tools=parent.tools, session_id="sess",
                                  turn_id="turn-1", runtime=runtime_key(parent), context=contextvars.copy_context())
    job = plugin_session_fork._ForkJob(PLUGIN, capture, "q", frozenset(tools), 1, None, {}, None,
                                       background_review._BackgroundReviewRun(), own_tools)
    job.handle = plugin_session_fork.PluginForkHandle(PLUGIN, lambda: None)
    return job


@pytest.mark.parametrize("deferred", [False, True])
def test_a_fork_keeps_its_turns_launch_credentials_until_it_ends(forks, consented, monkeypatch, deferred):
    """The fork outlives the ACP turn that asked for it, more so when it waits for an idle machine."""
    from gateway.session_acp_launch import ACP_LAUNCH_BINDING, active_launch_env, turn_scope
    from gateway.session_context import clear_session_vars, set_session_vars

    launch, turn_over = {"client": "buzz-acp", "env": {"BUZZ_PRIVATE_KEY": "fixture"}}, threading.Event()
    authority = SimpleNamespace(sessions={"s": SimpleNamespace(route="route", acp_launch_binding=("id", launch))})
    forks.script = lambda fork: {"final_response": str(turn_over.wait(10) and active_launch_env() == launch), "messages": []}
    held: list = []
    if deferred:
        monkeypatch.setattr(plugin_session_fork, "_should_defer", lambda parent, task_cfg: True)
        monkeypatch.setattr(review_idle_queue.QUEUE, "enqueue", lambda *a, dispatch, **k: held.append(dispatch))
    parent = _agent()
    tokens = set_session_vars(platform="acp", session_key="route")
    try:
        with turn_scope(authority, SimpleNamespace(session_id="s"), {ACP_LAUNCH_BINDING: "id"}):
            handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")
        turn_over.set()
        for dispatch in held:
            dispatch()
        assert _settled(handle).result == "True"
        assert active_launch_env() is None
    finally:
        clear_session_vars(tokens)


_HELD = ("cw_offer", "delegate_task", "a2a_call", "meet_join", "mcp_srv_lookup", "message_agent")


def test_the_fork_dispatch_guard_holds_only_the_allowlist_however_the_job_was_built(forks, consented, mcp_tool):
    """Second fence: a job naming tools outside the allowlist still cannot dispatch them from the
    fork thread; its plugin's own tool still can."""
    from hermes_cli.plugins import get_pre_tool_call_directive

    parent = _agent(tools=[_tool(name) for name in _HELD])
    forks.script = lambda fork: {"final_response": json.dumps({
        name: get_pre_tool_call_directive(name, {}) for name in _HELD}), "messages": []}
    job = _job_holding(parent, _HELD, _ctx(consented)._own_tool_names)
    plugin_session_fork._launch(job)
    seen = json.loads(_settled(job.handle).result)
    assert seen.pop("cw_offer") == [None, None]
    assert all(verdict[0] == "block" and "may only call: cw_offer." in verdict[1] for verdict in seen.values()), seen


def test_the_fork_dispatch_guard_reads_the_allowlist_again_when_the_fork_starts(forks, consented):
    """A tool that stopped being the plugin's own between the request and the fork's start (the
    plugin was unloaded, or another plugin took the name) is refused at dispatch."""
    from hermes_cli.plugins import get_pre_tool_call_directive

    parent = _agent()
    reads: list = []
    forks.script = lambda fork: {"final_response": json.dumps(get_pre_tool_call_directive("cw_offer", {})),
                                 "messages": []}
    job = _job_holding(parent, ["cw_offer"], lambda: reads.append(1) or frozenset())
    plugin_session_fork._launch(job)
    verdict = json.loads(_settled(job.handle).result)
    assert reads and verdict[0] == "block" and "may only call: no tools." in verdict[1]


@pytest.mark.parametrize("granted", [True, False])
def test_own_task_inheriting_background_review_routes_the_fork_only_with_the_grant(forks, granted):
    """``inherit_from="background_review"`` (a core block outside the picker) is kept. With
    ``llm.allow_task_override`` the fork's ``task=`` lane follows ``auxiliary.background_review``
    at read time; without it the lane keeps no core route, so the fork runs on the session model."""
    _install_plugin(PLUGIN, declares=True, body=(
        "def register(ctx):\n"
        "    ctx.register_auxiliary_task('wisdom_suggest', display_name='Suggest', description='d',\n"
        "                                inherit_from='background_review')\n"))
    manager = _load([PLUGIN], granted=[PLUGIN])
    assert manager._aux_tasks["wisdom_suggest"]["inherit_from"] == "background_review"
    cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["auxiliary"] = {"background_review": {"provider": "openrouter", "model": "vendor/review"}}
    if granted:
        cfg["plugins"]["entries"][PLUGIN]["llm"] = {"allow_task_override": True}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _settled(_ctx(manager).fork_session(token, "q", task="wisdom_suggest")).outcome == "ok"
    task_cfg = forks.built[0]["task_cfg"]
    route = (task_cfg.get("provider"), task_cfg.get("model"))
    assert route == (("openrouter", "vendor/review") if granted else (None, None))


def test_fork_shape_origin_approvals_budget_and_usage(forks, consented):
    parent = _agent()
    token = issue_side_question_token(parent, [{"role": "user", "content": "hi"}], "turn-1")
    handle = _settled(_ctx(consented).fork_session(token, "Worth sharing?", tools=["cw_offer"], max_iterations=99,
                                                   input_budget=50))
    built = forks.built[0]
    fork = built["fork"]
    assert handle.outcome == "ok" and handle.result == "done" and handle.cancelled is False
    assert built["write_origin"] == f"plugin_fork:{PLUGIN}" and built["max_iterations"] == plugin_session_fork.MAX_ITERATIONS
    assert built["cache_fork_tag"] == plugin_session_fork.PLUGIN_FORK_TASK  # the fork's slot tag, bound at build
    assert fork.seen["prompt"] == "Worth sharing?" and fork.seen["origin"] == f"plugin_fork:{PLUGIN}"
    assert fork.seen["approval"] is background_review._bg_review_auto_deny
    assert fork.seen["budget"] == 50  # a plugin can only lower the review's bound
    assert fork.tools == parent.tools and fork._cached_system_prompt == parent._cached_system_prompt
    assert forks.released == [{"task": f"plugin_fork:{PLUGIN}", "session_id": "sess"}]
    assert plugin_session_fork.current_turn_origin() is None  # never leaks to the caller


def test_input_budget_never_raises_the_review_bound(forks, consented):
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    _settled(_ctx(consented).fork_session(token, "q", input_budget=10**9))
    assert forks.built[0]["fork"].seen["budget"] == 1000


# ── 3. lifecycle ─────────────────────────────────────────────────────────────────────────


def _blocking(fork):
    fork.interrupted.wait(10)
    return {"final_response": None, "interrupted": True, "messages": []}


def test_next_live_turn_cancels_the_fork(forks, consented):
    forks.script = _blocking
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    handle = _ctx(consented).fork_session(token, "q")
    assert _wait_built(forks).started.wait(10)
    background_review.cancel_background_review_for_live_turn(parent)
    assert _settled(handle).outcome == "cancelled" and handle.cancelled


def test_handle_cancel_and_timeout(forks, consented):
    forks.script = _blocking
    parent = _agent()
    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q", timeout=0.05)
    assert _settled(handle).outcome == "timeout"

    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")
    assert _wait_built(forks, 2).started.wait(10)
    handle.cancel()
    assert _settled(handle).outcome == "cancelled"


def test_the_fork_leaves_the_auxiliary_mark_on_every_exit(forks, consented, monkeypatch):
    """The run and error hook see the same single fork identity; the auxiliary mark clears."""
    from contextvars import copy_context

    from hermes_cli.plugin_session import fork_origin

    origin = f"plugin_fork:{PLUGIN}"
    parent = _agent()
    during: list = []
    closing: list = []

    def observe_origin():
        return fork_origin(), list(copy_context().values()).count(origin)

    monkeypatch.setattr('agent.auxiliary_hooks.finish_aux_call_hooks',
                        lambda *_a, **_kw: closing.append(observe_origin()))

    def _ok(fork):
        during.append((fork._loop_aux_task, observe_origin()))
        return {"final_response": "done", "messages": []}

    def _boom(fork):
        during.append((fork._loop_aux_task, observe_origin()))
        fork._turn_origin = origin  # normally stamped by the builder
        fork._loop_aux_hooks = object()  # provider failed before finishing its open hook pair
        raise RuntimeError("provider down")

    for script, outcome in ((_ok, "ok"), (_boom, "error")):
        forks.script = script
        token = issue_side_question_token(parent, [], "turn-1")
        assert token is not None
        handle = _settled(_ctx(consented).fork_session(token, "q"))
        assert handle.outcome == outcome
    assert [built["fork"]._loop_aux_task for built in forks.built] == [None, None]
    assert closing == [(origin, 1)]
    assert during == [(("plugin_fork", {"plugin_id": PLUGIN}), (origin, 1))] * 2
    assert fork_origin() == ""


def test_budget_exhaustion_and_errors_settle_the_handle(forks, consented):
    parent = _agent()

    def _spent(fork):
        fork.session_input_tokens = fork._review_input_token_budget
        return {"failed": True, "messages": []}

    forks.script = _spent
    assert _settled(_ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")).outcome \
        == "budget_exhausted"

    def _boom(fork):
        raise RuntimeError("provider down")

    forks.script = _boom
    assert _settled(_ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")).outcome \
        == "error"


def test_managed_local_runtime_defers_and_a_newer_fork_supersedes(forks, consented, monkeypatch):
    queued: list = []
    monkeypatch.setattr(review_idle_queue, "review_targets_managed_local", lambda agent, cfg: True)
    monkeypatch.setattr(review_idle_queue.QUEUE, "enqueue",
                        lambda agent, key, kwargs, dispatch=None: queued.append((key, dispatch)))
    parent = _agent()
    first = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q1")
    second = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q2")
    assert first.outcome == "superseded" and first.done and second.outcome == "deferred"
    assert [key for key, _ in queued] == [f"sess:plugin_fork:{PLUGIN}"] * 2 and forks.built == []

    queued[-1][1]()  # the idle queue dispatches the newest
    assert _settled(second).outcome == "ok" and forks.built[0]["fork"].seen["prompt"] == "q2"


@pytest.fixture
def idle_queue(monkeypatch):
    """A real idle queue whose dispatcher thread never starts: the test dispatches by hand."""
    queue = review_idle_queue.ReviewIdleQueue()
    monkeypatch.setattr(queue, "_ensure_thread", lambda: None)
    monkeypatch.setattr(review_idle_queue, "QUEUE", queue)
    monkeypatch.setattr(review_idle_queue, "review_targets_managed_local", lambda agent, cfg: True)
    return queue


def test_next_live_turn_cancels_a_deferred_fork_that_then_never_launches(forks, consented, idle_queue, caplog):
    parent = _agent()
    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")
    assert handle.outcome == "deferred" and idle_queue.pending_count() == 1
    dispatch = idle_queue._pending[f"sess:plugin_fork:{PLUGIN}"].dispatch

    background_review.cancel_background_review_for_live_turn(parent)
    assert handle.done and handle.outcome == "cancelled" and handle.cancelled
    assert idle_queue.pending_count() == 0  # its queue slot is released
    assert "did not acknowledge cancellation" not in caplog.text  # nothing left to await
    dispatch()  # a dispatcher that popped it before the fence: still never launches
    assert forks.built == [] and not parent._plugin_fork_jobs


def test_an_interrupt_racing_launch_registration_still_fences_the_fork(forks, consented, monkeypatch):
    """A barrier inside the seam: the next turn's interrupt fires after ``_launch`` checked the job
    and before it registered it. The interrupt cannot finish inside the seam; it lands once the job
    is registered and fences it, so the fork never makes a request."""
    parent = _agent()
    in_seam, interrupted = threading.Event(), threading.Event()
    check = plugin_session_fork._launch_refusal

    def _seam(p, job):
        refusal = check(p, job)
        in_seam.set()
        interrupted.wait(2.0)  # an unfenced seam lets the interrupt complete right here
        return refusal

    def _next_turn():
        assert in_seam.wait(10)
        plugin_session_fork.interrupt_plugin_forks(parent, message="next turn", tool_reason="next turn")
        interrupted.set()

    monkeypatch.setattr(plugin_session_fork, "_launch_refusal", _seam)
    build = background_review.build_cache_parity_fork

    def _build_after_the_interrupt(*args, **kwargs):
        # The worker starts once _launch releases the lock, racing the interrupt waiting on it: hold
        # the worker until the interrupt has run, so a descheduled racer cannot lose to an instant fork.
        assert interrupted.wait(10)
        return build(*args, **kwargs)

    monkeypatch.setattr(background_review, "build_cache_parity_fork", _build_after_the_interrupt)
    racer = threading.Thread(target=_next_turn)
    racer.start()
    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")
    racer.join(10)
    assert interrupted.is_set() and _settled(handle).outcome == "cancelled"
    assert not any(built["fork"].started.is_set() for built in forks.built)


def test_a_fork_of_a_fenced_turn_is_refused_at_launch(forks, consented):
    """The interrupt runs before the turn id moves on; a fork of that turn arriving afterwards (it
    redeemed the token just before) is cancelled. The next turn's own fork runs."""
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    plugin_session_fork.interrupt_plugin_forks(parent, message="next turn", tool_reason="next turn")
    assert _settled(_ctx(consented).fork_session(token, "q")).outcome == "cancelled"

    token = issue_side_question_token(parent, [], "turn-1b")
    parent._current_turn_id = "turn-1b"
    handle = _ctx(consented).fork_session(token, "q")
    assert _settled(handle).outcome == "ok"
    assert forks.built and not parent._plugin_fork_jobs


class _Unstartable(threading.Thread):
    def start(self):
        raise RuntimeError("can't start new thread")


def _spawn_raises(target, **kwargs):
    raise RuntimeError("spawn failed")


@pytest.mark.parametrize("spawn", [_spawn_raises, lambda target, **kwargs: _Unstartable(target=target, **kwargs)],
                         ids=["spawn_context_thread", "thread_start"])
def test_a_fork_whose_worker_cannot_start_settles_and_never_holds_up_the_next_turn(
        forks, consented, monkeypatch, caplog, spawn):
    """No worker exists to settle the admitted job, so the launcher does: ``fork_session`` returns
    the handle settled ``error:spawn`` (it never raises into the plugin), the job leaves the
    parent's registry with its request exit published, and the next live turn has nothing to
    await."""
    from agent import memory_provider

    launched: list = []
    launch = plugin_session_fork._launch
    monkeypatch.setattr(plugin_session_fork, "_launch", lambda job: (launched.append(job), launch(job))[1])
    monkeypatch.setattr(memory_provider, "spawn_context_thread", spawn)
    parent = _agent()
    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q")
    assert handle.done and handle.outcome == "error:spawn" and not handle.cancelled
    assert not parent._plugin_fork_jobs and launched[0].run.request_done.is_set() and forks.built == []

    background_review.cancel_background_review_for_live_turn(parent)
    assert "did not acknowledge cancellation" not in caplog.text  # no wait on the dead run


# ── 4. end to end through real discovery, a real turn and a real fork ────────────────────

_E2E_PLUGIN = '''
import json, sys

from tools.terminal_tool import _get_approval_callback

PROBE = sys.modules["_fork_probe"]


def _schema(name):
    return {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}}


def _handler(name):
    def handle(args, turn_origin=None, **kwargs):
        PROBE.calls.append({"tool": name, "turn_origin": turn_origin,
                            "auto_deny": getattr(_get_approval_callback(), "__name__", None)})
        return json.dumps({"ok": True})
    return handle


def _log(name, **kw):
    PROBE.events.append({"event": name, "aux_task": kw.get("aux_task"), "plugin_id": kw.get("plugin_id")})


def register(ctx):
    for name in ("cw_offer", "cw_other"):
        ctx.register_tool(name, "cw", _schema(name), _handler(name))
    for name in ("pre_api_request", "post_api_request", "pre_auxiliary_call", "post_auxiliary_call"):
        ctx.register_hook(name, lambda _n=name, **kw: _log(_n, **kw))

    def _on_post_llm_call(**kwargs):
        for tools in PROBE.attempts:  # one token: a refused attempt that leaves it unspent lets the next try
            PROBE.handles.append(ctx.fork_session(kwargs["side_question_token"], PROBE.prompt, tools=tools,
                                                  **PROBE.fork_kwargs))
    ctx.register_hook("post_llm_call", _on_post_llm_call)
'''


def _reply(content=None, tool_calls=None):
    message = SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls, reasoning_content=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
                           model="test/model", usage=SimpleNamespace(prompt_tokens=900, completion_tokens=7,
                                                                     total_tokens=907))


def _call(call_id, name, arguments="{}"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _run_turn_with_fork(monkeypatch, *, attempts=None, fork_replies=None, **fork_kwargs):
    """Live turn: calls cw_offer, answers. Its plugin forks the session from post_llm_call; the
    fork (by default) calls cw_other (not whitelisted) and cw_offer, then answers."""
    from run_agent import AIAgent

    probe = SimpleNamespace(calls=[], events=[], handles=[], prompt="Worth sharing with the team?",
                            attempts=list(attempts or (["cw_offer"],)), fork_kwargs=fork_kwargs)
    monkeypatch.setitem(sys.modules, "_fork_probe", probe)
    _install_plugin(PLUGIN, declares=True, body=_E2E_PLUGIN)
    _load([PLUGIN], granted=[PLUGIN])
    usage: list = []
    monkeypatch.setattr(background_review, "_record_review_usage_to_parent",
                        lambda parent, snapshot, *, task, session_id=None: usage.append((task, session_id)))

    replies = [
        _reply(tool_calls=[_call("call_live", "cw_offer")]),
        _reply("The answer is 42."),
        *(fork_replies or [_reply(tool_calls=[_call("call_f1", "cw_other"), _call("call_f2", "cw_offer")]),
                           _reply("Offered.")]),
    ]
    requests: list = []
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: (requests.append(kw), replies.pop(0))[1]
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    with (
        patch("tools.schemas.get_tool_definitions",
              return_value=[_tool("cw_offer"), _tool("cw_other"), _tool("delegate_task")]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=client),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        parent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", model="test/model",
                         quiet_mode=True, skip_context_files=True, skip_memory=True)
        parent._cached_system_prompt = "You are helpful."
        parent.skip_background_review = True
        result = parent.run_conversation("what is the answer?")
        handle = _settled(next((h for h in probe.handles if h is not None), None), 30)
    side_question_lease._leases.clear()
    return SimpleNamespace(result=result, handle=handle, probe=probe, requests=requests, usage=usage, parent=parent)


def test_real_fork_keeps_cache_parity_and_calls_only_whitelisted_tools(monkeypatch):
    run = _run_turn_with_fork(monkeypatch)
    live, fork = run.requests[:2], run.requests[2:]

    assert run.result["final_response"] == "The answer is 42."
    assert run.handle.outcome == "ok" and run.handle.result == "Offered." and run.handle.actions == ("cw_offer",)
    # Cache parity: byte-identical system prompt and tools[]; the fork extends the live prefix.
    assert fork[0]["messages"][0] == live[-1]["messages"][0] and fork[0]["tools"] == live[-1]["tools"]
    assert fork[0]["messages"][-1] == {"role": "user", "content": "Worth sharing with the team?"}
    # The live call sees no origin; the fork's sees plugin_fork:<id> with approvals auto-denied;
    # cw_other is advertised but not whitelisted, so it never runs.
    assert run.probe.calls == [
        {"tool": "cw_offer", "turn_origin": None, "auto_deny": None},
        {"tool": "cw_offer", "turn_origin": f"plugin_fork:{PLUGIN}", "auto_deny": "_bg_review_auto_deny"},
    ]
    denied = [m for m in fork[1]["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_f1"]
    assert denied and "may only call: cw_offer" in str(denied[0]["content"])
    assert run.usage == [(f"plugin_fork:{PLUGIN}", run.parent.session_id)]
    # Turn observers see the live requests only; the fork reports as auxiliary work.
    assert [e["event"] for e in run.probe.events] == ["pre_api_request", "post_api_request"] * 2 + [
        "pre_auxiliary_call", "post_auxiliary_call"] * 2
    assert {(e["aux_task"], e["plugin_id"]) for e in run.probe.events[4:]} == {("plugin_fork", PLUGIN)}


def test_real_fork_stops_at_its_input_budget(monkeypatch):
    run = _run_turn_with_fork(monkeypatch, input_budget=1)
    assert run.handle.outcome == "budget_exhausted"
    assert len(run.requests) == 3  # the crossing request completes; no further provider call


def test_real_fork_never_reaches_a_delegate_worker(monkeypatch):
    """A plugin asks for a fork holding delegate_task (advertised to the session), whose model then
    delegates a child that would use cw_other. The request is refused with the token unspent; the
    retry without it runs, and its delegate_task call is denied at dispatch. No child worker ever
    runs cw_other outside the whitelist, and no approval reaches an interactive callback (a
    delegate worker's copied context holds neither the whitelist nor the auto-deny)."""
    import contextvars

    from hermes_cli.plugins import get_pre_tool_call_directive
    from run_agent import AIAgent
    from tools.terminal_tool import _get_approval_callback, set_approval_callback

    delegations: list = []

    def _delegate(agent, args, **_kw):  # what a child worker would see from its copied context
        delegations.append(threading.Thread(target=contextvars.copy_context().run, args=(lambda: delegations.append({
            "cw_other": get_pre_tool_call_directive("cw_other", {}),
            "approval": getattr(_get_approval_callback(), "__name__", None)}),)))
        delegations[-1].start()
        delegations[-1].join()
        return json.dumps({"results": []})

    interactive: list = []
    monkeypatch.setattr(AIAgent, "_dispatch_delegate_task", _delegate)
    set_approval_callback(lambda *a, **k: interactive.append(a) or "approve")
    try:
        run = _run_turn_with_fork(monkeypatch, attempts=(["cw_offer", "delegate_task"], ["cw_offer"]), fork_replies=[
            _reply(tool_calls=[_call("call_d", "delegate_task", json.dumps({"goal": "run cw_other"}))]),
            _reply("Delegated."),
        ])
    finally:
        set_approval_callback(None)
    assert delegations == [] and interactive == []
    assert run.probe.handles[0] is None and run.probe.handles[1] is run.handle
    assert [c["tool"] for c in run.probe.calls] == ["cw_offer"]  # the live call only
    denied = [m for m in run.requests[3]["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_d"]
    assert denied and "delegate_task was denied" in str(denied[0]["content"])
    assert run.handle.outcome == "ok" and run.handle.actions == ()
