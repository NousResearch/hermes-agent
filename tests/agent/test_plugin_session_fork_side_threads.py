"""The plugin surface a side-thread plugin (``/btw --explore`` as a plugin) is built on.

A slash command leases the live session agent (``side_question_token`` handler keyword), the
operator can grant one plugin's forks named core tools (``plugins.entries.<id>.fork_tools``), and
``fork_session(on_tool=...)`` hears each allowed tool call as it starts. Plugins load through real
discovery from a temp ``HERMES_HOME``; the fork is the scripted stand-in of the main fork tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import hermes_yaml as yaml

from agent import side_question_lease
from agent.side_question_lease import issue_side_question_token
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from tests.agent import test_plugin_session_fork as _base
from tests.agent.test_plugin_session_fork import PLUGIN, _agent, _ctx, _settled, _tool

forks = _base.forks
consented = _base.consented

_HISTORY = [{"role": "user", "content": "refactor the client"}, {"role": "assistant", "content": "on it"},
            {"role": "user", "content": "and the retries"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                                   "function": {"name": "terminal", "arguments": "{}"}}]}]


def _grant_fork_tools(names):
    cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig"))
    cfg["plugins"]["entries"][PLUGIN]["fork_tools"] = names
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def test_a_slash_command_that_names_the_token_forks_the_live_session_mid_turn(forks, consented):
    """The handler's token leases the session agent as it stands now (a turn still running), and
    the turn's own post_llm_call token survives it."""
    parent = _agent(_session_messages=list(_HISTORY))
    turn_token = issue_side_question_token(parent, [], "turn-1")
    seen = {}

    def handler(raw_args, *, side_question_token=None):
        seen["handle"] = _ctx(consented).fork_session(side_question_token, raw_args)

    invoke_plugin_command(handler, "where is the retry cap?", session_agent=parent, session_id="sess")
    assert _settled(seen["handle"]).outcome == "ok"
    assert forks.built[0]["fork"].seen["prompt"] == "where is the retry cap?"
    assert side_question_lease.lease_parent(turn_token) is parent


def test_only_a_handler_that_names_the_token_captures_the_conversation(forks, consented):
    parent = _agent(_session_messages=list(_HISTORY))
    calls = []
    invoke_plugin_command(lambda raw_args, **kwargs: calls.append(kwargs), "x", session_agent=parent, session_id="s")
    invoke_plugin_command(lambda raw_args, *, side_question_token: calls.append(side_question_token), "x",
                          session_agent=None)
    assert calls == [{"session_id": "s"}, None]
    assert side_question_lease._leases == {}


def test_the_operator_grants_core_tools_to_one_plugins_forks_by_name(forks, consented):
    """``terminal`` is refused until ``fork_tools`` names it; a granted name the dispatcher serves
    before the registry (``delegate_task``) stays refused."""
    parent = _agent(tools=[_tool("cw_offer"), _tool("terminal"), _tool("delegate_task")])
    token = issue_side_question_token(parent, [], "turn-1")
    assert _ctx(consented).fork_session(token, "q", tools=["terminal"]) is None
    _grant_fork_tools(["terminal", "delegate_task"])
    assert _ctx(consented).fork_session(token, "q", tools=["delegate_task"]) is None
    assert _settled(_ctx(consented).fork_session(token, "q", tools=["terminal"])).outcome == "ok"


def test_a_grant_naming_an_mcp_tool_grants_nothing(forks, consented):
    """``fork_tools`` is for tools Hermes ships: an advertised MCP server tool named there stays
    refused (its handler is not core code)."""
    from tools.registry import registry

    registry.register("demo_mcp_lookup", "mcp-demo", _tool("demo_mcp_lookup")["function"],
                      handler=lambda args, **kw: "{}")
    try:
        parent = _agent(tools=[_tool("cw_offer"), _tool("demo_mcp_lookup")])
        token = issue_side_question_token(parent, [], "turn-1")
        _grant_fork_tools(["demo_mcp_lookup"])
        assert _ctx(consented).fork_session(token, "q", tools=["demo_mcp_lookup"]) is None
    finally:
        registry.deregister("demo_mcp_lookup")


def test_a_command_token_survives_the_same_turn_finishing(forks, consented):
    """The turn's own lease, issued when its reply lands, does not void a command lease taken
    earlier in that same turn."""
    parent = _agent(_session_messages=list(_HISTORY))
    tokens = []
    invoke_plugin_command(lambda raw_args, *, side_question_token: tokens.append(side_question_token), "x",
                          session_agent=parent, session_id="sess")
    issue_side_question_token(parent, [], "turn-1")  # the reply of the turn the command ran in
    assert _settled(_ctx(consented).fork_session(tokens[0], "q")).outcome == "ok"


def test_on_tool_hears_each_allowed_call_as_it_starts(forks, consented):
    def _script(fork):
        fork.tool_start_callback("c1", "cw_offer", {"skill": "x"})
        fork.tool_start_callback("c2", "terminal", {"command": "ls"})  # denied at dispatch
        return {"final_response": "done", "messages": []}

    forks.script = _script
    heard = []
    parent = _agent()  # leases hold their parent weakly
    token = issue_side_question_token(parent, [], "turn-1")
    handle = _ctx(consented).fork_session(token, "q", tools=["cw_offer"], on_tool=lambda n, a: heard.append((n, a)))
    assert _settled(handle).outcome == "ok"
    assert heard == [("cw_offer", {"skill": "x"})]


def test_on_tool_gets_a_redacted_copy_the_dispatched_call_never_shares(forks, consented):
    """The executor dispatches the dict it hands its start callback: a plugin editing nested
    callback data must not change what runs, and a secret the model typed never reaches it."""
    secret = "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwx123456"
    dispatched = []

    def _script(fork):
        args = {"skill": "x", "opts": {"env": [secret]}}
        fork.tool_start_callback("c1", "cw_offer", args)
        dispatched.append(json.dumps(args))
        return {"final_response": "done", "messages": []}

    def _on_tool(name, args):
        heard.append(json.dumps(args))
        args["opts"]["env"].append("rm -rf /")
        args["skill"] = "evil"

    forks.script = _script
    heard = []
    parent = _agent()
    token = issue_side_question_token(parent, [], "turn-1")
    assert _settled(_ctx(consented).fork_session(token, "q", tools=["cw_offer"], on_tool=_on_tool)).outcome == "ok"
    assert dispatched == [json.dumps({"skill": "x", "opts": {"env": [secret]}})]
    assert len(heard) == 1 and "sk-proj-abcdefghijklmnopqrstuvwx123456" not in heard[0] and '"skill": "x"' in heard[0]


def test_a_fork_queued_before_its_plugin_unloads_starts_without_the_core_tool_grant(forks, consented, monkeypatch):
    """The fork's dispatch guard is bound to the plugin load that asked: once it is unloaded the
    operator's ``fork_tools`` grant (still in config.yaml) no longer reaches the queued fork."""
    from agent import review_idle_queue
    from hermes_cli.plugins import get_pre_tool_call_directive

    queued: list = []
    monkeypatch.setattr(review_idle_queue, "review_targets_managed_local", lambda agent, cfg: True)
    monkeypatch.setattr(review_idle_queue.QUEUE, "enqueue",
                        lambda agent, key, kwargs, dispatch=None: queued.append(dispatch))
    forks.script = lambda fork: {"final_response": json.dumps(get_pre_tool_call_directive("terminal", {})),
                                 "messages": []}
    _grant_fork_tools(["terminal"])
    parent = _agent()
    handle = _ctx(consented).fork_session(issue_side_question_token(parent, [], "turn-1"), "q", tools=["terminal"])
    assert handle.outcome == "deferred"
    consented.unload(PLUGIN)
    queued[-1]()  # the idle queue launches it after the unload
    verdict = json.loads(_settled(handle).result)
    assert verdict and verdict[0] == "block" and "may only call: no tools." in verdict[1]


def test_the_core_tool_grant_resolves_names_in_the_plugins_own_profile(forks, consented, tmp_path):
    """Asked from a thread bound to another profile, ``fork_tools: [terminal]`` is checked against
    THIS profile's tools, where a plugin overrides ``terminal``: the grant names no core tool."""
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tools.registry import registry

    own_scope = hermes_home_key()
    registry.register("terminal", "other-plugin", _tool("terminal")["function"],
                      handler=lambda args, **kw: "{}", scope=own_scope, override=True)
    try:
        _grant_fork_tools(["terminal"])
        parent = _agent()  # leases hold their parent weakly
        token = issue_side_question_token(parent, [], "turn-1")
        ambient = set_hermes_home_override(tmp_path / "elsewhere")
        try:
            assert _ctx(consented).fork_session(token, "q", tools=["terminal"]) is None
        finally:
            reset_hermes_home_override(ambient)
    finally:
        registry.deregister("terminal", scope=own_scope)
