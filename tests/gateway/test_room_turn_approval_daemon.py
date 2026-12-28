"""E2E: a gated call in a multi-agent room turn waits for a person, on every gateway route.

Real gateway daemons, room store, approval gate and stdio MCP server; only the model is scripted.
The ledger the MCP server appends to is the proof a call ran.
"""
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sqlite3
import sys

import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.gateway.test_session_group_peer_daemons import _create, _invite, _register, _room_link
from tests.loopback_ports import listen_port
from tests.waiting import async_wait_until

# These tests kill only the child handles returned by their isolated daemon fixture.
pytestmark = pytest.mark.live_system_guard_bypass

ROOT = Path(__file__).resolve().parents[2]
RUN = "mcp__rmm__run_script"
LIST = "mcp__backup__list_tenants"
SETTLED = ("turn.settled", "turn.failed")
MEMBERS = [{"member_id": "one", "profile": "default", "handle": "one"},
           {"member_id": "two", "profile": "two", "handle": "two"}]


CHILD_GOAL = "list the tenants"


def _is_child(request):
    return "delegate_task" not in {t["function"]["name"] for t in request["body"]["tools"]}


class Model:
    """Answers each model request with the next scripted step, then stays silent. Requests that can
    arrive at any moment (a delegated child, its completion notice) are answered by their content,
    so they never eat a member's step."""

    def __init__(self):
        self.steps, self.seen = [], []
        self.server = FakeLLMServer(self._reply)

    def _reply(self, request):
        self.seen.append(request)
        messages = request["body"]["messages"]
        texts = [str(m.get("content")) for m in messages if m["role"] == "user"]
        if _is_child(request):
            return Text("child done") if messages[-1]["role"] == "tool" else ToolCall(LIST, {})
        if texts and "[ASYNC DELEGATION" in texts[-1] and messages[-1]["role"] == "user":
            return Text("noted")
        return self.steps.pop(0) if self.steps else Text("PASS")

    def script(self, *steps):
        self.steps[:], self.seen[:] = steps, []

    def tool_results(self):
        found = {m["tool_call_id"]: str(m["content"]) for r in self.seen for m in r["body"]["messages"]
                 if m["role"] == "tool"}
        return list(found.values())

    def child_results(self):
        """Tool results a delegated (leaf) child was answered with."""
        return [str(r["body"]["messages"][-1]["content"]) for r in self.seen if _is_child(r)
                and r["body"]["messages"][-1]["role"] == "tool"]

    def offered(self):
        return {t["function"]["name"] for r in self.seen for t in r["body"].get("tools") or []}


def _home(path, base_url, ledger, **extra):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fixture = str(ROOT / "tests/gateway/fixtures/room_tools_mcp_server.py")
    config = {
        "model": {"provider": "custom", "default": "fake-model", "base_url": base_url, "context_length": 128000},
        "auxiliary": {"title_generation": {"enabled": False}},
        "approvals": {"gateway_timeout": 60, "timeout": 60},
        "tools": {"tool_search": {"enabled": "off"}},
        "terminal": {"cwd": str(path)},
        "mcp_discovery_timeout": 60,
        "mcp_servers": {name: {"command": sys.executable, "args": [fixture, name], "timeout": 30,
                               "connect_timeout": 60,
                               "env": {"ROOM_MCP_LEDGER": str(ledger), "PYTHONPATH": str(ROOT)}}
                        for name in ("rmm", "backup")},
    } | extra
    (path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (path / ".env").write_text("OPENAI_API_KEY=loopback-only\n", encoding="utf-8")
    return path


def _env(home, user, base_url, **extra):
    user.mkdir(exist_ok=True)
    return child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(ROOT),
                              OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=base_url, PYTHONUNBUFFERED="1",
                              NO_PROXY="127.0.0.1,localhost", **extra)


def _ledger(path):
    return path.read_text(encoding="utf-8").split() if path.exists() else []


async def _turns(ws, room_id, text, event_id, *, turns, answer=None, asks=0):
    """Send *text*, answer every approval the room shows, wait for *turns* member turns to settle
    (and for *asks* approvals: a background child may ask after its parent's turn settled).
    *answer* is a choice or a function of the shown action. Returns the approvals the room showed."""
    sent = await rpc(ws, "groups.send", room_id=room_id, event_id=event_id,
                     payload={"text": text, "thread_id": event_id})
    assert sent["result"]["accepted"], sent
    shown, events = {}, []

    async def settled():
        state = (await rpc(ws, "groups.state", room_id=room_id))["result"]
        for action in state["driver_status"].get("pending_actions", []):
            request_id = action.get("request_id")
            if action.get("kind") != "approval" or request_id in shown:
                continue
            shown[request_id] = action
            assert answer, f"an approval was not expected here: {action}"
            choice = answer(action) if callable(answer) else answer
            resolved = await rpc(ws, "groups.approve", room_id=room_id, member_id=action["member_id"],
                                 task_id=action["task_id"], execution_generation=action["execution_generation"],
                                 request_id=request_id, choice=choice)
            assert "result" in resolved, resolved
        events[:] = (await rpc(ws, "groups.log", room_id=room_id, limit=200))["result"]["events"]
        done = [e for e in events if e["kind"] in SETTLED and e["payload"].get("thread_id") == event_id]
        assert all(e["kind"] == "turn.settled" for e in done), done
        return len(done) >= turns and len(shown) >= asks

    await async_wait_until(settled, timeout=180, interval=0.1,
                           what=f"{room_id}/{event_id}: {turns} turns and {asks} approvals")
    return list(shown.values())


async def _disband(ws, room_id):
    gone = await rpc(ws, "groups.disband", room_id=room_id, cancel_id="cleanup-" + room_id)
    assert "result" in gone, gone
    assert "error" in await rpc(ws, "groups.state", room_id=room_id)
    listed = (await rpc(ws, "groups.list", limit=100))["result"]["rooms"]
    assert room_id not in {room["room_id"] for room in listed}, listed


def test_local_route_room_turns_ask_and_direct_chat_does_not(tmp_path):
    model, ledger = Model(), tmp_path / "ledger"

    def relay(*steps):
        # "one" asks "two" (a served secondary profile) inside the room.
        model.script(Text("@two please do it"), *steps, Text("done"))

    def blocked(tool):
        results = model.tool_results()
        assert any("BLOCKED" in r and tool in r and "multi-agent room" in r for r in results), results

    async def room(home, desc, room_id, scenario, *, create=True, keep=False):
        async with websocket(home, desc) as ws:
            if create:
                created = await rpc(ws, "groups.create", room_id=room_id, name=room_id, members=MEMBERS)
                assert "result" in created, created
            try:
                await scenario(ws, room_id)
            except BaseException:
                keep = False
                raise
            finally:
                if not keep:
                    await _disband(ws, room_id)

    async def denied(ws, room_id):
        outcome = []
        for event, tool, args in (("a", RUN, {"script": "restart.sh"}), ("b", LIST, {})):
            relay(ToolCall(tool, args))
            shown = await _turns(ws, room_id, "@one ask two", event, turns=2, answer="deny")
            assert {RUN, LIST} <= model.offered(), model.offered()
            outcome.append((event, _ledger(ledger), [a["approval"]["command"].split()[0] for a in shown]))
            ledger.unlink(missing_ok=True)
            if shown:
                blocked(tool)
                print(f"case {event}: shown={shown[0]['approval']['command']!r} ledger={outcome[-1][1]} "
                      f"result={model.tool_results()[-1]!r}")
        assert outcome == [("a", [], [RUN]), ("b", [], [LIST])], outcome

    async def approved(ws, room_id):
        relay(ToolCall(RUN, {"script": "restart.sh"}))
        shown = await _turns(ws, room_id, "@one ask two", "c", turns=2, answer="once")
        assert len(shown) == 1 and _ledger(ledger) == ["run_script"], (shown, _ledger(ledger))
        print(f"case c: approvals={len(shown)} ledger={_ledger(ledger)}")

    async def carriers(ws, room_id):
        """The signal reaches concurrent tool threads, the execute_code RPC thread and subagents."""
        ledger.unlink(missing_ok=True)
        # The CLI name is assembled at run time, so only the nested terminal call can be detected.
        code = "import hermes_tools\nprint(hermes_tools.terminal(chr(104) + 'ermes kanban create x'))"

        def allow_the_carrier_only(action):
            # The person allows the delegation or the script itself, then refuses what it calls.
            return "once" if action["approval"]["command"].split()[0] in ("delegate_task", "execute_code") else "deny"

        for event, steps, asked in (
                ("parallel", [ToolCall(RUN, {"script": "a"}, parallel=[(LIST, {})])], [RUN, LIST]),
                ("code", [ToolCall("execute_code", {"code": code})], ["execute_code", "terminal"]),
                ("delegation", [ToolCall("delegate_task", {"goal": CHILD_GOAL})], ["delegate_task"])):
            relay(*steps)
            shown = await _turns(ws, room_id, "@one ask two", event, turns=2, answer=allow_the_carrier_only,
                                 asks=len(asked))
            commands = [a["approval"]["command"] for a in shown]
            assert sorted(c.split()[0] for c in commands) == sorted(asked), (event, commands, model.tool_results())
            assert _ledger(ledger) == [], (event, commands)
            if "terminal" in asked:
                await async_wait_until(lambda: any("multi-agent room" in r for r in model.tool_results()), timeout=60,
                                       what="the nested terminal refusal")
                assert any(c.startswith("terminal") and "mes kanban create" in c for c in commands), commands
            if event == "delegation":
                # A background child has no prompt of its own: its call is refused outright.
                await async_wait_until(model.child_results, timeout=60, what="the child's tool result")
                assert "multi-agent room" in model.child_results()[0] and _ledger(ledger) == [], model.child_results()
                print(f"carrier background child: {model.child_results()[0][-280:]!r}")
            print(f"carrier {event}: asked={[c.split()[0] for c in commands]} ledger={_ledger(ledger)}")
        # The delegated children stay hidden subagent rows, not extra room sessions.
        with sqlite3.connect(f"file:{second / 'state.db'}?mode=ro", uri=True) as db:
            children = db.execute("SELECT source FROM sessions WHERE source = 'subagent'").fetchall()
        assert len(children) == 1, children

    async def warm(ws, room_id):
        model.script(Text("@two hello"), Text("hello"))
        await _turns(ws, room_id, "@one hi", "warm", turns=2)

    async def restored(ws, room_id):
        ledger.unlink(missing_ok=True)
        relay(ToolCall(LIST, {}))
        shown = await _turns(ws, room_id, "@one ask two", "restored", turns=2, answer="deny")
        assert len(shown) == 1 and _ledger(ledger) == [], (shown, model.tool_results())
        print(f"restart: approvals={len(shown)} ledger={_ledger(ledger)}")

    async def inline_child(ws, room_id):
        """``delegation.gateway_mode: inline``: the child runs inside the turn, on its own worker pool."""
        ledger.unlink(missing_ok=True)
        relay(ToolCall("delegate_task", {"goal": CHILD_GOAL}))
        await _turns(ws, room_id, "@one ask two", "inline", turns=2, asks=1,
                     answer=lambda a: "once" if a["approval"]["command"].startswith("delegate_task") else "deny")
        child, parent = model.child_results(), model.tool_results()
        assert child and "multi-agent room" in child[0] and _ledger(ledger) == [], (child, parent)
        assert not any('"background"' in r for r in parent), parent  # joined, not dispatched
        print(f"carrier local sync child: {child[0][-280:]!r}")

    async def direct(home, desc):
        ledger.unlink(missing_ok=True)
        model.script(ToolCall(RUN, {"script": "restart.sh"}), Text("done"))
        async with websocket(home, desc) as ws:
            created = await rpc(ws, "session.create", request_id="direct", source="gui", cwd=str(home))
            session = created["result"]["session_id"]
            sent = await rpc(ws, "prompt.submit", session_id=session, input_id="d", text="run restart.sh")
            assert "result" in sent, sent
            await async_wait_until(lambda: _ledger(ledger) == ["run_script"] and not model.steps,
                                   timeout=60, what="direct chat call ran without an approval")
            print(f"case d: ledger={_ledger(ledger)} result={model.tool_results()[-1][:80]!r}")

    with model.server:
        base = model.server.base_url
        home = tmp_path / "state"
        second = _home(home / "profiles" / "two", base, ledger)
        _home(home, base, ledger, gateway={"multiplex_profiles": True},
              hosted_rooms={"profiles": {"two": str(second)}})
        env = _env(home, tmp_path / "user", base)
        with daemon(ROOT, home, env, barrier=False) as (_, desc):
            asyncio.run(room(home, desc, "denied", denied))
            asyncio.run(room(home, desc, "approved", approved))
            asyncio.run(room(home, desc, "carriers", carriers))
            asyncio.run(direct(home, desc))
            asyncio.run(room(home, desc, "restarted", warm, keep=True))
        inline = json.loads((second / "config.yaml").read_text(encoding="utf-8"))
        (second / "config.yaml").write_text(json.dumps(inline | {"delegation": {"gateway_mode": "inline"}}),
                                            encoding="utf-8")
        # The same room's stored member sessions, restored by a new process, still ask.
        with daemon(ROOT, home, env, barrier=False) as (_, desc):
            asyncio.run(room(home, desc, "restarted", restored, create=False))
            asyncio.run(room(home, desc, "inline", inline_child))


def test_side_tasks_and_frozen_policy_turns_of_a_room_session_stay_room_turns(tmp_path):
    """``/btw``-style side tasks bind their own session variables inside the policy scope; turns
    resumed without a gateway message (automatic resume) get the source from the scope alone."""
    from dataclasses import replace
    from types import SimpleNamespace

    from approval.room_policy import room_approval_required
    from gateway.session_context import reset_session_vars, set_session_vars
    from gateway.session_policy import build_policy, policy_scope
    from gateway.session_tui_side import _side_scope

    home = Path(os.environ["HERMES_HOME"])
    config = {"model": {"default": "fixture"}, "terminal": {"cwd": str(tmp_path)}}
    local = build_policy({"source": "gui", "cwd": str(tmp_path)}, config, private_secrets={})
    authority = SimpleNamespace(profile_id=str(home))
    # No live profile to follow: only the scope's own bindings are under test.
    local = replace(local, ignore_user_config=True)
    try:
        for source in ("bot_room", local.source):
            policy = replace(local, source=source, platform=source)
            expected = source == "bot_room"
            with _side_scope(authority, policy, "bg_task"):
                assert room_approval_required(LIST, {}) is expected, source
            set_session_vars(platform="local")
            with policy_scope(policy):
                assert room_approval_required(LIST, {}) is expected, source
            assert not room_approval_required(LIST, {}), source
    finally:
        reset_session_vars()


def test_peer_member_on_another_gateway_asks_in_the_home_room(tmp_path):
    ledger = tmp_path / "ledger"
    home_model, target_model = Model(), Model()
    with home_model.server, target_model.server, ExitStack() as scope:
        port = listen_port()
        home = _home(tmp_path / "home", home_model.server.base_url, ledger)
        target = _home(tmp_path / "target", target_model.server.base_url, ledger,
                       gateway={"multiplex_profiles": False, "room_link_url": f"http://127.0.0.1:{port}",
                                "platforms": {"api_server": {"enabled": True, "port": port, "host": "127.0.0.1"}}})
        home_env = _env(home, tmp_path / "home-user", home_model.server.base_url)
        target_env = _env(target, tmp_path / "target-user", target_model.server.base_url,
                          API_SERVER_KEY="target-gateway-owned-secret", API_SERVER_ENABLED="true",
                          API_SERVER_PORT=str(port))
        _, target_desc = scope.enter_context(daemon(ROOT, target, target_env, barrier=False))
        _, home_desc = scope.enter_context(daemon(ROOT, home, home_env, barrier=False))

        async def run():
            async with websocket(home, home_desc) as home_ws, websocket(target, target_desc) as target_ws:
                catalog = (await _room_link(target_ws))["catalog"]
                room = await _create(home_ws, catalog)
                try:
                    grant = (await _invite(target_ws, room))["grant"]
                    registered = await _register(home_ws, catalog, grant)
                    assert "result" in registered, registered
                    target_model.script(ToolCall(RUN, {"script": "restart.sh"}), Text("done"))
                    shown = await _turns(home_ws, "linked", "@reviewer run it", "e", turns=1, answer="deny")
                    results = target_model.tool_results()
                    assert RUN in target_model.offered(), target_model.offered()
                    assert len(shown) == 1 and RUN in json.dumps(shown[0]["approval"]), shown
                    assert _ledger(ledger) == [] and any("multi-agent room" in r for r in results), results
                    print(f"case e: approvals={len(shown)} ledger={_ledger(ledger)} result={results[-1][-330:]!r}")
                    # A peer turn delegates in line: the child of an allowed delegation is still refused.
                    target_model.script(ToolCall("delegate_task", {"goal": CHILD_GOAL}), Text("done"))
                    shown = await _turns(
                        home_ws, "linked", "@reviewer delegate it", "f", turns=1,
                        answer=lambda a: "once" if "delegate_task" in a["approval"]["command"] else "deny", asks=1)
                    child = target_model.child_results()
                    assert child and "multi-agent room" in child[0] and _ledger(ledger) == [], (shown, child)
                    print(f"carrier sync child: asked={len(shown)} {child[0][-280:]!r}")
                finally:
                    await _disband(home_ws, "linked")

        asyncio.run(run())
