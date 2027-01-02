"""A skill the USER loads (``/svc``, ``-s svc``, a route's or job's ``skills``) is loaded outside the turn. Its credential
file is listed for the conversation it was loaded for: the next turn has it, and no other conversation does."""

import asyncio
import json
import os
import threading
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import pytest

from terminal_backends import conversation_credentials, credential_files, file_sync
from tests.waiting import async_wait_until

CRED = "/root/.hermes/svc_cred.json"
pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


@pytest.fixture(autouse=True)
def home(monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    skill = home / "skills" / "svc"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: svc\ndescription: Service.\nrequired_credential_files:\n"
                                    "  - svc_cred.json\n---\n\nUse the service.\n", encoding="utf-8")
    (home / "svc_cred.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(credential_files, "_registered_files_var", ContextVar("files", default=None))
    monkeypatch.setattr(conversation_credentials, "_files", {})
    return home


def _listed(session_id):
    """Whether a command in *session_id*'s next turn copies the file."""
    with credential_files.bind_conversation(session_id):
        return CRED in [entry.remote_path for entry in file_sync.iter_sync_files()]


def _cli_slash(sid, monkeypatch):
    from cli import HermesCLI

    queued = []
    cli = SimpleNamespace(session_id=sid, _queue_loaded_skills=lambda *a: queued.append(a))
    HermesCLI._run_skill_slash_command(cli, "/svc", {"name": "svc"}, "go")
    assert queued


def _cli_preload(sid, monkeypatch):
    from agent.skill_commands import build_preloaded_skills_prompt

    thread = threading.Thread(target=build_preloaded_skills_prompt, args=(["svc"],), kwargs={"task_id": sid})
    thread.start()
    thread.join()


def _gateway_launch(sid, monkeypatch):
    from gateway.session_policy import render_launch_skills

    assert render_launch_skills({"skills": ["svc"]}, sid)


def _kanban(sid, monkeypatch):
    from gateway.session_kanban import _run_task_turns

    class Ran(Exception):
        pass

    def turn(prompt, **_kwargs):
        raise Ran
    with pytest.raises(Ran):
        _run_task_turns(SimpleNamespace(session_id=sid, run_conversation=turn), {"text": "go"}, [],
                        {"skills": ["svc"], "context": ""})


def _tui_startup(sid, monkeypatch):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_TUI_SKILLS", "svc")
    assert "Use the service" in server._startup_system_prompt({}, sid)


def _tui_dispatch(sid, monkeypatch):
    from tui_gateway import server

    monkeypatch.setitem(server._sessions, "ui", {"session_key": sid, "cwd": os.getcwd()})
    reply = server._methods["command.dispatch"]("r", {"name": "svc", "arg": "go", "session_id": "ui"})
    assert reply["result"]["type"] == "skill", reply


def _tui_replay(sid, monkeypatch):
    from tui_gateway import server

    assert "Use the service" in server._expand_skill_invocation_for_replay("/svc go", sid)


def _cron(sid, monkeypatch):
    from cron import scheduler, scheduler_authority

    monkeypatch.setattr(scheduler_authority, "job_executes_in_gateway", lambda job: False)
    built = []

    def construct(*_args, session_id, **_kwargs):
        built.append(session_id)
        raise RuntimeError("the agent is not needed")
    monkeypatch.setattr(scheduler, "_construct_cron_agent", construct)
    scheduler.run_job({"id": "job", "prompt": "go", "skills": ["svc"], "model": "m", "provider": "custom",
                       "base_url": "http://127.0.0.1:9/v1"}, execution_id="fire")
    return built[0]


@pytest.mark.parametrize("load", [_cli_slash, _cli_preload, _gateway_launch, _kanban, _tui_startup, _tui_dispatch,
                                  _tui_replay, _cron], ids=lambda load: load.__name__.strip("_"))
def test_the_file_is_listed_for_the_conversation_the_skill_was_loaded_for(load, monkeypatch):
    conversation_credentials.current.set("chat-before")  # left by a task that was started inside another chat's turn
    try:
        loaded_for = load("chat-a", monkeypatch) or "chat-a"  # a job's run names its own session
    finally:
        conversation_credentials.current.set(None)
    # On this very thread, where the loader's own context still has the registration.
    assert [_listed(sid) for sid in ("chat-b", loaded_for, "chat-b", "chat-before", loaded_for)] == [
        False, True, False, False, True]


def test_a_subagents_auto_loaded_skill_belongs_to_the_conversation_it_works_in(home):
    from agent.system_prompt import _auto_load_parts

    (home / "config.yaml").write_text("skills:\n  auto_load: [svc]\n", encoding="utf-8")
    child = SimpleNamespace(session_id="child", valid_tool_names={"skill_view"}, skip_context_files=False)
    with credential_files.bind_conversation("chat-a"), credential_files.bind_conversation("child", subagent=True):
        assert _auto_load_parts(child)
    assert _listed("chat-a") and not _listed("child")


@pytest.mark.asyncio
async def test_a_slash_skill_through_the_gateway_session(tmp_path):
    """``slash.exec``: the CLI, the TUI and the Desktop app load a skill here."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", multiplex_profiles=False))
    authority = await initialize_session_authority(runner, profile_id=os.environ["HERMES_HOME"], instance_id="owner")
    connection = AuthorityConnection(authority, object(), {"user_id": "human"})

    async def call(method, **params):
        reply = await connection.dispatch({"id": 1, "method": method, "params": params})
        assert "result" in reply, reply
        return reply["result"]
    try:
        chats = [(await call("session.create", request_id=rid, source="cli", cwd=str(tmp_path), toolsets=[]))["session_id"]
                 for rid in "ab"]
        assert (await call("slash.exec", session_id=chats[0], command="svc go"))["type"] == "skill"
    finally:
        await connection.close()
    assert [_listed(sid) for sid in chats] == [True, False]


async def _messaging(monkeypatch):
    """A real runner, Discord adapter and authority; ``rig.turns`` notes per message what its turn would copy."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig())
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))

    async def send(*_args, **_kwargs):
        return SendResult(success=True, message_id="s")
    monkeypatch.setattr(adapter, "send", send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    rig = SimpleNamespace(runner=runner, turns={}, hold=asyncio.Event(), started=asyncio.Event())

    async def turn(event, source, quick_key, run_generation):
        entry = runner.session_store.get_or_create_session(source)
        rig.turns[event.message_id] = _listed(entry.session_id)
        if event.message_id == "hold":
            rig.started.set()
            await rig.hold.wait()
        if (captured := execution_result.get()) is not None:
            captured["result"] = {"final_response": "ok", "messages": []}
        return "ok"
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)

    async def say(chat, text, message_id, wait=True):
        source = adapter.build_source(chat_id=chat, chat_type="dm", user_id="42")
        kind = MessageType.COMMAND if text.startswith("/") else MessageType.TEXT
        await adapter.handle_message(MessageEvent(text=text, message_type=kind, source=source, message_id=message_id))
        if wait:
            await async_wait_until(lambda: message_id in rig.turns, timeout=15, what=f"{message_id} to run")
    rig.say = say
    return rig


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["first message of a new chat", "while a turn runs"])
async def test_a_slash_skill_in_a_messaging_chat(monkeypatch, busy):
    rig = await _messaging(monkeypatch)
    if busy:
        await rig.say("1", "hold", "hold", wait=False)
        await asyncio.wait_for(rig.started.wait(), 15)
        await rig.say("1", "/svc go", "slash", wait=False)
        await rig.say("2", "hello", "other")
        rig.hold.set()
        await async_wait_until(lambda: "slash" in rig.turns, timeout=15, what="the queued skill to run")
    else:
        await rig.say("1", "/svc go", "slash")
        await rig.say("2", "hello", "other")
    await rig.say("1", "again", "next")
    rig.turns.pop("hold", None)
    assert rig.turns == {"slash": True, "other": False, "next": True}


@pytest.mark.asyncio
async def test_a_skill_sent_during_a_one_turn_model_run(monkeypatch, tmp_path):
    """It is not admitted then: the running turn takes it as a steer, or it is the next turn of the same run."""
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    from tests.gateway.test_queued_followup_processing_hooks import (
        HookRecordingAdapter, _install_fake_agent, _make_runner)

    key, seen = "agent:main:telegram:dm:1", {}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="42")

    def skill(text):
        event = MessageEvent(text=text, source=source, message_id=text)
        event._skill_files = {(conversation_credentials.hermes_home_key(), CRED): "/host/" + text}
        return event

    class Agent:
        session_id = "s1"

        def __init__(self, **_kwargs):
            self.tools = []

        def run_conversation(self, message, *_args, **_kwargs):
            name = message.rsplit("] ", 1)[-1]
            if name == "steered-into":
                runner._session_state(key).turn.agent = self
                runner._fold_into_running_turn(self, key, skill("steer"))
            with credential_files.bind_conversation("s1"):
                seen[name] = conversation_credentials.kept().get(CRED)
            return {"final_response": "ok", "messages": [], "api_calls": 1}

    _install_fake_agent(monkeypatch, tmp_path, Agent)
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)

    async def run(message):
        await runner._run_agent(message=message, context_prompt="", history=[], source=source, session_id="s1",
                                session_key=key)
    await run("steered-into")
    adapter._pending_messages[key] = skill("follow-up")
    await run("opener")
    assert seen == {"steered-into": "/host/steer", "opener": "/host/steer", "follow-up": "/host/follow-up"}
    assert not _listed("s2")


@pytest.mark.asyncio
async def test_a_slash_skill_that_is_dropped_leaves_nothing(monkeypatch):
    """A ``/stop`` that lands while the skill is being read drops the command before it is a turn."""
    import agent.skill_commands as skills

    rig = await _messaging(monkeypatch)
    started, gate, build = threading.Event(), threading.Event(), skills.build_skill_invocation_message

    def slow(*args, **kwargs):
        message = build(*args, **kwargs)
        started.set()
        gate.wait(15)
        return message
    monkeypatch.setattr(skills, "build_skill_invocation_message", slow)
    await rig.say("1", "hold", "hold", wait=False)
    await asyncio.wait_for(rig.started.wait(), 15)
    dropped = asyncio.create_task(rig.say("1", "/svc go", "slash", wait=False))
    await async_wait_until(started.is_set, timeout=15, what="the skill to load")
    await rig.say("1", "/stop", "stop", wait=False)
    gate.set()
    await dropped
    rig.hold.set()
    await rig.say("1", "again", "next")
    assert "slash" not in rig.turns and rig.turns["next"] is False
    assert conversation_credentials._files == {}


@pytest.mark.asyncio
async def test_a_webhook_routes_skill():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.fixtures.webhook_route_authority import mount_authority, standard_webhook_headers

    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"secret": "owned-secret", "routes": {
        "with": {"prompt": "{text}", "skills": ["svc"]}, "without": {"prompt": "{text}"}}}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as client:
        body = json.dumps({"text": "hello"}).encode()
        for route in ("with", "without"):
            reply = await client.post(f"/webhooks/{route}", data=body,
                                      headers=standard_webhook_headers("owned-secret", "d-" + route, body))
            assert reply.status == 202
        db = raw_holder(adapter._message_handler.__self__.session_authority.persistence)
        rows = db._read_all("SELECT request_id, target_session_id FROM session_admissions")
    assert {row["request_id"]: _listed(row["target_session_id"]) for row in rows} == {"d-with": True, "d-without": False}
