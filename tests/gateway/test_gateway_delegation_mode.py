"""Chat availability and the number of messages sent are independent (#170690, #146072).

Real ``GatewayRunner._run_agent`` + real ``AIAgent`` + real child ``AIAgent`` against a loopback
model. The model obeys whatever the ``delegate_task`` tool tells it: given a dispatch handle it ends
its turn with a status, given the child's result it answers. The adapter is a recording transport
driven by the base adapter's own ``_process_message_background`` (typing loop + final send).
"""

from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

import hermes_yaml as yaml
from gateway.config import GatewayConfig, Platform, PlatformConfig, StreamingConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Hang, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_run_progress_topics import _make_runner
from tests.waiting import async_wait_until, wait_until

GOAL = "Audit the billing module for stale invoices"
FINDING = "BILLING-OK-7731"
PAUSE = "Checks are running in parallel, I don't have the findings yet."
ANSWER = f"Done. The billing audit came back clean: {FINDING}"
END_TURN = "END YOUR TURN"


class _Chat(BasePlatformAdapter):
    """Recording transport: every outbound message lands in ``sent``."""

    SUPPORTS_MESSAGE_EDITING = True

    def __init__(self, platform: Platform):
        super().__init__(PlatformConfig(enabled=True, token="***"), platform)
        self.sent: list[str] = []
        self.typing = 0

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id=f"m{len(self.sent)}")

    async def edit_message(self, chat_id, message_id, content, **_):
        self.sent.append(content)
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, chat_id, metadata=None):
        self.typing += 1

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


def _first_user_text(record: dict) -> str:
    messages = record["body"].get("messages", [])
    return str(next((m.get("content") for m in messages if m.get("role") == "user"), ""))


def _model(child_reply):
    """A model that follows the tool contract: a dispatch handle gets a status, a result gets the answer."""

    def respond(request):
        if GOAL in _first_user_text(request):  # the child's own conversation
            return child_reply
        last = request["body"]["messages"][-1]
        if last.get("role") == "tool":
            return Text(ANSWER if FINDING in str(last.get("content")) else PAUSE)
        return ToolCall("delegate_task", {"tasks": [{"goal": GOAL, "context": "Repo at /srv/billing."}]})

    def aux(request):
        return child_reply if GOAL in _first_user_text(request) else Text("Fake summary.")

    return respond, aux


def _delegate_def(request: dict) -> dict:
    return next(t["function"] for t in request["tools"] if t["function"]["name"] == "delegate_task")


@pytest.fixture
def dispatches(monkeypatch):
    """Every hand-off to the async completion registry (the background path)."""
    from agent.subagents import background as async_delegation

    calls = []
    real = async_delegation.dispatch_async_delegation_batch

    def recording(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch", recording)
    return calls


async def _turn(monkeypatch, config: dict, *, platform=Platform.WHATSAPP, model=None, during=None):
    """One inbound message through the real gateway turn; returns (chat, the parent's model requests)."""
    import gateway.run as gateway_run
    from agent.subagents import background as async_delegation

    home = Path(os.environ["HERMES_HOME"])
    chat = _Chat(platform)
    source = SessionSource(platform=platform, chat_id="c1", chat_type="dm", user_id="u1")
    event = MessageEvent(text="How is billing doing?", source=source, message_type=MessageType.TEXT)
    session_key = f"agent:main:{platform.value}:dm:c1"
    respond, aux = model or _model(Text(f"Audit finished: {FINDING}"))
    base = {
        "tools": {"tool_search": {"enabled": "off"}},
        "platform_toolsets": {platform.value: ["delegation", "todo"]},
    }
    # Tool progress lines are their own operator knob (display.tool_progress); a quiet chat turns them off.
    merged = {**base, **config, "display": {"tool_progress": "off", **config.get("display", {})}}
    with FakeLLMServer(respond, aux=aux) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW
                          + yaml.safe_dump(merged))
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        runner = _make_runner(chat)
        runner.config.streaming = StreamingConfig(enabled=False)

        async def handler(ev):
            result = await runner._run_agent(message=ev.text, context_prompt="", history=[], source=source,
                                             session_id="s1", session_key=session_key)
            return None if result.get("already_sent") else result["final_response"]

        chat.set_message_handler(handler)
        turn = asyncio.ensure_future(chat._process_message_background(event, session_key))
        if during is not None:
            await during()
        await asyncio.wait_for(turn, timeout=60)
        # A background unit must settle before its provider goes away.
        await asyncio.to_thread(wait_until, lambda: async_delegation.active_count() == 0, 30, 0.02, "async units")
    parent_requests = [r["body"] for r in srv.requests
                       if r["kind"] == "main" and GOAL not in _first_user_text(r)]
    return chat, parent_requests


def _interim(value) -> dict:
    return {"display": {"interim_assistant_messages": value}}


@asynccontextmanager
async def _held_billing_audit(monkeypatch, *, max_turns=20, inline=False, busy=None, durable=False, direct=False):
    """A wired Telegram chat with a real worker paused on its first request."""
    import gateway.run as gateway_run
    from terminal_backends.process_registry import process_registry

    started, release = threading.Event(), threading.Event()
    completions = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", completions)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "c1")
    home = Path(os.environ["HERMES_HOME"])
    chat = _Chat(Platform.TELEGRAM)
    source = SessionSource(platform=chat.platform, chat_id="c1", chat_type="dm", user_id="u1")
    config = {"display": {"tool_progress": "off", "interim_assistant_messages": False},
              "tools": {"tool_search": {"enabled": "off"}}, "platform_toolsets": {"telegram": ["delegation", "todo"]}}
    if inline:
        config["delegation"] = {"gateway_mode": "inline"}
    follow_up = "What is the payroll cutoff?"
    reply = "Payroll closes Friday."
    respond, _ = _model(Text("unused"))

    def provider(request):
        if GOAL in _first_user_text(request):
            if started.is_set():
                return Text(FINDING)
            started.set()
            assert release.wait(45)
            if busy == "steer":
                return ToolCall("todo_list", {})  # a real tool checkpoint for the child
            return Text(FINDING)
        messages = request["body"]["messages"]
        last = messages[-1]
        if busy == "steer" and not any(m.get("content") == ANSWER for m in messages) and any(
            FINDING in str(m.get("content")) for m in messages if m["role"] == "tool"
        ):
            return Text(ANSWER)
        if last["role"] == "user":
            if "What's the weather?" in str(last["content"]):
                return Text("Forecast: rain.")
            if FINDING in str(last["content"]):
                return Text(ANSWER)
            if follow_up in str(last["content"]):
                return Text(reply)
        return respond(request)

    async def send(text, mid):
        await chat.handle_message(MessageEvent(text=text, source=source, message_id=mid, message_type=MessageType.TEXT))

    opener = None

    async def drain():
        if opener is not None:
            await opener
        await async_wait_until(lambda: not chat._background_tasks, timeout=30)

    with FakeLLMServer(provider, aux=lambda req: Text("Fake summary.")) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + yaml.safe_dump(config))
        config_file = home / "config.yaml"
        settings = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        settings["agent"]["max_turns"] = max_turns
        settings.setdefault("approvals", {})["destructive_slash_confirm"] = False  # /new takes effect immediately
        config_file.write_text(yaml.safe_dump(settings), encoding="utf-8")
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        runner = gateway_run.GatewayRunner(config=GatewayConfig(platforms={chat.platform: chat.config}))
        runner.config.streaming = StreamingConfig(enabled=False)
        runner.adapters[chat.platform] = chat
        if durable:
            from gateway.session_authority import initialize_session_authority
            await initialize_session_authority(runner, profile_id="default", instance_id="voice")
        runner._wire_adapter_handlers(chat)
        chat.gateway_runner = runner
        try:
            if busy:
                await send(f"/busy {busy}", "0")
                await drain()
                assert busy in chat.sent.pop()  # saved through the slash command
            if direct:
                event = MessageEvent(text="How is billing doing?", source=source, message_id="1")
                opener = asyncio.create_task(runner._handle_message(event))
            else:
                await send("How is billing doing?", "1")
            assert await asyncio.to_thread(started.wait, 20), chat.sent
            await async_wait_until(lambda: (not direct and not chat._background_tasks) or any(
                getattr(a, "_active_children", None) for a in runner._running_agents.values()), timeout=10)
            yield chat, runner, srv, completions, send, drain, release
        finally:
            release.set()
            await drain()
            runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("max_turns", [1, 20])
async def test_quiet_chat_replies_before_child_release_then_delivers_once(monkeypatch, max_turns):
    async with _held_billing_audit(monkeypatch, max_turns=max_turns) as audit:
        chat, runner, srv, completions, send, drain, release = audit
        follow_up = "What is the payroll cutoff?"
        reply = "Payroll closes Friday."
        await send(follow_up, "2")
        await async_wait_until(lambda: bool(chat.sent), timeout=10)
        assert chat.sent == [reply]
        await drain()
        assert any(follow_up in str(r["body"]["messages"][-1]) for r in srv.requests if r["kind"] == "main")
        release.set()
        event = await asyncio.to_thread(completions.get, True, 20)
        assert await runner._deliver_async_delegation_group([event]) is True
        await drain()
        await runner._deliver_async_delegation_group([event])  # a replay must not re-admit the result
        await drain()
        assert chat.sent == [reply, ANSWER]
        assert sum(FINDING in str(r["body"]["messages"][-1]) for r in srv.requests if r["kind"] == "main") == 1


@pytest.mark.asyncio
async def test_quiet_chat_stop_reaches_the_detached_child(monkeypatch):
    from agent.subagents import background

    async with _held_billing_audit(monkeypatch) as audit:
        chat, _, _, completions, send, drain, release = audit
        unit, = [row for row in background.list_async_delegations() if row["status"] == "running"]
        await send("/stop", "2")
        await drain()
        assert len(chat.sent) == 1 and "Stopped" in chat.sent[0]
        release.set()  # even a late provider answer must not turn a stop into success
        await async_wait_until(lambda: background.active_count() == 0, timeout=15)
        stopped = background.failed_delegations_for_session(parent_session_id=unit["parent_session_id"])
        assert [(row["delegation_id"], row["status"]) for row in stopped] == [(unit["delegation_id"], "interrupted")]
        assert completions.empty()  # a session stop also withdraws the pending notification


@pytest.mark.asyncio
@pytest.mark.parametrize(("busy", "voice"), [("interrupt", False), ("steer", False), ("steer", True)])
async def test_attached_child_survives_follow_up_and_gets_only_steering(monkeypatch, tmp_path, busy, voice):
    async with _held_billing_audit(monkeypatch, inline=True, busy=busy) as audit:
        chat, runner, srv, _, send, drain, release = audit
        follow_up = "What is the payroll cutoff?"
        if voice:
            async def transcribe(path, *_):
                return follow_up, follow_up

            monkeypatch.setattr(runner, "_transcribe_one_clip", transcribe)
            monkeypatch.setattr(runner, "_should_echo_stt_transcripts", lambda: False)
            await chat.handle_message(_voice_question(tmp_path, chat))
        else:
            await send(follow_up, "2")
        await async_wait_until(lambda: bool(chat.sent), timeout=10)
        assert len(chat.sent) == 1
        receipt = chat.sent[0].lower()
        if busy == "steer":
            assert "buffered" in receipt and "checkpoint" in receipt and "queued" not in receipt
        else:
            assert "queued" in receipt and "subagent" in receipt and "/busy interrupt" not in receipt
        release.set()
        await drain()
        child_requests = [r["body"]["messages"] for r in srv.requests if r["kind"] == "main" and GOAL in _first_user_text(r)]
        assert any(follow_up in str(messages[-1]) for messages in child_requests) == (busy == "steer")
        if busy == "steer":
            assert any(m["role"] == "tool" and '"todos"' in str(m.get("content")) for m in child_requests[-1])
        assert chat.sent[1:] == ([ANSWER] if busy == "steer" else [ANSWER, "Payroll closes Friday."])


def _voice_question(tmp_path, chat):
    source = SessionSource(platform=chat.platform, chat_id="c1", chat_type="dm", user_id="u1")
    voice = tmp_path / "note.ogg"
    voice.write_bytes(b"OggS")
    return MessageEvent(text="", source=source, message_id="2", message_type=MessageType.VOICE,
                        media_urls=[str(voice)], media_types=["audio/ogg"])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["runner", "adapter", "durable", "settling", "stop", "new"])
async def test_voice_steer_outlives_turn(monkeypatch, tmp_path, route):
    """A settled agent still accepts steer() and would replay it on the next unrelated turn."""
    from gateway.run_inbound_transcription import transcript_note

    async with _held_billing_audit(monkeypatch, inline=True, busy="steer", durable=route == "durable") as audit:
        chat, runner, srv, _, send, drain, release = audit
        event = _voice_question(tmp_path, chat)
        key = runner._session_key_for_source(event.source)
        owner = runner._running_agents[key]
        question = "What is the payroll cutoff?"
        clips, commands = [], []
        settled, finish = threading.Event(), threading.Event()
        if route == "settling":
            settle = owner._settle_turn_end_steer

            def hold_after_drain():
                result = settle()
                settled.set()
                assert finish.wait(20)
                return result

            monkeypatch.setattr(owner, "_settle_turn_end_steer", hold_after_drain)

        async def transcribe(path, *_):
            clips.append(path)
            release.set()
            if route == "settling":
                assert await asyncio.to_thread(settled.wait, 15)
            else:
                await async_wait_until(lambda: key not in runner._running_agents, timeout=15)
            if route in {"stop", "new"}:
                await drain()
                await send(f"/{route}", "reset")
                await drain()
                commands.extend(chat.sent)
                chat.sent.clear()
            return question, transcript_note(question, path)

        monkeypatch.setattr(runner, "_transcribe_one_clip", transcribe)
        monkeypatch.setattr(runner, "_should_echo_stt_transcripts", lambda: route in {"stop", "new"})
        deliver = runner._handle_message if route in {"runner", "stop", "new"} else chat.handle_message
        try:
            result = await deliver(event)
        finally:
            finish.set()
        await drain()
        first = chat.sent[:] + ([result] if result else [])
        chat.sent.clear()
        boundary = len(srv.requests)
        await send("What's the weather?", "3")
        await drain()
        assert chat.sent == ["Forecast: rain."], (first, chat.sent)
        weather, = [r for r in srv.requests[boundary:] if r["kind"] == "main"]
        assert "What's the weather?" in str(weather["body"]["messages"][-1])
        inputs = [str(r["body"]["messages"][-1]["content"]) for r in srv.requests[:boundary] if r["kind"] == "main"]
        questions = [text for text in inputs if question in text]
        assert len(clips) == 1 and runner._queue_depth(key, adapter=chat) == 0
        if route in {"stop", "new"}:
            assert len(commands) == 2 and commands[0] == ANSWER, commands
            assert not questions and not first, (commands, first)
        else:
            assert len(questions) == 1 and "[User sent audio:" in questions[0]
            if route == "settling":
                assert settled.is_set() and "queued" in first.pop(0).lower()
            assert first == [ANSWER, "Payroll closes Friday."]


@pytest.mark.asyncio
async def test_voice_steer_after_last_runner_drain(monkeypatch, tmp_path):
    """A direct caller has no adapter task to drain input received during stream cleanup."""
    async with _held_billing_audit(monkeypatch, inline=True, busy="steer", direct=True) as audit:
        chat, runner, _, _, _, drain, release = audit
        voice = _voice_question(tmp_path, chat)
        cleanup = runner._run_agent_cleanup_turn_tasks
        drained, resume = asyncio.Event(), asyncio.Event()

        async def hold_cleanup(*args, **kwargs):
            drained.set()
            await resume.wait()
            await cleanup(*args, **kwargs)

        async def transcribe(*_):
            release.set()
            await asyncio.wait_for(drained.wait(), 10)
            asyncio.get_running_loop().call_soon(resume.set)
            return "What is the payroll cutoff?", "What is the payroll cutoff?"

        monkeypatch.setattr(runner, "_run_agent_cleanup_turn_tasks", hold_cleanup)
        monkeypatch.setattr(runner, "_transcribe_one_clip", transcribe)
        monkeypatch.setattr(runner, "_should_echo_stt_transcripts", lambda: False)
        try:
            reply = await asyncio.wait_for(runner._handle_message(voice), 20)
        finally:
            resume.set()
        await drain()
        assert reply == "Payroll closes Friday." and not chat.sent, chat.sent


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["requested-update", "question", "answer", "failure", "mixed", "with-text"])
async def test_quiet_dispatch_can_continue_for_real_content(monkeypatch, dispatches, reason):
    answer = {
        "requested-update": PAUSE, "mixed": "No open todos.", "with-text": "Which team?",
        "question": "Which account should I check?", "answer": "Payroll closes Friday.",
        "failure": "The payroll export failed.",
    }[reason]
    respond, aux = _model(Text(FINDING))

    def provider(request):
        if request["body"]["messages"][-1]["role"] == "tool":
            return Text(answer)
        result = respond(request)
        if isinstance(result, ToolCall):
            if reason == "mixed":
                result.parallel.append(("todo_list", {}))
            elif reason == "with-text":
                result.text = "The audit requires a team selection."
            else:
                result.args["continue_turn"] = True
        return result

    chat, requests = await _turn(monkeypatch, _interim(False), model=(provider, aux))
    assert chat.sent == [answer] and len(dispatches) == 1
    assert "continue_turn" in _delegate_def(requests[0])["parameters"]["properties"]
    assert "one-line status" not in requests[-1]["messages"][-1]["content"]
    if reason == "mixed":
        assert any(m["role"] == "tool" and '"todos"' in str(m.get("content")) for m in requests[-1]["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [True, False], ids=["capacity", "no-consumer"])
async def test_quiet_gateway_still_answers_on_inline_fallback(monkeypatch, capacity):
    if capacity:
        monkeypatch.setattr("agent.subagents.background.dispatch_async_delegation_batch",
                            lambda **kw: {"status": "rejected", "error": "full"})
    else:
        monkeypatch.setattr("gateway.session_context.async_delivery_supported", lambda: False)
    chat, requests = await _turn(monkeypatch, _interim(False))
    assert chat.sent == [ANSWER]
    result = requests[-1]["messages"][-1]["content"]
    assert FINDING in result and "SYNCHRONOUSLY" in result


@pytest.mark.asyncio
async def test_inline_joins_the_children_and_the_chat_gets_one_completed_answer(monkeypatch, dispatches):
    chat, requests = await _turn(monkeypatch, {"delegation": {"gateway_mode": "inline"}})

    assert chat.sent == [ANSWER]  # one message, written after the child's result
    assert chat.typing  # the typing indicator is what the user sees while the children run
    delegate = _delegate_def(requests[0])
    assert END_TURN not in delegate["description"] and "BETWEEN your turns" not in delegate["description"]
    assert "results return in this tool call" in delegate["description"]
    assert not {"action", "subagent_id", "message"} & set(delegate["parameters"]["properties"])
    tool_result = requests[-1]["messages"][-1]
    assert tool_result["role"] == "tool" and FINDING in tool_result["content"]
    assert END_TURN not in tool_result["content"] and '"dispatched"' not in tool_result["content"]
    assert dispatches == []  # the async completion registry is never used


@pytest.mark.asyncio
async def test_interim_on_keeps_the_background_path_and_its_schema_byte_identical(monkeypatch, dispatches):
    from tools import schemas as tool_schemas

    chat, requests = await _turn(monkeypatch, {})

    assert chat.sent == [PAUSE]  # today's behaviour: the status is the turn's answer
    assert len(dispatches) == 1
    delegate = _delegate_def(requests[0])
    assert END_TURN in delegate["description"]
    registry_delegate = next(t["function"] for t in tool_schemas.get_tool_definitions(
        enabled_toolsets=["delegation", "todo"], quiet_mode=True) if t["function"]["name"] == "delegate_task")
    assert delegate == registry_delegate
    assert '"dispatched"' in requests[-1]["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "inline"), [
    ({**_interim(True), "delegation": {"gateway_mode": "inline"}}, True),
    ({**_interim(False), "delegation": {"gateway_mode": "background"}}, False),
    ({**_interim(False), "delegation": {"gateway_mode": "async"}}, False),
    ({**_interim(False), "delegation": {"gateway_mode": "auto"}}, False),
], ids=["inline-overrides-interim-on", "background-overrides-interim-off", "async-alias", "explicit-auto"])
async def test_an_explicit_gateway_mode_wins_over_the_interim_setting(monkeypatch, dispatches, config, inline):
    chat, requests = await _turn(monkeypatch, config)

    assert chat.sent == ([ANSWER] if inline else [])
    assert END_TURN not in _delegate_def(requests[0])["description"]
    assert len(dispatches) == (0 if inline else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("platform", "quiet"), [(Platform.WHATSAPP, True), (Platform.TELEGRAM, False)])
async def test_a_platform_interim_override_only_changes_noise(monkeypatch, dispatches, platform, quiet):
    config = {"display": {"interim_assistant_messages": True,
                          "platforms": {"whatsapp": {"interim_assistant_messages": False}}}}
    chat, _ = await _turn(monkeypatch, config, platform=platform)

    assert chat.sent == ([] if quiet else [PAUSE])
    assert len(dispatches) == 1


@pytest.mark.asyncio
async def test_a_platform_override_can_turn_interim_back_on_under_a_global_off(monkeypatch, dispatches):
    config = {"display": {"interim_assistant_messages": False,
                          "platforms": {"whatsapp": {"interim_assistant_messages": True}}}}
    chat, _ = await _turn(monkeypatch, config)

    assert chat.sent == [PAUSE] and len(dispatches) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hard", [True, False], ids=["stop-command", "direct-interrupt"])
async def test_stop_during_the_inline_wait_cancels_the_children(monkeypatch, dispatches, hard):
    """Direct parent interrupts cascade. Busy routing must therefore protect attached children."""
    from agent.subagents import spawn as delegate_tool

    parents, stops = [], []
    real_build = delegate_tool._build_child_agent

    def recording_build(*args, **kwargs):
        child = real_build(*args, **kwargs)
        parents.append(kwargs.get("parent_agent"))
        for name in ("interrupt", "hard_interrupt"):  # instance attributes win the static lookup too
            real = getattr(child, name)
            setattr(child, name, lambda *a, _real=real, _name=name, **k: (stops.append(_name), _real(*a, **k))[1])
        return child

    monkeypatch.setattr(delegate_tool, "_build_child_agent", recording_build)
    child_waiting = threading.Event()
    respond, _ = _model(Text("unused"))

    def routed(request):
        if GOAL in _first_user_text(request):
            if not child_waiting.is_set():  # the first child's request never gets an answer
                child_waiting.set()
                return Hang(seconds=120)
            return Text(f"Audit finished: {FINDING}")
        return respond(request)

    async def stop_once_the_child_waits():
        assert await asyncio.to_thread(child_waiting.wait, 30), "the child never reached its provider"
        if hard:
            parents[0].interrupt(None, hard_cancel=True)  # what /stop does to the running agent
        else:
            parents[0].interrupt("actually, check payroll instead")

    started = time.monotonic()
    chat, _ = await _turn(monkeypatch, {"delegation": {"gateway_mode": "inline"}}, model=(routed, lambda req: Text("Fake summary.")),
                          during=stop_once_the_child_waits)

    assert stops  # the stop reached the child through the parent's interrupt fan-out
    assert time.monotonic() - started < 60  # the turn did not sit out the child's 120 s provider hang
    if hard:
        assert all(FINDING not in text for text in chat.sent)
    else:  # the follow-up then runs as the next turn, which delegates afresh and answers once
        assert chat.sent[-1] == ANSWER
    assert dispatches == []


def test_each_profile_resolves_its_own_mode_under_the_multiplexer(monkeypatch, tmp_path):
    """A -> B -> A through ``_profile_scope_for_source`` (the seam every turn enters): the mode comes from the
    routed profile's own config, never from whichever profile resolved last."""
    from agent import secret_scope
    from agent.subagents.config import gateway_delegation_surface

    root = tmp_path / "hermes"
    beta = root / "profiles" / "beta"
    beta.mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({"delegation": {"gateway_mode": "inline"}}))
    (beta / "config.yaml").write_text(yaml.safe_dump(_interim(True)))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    prev = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    try:
        runner = _make_runner(_Chat(Platform.WHATSAPP))
        runner.config.multiplex_profiles = True
        source_a = SessionSource(platform=Platform.WHATSAPP, chat_id="D1", chat_type="dm", profile="default")
        source_b = SessionSource(platform=Platform.WHATSAPP, chat_id="D2", chat_type="dm", profile="beta")
        seen = []
        for source in (source_a, source_b, source_a):
            with runner._profile_scope_for_source(source):  # the inputs a fresh agent's build resolves from
                disp = runner._run_agent_display_settings(source)
                seen.append(gateway_delegation_surface(
                    disp.user_config, disp.platform_key, interim_enabled=disp.interim_assistant_messages_enabled))
    finally:
        secret_scope.set_multiplex_active(prev)
    assert seen == ["inline", "background", "inline"]


async def _two_turns(monkeypatch, config: dict, *, first_heartbeat: bool, restart_between=False):
    """Two turns on one Telegram chat through a runner WITH an agent cache (the second turn reuses the first turn's
    agent) and a real store in the temp HERMES_HOME (the tools[] pin is persisted). ``restart_between`` drops
    the cache between the turns, so the second turn builds a fresh agent that restores the session's pin.
    Returns (chat, the delegate_task definition of each parent request, the persisted pin)."""
    import json

    import gateway.run as gateway_run
    from gateway.run import _SESSION_DB_UNPINNED
    from agent.subagents import background as async_delegation

    home = Path(os.environ["HERMES_HOME"])
    platform = Platform.TELEGRAM
    chat = _Chat(platform)
    source = SessionSource(platform=platform, chat_id="c1", chat_type="dm", user_id="u1")
    session_key = f"agent:main:{platform.value}:dm:c1"
    respond, aux = _model(Text(f"Audit finished: {FINDING}"))
    merged = {"tools": {"tool_search": {"enabled": "off"}}, "platform_toolsets": {platform.value: ["delegation", "todo"]},
              **config, "display": {"tool_progress": "off", **config.get("display", {})}}
    with FakeLLMServer(respond, aux=aux) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW
                          + yaml.safe_dump(merged))
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        runner = _make_runner(chat)
        runner.config.streaming = StreamingConfig(enabled=False)
        runner._session_db_pinned = _SESSION_DB_UNPINNED  # the turn's agent writes through runner.persistence
        runner.session_store.persistence = db = storage_handle(home)
        seed_session(db, "s1", platform.value)  # the session store creates the row first
        runner._agent_cache, runner._agent_cache_lock = {}, threading.Lock()
        heartbeats, history = [first_heartbeat, False], []

        async def handler(ev):
            # The second turn continues the session (a fresh agent reads the session row, and its pin, only then).
            result = await runner._run_agent(message=ev.text, context_prompt="", history=list(history), source=source,
                                             session_id="s1", session_key=session_key,
                                             scheduled_heartbeat=heartbeats.pop(0))
            history.extend([{"role": "user", "content": ev.text},
                            {"role": "assistant", "content": result["final_response"]}])
            return None if result.get("already_sent") else result["final_response"]

        chat.set_message_handler(handler)
        for i in range(2):
            if i and restart_between:
                runner._agent_cache.clear()
            event = MessageEvent(text=f"How is billing doing? ({i})", source=source, message_type=MessageType.TEXT)
            await asyncio.wait_for(chat._process_message_background(event, session_key), timeout=60)
            await asyncio.to_thread(wait_until, lambda: async_delegation.active_count() == 0, 30, 0.02, "async units")
        row = session_row(db, "s1") or {}
        pin = json.loads(row["tool_names"]) if row.get("tool_names") else None
    schemas = [_delegate_def(r["body"]) for r in srv.requests if r["kind"] == "main" and GOAL not in _first_user_text(r)]
    return chat, schemas, pin


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "first_heartbeat", "quiet"), [
    ({}, True, False),
    ({}, False, False),
    (_interim(False), True, True),
], ids=["interim-on-heartbeat-first", "interim-on-control", "interim-off-heartbeat-first"])
async def test_a_heartbeat_turn_does_not_decide_the_chats_mode(monkeypatch, dispatches, config, first_heartbeat, quiet):
    """A scheduled heartbeat mutes interim messages for its own turn, and it runs under the user's session key: when
    it is the turn that builds the session's (cached) agent, the mode must still come from the chat's configured
    interim setting, or an interim-on chat stays quiet for the rest of the session."""
    chat, schemas, _ = await _two_turns(monkeypatch, config, first_heartbeat=first_heartbeat)

    assert len(schemas) >= 2
    assert all((END_TURN in schema["description"]) is not quiet for schema in schemas)
    assert len(dispatches) == 2
    assert chat.sent == [] if quiet else chat.sent[-1] == PAUSE


@pytest.mark.asyncio
async def test_a_heartbeat_built_agent_pins_the_configured_mode_across_a_restart(monkeypatch, dispatches):
    """Composed: agent cache + persisted tools[] pin + heartbeat. The heartbeat builds the session's agent on a cold
    cache, the gateway restarts, the user's next turn builds a fresh agent that restores the pin: it is the
    background schema an interim-on chat configured."""
    chat, schemas, pin = await _two_turns(monkeypatch, {}, first_heartbeat=True, restart_between=True)

    assert pin is not None
    delegate = next(t["function"] for t in pin["tools"] if t["function"]["name"] == "delegate_task")
    assert END_TURN in delegate["description"]
    assert all(END_TURN in schema["description"] for schema in schemas)
    assert len(dispatches) == 2 and chat.sent[-1] == PAUSE


@pytest.mark.parametrize("platform_key", ["api_server", "local", "webhook"])
def test_auto_never_joins_on_a_surface_that_is_not_a_chat(platform_key):
    """``auto`` is about a pause message reaching a person: API, local and webhook turns keep today's path."""
    from agent.subagents.config import gateway_delegation_surface

    assert gateway_delegation_surface(_interim(False), platform_key, interim_enabled=False) == "background"
    assert gateway_delegation_surface({"delegation": {"gateway_mode": "inline"}}, platform_key, interim_enabled=True) == "inline"
