"""An answer asked for privately (a native Slack command in a channel) is seen by its asker only, whichever
process answers it and whichever lane is left.

Real Slack dispatch, GatewayRunner and SessionAuthority over SQLite, with Slack's HTTP faked (``_SlashWire``);
a restart is a second adapter, runner and authority over the same state DB.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig

from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
from gateway.session_contract import SessionRef
from tests.gateway.test_slack import SlackAdapter
from tests.gateway.test_slack_slash_private_reply import _SlashWire
from tests.waiting import async_wait_until



class Gateway:
    """One gateway process connected to the workspace; ``ran`` is shared by all of them."""

    @classmethod
    async def start(cls, monkeypatch, name, ran, answer="ANSWER"):
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1,U2")
        self = cls()
        self.slack = slack = SlackAdapter(PlatformConfig(enabled=True, token="***"))
        slack.config.extra["group_sessions_per_user"] = False
        client = AsyncMock()
        client.users_info = AsyncMock(return_value={"user": {
            "is_bot": False, "profile": {"display_name": "Test User"}, "real_name": "Test User"}})
        client.conversations_open = AsyncMock(return_value={"ok": True, "channel": {"id": "D_U1"}})
        slack._app = MagicMock(client=client)
        slack._team_clients, slack._bot_user_id, slack._running = {"T1": client}, "U_BOT", True
        self.wire, self.client = _SlashWire(slack, monkeypatch), client
        config = GatewayConfig()
        config.group_sessions_per_user = False
        self.runner = GatewayRunner(config)
        slack.gateway_runner, self.runner.adapters = self.runner, {Platform.SLACK: slack}
        self.authority = await initialize_session_authority(self.runner, profile_id="default", instance_id=name)
        self.runner._wire_adapter_handlers(slack)

        async def turn(event, *_args):
            ran.append((name, event.text))
            return answer
        monkeypatch.setattr(self.runner, "_handle_message_with_agent", turn)
        return self

    async def command(self, command, text, user="U1"):
        await self.slack._handle_slash_command({
            "command": command, "text": text, "user_id": user, "channel_id": "C1", "team_id": "T1",
            "response_url": f"https://hooks.slack.test/{command[1:]}"})

    def rows(self):
        return [row for sid in self.authority.sessions for row in
                self.authority.persistence.admissions.list(session_id=sid, pending_only=False)]

    async def queued(self, count=1):
        await async_wait_until(lambda: len(self.rows()) >= count, what="the message to be queued")

    async def recover(self):
        await recover_profile_native_sessions(self.runner, self.authority)  # a real gateway's startup step
        await self.done()

    async def done(self):
        await async_wait_until(lambda: self.rows() and all(row.status == "terminal" for row in self.rows()),
                               what="the queue to rest")
        await settle_gateway_runtime(self.runner)

    async def stop(self):
        """The process ends: a task of it still waiting for its answer would send into the next one's wire."""
        self.runner._draining = True
        await settle_gateway_runtime(self.runner)
        await self.slack.cancel_background_tasks()

    def public(self):
        return [entry for entry in self.wire.out if entry[0] == "public"]


@pytest.mark.asyncio
async def test_a_private_command_waiting_at_a_restart_is_answered_to_its_asker_only(monkeypatch):
    ran = []
    old = await Gateway.start(monkeypatch, "old", ran)
    monkeypatch.setattr(old.authority, "_schedule", lambda ref: None)  # still waiting behind other work
    await old.command("/plan", "a launch")
    await old.queued()
    await old.stop()

    new = await Gateway.start(monkeypatch, "new", ran)
    await new.recover()
    assert [name for name, _text in ran] == ["new"]
    assert new.wire.out == [("ephemeral", "U1", "ANSWER")]


@pytest.mark.asyncio
async def test_a_private_command_a_crash_cut_off_tells_its_asker_only(monkeypatch):
    ran = []
    old = await Gateway.start(monkeypatch, "old", ran)
    started = asyncio.Event()

    async def turn(event, *_args):
        started.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(old.runner, "_handle_message_with_agent", turn)
    await old.command("/plan", "a launch")
    await asyncio.wait_for(started.wait(), 10)

    new = await Gateway.start(monkeypatch, "new", ran)  # the old process never got to settle anything
    new.authority.persistence.admissions.recover(epoch=new.authority.epoch)
    await new.recover()
    assert ran == [] and [entry[:2] for entry in new.wire.out] == [("ephemeral", "U1")]


@pytest.mark.asyncio
async def test_a_private_command_is_never_answered_together_with_the_same_persons_public_question(monkeypatch):
    ran = []
    gateway = await Gateway.start(monkeypatch, "one", ran)
    schedule = gateway.authority._schedule
    monkeypatch.setattr(gateway.authority, "_schedule", lambda ref: None)
    first = asyncio.create_task(gateway.command("/hermes", "what is new?"))
    await gateway.queued(1)
    second = asyncio.create_task(gateway.command("/plan", "a launch"))
    await gateway.queued(2)
    monkeypatch.setattr(gateway.authority, "_schedule", schedule)
    schedule(SessionRef("default", gateway.rows()[0].target_session_id))
    await gateway.done()
    await asyncio.gather(first, second)
    await gateway.wire.settle()
    assert len(ran) == 2
    assert [text for _lane, text in gateway.public()] == ["ANSWER"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["expired", "used up"])
async def test_an_answer_after_the_response_url_ran_out_stays_with_its_asker(monkeypatch, lane):
    ran = []
    gateway = await Gateway.start(monkeypatch, "one", ran)
    if lane == "expired":
        gateway.wire.url_fails = "all"
    else:
        monkeypatch.setattr(gateway.slack, "_SLASH_URL_POSTS", 0)
    await gateway.command("/plan", "a launch")
    await gateway.done()
    await gateway.wire.settle()
    assert ("ephemeral", "U1", "ANSWER") in gateway.wire.out and not gateway.public()


@pytest.mark.asyncio
async def test_a_file_in_a_private_answer_goes_to_the_askers_direct_message(monkeypatch, tmp_path):
    report = tmp_path / "report.txt"
    report.write_text("secret")
    gateway = await Gateway.start(monkeypatch, "one", [], answer=f"Here it is.\nMEDIA:{report}")
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    await gateway.command("/plan", "a launch")
    await gateway.done()
    await gateway.wire.settle()
    uploads = [call.kwargs["channel"] for call in gateway.client.files_upload_v2.await_args_list]
    assert (uploads, gateway.public()) == (["D_U1"], [])


@pytest.mark.asyncio
async def test_a_private_answer_is_not_streamed_or_asked_about_in_the_channel(monkeypatch):
    gateway, tried = await Gateway.start(monkeypatch, "one", []), []

    async def turn(event, *_args):
        thread = {"thread_id": "1.1", "slack_team_id": "T1"}
        tried.append(await gateway.slack.send_draft("C1", 1, "AN", metadata=thread))
        tried.append(gateway.slack.native_task_card_destination_supported("C1", metadata=thread))
        await gateway.slack.send_clarify("C1", "Which launch?", ["May", "June"], "c1", "key", metadata=thread)
        return "ANSWER"
    monkeypatch.setattr(gateway.runner, "_handle_message_with_agent", turn)
    await gateway.command("/plan", "a launch")
    await gateway.done()
    await gateway.wire.settle()
    assert (tried[0].success, tried[1], gateway.public()) == (False, False, [])
    assert any("Which launch?" in entry[-1] for entry in gateway.wire.out)
    gateway.client.chat_startStream.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("command, marked, lane", [
    ("/plan", False, "ephemeral"), ("/hermes", False, "public"), ("/hermes", True, "public")])
async def test_a_plain_question_through_hermes_stays_public_and_an_earlier_versions_command_does_not(
        monkeypatch, command, marked, lane):
    """``/hermes <question>`` is a public question. A row an earlier version queued has no mark: its text decides,
    as it did at arrival."""
    ran = []
    old = await Gateway.start(monkeypatch, "old", ran)
    if not marked:
        monkeypatch.setattr("gateway.session_envelope.mark_private", lambda *_args: None)
    monkeypatch.setattr(old.authority, "_schedule", lambda ref: None)
    await old.command(command, "a launch")
    await old.queued()
    await old.stop()
    new = await Gateway.start(monkeypatch, "new", ran)
    await new.recover()
    assert [entry[0] for entry in new.wire.out] == [lane]


@pytest.mark.asyncio
@pytest.mark.parametrize("commands", [("/hermes", "/plan"), ("/plan", "/hermes")])
async def test_private_and_public_rows_of_an_earlier_version_never_share_a_turn(monkeypatch, commands):
    ran = []
    old = await Gateway.start(monkeypatch, "old", ran)
    with monkeypatch.context() as earlier:
        earlier.setattr("gateway.session_envelope.mark_private", lambda *_args: None)
        earlier.setattr(old.authority, "_schedule", lambda ref: None)
        waiting = []
        for count, command in enumerate(commands, 1):
            waiting.append(asyncio.create_task(old.command(command, "a launch")))
            await old.queued(count)
    for task in waiting:  # they wait for an answer of the process that ends
        task.cancel()
    await old.stop()
    new = await Gateway.start(monkeypatch, "new", ran)
    await new.recover()
    assert [entry[0] for entry in new.wire.out] == [
        {"/hermes": "public", "/plan": "ephemeral"}[command] for command in commands]


@pytest.mark.asyncio
async def test_a_private_command_is_not_run_once_no_private_way_to_its_asker_is_left(monkeypatch):
    """An adapter with a private lane and no second one (a plugin): silence, never the channel."""
    ran = []
    old = await Gateway.start(monkeypatch, "old", ran)
    monkeypatch.setattr(old.authority, "_schedule", lambda ref: None)
    await old.command("/plan", "a launch")
    await old.queued()
    await old.stop()
    new = await Gateway.start(monkeypatch, "new", ran)
    monkeypatch.setattr(new.slack, "private_reply_lane", None, raising=False)
    await new.recover()
    assert (ran, new.wire.out) == ([], [])


@pytest.mark.asyncio
async def test_what_a_private_turn_leaves_for_later_goes_to_its_asker_after_a_restart_too(monkeypatch, tmp_path):
    """A process that ends and a subagent's result, started by a private turn, reach the asker's direct message. The
    same work of the next person's public question in the same chat reaches the channel."""
    from agent.subagents.background import _capture_routing_origin
    from gateway.session_context import get_session_env
    from terminal_backends.process_registry import ProcessRegistry, ProcessSession
    from tools.terminal_tool_background import _stamp_gateway_routing
    report = tmp_path / "report.txt"
    report.write_text("secret")
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    left = []

    async def agent(*_args, **_kwargs):
        if not executing[0]:
            return {"final_response": f"LATE\nMEDIA:{report}", "messages": [], "completed": True}
        key, number = get_session_env("HERMES_SESSION_KEY"), len(left)
        process = ProcessSession(id=f"proc_{number}", command="make", session_key=key, started_at=1.0)
        _stamp_gateway_routing(process, get_session_env)
        left.append({**ProcessRegistry._watch_event_base(process), "type": "completion", "exit_code": 0})
        left.append({"type": "async_delegation", "delegation_id": f"d{number}", "session_key": key,
                     "parent_session_id": get_session_env("HERMES_SESSION_ID"), **_capture_routing_origin()})
        return {"final_response": "NOW", "messages": [], "completed": True}

    async def start(name):
        gateway = await Gateway.start(monkeypatch, name, [])
        del gateway.runner.__dict__["_handle_message_with_agent"]  # the real turn binds the real session context
        monkeypatch.setattr(gateway.runner, "_run_agent", agent)
        return gateway
    executing = [True]
    old = await start("old")
    for command, user, count in (("/plan", "U1", 2), ("/hermes", "U2", 4)):
        await old.command(command, "a launch", user)
        await async_wait_until(lambda: len(left) == count, what="the turn to run")
        await old.wire.settle()
    await old.done()
    assert ("public", "NOW") in old.wire.out and ("url", "plan", "NOW") in old.wire.out

    executing[0] = False
    new = await start("new")
    await recover_profile_native_sessions(new.runner, new.authority)
    where = []
    for event in left:
        new.client.chat_postMessage.reset_mock()
        new.client.files_upload_v2.reset_mock()
        assert await new.runner._inject_watch_notification("a result", event)
        await async_wait_until(lambda: new.client.files_upload_v2.await_count, what="the result to be sent")
        where.append(({call.kwargs["channel"] for call in new.client.chat_postMessage.await_args_list},
                      {call.kwargs["channel"] for call in new.client.files_upload_v2.await_args_list}))
    new.client.chat_postMessage.reset_mock()
    for event in (left[0], left[2]):  # the watcher's own notice, without a turn
        await new.runner._send_watcher_message("slack", "C1", None, "make finished", event)
    await new.done()
    assert where == [({"D_U1"}, {"D_U1"})] * 2 + [({"C1"}, {"C1"})] * 2
    assert [call.kwargs["channel"] for call in new.client.chat_postMessage.await_args_list] == ["D_U1", "C1"]
