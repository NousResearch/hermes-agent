"""Every reply of a native slash invocation in a channel reaches only its invoker (Slack reply owner).

Overlapping, queued, replayed and slow slashes each keep their own private lane, and no reply of
the invocation (acknowledgement, retry, plain-text fallback, chunk) is posted to the channel.
"""

import asyncio
import contextvars
import functools
import time
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent
from tests.gateway.test_slack import SlackAdapter, _slack_mod


@pytest.fixture()
def adapter():
    """Same adapter as ``tests/gateway/test_slack.py``, with the real dispatch."""
    a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._team_clients = {"T1": a._app.client}  # connect() registers every workspace's client
    a._app.client.users_info = AsyncMock(return_value={"user": {
        "is_bot": False, "profile": {"display_name": "Test User"}, "real_name": "Test User"}})
    a._bot_user_id = "U_BOT"
    a._running = True
    return a


@pytest.fixture(autouse=True)
def _redirect_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache")
    monkeypatch.setattr("gateway.platforms.base.VIDEO_CACHE_DIR", tmp_path / "video_cache")


class _SlashWire:
    """Slack's HTTP faked under the real slash ingress, base dispatch/drain/retry and send():
    ``out`` records the lane each output took: ``url`` (the invocation's response_url, by command
    name), ``ephemeral`` (chat.postEphemeral) or ``public`` (chat.postMessage)."""

    def __init__(self, adapter, monkeypatch, *, url_fails=(), ephemeral_errors=()):
        self.adapter, self.out, self.replaced, self.url_posts = adapter, [], [], 0
        self.url_fails, self.ephemeral_errors = url_fails, list(ephemeral_errors)
        wire = self

        class _Resp:
            def __init__(self, status):
                self.status = status

            async def __aenter__(self):
                await asyncio.sleep(0)  # the round trip: an overlapping send of the invocation runs meanwhile
                return self

            async def __aexit__(self, *exc):
                return False

            async def text(self):
                return "failed"

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def post(self, url, json, timeout):
                wire.url_posts += 1
                if wire.url_fails == "all" or wire.url_posts in wire.url_fails:
                    return _Resp(500)
                wire.out.append(("url", url.rsplit("/", 1)[-1], json["text"]))
                wire.replaced.append(json["replace_original"])
                return _Resp(200)

        monkeypatch.setattr(_slack_mod.aiohttp, "ClientSession", lambda **_kw: _Session())

        async def post_ephemeral(channel, user, text):
            error = wire.ephemeral_errors.pop(0) if wire.ephemeral_errors else None
            if isinstance(error, Exception):
                raise error
            if error:
                return {"ok": False, "error": error}
            wire.out.append(("ephemeral", user, text))
            return {"ok": True}

        def public(**kwargs):
            wire.out.append(("public", kwargs["text"]))
            return {"ok": True, "ts": "1.2"}

        client = adapter._app.client
        client.chat_postEphemeral = AsyncMock(side_effect=post_ephemeral)
        client.chat_postMessage = AsyncMock(side_effect=public)

    async def slash(self, command, user="U1", channel="C1"):
        await self.adapter._handle_slash_command({
            "command": command, "text": "", "user_id": user, "channel_id": channel,
            "team_id": "T1", "response_url": f"https://hooks.slack.test/{command[1:]}"})

    def message(self, user, text):
        return MessageEvent(text=text, raw_message={"type": "message"}, source=self.adapter.build_source(
            chat_id="C1", chat_type="group", user_id=user, scope_id="T1"))

    async def settle(self):
        while pending := [t for t in self.adapter._background_tasks if not t.done()]:
            await asyncio.gather(*pending)


async def _shared_session_drain(adapter, monkeypatch):
    """A real session authority (SQLite ledger, drain) over one shared Slack channel session: the
    turn the drain executes is stood in for (sends ``working on X``, waits for ``gates[X]``, raises
    for a text in ``failing``, answers ``answer X``). ``find(text)`` is that input's ledger row."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress import executing_admission

    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1,U2")
    wire = _SlashWire(adapter, monkeypatch)
    config = GatewayConfig()
    config.group_sessions_per_user = adapter.config.extra["group_sessions_per_user"] = False
    runner = GatewayRunner(config)
    runner.adapters = {Platform.SLACK: adapter}
    handle, gates, failing = runner._handle_message, {"A": asyncio.Event(), "B": asyncio.Event()}, set()

    async def turn(event):
        if not executing_admission.get():
            return await handle(event)
        await adapter.send("C1", f"working on {event.text}", metadata={"slack_team_id": "T1"})
        await gates[event.text].wait()
        if event.text in failing:
            raise RuntimeError("turn failed")
        return f"answer {event.text}"
    runner._handle_message = turn
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="drain")
    runner._wire_adapter_handlers(adapter)

    def find(text):
        return next((row for sid in authority.sessions for row in authority.persistence.admissions.list(
            session_id=sid, pending_only=False) if row.payload.get("text") == text), None)
    return authority, wire, find, gates, failing


async def _wait(predicate, what):
    from tests.waiting import async_wait_until
    await async_wait_until(predicate, what=what)


async def _wait_status(find, text, status):
    await _wait(lambda: getattr(find(text), "status", None) == status, f"{text} {status}")


def _close(authority, gates):
    from persistence_assembly import close_stores_under
    for gate in gates.values():
        gate.set()
    close_stores_under(authority.persistence.scope.profile_dir)


class TestSlashInvocationPrivateReply:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", [
        "overlap", "queued-slash", "queued-other-user", "replayed", "slow", "other-channel"])
    async def test_each_slash_invocation_owns_its_private_reply(self, adapter, monkeypatch, row):
        """Through the real dispatch (an inline bypass command, the base queue's drain task, the
        runner replaying an event it held), a reply reaches only the private lane of the
        invocation it answers: never public, never another invocation's response_url, however
        long the turn takes. A send to another channel or workspace is not the slash reply."""
        wire = _SlashWire(adapter, monkeypatch)
        adapter.config.extra["group_sessions_per_user"] = row != "queued-other-user"
        gate, held = asyncio.Event(), []

        async def runner(event):
            command = event.text.split()[0]
            if command == "/slow":
                await gate.wait()
                if row == "other-channel":
                    await adapter.send("C2", "elsewhere", metadata={"slack_team_id": "T1"})
                    await adapter.send("C1", "other workspace", metadata={"slack_team_id": "T2"})
                return None if row == "queued-other-user" else "reply /slow"
            if row == "replayed" and not held:
                held.append(event)  # the startup-restore gate keeps it for later
                return None
            return f"reply {command}"

        adapter._message_handler = runner
        if row == "replayed":
            await wire.slash("/later")
            await wire.settle()
            await asyncio.create_task(
                adapter.handle_message(held[0]), context=contextvars.Context())
        else:
            await wire.slash("/slow")
            mid_turn = {
                "overlap": lambda: wire.slash("/status"),  # registered: dispatched inline mid-turn
                "queued-slash": lambda: wire.slash("/zz"),  # unregistered: queued behind /slow
                "queued-other-user": lambda: adapter.handle_message(wire.message("U2", "hello")),
            }.get(row)
            if mid_turn:
                await mid_turn()
            if row == "slow":  # the answer comes ten minutes after the command
                real = time.monotonic
                monkeypatch.setattr(_slack_mod.time, "monotonic", lambda: real() + 600.0)
            gate.set()
        await wire.settle()

        assert wire.out == {
            "overlap": [("url", "status", "reply /status"), ("url", "slow", "reply /slow")],
            "queued-slash": [("url", "slow", "reply /slow"), ("url", "zz", "reply /zz")],
            "queued-other-user": [("public", "reply hello")],
            "replayed": [("url", "later", "reply /later")],
            "slow": [("url", "slow", "reply /slow")],
            "other-channel": [("public", "elsewhere"), ("public", "other workspace"),
                              ("url", "slow", "reply /slow")],
        }[row]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", [
        "ack-then-final", "retry", "plain-fallback", "chunk-2-fails", "chunk-3-fails",
        "partial-then-retry", "dm-control", "dm-partial-then-retry", "overlapping-acks", "ack-then-long",
        "overlap-at-cap"])
    async def test_every_reply_of_a_slash_invocation_stays_private(self, adapter, monkeypatch, row):
        """Every reply of one native slash invocation in a channel stays private, through the
        real delivery path: an acknowledgement before the final, a retry or plain-text fallback
        after a failed private send, and a response_url that fails mid-reply (no chunk twice).
        In a DM (already private) only the first reply replaces the ack and the rest stays in
        the conversation history, also the retry of a reply the private lane delivered in part."""
        import gateway.platforms.base as _base

        wire = _SlashWire(
            adapter, monkeypatch,
            url_fails={"retry": "all", "plain-fallback": "all", "chunk-2-fails": {2},
                       "chunk-3-fails": {3}, "partial-then-retry": {2}, "dm-partial-then-retry": {2}}.get(row, ()),
            ephemeral_errors={"retry": [ConnectionError("network unreachable")],
                              "partial-then-retry": [ConnectionError("network unreachable")],
                              "dm-partial-then-retry": [ConnectionError("network unreachable")],
                              "plain-fallback": ["channel_not_found"] * 9}.get(row, ()))
        monkeypatch.setattr(adapter, "_send_with_retry", functools.partial(
            SlackAdapter._send_with_retry, adapter, base_delay=0))
        monkeypatch.setattr(_base.random, "uniform", lambda lo, _hi: lo)
        split = row.startswith(("chunk", "partial", "dm-partial", "ack-then-long", "overlap-at-cap"))
        if split:
            monkeypatch.setattr(adapter, "_format_chunks", lambda content: content.split("|"))
        channel = "D1" if row.startswith("dm-") else "C1"

        async def runner(event):
            if row in ("ack-then-final", "dm-control", "ack-then-long"):
                await adapter.send(channel, "ack", metadata={"slack_team_id": "T1"})
            if row == "overlapping-acks":  # e.g. a progress line and an interim message at once
                await asyncio.gather(*(adapter.send(channel, text, metadata={"slack_team_id": "T1"})
                                       for text in ("ack", "progress")))
            if row == "overlap-at-cap":  # three POSTs spent, then two 2-chunk sends at once
                for text in ("a1", "a2", "a3"):
                    await adapter.send(channel, text, metadata={"slack_team_id": "T1"})
                await asyncio.gather(*(adapter.send(channel, text, metadata={"slack_team_id": "T1"})
                                       for text in ("P|Q", "R|S")))
                return "final"
            if row == "ack-then-long":
                return "A|B|C|D|E|F"
            return "A|B|C" if split else "final"

        adapter._message_handler = runner
        await wire.slash("/cmd", channel=channel)
        await wire.settle()

        url = [("url", "cmd", text) for text in ("A", "B", "C")]
        assert wire.out == {
            "ack-then-final": [("url", "cmd", "ack"), ("url", "cmd", "final")],
            "retry": [("ephemeral", "U1", "final")],
            "plain-fallback": [],
            "chunk-2-fails": url[:1] + [("ephemeral", "U1", "B"), ("ephemeral", "U1", "C")],
            "chunk-3-fails": url[:2] + [("ephemeral", "U1", "C")],
            "partial-then-retry": url[:1],  # the retry must not resend what the user has seen
            "dm-control": [("url", "cmd", "ack"), ("public", "final")],
            "dm-partial-then-retry": url[:1] + [("public", "A|B|C")],  # the retry lands in history
            "overlapping-acks": [("url", "cmd", "ack"), ("url", "cmd", "progress"), ("url", "cmd", "final")],
            # The ack spent one of the response_url's five POSTs: the answer gets the other four.
            "ack-then-long": [("url", "cmd", "ack")] + url + [("url", "cmd", "D" + _slack_mod.t(
                "platform.slack.slash.reply_truncated", count="2"))],
            # Two POSTs left for two overlapping 2-chunk sends: never a sixth POST.
            "overlap-at-cap": [("url", "cmd", text) for text in ("a1", "a2", "a3", "P")] + [
                ("url", "cmd", "R" + _slack_mod.t("platform.slack.slash.reply_truncated", count="1")),
                ("ephemeral", "U1", "Q"), ("ephemeral", "U1", "final")],
        }[row]
        assert wire.replaced[:1] == ([True] if wire.replaced else [])
        assert not any(wire.replaced[1:])


class TestSlashOwnerScope:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["message", "derived-turn"])
    async def test_in_band_follow_up_reply_goes_to_its_own_sender(self, adapter, monkeypatch, row):
        """A follow-up the runner drains in-band answers its own sender: its terminal reply, which
        the adapter sends after the opening slash's handler returns, is not posted to the opening
        slash's private lane once that slash's own answer was delivered. Also for a turn with no
        message id and no slash invocation of its own: it is answered as a normal message."""
        from gateway.run import _dequeue_pending_event
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "reply to U2", "messages": []})
        runner._intake_adapter_for = lambda source: adapter  # standalone: one adapter per platform
        adapter.config.extra["group_sessions_per_user"] = False
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False

        async def dispatch(opening):
            turn_ctx.source = opening.source
            parked = wire.message("U2", "follow-up")
            if row == "message":
                parked.message_id = "200.002"
            else:
                parked.raw_message = None
            adapter._pending_messages[turn_ctx.session_key] = parked
            pending = _dequeue_pending_event(adapter, turn_ctx.session_key)  # the runner's drain

            async def first_reply(*_args):
                await adapter.send("C1", "reply to U1", metadata={"slack_team_id": "T1"})
            runner._run_agent_deliver_first_response = first_reply
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, pending.text, pending, "reply to U1", {"messages": []}, None)
            return merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        assert wire.out == [("url", "plan", "reply to U1"), ("public", "reply to U2")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["refused", "refused-after-unsent-reply", "transcript"])
    async def test_in_band_follow_up_preparation_notices_go_to_its_own_sender(self, adapter, monkeypatch, row):
        """What preparing an in-band follow-up's text sends (a refused @ reference, an echoed
        transcript) reaches the follow-up's sender, not the opening slash's private lane. A follow-up
        refused there ends the chain: an opening reply that was not delivered yet is still sent on
        the opener's own lane, never in the channel."""
        from gateway.run import _dequeue_pending_event
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "reply to U2", "messages": []})
        runner._intake_adapter_for = lambda source: adapter  # standalone: one adapter per platform
        adapter.config.extra["group_sessions_per_user"] = False
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False

        async def prepare(*, event, source, history, session_key):
            await adapter.send(source.chat_id, "refused @ reference" if row != "transcript" else "transcript")
            return "the follow-up" if row == "transcript" else None
        runner._prepare_profile_scoped_inbound_message_text = prepare

        async def dispatch(opening):
            turn_ctx.source = opening.source
            parked = wire.message("U2", "follow-up @file:x")
            parked.message_id = "200.002"
            adapter._pending_messages[turn_ctx.session_key] = parked
            pending = _dequeue_pending_event(adapter, turn_ctx.session_key)  # the runner's drain
            first = {"final_response": "reply to U1", "messages": []}

            async def first_reply(*_args):
                if row != "refused-after-unsent-reply":
                    await adapter.send("C1", "reply to U1", metadata={"slack_team_id": "T1"})
                    first["already_sent"] = True
            runner._run_agent_deliver_first_response = first_reply
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, pending.text, pending, "reply to U1", first, None)
            return None if merged.get("already_sent") else merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        assert wire.out == {
            "refused": [("url", "plan", "reply to U1"), ("public", "refused @ reference")],
            "refused-after-unsent-reply": [("public", "refused @ reference"), ("url", "plan", "reply to U1")],
            "transcript": [("url", "plan", "reply to U1"), ("public", "transcript"), ("public", "reply to U2")],
        }[row]

    @pytest.mark.asyncio
    async def test_in_band_command_turn_keeps_its_own_reply_owner(self, adapter, monkeypatch):
        """A /steer that becomes its own turn (no agent to steer yet) and is drained in-band by
        the opening slash's task answers in its own private lane, not the opener's: the turn the
        command produced carries the /steer invocation's own command dict, but no message id."""
        from gateway.config import Platform
        from gateway.run import _dequeue_pending_event
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "reply to U2", "messages": []})
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = lambda source: adapter  # standalone: one adapter per platform
        runner._delivery_adapter_for.return_value = adapter
        runner._peek_session_state = lambda _key: None  # between turns: the steer is queued
        adapter.config.extra["group_sessions_per_user"] = False
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False
        opened, steered = asyncio.Event(), asyncio.Event()

        async def dispatch(event):
            if event.get_command() == "steer":
                try:
                    return await runner._busy_steer_command(event, turn_ctx.session_key, event.source)
                finally:
                    steered.set()
            turn_ctx.source = event.source
            opened.set()
            await steered.wait()
            pending = _dequeue_pending_event(adapter, turn_ctx.session_key)  # the runner's drain

            async def first_reply(*_args):
                await adapter.send("C1", "reply to U1", metadata={"slack_team_id": "T1"})
            runner._run_agent_deliver_first_response = first_reply
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, pending.text, pending, "reply to U1", {"messages": []}, None)
            return merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await opened.wait()
        await adapter._handle_slash_command({
            "command": "/steer", "text": "note", "user_id": "U2", "channel_id": "C1",
            "team_id": "T1", "response_url": "https://hooks.slack.test/steer"})
        await wire.settle()
        assert [lane[:2] for lane in wire.out] == [("url", "steer"), ("url", "plan"), ("url", "steer")]
        assert wire.out[1:] == [("url", "plan", "reply to U1"), ("url", "steer", "reply to U2")]

    @pytest.mark.asyncio
    async def test_goal_continuation_after_a_slash_turn_answers_in_the_channel(self, adapter, monkeypatch):
        """A goal continuation the runner queues on a slash turn's source is not a turn of that
        invocation: drained and answered in a later task, its reply goes to the channel."""
        from gateway.config import Platform
        from gateway.run import _dequeue_pending_event
        from tests.gateway.restart_test_helpers import make_restart_runner

        wire = _SlashWire(adapter, monkeypatch)
        runner, _ = make_restart_runner(adapter)
        runner.adapters = {Platform.SLACK: adapter}
        drained = []

        async def dispatch(event):
            key = adapter._event_session_key(event)
            goal = runner._synthetic_prompt_event(event.source, "[Continuing toward your standing goal]")
            assert goal.source is event.source
            runner._enqueue_fifo(key, goal, adapter)
            drained.append(_dequeue_pending_event(adapter, key))

        async def deliver():
            await adapter.on_processing_start(drained[0])
            await adapter.send("C1", "goal reply", metadata={"slack_team_id": "T1"})

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        await asyncio.create_task(deliver(), context=contextvars.Context())
        assert wire.out == [("public", "goal reply")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["two-members", "same-user", "plain-message", "cancelled"])
    async def test_each_row_the_session_drain_runs_uses_its_own_lane(self, adapter, monkeypatch, row):
        """The session authority's one drain runs every queued row of a shared session: each queued
        command's in-turn text goes to its own invocation's private lane, a queued plain message's
        to the channel. The per-row invocation data is dropped once the row ran or was cancelled."""
        from gateway.config import GatewayConfig, Platform
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session_contract import SessionActor, SessionRef
        from gateway.session_ingress import executing_admission
        from persistence_assembly import close_stores_under
        from tests.waiting import async_wait_until

        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1,U2")
        wire = _SlashWire(adapter, monkeypatch)
        config = GatewayConfig()
        config.group_sessions_per_user = adapter.config.extra["group_sessions_per_user"] = False
        runner = GatewayRunner(config)
        runner.adapters = {Platform.SLACK: adapter}
        handle, gates = runner._handle_message, {"A": asyncio.Event(), "B": asyncio.Event()}

        async def turn(event):  # only the turn the drain executes is stood in for
            if not executing_admission.get():
                return await handle(event)
            await adapter.send("C1", f"working on {event.text}", metadata={"slack_team_id": "T1"})
            await gates[event.text].wait()
            return f"answer {event.text}"
        runner._handle_message = turn
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="drain")
        runner._wire_adapter_handlers(adapter)

        def admission(text):
            return next(((sid, r) for sid in authority.sessions for r in authority.persistence.admissions.list(
                session_id=sid, pending_only=False) if r.payload.get("text") == text), (None, None))

        def status(text):
            return getattr(admission(text)[1], "status", None)
        second = {"two-members": lambda: wire.slash("/queue B", user="U2"),
                  "same-user": lambda: wire.slash("/queue B", user="U1"),
                  "plain-message": lambda: adapter.handle_message(replace(wire.message("U2", "B"), message_id="9.1")),
                  "cancelled": lambda: wire.slash("/queue B", user="U2")}[row]
        try:
            await wire.slash("/queue A", user="U1")
            await async_wait_until(lambda: status("A") == "started", what="A runs")
            queued = asyncio.create_task(second())  # Slack runs each slash in its own task
            await async_wait_until(lambda: status("B") == "queued", what="B waits behind A")
            if row != "cancelled":  # the row is visible before its write publishes its lane data
                await async_wait_until(lambda: admission("B")[1].admission_id in authority.admission_raw,
                                       what="B's lane data recorded")
            if row == "cancelled":
                sid, b = admission("B")
                actor = SessionActor("U2", "default", frozenset({"session:submit", "session:control"}), "slack")
                await authority.cancel_queued(actor, SessionRef("default", sid), b.admission_id)
                assert authority.admission_raw == {}
            gates["A"].set()
            if row != "cancelled":
                await async_wait_until(lambda: status("B") == "started", what="the same drain runs B")
            gates["B"].set()
            await queued
            await wire.settle()
            await async_wait_until(lambda: status("A") == status("B") == "terminal", what="both rows end")
        finally:
            for gate in gates.values():
                gate.set()
            close_stores_under(authority.persistence.scope.profile_dir)
        expected = {"two-members": [("url", "queue B", "working on B")], "same-user": [("url", "queue B", "working on B")],
                    "plain-message": [("public", "working on B")], "cancelled": []}[row]
        assert [lane for lane in wire.out if lane[-1].startswith("working on")] == [
            ("url", "queue A", "working on A"), *expected]
        assert authority.admission_raw == {}

    @pytest.mark.asyncio
    async def test_a_row_the_drain_delivers_runs_its_post_delivery_text_in_its_own_lane(self, adapter, monkeypatch):
        """A row with no live waiter (one whose waiter a pause released, or recovered) is answered by
        the drain, which also runs its post-delivery callbacks, such as a deferred /goal status
        notice. That notice is the row's own text: never the private lane of the slash whose
        admission started the drain."""
        from gateway.config import GatewayConfig, Platform
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session_ingress import executing_admission
        from persistence_assembly import close_stores_under
        from tests.waiting import async_wait_until

        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1,U2")
        wire = _SlashWire(adapter, monkeypatch)
        config = GatewayConfig()
        config.group_sessions_per_user = adapter.config.extra["group_sessions_per_user"] = False
        runner = GatewayRunner(config)
        runner.adapters = {Platform.SLACK: adapter}
        handle, gates = runner._handle_message, {"A": asyncio.Event(), "R": asyncio.Event()}

        async def turn(event):  # only the turn the drain executes is stood in for
            if not executing_admission.get():
                return await handle(event)
            if event.text == "R":
                async def notice():
                    await adapter.send("C1", "goal notice R", metadata={"slack_team_id": "T1"})
                adapter.register_post_delivery_callback(runner._session_key_for_source(event.source), notice)
            await gates[event.text].wait()
            return f"answer {event.text}"
        runner._handle_message = turn
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="post-delivery")
        runner._wire_adapter_handlers(adapter)

        def status(text):
            return next((r.status for sid in authority.sessions for r in authority.persistence.admissions.list(
                session_id=sid, pending_only=False) if r.payload.get("text") == text), None)
        try:
            await wire.slash("/queue A", user="U1")
            await async_wait_until(lambda: status("A") == "started", what="the drain runs A")
            row = replace(wire.message("U2", "R"), message_id="9.2")
            # Committed with no native waiter, from a context that binds nothing.
            await asyncio.create_task(authority.admit_native(row), context=contextvars.Context())
            await async_wait_until(lambda: status("R") == "queued", what="R waits behind A")
            gates["A"].set()
            gates["R"].set()
            await async_wait_until(lambda: status("R") == "terminal", what="the drain settles R")
            await wire.settle()
            await async_wait_until(lambda: any(lane[-1] == "goal notice R" for lane in wire.out),
                                   what="R's notice is sent")
        finally:
            for gate in gates.values():
                gate.set()
            close_stores_under(authority.persistence.scope.profile_dir)
        assert [lane for lane in wire.out if lane[-1].endswith(" R")] == [
            ("public", "answer R"), ("public", "goal notice R")]

    @pytest.mark.asyncio
    async def test_a_row_run_before_its_admitter_resumes_answers_its_own_invocation(self, adapter, monkeypatch):
        """A running drain may claim a queued command's row as soon as it is committed, before the
        admitting task resumes (here held right after the real SQLite commit). The row's in-turn text
        and its final reply, sent by the drain with no live waiter, both reach its own invocation,
        and nothing of it is kept once it is terminal."""
        import threading
        authority, wire, find, gates, _failing = await _shared_session_drain(adapter, monkeypatch)
        committed, release_write = threading.Event(), threading.Event()
        write = authority._admit_native_write

        def pause_after_commit(**kwargs):
            row = write(**kwargs)
            if row["payload"]["text"] == "B":
                committed.set()
                assert release_write.wait(10)
            return row
        monkeypatch.setattr(authority, "_admit_native_write", pause_after_commit)
        gates["B"].set()
        try:
            await wire.slash("/queue A", user="U1")
            await _wait_status(find, "A", "started")
            second = asyncio.create_task(wire.slash("/queue B", user="U2"))
            await _wait(committed.is_set, "B committed, its admitter not resumed")
            gates["A"].set()
            await _wait(lambda: any(lane[-1] == "answer B" for lane in wire.out), "B settled and delivered")
            release_write.set()
            await second
            await wire.settle()
            assert find("B").status == "terminal"
        finally:
            release_write.set()
            _close(authority, gates)
        assert [lane for lane in wire.out if lane[-1] in ("working on B", "answer B")] == [
            ("url", "queue B", "working on B"), ("url", "queue B", "answer B")]
        assert authority.admission_raw == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["run", "cancelled"])
    async def test_a_row_ended_before_its_entry_is_recorded_keeps_none(self, adapter, monkeypatch, path):
        """The write is held between the real SQLite commit of B's row and the recording of its
        invocation data; meanwhile the drain runs B to the end (its text and answer go to its own
        sender, never the channel or another invocation's lane), or B is cancelled while queued. The late
        recording is dropped: nothing of B is kept, and no id is left behind for it."""
        import threading
        from gateway.session_contract import SessionActor, SessionRef
        authority, wire, find, gates, _failing = await _shared_session_drain(adapter, monkeypatch)
        store = type(authority.persistence.admissions)
        admit, committed, release = store.admit, threading.Event(), threading.Event()

        def pause_after_commit(self, **kwargs):
            row, created = admit(self, **kwargs)
            if row.payload.get("text") == "B":
                committed.set()
                assert release.wait(10)
            return row, created
        monkeypatch.setattr(store, "admit", pause_after_commit)
        gates["B"].set()
        second = None
        try:
            await wire.slash("/queue A", user="U1")
            await _wait_status(find, "A", "started")
            second = asyncio.create_task(wire.slash("/queue B", user="U2"))
            await _wait(committed.is_set, "B committed, its entry not recorded")
            if path == "cancelled":
                actor = SessionActor("U2", "default", frozenset({"session:submit", "session:control"}), "slack")
                b = find("B")
                assert b is not None
                await authority.cancel_queued(actor, SessionRef("default", b.target_session_id), b.admission_id)
            gates["A"].set()
            await _wait_status(find, "B", "terminal")
            if path == "run":
                await _wait(lambda: any(lane[-1] == "answer B" for lane in wire.out), "B delivered")
            release.set()
            await second
            await wire.settle()
        finally:
            release.set()
            if second is not None and not second.done():
                await asyncio.gather(second, return_exceptions=True)
            _close(authority, gates)
        assert [lane for lane in wire.out if lane[-1] in ("working on B", "answer B")] == {
            "run": [("ephemeral", "U2", "working on B"), ("ephemeral", "U2", "answer B")], "cancelled": []}[path]
        assert authority.admission_raw == {}
        assert (authority._raw_publishing, authority._raw_taken) == (0, set())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", ["fails-before-run", "cancelled-before-run", "turn-fails", "retired"])
    async def test_no_row_data_is_kept_once_the_row_leaves_this_owner(self, adapter, monkeypatch, path):
        """A queued command's invocation data is dropped on every way its row ends here: a claim that
        fails or is cancelled before the turn starts, a failing turn, and the profile retiring with
        the row still queued for the next owner (which never had it). Running and cancelling a
        queued row are covered by ``test_each_row_the_session_drain_runs_uses_its_own_lane``."""
        import gateway.session_finite as finite
        from gateway.run_runtime import _retire_profile_authority
        authority, wire, find, gates, failing = await _shared_session_drain(adapter, monkeypatch)
        execute = finite.execute_finite_admission

        async def before_run(authority_, ref, row):
            if row["payload"]["text"] == "B":
                if path == "fails-before-run":
                    raise RuntimeError("claim follow-up failed")
                if path == "cancelled-before-run":
                    raise asyncio.CancelledError
                gates["B"].set()
            return await execute(authority_, ref, row)
        monkeypatch.setattr(finite, "execute_finite_admission", before_run)
        if path == "turn-fails":
            failing.add("B")

        try:
            await wire.slash("/queue A", user="U1")
            await _wait_status(find, "A", "started")
            queued = asyncio.create_task(wire.slash("/queue B", user="U2"))
            await _wait_status(find, "B", "queued")
            # The row is visible before its write publishes its lane data.
            await _wait(lambda: list(authority.admission_raw) == [find("B").admission_id], "B's lane data recorded")
            if path == "retired":
                retire = asyncio.create_task(_retire_profile_authority(authority, timeout=10))
                await _wait(lambda: authority.retiring, "retiring")
                gates["A"].set()
                assert await retire
                queued.cancel()
                assert find("B").status == "queued"  # kept for the successor
            else:
                gates["A"].set()
                if path == "cancelled-before-run":  # the drain ended with B unsettled: its waiter stays parked
                    await _wait(lambda: authority.admission_raw == {}, "the row's data dropped")
                    queued.cancel()
                else:
                    await queued
            await _wait(lambda: authority.admission_raw == {}, "the row's data dropped")
        finally:
            _close(authority, gates)
        assert authority.admission_raw == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["folded", "opener", "other_sender"])
    async def test_turn_reusing_the_openers_source_is_not_its_reply(self, adapter, monkeypatch, row):
        """A turn the runner builds on the opener's source is not a turn of the slash invocation:
        only a turn carrying the invocation's command dict is. Carry-over text (after another
        member's input folded in, or the opener's own) and another sender's turn answer in the
        channel, as without a slash, even though the adapter's dequeue and the processing hook
        both run."""
        from gateway.config import Platform
        from gateway.run import _dequeue_pending_event
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "carry-over reply", "messages": []})
        runner.adapters = {Platform.SLACK: adapter}
        runner._delivery_adapter_for.return_value = adapter
        adapter.config.extra["group_sessions_per_user"] = False
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False

        async def dispatch(opening):
            turn_ctx.source = opening.source
            runner._session_state(turn_ctx.session_key).turn.event = opening
            if row == "other_sender":
                adapter._pending_messages[turn_ctx.session_key] = MessageEvent(
                    text="other text", source=opening.source, user_id="U2")
            else:
                later = wire.message("U2", "folded text")
                if row == "folded":
                    runner._fold_into_running_turn(None, turn_ctx.session_key, later)
                assert runner._defer_past_exhaustion_reset(  # builds the carry-over on the opener's source
                    {"pending_steer": "leftover text"}, adapter, opening.source, turn_ctx.session_key, later)
            pending = _dequeue_pending_event(adapter, turn_ctx.session_key)
            assert pending.source is opening.source
            assert pending.sender_id() == {"folded": "", "opener": "U1", "other_sender": "U2"}[row]
            assert runner._intake_adapter_for(pending.source) is adapter

            async def first_reply(*_args):
                await adapter.send("C1", "reply to U1", metadata={"slack_team_id": "T1"})
            runner._run_agent_deliver_first_response = first_reply
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, pending.text, pending, "reply to U1", {"messages": []}, None)
            return merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        assert wire.out == [("url", "plan", "reply to U1"), ("public", "carry-over reply")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["leftover-steer", "interrupt-text"])
    async def test_follow_up_with_no_event_of_its_own_answers_in_the_channel(self, adapter, monkeypatch, row):
        """Text the runner drains with no event of its own (a late /steer, interrupt text) is not a
        turn of the slash invocation: its reply posts in the channel, as without a slash, while the
        invocation's own acknowledgement stays private."""
        from gateway.config import Platform
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "follow-up reply", "messages": []})
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter

        async def dispatch(opening):
            turn_ctx.source, turn_ctx.channel_prompt = opening.source, None
            turn_ctx.session_key = adapter._event_session_key(opening)
            runner._session_state(turn_ctx.session_key).turn.event = opening
            await adapter.send("C1", "opening ack", metadata={"slack_team_id": "T1"})
            first = {"interrupted": True, "messages": [], **(
                {"pending_steer": "late text"} if row == "leftover-steer" else {"interrupt_message": "late text"})}
            event, text = await runner._run_agent_drain_pending(first, adapter, opening.source, turn_ctx.session_key)
            assert event is None and text == "late text"
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, text, event, "", first, None)
            return merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        assert wire.out == [("url", "plan", "opening ack"), ("public", "follow-up reply")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["goal-overflow", "text-overflow"])
    async def test_follow_up_promoted_from_the_queue_overflow_answers_in_the_channel(
            self, adapter, monkeypatch, row):
        """A follow-up without a message id the runner takes straight from its queue overflow
        (the adapter's slot is empty) is not a turn of the slash invocation either: a goal
        continuation or queued text replies in the channel, as without a slash."""
        from gateway.config import Platform
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(
            {"final_response": "follow-up reply", "messages": []})
        runner.adapters = {Platform.SLACK: adapter}
        runner._delivery_adapter_for.return_value = adapter
        runner._is_goal_continuation_event.side_effect = runner_type._is_goal_continuation_event
        runner._goal_still_active_for_session = lambda _session, _round=None: True
        goal_text = "[Continuing toward your standing goal]\nGoal: next"
        text = goal_text if row == "goal-overflow" else "queued text"

        async def dispatch(opening):
            turn_ctx.source, turn_ctx.channel_prompt = opening.source, None
            turn_ctx.session_key = adapter._event_session_key(opening)
            state = runner._session_state(turn_ctx.session_key)
            state.turn.event = opening
            await adapter.send("C1", "opening ack", metadata={"slack_team_id": "T1"})
            if row == "goal-overflow":
                state.conversation.queued_events.append(runner._synthetic_prompt_event(opening.source, text))
            else:
                queued = MessageEvent(text=text, source=opening.source)
                prior_wake = runner._synthetic_prompt_event(
                    opening.source, "[Continuing toward your standing goal]\nGoal: prior")
                prior_wake._goal_round = "prior-round"
                runner._enqueue_fifo(turn_ctx.session_key, prior_wake, adapter)
                runner._enqueue_fifo(turn_ctx.session_key, queued, adapter)
                # Cleanup for a DIFFERENT round removes nothing: deletion needs the exact round
                # the command committed against, not merely a continuation-shaped entry.
                assert runner._clear_goal_pending_continuations(
                    turn_ctx.session_key, adapter, "other-round") == 0
                assert state.conversation.queued_events == [queued]
                assert adapter._pending_messages[turn_ctx.session_key] is prior_wake
                # Without a round nothing is authorized either: cleanup is not a route-wide
                # capability a command may invoke without naming its target.
                assert runner._clear_goal_pending_continuations(
                    turn_ctx.session_key, adapter, None) == 0
                assert state.conversation.queued_events == [queued]
                assert adapter._pending_messages[turn_ctx.session_key] is prior_wake
                # The committed round's own wake is removed, and the real queue item survives.
                assert runner._clear_goal_pending_continuations(
                    turn_ctx.session_key, adapter, "prior-round") == 1
                assert state.conversation.queued_events == [queued]
            assert turn_ctx.session_key not in adapter._pending_messages
            first = {"interrupted": True, "messages": []}
            event, pending = await runner._run_agent_drain_pending(
                first, adapter, opening.source, turn_ctx.session_key)
            assert event is not None and pending == text
            merged = await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, pending, event, "", first, None)
            return merged["final_response"]

        adapter._message_handler = dispatch
        await wire.slash("/plan")
        await wire.settle()
        assert wire.out == [("url", "plan", "opening ack"), ("public", "follow-up reply")]

    @pytest.mark.asyncio
    async def test_stop_leaves_the_parked_wake_it_inspects_as_it_was(self, adapter):
        """/stop only inspects a parked internal wake and leaves it for the post-command drain:
        the event stays exactly as it was parked, with no reply owner or raw message added."""
        from gateway.config import GatewayConfig, Platform
        from gateway.platforms.event import MessageType
        from gateway.run import _INTERRUPT_REASON_STOP, GatewayRunner

        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig()
        runner.adapters = {Platform.SLACK: adapter}
        source = adapter.build_source(chat_id="C1", chat_type="group", user_id="U1", scope_id="T1")
        wake = MessageEvent(text="delegation done", message_type=MessageType.TEXT, source=source, internal=True)
        key = adapter._event_session_key(wake)
        adapter._pending_messages[key] = wake
        await runner._interrupt_and_clear_session(
            key, source, interrupt_reason=_INTERRUPT_REASON_STOP, invalidation_reason="stop_command")
        assert adapter._pending_messages[key] is wake
        assert wake.raw_message is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["delayed", "retry"])
    async def test_dm_slash_reply_after_the_first_attempt_stays_in_history(
            self, adapter, monkeypatch, row):
        """In a DM only the first delivery attempt within two minutes replaces the ack: a late
        answer, or the retry after both private paths failed, lands in the DM's history."""
        import gateway.platforms.base as _base

        wire = _SlashWire(adapter, monkeypatch, url_fails="all" if row == "retry" else (),
                          ephemeral_errors=[ConnectionError("network unreachable")] if row == "retry" else ())
        monkeypatch.setattr(adapter, "_send_with_retry", functools.partial(
            SlackAdapter._send_with_retry, adapter, base_delay=0))
        monkeypatch.setattr(_base.random, "uniform", lambda lo, _hi: lo)

        async def runner(event):
            if row == "delayed":
                real = time.monotonic
                monkeypatch.setattr(_slack_mod.time, "monotonic", lambda: real() + 180.0)
            return "final"

        adapter._message_handler = runner
        await wire.slash("/cmd", channel="D1")
        await wire.settle()
        assert wire.out == [("public", "final")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["first-post-fails", "third-post-fails"])
    async def test_failed_response_url_falls_back_to_the_whole_reply(self, adapter, monkeypatch, row):
        """A reply longer than the response_url's post budget is cut there with a notice; when the
        response_url fails, chat.postEphemeral delivers everything the user has not seen, uncut."""
        wire = _SlashWire(adapter, monkeypatch, url_fails="all" if row == "first-post-fails" else {3})
        monkeypatch.setattr(adapter, "_format_chunks", lambda content: content.split("|"))
        adapter._message_handler = AsyncMock(return_value="A|B|C|D|E|F|G")
        await wire.slash("/cmd")
        await wire.settle()
        seen = 0 if row == "first-post-fails" else 2
        assert wire.out == ([("url", "cmd", c) for c in "ABCDEFG"[:seen]]
                            + [("ephemeral", "U1", c) for c in "ABCDEFG"[seen:]])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["owner-workspace", "owner-workspace-missing"])
    async def test_ephemeral_fallback_uses_the_invokers_workspace(self, adapter, monkeypatch, row):
        """chat.postEphemeral goes through the invoking workspace's client, even when the channel
        is also known under another workspace; without that client the reply is dropped, never
        sent through another workspace's client or posted publicly."""
        wire = _SlashWire(adapter, monkeypatch, url_fails="all")
        primary = adapter._app.client
        owner = MagicMock(chat_postEphemeral=AsyncMock(return_value={"ok": True}))
        adapter._team_clients = {"T2": primary} | ({"T1": owner} if row == "owner-workspace" else {})
        adapter._remember_channel_team("C1", "T2")
        adapter._message_handler = AsyncMock(return_value="private reply")
        await wire.slash("/status")
        await wire.settle()
        assert wire.out == []
        primary.chat_postEphemeral.assert_not_awaited()
        if row == "owner-workspace":
            owner.chat_postEphemeral.assert_awaited_once_with(channel="C1", user="U1", text="private reply")


class TestSlashRestartRecovery:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("row", ["channel-slash", "dm-slash", "channel-message"])
    async def test_channel_slash_turn_is_not_recovered_after_a_restart(self, adapter, monkeypatch, row):
        """Restart recovery delivers in the channel, so a turn answering a channel slash invocation
        gets no durable active-turn marker, no shutdown resume mark and no ledgered final. A DM
        slash turn and a normal channel message keep all three."""
        import gateway.delivery_ledger as ledger
        from gateway.config import Platform
        from gateway.platforms.base_delivery_ledger import record_final_obligation
        from tests.gateway.restart_test_helpers import make_restart_runner

        wire, seen = _SlashWire(adapter, monkeypatch), []

        async def runner(event):
            seen.append(event)

        adapter._message_handler = runner
        if row == "channel-message":
            await adapter.handle_message(wire.message("U1", "hello"))
        else:
            await wire.slash("/plan", channel="D1" if row == "dm-slash" else "C1")
        await wire.settle()
        event = seen[0]
        event.text = "a rewritten agent prompt"  # /plan, /learn no longer start with "/" here
        marks = []
        gateway, _ = make_restart_runner(adapter)
        gateway.adapters = {Platform.SLACK: adapter}
        gateway.session_store.mark_turn_active = lambda _sk, **_kw: marks.append("active") or "tok"
        gateway.session_store.mark_resume_pending = lambda _sk, _why: marks.append("shutdown")
        monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
        monkeypatch.setattr(ledger, "record_obligation", lambda **_kw: marks.append("ledger"))
        monkeypatch.setattr(ledger, "mark_attempting", lambda _oid: None)

        sk = adapter._event_session_key(event)
        gateway._running_agents[sk] = MagicMock()
        gateway._session_state(sk).turn.event = event
        await gateway._mark_durable_active_turn(event, sk)
        await gateway._mark_running_sessions_resume_pending("restart")
        await record_final_obligation(adapter, event, sk, "final", adapter, False)

        assert marks == ([] if row == "channel-slash" else ["active", "shutdown", "ledger"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("second", ["queued-command", "unwaited-command", "queued-message"])
    async def test_a_queued_command_the_session_drain_runs_is_not_recovered(self, adapter, monkeypatch, second):
        """B waits in the real session queue (SQLite ledger) behind A and the drain runs it with an
        event rebuilt from its admission; a restart starts while B runs. A queued channel slash
        command gets no durable active-turn marker, no shutdown resume mark and no ledgered final,
        also when the drain itself sends its final (B ran before its admitting handler resumed,
        held right after the commit); a queued plain message keeps all three."""
        import threading
        import gateway.delivery_ledger as ledger
        from gateway.session_ingress import executing_admission

        authority, wire, find, gates, _failing = await _shared_session_drain(adapter, monkeypatch)
        runner, stand_in, marks = authority.runner, authority.runner._handle_message, []
        runner.session_store.mark_turn_active = lambda _sk, **_kw: marks.append("active") or "tok"
        runner.session_store.mark_resume_pending = lambda _sk, _why: marks.append("shutdown")
        monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
        monkeypatch.setattr(ledger, "record_obligation", lambda **_kw: marks.append("ledger"))
        monkeypatch.setattr(ledger, "mark_attempting", lambda _oid: None)
        committed, release_write = threading.Event(), threading.Event()
        write = authority._admit_native_write

        def pause_after_commit(**kwargs):
            row = write(**kwargs)
            if row["payload"]["text"] == "B" and second == "unwaited-command":
                committed.set()
                assert release_write.wait(10)
            return row
        monkeypatch.setattr(authority, "_admit_native_write", pause_after_commit)

        async def turn(event):
            if not executing_admission.get() or event.text != "B":
                return await stand_in(event)
            sk = adapter._event_session_key(event)
            runner._running_agents[sk] = MagicMock()
            runner._session_state(sk).turn.event = event
            try:
                await runner._mark_durable_active_turn(event, sk)
                await runner._mark_running_sessions_resume_pending("restart")
            finally:
                runner._running_agents.pop(sk, None)
            return "answer B"
        runner._handle_message = turn
        queue_b = {"queued-message": lambda: adapter.handle_message(replace(wire.message("U2", "B"), message_id="9.1"))
                   }.get(second, lambda: wire.slash("/queue B", user="U2"))
        try:
            await wire.slash("/queue A", user="U1")
            await _wait_status(find, "A", "started")
            queued = asyncio.create_task(queue_b())
            if second == "unwaited-command":
                await _wait(committed.is_set, "B committed, its admitter not resumed")
            else:
                await _wait_status(find, "B", "queued")
            gates["A"].set()
            await _wait(lambda: any(lane[-1] == "answer B" for lane in wire.out), "B delivered")
            release_write.set()
            await queued
            await wire.settle()
        finally:
            release_write.set()
            _close(authority, gates)
        assert marks == ([] if second != "queued-message" else ["active", "shutdown", "ledger"])
        assert [lane for lane in wire.out if lane[-1] == "answer B"] == (
            [("public", "answer B")] if second == "queued-message" else [("url", "queue B", "answer B")])

    @pytest.mark.asyncio
    async def test_a_failing_private_reply_hook_skips_only_that_turns_recovery(self, adapter, monkeypatch):
        """A raising ``reply_is_private`` counts its event as private: the shutdown pre-mark loop
        still marks the other running session, and the live final is sent but not ledgered."""
        import gateway.delivery_ledger as ledger
        from gateway.config import Platform
        from tests.gateway.restart_test_helpers import make_restart_runner

        wire = _SlashWire(adapter, monkeypatch)
        broken, normal = (MessageEvent(text=text, raw_message={"type": "message"}, source=adapter.build_source(
            chat_id=chat, chat_type="group", user_id="U1", scope_id="T1"))
            for chat, text in (("C1", "broken hook"), ("C2", "working hook")))

        def check(event):
            if event is broken:
                raise RuntimeError("hook failed")
            return False

        monkeypatch.setattr(adapter, "reply_is_private", check)
        gateway, _ = make_restart_runner(adapter)
        gateway.adapters = {Platform.SLACK: adapter}
        marks = []
        gateway.session_store.mark_resume_pending = lambda sk, _why: marks.append(sk)
        monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
        monkeypatch.setattr(ledger, "record_obligation", lambda **kw: marks.append(kw["content"]))
        monkeypatch.setattr(ledger, "mark_attempting", lambda _oid: None)
        keys = {}
        for event in (broken, normal):
            keys[event.text] = sk = adapter._event_session_key(event)
            gateway._running_agents[sk] = MagicMock()
            gateway._session_state(sk).turn.event = event

        await gateway._mark_running_sessions_resume_pending("restart")
        await adapter.send_final_ledgered(broken, keys["broken hook"], "final", {}, reply_to=None)

        assert marks == [keys["working hook"]]
        assert wire.out == [("public", "final")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("command", "channel", "private"), [
        ("/queue hello there", "C1", True), ("/plan write a launch plan", "C1", True),
        ("/queue hello there", "D1", False)])
    async def test_session_queue_turn_keeps_the_private_reply_verdict(
            self, adapter, monkeypatch, command, channel, private):
        """A slash turn the session authority's queue runs executes a copy restored from its
        committed row (no ``raw_message``): a channel slash turn still gets no durable marker and no
        shutdown resume mark there, and a DM slash turn keeps both."""
        from gateway.config import GatewayConfig, Platform
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session_ingress import executing_admission
        from persistence_assembly import close_stores_under
        from tests.waiting import async_wait_until

        monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
        wire = _SlashWire(adapter, monkeypatch)
        runner = GatewayRunner(GatewayConfig())
        runner.adapters = {Platform.SLACK: adapter}
        real_handle, seen = runner._handle_message, []

        async def handle(event):  # the queue-run turn: record what the restart gates answer for it
            if not executing_admission.get():
                return await real_handle(event)
            key = runner._session_key_for_source(event.source)
            runner._session_state(key).turn.event = event
            runner._running_agents[key] = object()
            try:
                seen.append((runner._restart_resume_skipped(key), await runner._mark_durable_active_turn(event, key)))
            finally:
                runner._running_agents.pop(key, None)
            return "final answer"

        runner._handle_message = handle
        authority = await initialize_session_authority(runner, profile_id="default", instance_id="test")
        runner._wire_adapter_handlers(adapter)
        try:
            await wire.slash(command, user="U1", channel=channel)
            await async_wait_until(lambda: bool(seen), what="queued turn ran", timeout=20)
            await wire.settle()
        finally:
            close_stores_under(authority.persistence.scope.profile_dir)
        assert seen == [(private, not private)]


async def _slash_turn_event(wire, adapter, command="/plan", channel="C1"):
    """The event the real slash ingress hands the runner for *command* in *channel*."""
    seen = []

    async def dispatch(event):
        seen.append(event)

    adapter._message_handler = dispatch
    await wire.slash(command, channel=channel)
    await wire.settle()
    return seen[0]


async def _turn_of(wire, adapter, kind):
    """A normal channel message, a channel slash turn, or a DM slash turn from U1."""
    if kind == "text":
        return wire.message("U1", "ordinary text")
    return await _slash_turn_event(wire, adapter, channel="D1" if kind == "dm-slash" else "C1")


def _in_band_runner(store, adapter, opener):
    """A runner on the SQLite-backed *store* whose session's running turn is *opener*, plus the
    opener's turn context for ``_run_agent_queued_followup``."""
    from gateway.config import Platform
    from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

    runner_type, runner, ctx, _ = _chain_runner_and_ctx(None)
    runner.session_store = store
    runner.adapters = {Platform.SLACK: adapter}
    runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter
    entry = store.get_or_create_session(opener.source)
    runner._session_key_for_source = lambda _source: entry.session_key
    ctx.source, ctx.session_key, ctx.session_id = opener.source, entry.session_key, entry.session_id
    runner._session_state(entry.session_key).turn.event = opener
    return runner_type, runner, ctx, entry


def _stub_turn_preparation(runner, monkeypatch):
    """Stub the session-setup steps of ``_hmwa_prepare_turn`` around its durable-marker step; the
    returned exception class is raised once preparation goes past that step."""
    from gateway.config import GatewayConfig

    class Reached(Exception):
        pass

    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    runner.config = GatewayConfig()
    runner._hmwa_open_session = AsyncMock(return_value=(False, False))
    runner._set_session_env = lambda _context: {}
    runner._clear_session_env = lambda _tokens: None
    runner._pinned_session_context_prompt = lambda *_args, **_kwargs: ""
    runner._hmwa_acquire_turn_lease = AsyncMock()
    runner._hmwa_run_session_hygiene = AsyncMock(side_effect=Reached)
    return Reached


def _record_ledger_rows(monkeypatch):
    import gateway.delivery_ledger as ledger

    rows = []
    monkeypatch.setattr(ledger, "ledger_enabled", lambda: True)
    monkeypatch.setattr(ledger, "record_obligation", lambda **kw: rows.append(kw["content"]))
    for name in ("mark_attempting", "mark_delivered"):
        monkeypatch.setattr(ledger, name, lambda _oid: None)
    monkeypatch.setattr(ledger, "mark_failed", lambda _oid, _error: None)
    return rows


class TestSlashInBandTurnRecovery:
    """Restart recovery judges the turn running now: the in-band follow-up the opener's task runs,
    the terminal turn of a queued chain, and the queued-lane final sent for the running turn."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("at", ["hand-off", "agent"])
    @pytest.mark.parametrize(("opener_kind", "follow_kind", "marked"), [
        ("slash", "text", False), ("text", "slash", False), ("text", "text", True), ("dm-slash", "text", True)])
    async def test_shutdown_mark_takes_the_in_band_hand_off_verdict(
            self, adapter, monkeypatch, tmp_path, opener_kind, follow_kind, marked, at):
        """A shutdown while the opener's task hands the turn to an in-band follow-up (before that
        follow-up is the running event) or runs it marks the session for resume only when its crash
        marker would recover it: a channel slash turn on either side gets no mark, so a restart
        never answers slash input in the channel; two normal turns and a DM slash opener keep it."""
        from gateway.config import Platform
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        opener, follow_up = [await _turn_of(wire, adapter, kind) for kind in (opener_kind, follow_kind)]
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        runner._restart_requested = True
        runner._session_state(entry.session_key).turn.agent = object()
        observed = []

        async def shutdown(*_args, **_kwargs):
            runner._draining = True
            marks = await runner._mark_running_sessions_resume_pending("restart")
            observed.append((marks, [row.session_key for row in runner._resume_pending_candidates(Platform.SLACK) or []]))
            return {"final_response": "done", "messages": []}

        runner._refresh_agent_cache_message_count = shutdown if at == "hand-off" else AsyncMock()
        runner._run_agent = shutdown if at == "agent" else AsyncMock(return_value={"final_response": "done", "messages": []})
        try:
            await runner._mark_durable_active_turn(opener, entry.session_key)
            await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, follow_up.text, follow_up, "", {"interrupted": True, "messages": []}, None)
        finally:
            _close_store_handles(store)
        keys = [entry.session_key] if marked else []
        assert observed == [(keys, keys)], observed

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("opener_kind", "follow_kind", "runs"), [
        ("text", "slash", False), ("slash", "slash", True), ("text", "text", True)])
    async def test_private_follow_up_does_not_start_once_shutdown_may_have_marked_the_opener(
            self, adapter, monkeypatch, tmp_path, opener_kind, follow_kind, runs):
        """A shutdown that starts after a normal opener's turn but before the in-band hand-off may
        already have marked the session for resume: a channel slash follow-up then does not run
        in-band (it goes back to the queue head). A slash follow-up after a slash opener (no mark)
        and two normal turns run as before."""
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        opener, follow_up = [await _turn_of(wire, adapter, kind) for kind in (opener_kind, follow_kind)]
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        runner._restart_requested = True
        runner._session_state(entry.session_key).turn.agent = object()
        ran = []

        async def shutdown_before_hand_off(**kwargs):
            runner._draining = True
            await runner._mark_running_sessions_resume_pending("restart")
            return kwargs["event"].text

        async def in_band_turn(**_kwargs):
            ran.append(True)
            return {"final_response": "done", "messages": []}

        runner._prepare_profile_scoped_inbound_message_text = shutdown_before_hand_off
        runner._run_agent = in_band_turn
        follow_up._admitted_before_drain = True
        try:
            await runner._mark_durable_active_turn(opener, entry.session_key)
            await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, follow_up.text, follow_up, "", {"interrupted": True, "messages": []}, None)
        finally:
            _close_store_handles(store)
        assert ran == ([True] if runs else [])
        assert (adapter._pending_messages.get(entry.session_key) is follow_up) is not runs

    @pytest.mark.asyncio
    async def test_shutdown_during_a_nested_hand_off_takes_its_private_verdict(self, adapter, monkeypatch, tmp_path):
        """Normal opener A runs normal follow-up B in-band, whose turn drains channel slash
        follow-up C. A shutdown that starts while C's hand-off clears A's marker reads B as the
        running turn: it takes C's verdict (no resume mark), so C never runs under a resume mark."""
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        follow_up_c = await _slash_turn_event(wire, adapter)
        opener, follow_up_b = wire.message("U1", "ordinary opener"), wire.message("U1", "public follow-up")
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        runner._restart_requested = True
        runner._session_state(entry.session_key).turn.agent = object()
        clear, observed = runner.async_session_store.clear_turn_active, []

        async def shutdown_during_the_clear(*args):
            runner._draining = True
            observed.append(await runner._mark_running_sessions_resume_pending("restart"))
            return await clear(*args)

        async def turn(**_kwargs):
            if runner._session_state(entry.session_key).turn.running_event() is follow_up_b:  # B drains C in-band
                return await runner_type._run_agent_queued_followup(
                    runner, ctx, adapter, follow_up_c.text, follow_up_c, "", {"interrupted": True, "messages": []}, None)
            observed.append("C ran")
            return {"final_response": "done", "messages": []}

        monkeypatch.setattr(runner.async_session_store, "clear_turn_active", shutdown_during_the_clear)
        runner._run_agent = turn
        try:
            assert await runner._mark_durable_active_turn(opener, entry.session_key)
            await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, follow_up_b.text, follow_up_b, "", {"interrupted": True, "messages": []}, None)
        finally:
            _close_store_handles(store)
        assert observed == [[], "C ran"], observed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("point", ["draining-before-hand-off", "already-marked", "during-clear", "after-clear"])
    async def test_shutdown_around_a_nested_hand_off_keeps_the_public_resume_candidate(
            self, adapter, monkeypatch, tmp_path, point):
        """Opener A runs public follow-up B in-band; B's turn drains a queued channel /queue C. A
        stop that starts before C's hand-off refuses C and leaves B (still running) a resume
        candidate; one that starts during or after the marker clear finds C running, no candidate.
        An unrelated public session keeps its mark in every row (SQLite resume candidates)."""
        from gateway.config import Platform
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        command, third = await _slash_turn_event(wire, adapter, "/queue third turn"), None
        opener, second = wire.message("U1", "public one"), wire.message("U1", "public two")
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        key, runner._restart_requested = entry.session_key, True
        runner._session_state(key).turn.agent = object()
        clear, prepare = runner.async_session_store.clear_turn_active, runner._prepare_profile_scoped_inbound_message_text
        ctx.run_generation = runner._begin_session_run_generation(key)
        other = replace(opener, source=replace(opener.source, chat_id="C2"))
        other_key = store.get_or_create_session(other.source).session_key
        runner._session_state(other_key).turn.event = other
        runner._session_state(other_key).turn.agent = object()
        marks, candidates, ran = [], [], []

        async def pre_mark():
            runner._draining = True
            marks.append(set(await runner._mark_running_sessions_resume_pending("restart")))
            candidates.append({row.session_key for row in runner._resume_pending_candidates(Platform.SLACK) or []})

        async def clear_marker(*args):
            if point == "during-clear":
                await pre_mark()
            return await clear(*args)

        async def rebaseline(*_args):
            if point == "after-clear" and runner._session_state(key).turn.running_event() is second:
                await pre_mark()

        async def prepare_third(**kwargs):
            if kwargs["event"] is third and point == "draining-before-hand-off":
                runner._draining = True  # the stop entered teardown, its pre-mark pass not reached yet
            elif kwargs["event"] is third and point == "already-marked":
                await pre_mark()
            return await prepare(**kwargs)

        async def drain(result):
            event, text = await runner._run_agent_drain_pending(
                result, adapter, ctx.source, key, run_generation=ctx.run_generation)
            return await runner_type._run_agent_queued_followup(runner, ctx, adapter, text, event, "", result, None)

        async def turn(**_kwargs):
            nonlocal third
            event = runner._session_state(key).turn.running_event()
            ran.append(event)
            if event is not second:
                return {"final_response": "done", "messages": []}
            await runner._busy_queue_command(command, key, command.source)
            third = adapter._pending_messages[key]
            result = await drain({"interrupted": True, "messages": []})
            if point == "draining-before-hand-off":
                await pre_mark()
            return result

        monkeypatch.setattr(runner.async_session_store, "clear_turn_active", clear_marker)
        runner._prepare_profile_scoped_inbound_message_text = prepare_third
        runner._refresh_agent_cache_message_count = rebaseline
        runner._run_agent = turn
        try:
            assert await runner._mark_durable_active_turn(opener, key)
            adapter._pending_messages[key] = second
            await drain({"interrupted": True, "messages": []})
            stored, queued = store.lookup_by_session_key(key).active_turn_token, adapter._pending_messages.get(key)
        finally:
            _close_store_handles(store)
        refused = point in {"draining-before-hand-off", "already-marked"}
        assert (ran, queued is third, bool(stored)) == (([second], True, True) if refused else ([second, third], False, False))
        expected = {other_key, key} if refused else {other_key}
        assert (marks, candidates) == ([expected], [expected])

    @pytest.mark.asyncio
    async def test_private_follow_up_held_back_by_a_marker_it_cannot_clear_does_not_start_fresh(
            self, adapter, monkeypatch, tmp_path):
        """A channel slash follow-up held back because the normal opener's marker could not be
        cleared is dispatched again by the adapter as a fresh turn; while the marker still stands
        that turn does not start either: the invoker is told, privately, to resend once the store
        is healthy, and nothing loops."""
        from agent.i18n import t
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        follow_up = await _slash_turn_event(wire, adapter)
        opener = wire.message("U1", "ordinary opener")
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        adapter.gateway_runner = runner
        runner._is_user_authorized_for_source = lambda *_args, **_kwargs: True  # U1 is admitted
        key = entry.session_key
        dispatched = []
        failed = AsyncMock(side_effect=OSError("clear write failed"))
        monkeypatch.setattr(runner.async_session_store, "clear_turn_active", failed)
        _stub_turn_preparation(runner, monkeypatch)
        runner._run_agent = AsyncMock(side_effect=AssertionError("the follow-up ran"))

        async def dispatch(event):
            dispatched.append(event)
            runner._session_state(key).turn.event = event
            if event is opener:
                assert await runner._mark_durable_active_turn(event, key)
                event._turn_marker_handoff = True
                await runner_type._run_agent_queued_followup(
                    runner, ctx, adapter, follow_up.text, follow_up, "", {"interrupted": True, "messages": []}, None)
                return None
            reply, _ = await runner._hmwa_prepare_turn(event, event.source, entry, key, key, 1)
            return reply

        adapter._message_handler = dispatch
        try:
            await adapter.handle_message(opener)
            await wire.settle()
            for task in tuple(adapter._session_tasks.values()):
                await task
            stored = store.lookup_by_session_key(key).active_turn_token
        finally:
            _close_store_handles(store)
        assert dispatched == [opener, follow_up] and stored
        assert wire.out == [("url", "plan", t("gateway.errors.history_unavailable"))]

    @pytest.mark.asyncio
    async def test_fresh_private_turn_clears_a_marker_an_earlier_turn_left(self, adapter, monkeypatch, tmp_path):
        """A channel slash turn that starts while an earlier turn's marker is still stored (its own
        clear failed) clears it first and then runs."""
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        event = await _slash_turn_event(wire, adapter)
        store = _make_db_store(tmp_path)
        _, runner, _, entry = _in_band_runner(store, adapter, event)
        reached = _stub_turn_preparation(runner, monkeypatch)
        try:
            assert store.mark_turn_active(entry.session_key)
            with pytest.raises(reached):
                await runner._hmwa_prepare_turn(event, event.source, entry, entry.session_key, entry.session_key, 1)
            stored = store.lookup_by_session_key(entry.session_key).active_turn_token
        finally:
            _close_store_handles(store)
        assert not stored

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("private_opener", "private_follow_up", "resumed"), [
        (False, True, 0), (True, False, 0), (False, False, 1)])
    async def test_durable_marker_follows_the_in_band_follow_up(
            self, adapter, monkeypatch, tmp_path, private_opener, private_follow_up, resumed):
        """An unclean restart while the opener's task runs an in-band follow-up recovers the
        session only when the opener and that follow-up both answer publicly: a normal follow-up
        after a channel slash opener is not recovered (the user sends it again), so the slash
        input is never resumed into the channel; two normal turns recover as before."""
        from gateway.config import Platform
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        opener = await _slash_turn_event(wire, adapter) if private_opener else wire.message("U1", "ordinary text")
        follow_up = await _slash_turn_event(wire, adapter) if private_follow_up else wire.message("U1", "next text")
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(None)
        runner.session_store = store = _make_db_store(tmp_path)
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter
        entry = store.get_or_create_session(opener.source)
        runner._session_key_for_source = lambda _source: entry.session_key
        turn_ctx.source, turn_ctx.session_key, turn_ctx.session_id = opener.source, entry.session_key, entry.session_id
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False
        recovered = []

        async def in_band_turn(**_kw):  # the process dies while the follow-up's agent runs
            store.append_to_transcript(entry.session_id, {"role": "user", "content": "follow-up prompt"})
            recovered.append(await runner._recover_unclean_sessions())
            return {"final_response": "done", "messages": []}

        runner._run_agent = in_band_turn
        try:
            runner._session_state(entry.session_key).turn.event = opener
            await runner._mark_durable_active_turn(opener, entry.session_key)
            await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, follow_up.text, follow_up, "first", {"messages": []}, None)
        finally:
            _close_store_handles(store)
        assert recovered[0][0] == resumed, recovered

    @pytest.mark.asyncio
    @pytest.mark.parametrize("private_opener", [True, False])
    async def test_normal_follow_up_after_a_slash_opener_never_resumes_the_slash_input(
            self, adapter, monkeypatch, tmp_path, private_opener):
        """An unclean restart after a normal follow-up starts in-band but before its own input is
        stored leaves the opener's input as the transcript's unanswered tail: after a channel slash
        opener nothing is resumed; after a normal opener its marker recovers the session as before."""
        from gateway.config import Platform
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        opener = await _slash_turn_event(wire, adapter) if private_opener else wire.message("U1", "ordinary text")
        follow_up = wire.message("U1", "next text")
        runner_type, runner, turn_ctx, _ = _chain_runner_and_ctx(None)
        runner.session_store = store = _make_db_store(tmp_path)
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter
        entry = store.get_or_create_session(opener.source)
        runner._session_key_for_source = lambda _source: entry.session_key
        turn_ctx.source, turn_ctx.session_key, turn_ctx.session_id = opener.source, entry.session_key, entry.session_id
        recovered = []

        async def process_dies_at_the_cache_rebaseline(*_args):
            recovered.append(await runner._recover_unclean_sessions())

        try:
            runner._session_state(entry.session_key).turn.event = opener
            assert await runner._mark_durable_active_turn(opener, entry.session_key) is not private_opener
            store.append_to_transcript(entry.session_id, {"role": "user", "content": "opener prompt"})
            runner._refresh_agent_cache_message_count = process_dies_at_the_cache_rebaseline
            runner._run_agent = AsyncMock(return_value={"final_response": "done", "messages": []})
            await runner_type._run_agent_queued_followup(
                runner, turn_ctx, adapter, follow_up.text, follow_up, "", {"interrupted": True, "messages": []}, None)
        finally:
            _close_store_handles(store)
        assert recovered == [(0 if private_opener else 1, 0)], recovered

    @pytest.mark.asyncio
    @pytest.mark.parametrize("private_terminal", [True, False])
    async def test_chain_final_is_ledgered_only_for_a_public_terminal_turn(
            self, adapter, monkeypatch, tmp_path, private_terminal):
        """The outer final of a queued chain answers the chain's last turn: opened by a normal
        message, it gets no ledger row when that last turn is a channel slash invocation, and keeps
        it when the last turn is a normal message."""
        from gateway.run import _dequeue_pending_event
        from tests.gateway.test_gateway_silence_tokens import _runner
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        adapter.config.extra["group_sessions_per_user"] = False
        terminal = await _slash_turn_event(wire, adapter) if private_terminal else wire.message("U1", "last")
        terminal.message_id = terminal.message_id or "200.002"
        runner_type, chain, turn_ctx, _ = _chain_runner_and_ctx({"final_response": "terminal", "messages": []})
        chain._intake_adapter_for = chain._delivery_adapter_for = lambda source: adapter
        turn_ctx._cleanup_adapter, turn_ctx._cleanup_msg_ids, turn_ctx._cleanup_progress = None, [], False
        opener = wire.message("U1", "chain opener")
        opener.message_id = "200.001"
        turn_ctx.source = opener.source
        adapter._pending_messages[turn_ctx.session_key] = terminal
        pending = _dequeue_pending_event(adapter, turn_ctx.session_key)
        merged = await runner_type._run_agent_queued_followup(
            chain, turn_ctx, adapter, pending.text, pending, "first", {"messages": []}, None)

        outer = _runner(monkeypatch, tmp_path)
        outer.adapters = {}
        outer._run_agent = AsyncMock(return_value={
            **{k: v for k, v in merged.items() if k != "queued_terminal_source"},
            "tools": [], "history_offset": 0, "last_prompt_tokens": 0, "api_calls": 1, "failed": False,
            "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "terminal"}]})
        key = adapter._event_session_key(opener)
        response = await outer._handle_message_with_agent(opener, opener.source, key, 1)
        rows = _record_ledger_rows(monkeypatch)
        await adapter.send_final_ledgered(opener, key, response, {"slack_team_id": "T1"}, reply_to=None)
        assert rows == ([] if private_terminal else ["terminal"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("lane", ["send", "uncertain-stream"])
    @pytest.mark.parametrize("private_running", [True, False])
    async def test_queued_lane_final_is_ledgered_only_for_a_public_running_turn(
            self, adapter, monkeypatch, lane, private_running):
        """A queued-lane final (sent, or counted as shown by a stream that timed out) is ledgered for
        the running turn: none for a channel slash turn, one for a normal message turn."""
        from types import SimpleNamespace

        from gateway.config import Platform
        from tests.gateway.restart_test_helpers import make_restart_runner

        wire = _SlashWire(adapter, monkeypatch)
        runner, _ = make_restart_runner(adapter)
        runner.adapters = {Platform.SLACK: adapter}
        rows = _record_ledger_rows(monkeypatch)
        uncertain = lane == "uncertain-stream"

        async def dispatch(running):  # the running turn's task sends the queued-lane final
            running.text = "a rewritten agent prompt"
            key = adapter._event_session_key(running)
            runner._session_state(key).turn.event = running
            assert await runner._deliver_queued_first_response(
                "queued final", source=running.source, adapter=adapter, metadata={"slack_team_id": "T1"},
                session_key=key, deliver_media=False, text_already_delivered=uncertain,
                stream_consumer=SimpleNamespace(delivery_uncertain=True) if uncertain else None)

        adapter._message_handler = dispatch
        if private_running:
            await wire.slash("/plan")
        else:
            await adapter.handle_message(wire.message("U1", "hello"))
        await wire.settle()
        assert rows == ([] if private_running else ["queued final"])
        assert wire.out == ([] if uncertain else [("url", "plan", "queued final") if private_running
                                                  else ("public", "queued final")])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("private_opener", [True, False])
    async def test_eventless_follow_up_is_judged_by_its_live_reply_lane(self, adapter, monkeypatch, private_opener):
        """Text the drain returns without an event of its own (a /steer that arrived after the last
        tool batch) is answered on the reply lane bound in the opener's task: the shutdown check
        while it runs and the chain's final ledger verdict agree with the lane its final took."""
        from gateway.config import Platform
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        runner_type, runner, ctx, _ = _chain_runner_and_ctx(None)
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter
        running, merged = [], []

        async def in_band_turn(**_kw):
            running.append(runner._running_turn_reply_is_private(ctx.session_key))
            return {"final_response": "terminal text", "messages": []}

        async def dispatch(opener):
            ctx.source, ctx.channel_prompt = opener.source, None
            ctx.session_key = adapter._event_session_key(opener)
            runner._session_state(ctx.session_key).turn.event = opener
            runner._run_agent = in_band_turn
            first = {"pending_steer": "late steer text", "interrupted": True, "messages": []}
            event, text = await runner._run_agent_drain_pending(first, adapter, opener.source, ctx.session_key)
            assert event is None and text == "late steer text"
            merged.append(await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, text, event, "", first, None))
            await adapter.send("C1", merged[0]["final_response"], metadata={"slack_team_id": "T1"})

        adapter._message_handler = dispatch
        if private_opener:
            await wire.slash("/plan")
        else:
            await adapter.handle_message(wire.message("U1", "hello"))
        await wire.settle()
        live_private = wire.out[-1][0] == "url"
        assert (running, merged[0]["queued_terminal_reply_private"]) == ([live_private], live_private)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("clear", ["cleared", "store-error"])
    async def test_private_follow_up_after_an_unmarked_opener_clears_a_stale_marker_first(
            self, adapter, monkeypatch, tmp_path, clear):
        """The normal opener could not write its own marker while an earlier turn's is still stored:
        a channel slash follow-up clears that marker before it runs in-band, and goes back to the
        queue head when every clear write fails."""
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store

        wire = _SlashWire(adapter, monkeypatch)
        follow_up = await _slash_turn_event(wire, adapter)
        opener = wire.message("U1", "ordinary opener")  # its own mark write failed: it holds no token
        store = _make_db_store(tmp_path)
        runner_type, runner, ctx, entry = _in_band_runner(store, adapter, opener)
        runner._run_agent = AsyncMock(return_value={"final_response": "done", "messages": []})
        try:
            assert store.mark_turn_active(entry.session_key)  # left by an earlier turn whose clear failed
            if clear == "store-error":
                failed = AsyncMock(side_effect=OSError("clear write failed"))
                monkeypatch.setattr(runner.async_session_store, "clear_turn_active", failed)
            await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, follow_up.text, follow_up, "first", {"interrupted": True, "messages": []}, None)
            stored = store.lookup_by_session_key(entry.session_key).active_turn_token
        finally:
            _close_store_handles(store)
        if clear == "store-error":
            assert (runner._run_agent.await_count, bool(stored)) == (0, True)
            assert adapter._pending_messages.get(entry.session_key) is follow_up
        else:
            assert (runner._run_agent.await_count, stored) == (1, None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("clear", ["store-error", "newer-owner"])
    async def test_private_follow_up_waits_while_the_opener_marker_may_stand(
            self, adapter, monkeypatch, tmp_path, clear):
        """A channel slash follow-up runs in-band only once the normal opener's durable marker is
        known to be gone. When every clear write fails the follow-up does not run under it: it goes
        back to the queue head and the opener keeps its token for its own cleanup, so an unclean
        restart cannot resume it in the channel. A clear the store refuses because a newer turn owns
        the marker does not hold the follow-up back."""
        from gateway.config import Platform
        from tests.gateway.test_active_turn_recovery import _close_store_handles, _make_db_store
        from tests.gateway.test_queued_final_ledger import _chain_runner_and_ctx

        wire = _SlashWire(adapter, monkeypatch)
        follow_up = await _slash_turn_event(wire, adapter)
        opener = wire.message("U1", "ordinary opener")
        runner_type, runner, ctx, _ = _chain_runner_and_ctx(None)
        runner.session_store = store = _make_db_store(tmp_path)
        runner.adapters = {Platform.SLACK: adapter}
        runner._intake_adapter_for = runner._delivery_adapter_for = lambda source: adapter
        entry = store.get_or_create_session(opener.source)
        runner._session_key_for_source = lambda _source: entry.session_key
        ctx.source, ctx.session_key, ctx.session_id = opener.source, entry.session_key, entry.session_id
        ran = []

        async def in_band_turn(**_kw):
            ran.append(True)
            return {"final_response": "done", "messages": []}

        runner._run_agent = in_band_turn
        try:
            runner._session_state(entry.session_key).turn.event = opener
            assert await runner._mark_durable_active_turn(opener, entry.session_key)
            token = opener._gateway_active_turn_token
            if clear == "store-error":
                failed = AsyncMock(side_effect=OSError("clear write failed"))
                monkeypatch.setattr(runner.async_session_store, "clear_turn_active", failed)
            else:
                assert store.mark_turn_active(entry.session_key)  # a newer turn's marker
            await runner_type._run_agent_queued_followup(
                runner, ctx, adapter, follow_up.text, follow_up, "first", {"interrupted": True, "messages": []}, None)
        finally:
            _close_store_handles(store)
        if clear == "store-error":  # the public opener still runs: shutdown still marks it for resume
            assert (ran, opener._gateway_active_turn_token) == ([], token)
            assert adapter._pending_messages.get(entry.session_key) is follow_up
            assert not runner._restart_resume_skipped(entry.session_key)
        else:
            assert ran == [True]

    def test_event_copy_keeps_the_private_reply_verdict(self, adapter):
        """A copy of an event (a rewrite hook's ``dataclasses.replace``) keeps the runner's
        private-reply verdict instead of falling back to the adapter's answer."""
        from dataclasses import replace

        from gateway.platforms.base_delivery_ledger import reply_is_private

        event = MessageEvent(text="ordinary opener", source=adapter.build_source(
            chat_id="C1", chat_type="group", user_id="U1", scope_id="T1"))
        event._reply_private = True
        assert reply_is_private(adapter, replace(event)) and reply_is_private(adapter, replace(event, text="x"))


@pytest.mark.asyncio
async def test_a_private_reply_stays_private_across_the_restart(adapter, monkeypatch):
    """Its response_url lives in this process: the turn is answered here, never by the next gateway in public."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
    from gateway.session_authority import initialize_session_authority
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U1")
    ran = []

    async def gateway(name, slack):
        runner = GatewayRunner(GatewayConfig())
        slack.gateway_runner, runner.adapters = runner, {Platform.SLACK: slack}
        authority = await initialize_session_authority(runner, profile_id="default", instance_id=name)
        runner._wire_adapter_handlers(slack)

        async def turn(event, *_args):
            ran.append(name)
            return "ANSWER"
        monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
        return runner, authority
    runner, authority = await gateway("owner", adapter)
    wire, stamp = _SlashWire(adapter, monkeypatch), authority._stamp_claim

    def stop_begins(ref, live, row):
        row = stamp(ref, live, row)
        runner._draining = runner._draining or bool(row)
        return row
    monkeypatch.setattr(authority, "_stamp_claim", stop_begins)
    await adapter._handle_slash_command({
        "command": "/plan", "text": "write a launch plan", "user_id": "U1", "channel_id": "C1", "team_id": "T1",
        "response_url": "https://hooks.slack.test/private"})
    await wire.settle()
    before, wire.out = wire.out, []
    await settle_gateway_runtime(runner)

    after = SlackAdapter(adapter.config)
    after._app, after._team_clients = adapter._app, adapter._team_clients
    after._bot_user_id, after._running = "U_BOT", True
    successor, owner = await gateway("successor", after)
    await recover_profile_native_sessions(successor, owner)
    await _wait(lambda: all(row.status == "terminal" for sid in owner.sessions for row in
                            owner.persistence.admissions.list(session_id=sid, pending_only=False)), "the queue to rest")
    await settle_gateway_runtime(successor)
    assert (wire.out, ran) == ([], [])
    assert {lane for lane, *_ in before} == {"url"} and "not accepting new work" in before[-1][-1]
