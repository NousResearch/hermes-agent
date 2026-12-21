"""``inject_message(display_kind="hidden")`` through a real session authority.

The turn runs exactly as an ordinary plugin injection (same text to the model, internal, no gateway control),
but its admission commits a hidden presentation: the user row is stored ``hidden`` carrying the plugin-notice
marker, and no viewer is handed the prompt text (pending receipts, ``message.start``). The presentation is
committed at admission as the row's top-level ``display_v1`` and bound to the descriptor's identity at
execution, so a Desktop composer's own hidden send and the next human turn are never marked.
"""
import asyncio
import io
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import pytest_asyncio

from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
from tests.gateway.fixtures.local_recovery_probe import Model
from tests.waiting import async_wait_until

NOTICE = "[opencode] your run stopped: PRIVATE_NOTICE_TEXT"
PLAIN = "[opencode] an ordinary injection"


@pytest_asyncio.fixture
async def session(tmp_path, monkeypatch):
    """A real runner and authority over one local session with a viewer attached; ``answer`` records every
    turn it executes the way the turn's handler reads its presentation, and holds the first one open."""
    from gateway.config import GatewayConfig
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    state = SimpleNamespace(runner=runner, authority=authority, turns=[], release=asyncio.Event(), hold="head")

    async def answer(event):
        state.turns.append({
            "text": event.text, "kind": display_kind_for_event(event),
            "metadata": persisted_user_metadata_for_event(event), "internal": event.internal,
            "control": event.allow_gateway_control})
        if event.text == state.hold:
            await state.release.wait()
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", answer)
    viewer = SessionActor("test-owner", "default", frozenset(
        {"session:create", "session:submit", "session:read"}), "viewer")
    ref = create_local_session(authority, viewer, dict(request_id="gui", source="gui", model="fixture", toolsets=[]))
    live = authority.sessions[ref.session_id]
    await authority.attach(viewer, ref)
    state.frames = []
    live.event_stream.observers.add(state.frames.append)
    state.viewer, state.ref, state.live = viewer, ref, live
    state.entry = runner.session_store.lookup_by_session_key(live.route)
    state.adapter = runner._adapter_for_source(live.source)
    try:
        yield state
    finally:
        state.release.set()
        runner.session_store.close_all_db_handles()


async def _inject(state, text, **kwargs):
    return await state.runner._admit_plugin_injection(
        state.adapter, state.live.source, session_key=state.live.route, session_id=state.entry.session_id,
        content=text, plugin_id="desk", **kwargs)


def _pending(state):
    from gateway.session_queued_controls import pending_rows
    return [asdict(state.authority._pending_receipt(row)) for row in pending_rows(state.authority, state.ref)]


def _rows(state):
    owner = state.authority.logical_owner(state.entry.session_id)
    return {row.payload["text"]: row for row in state.authority.persistence.admissions.list(
        session_id=owner, pending_only=False)}


@pytest.mark.asyncio
async def test_a_hidden_plugin_injection_is_machinery_with_no_prompt_for_any_viewer(session):
    from gateway.session_contract import Submission

    state = session
    await state.authority.submit(state.viewer, Submission("head", state.ref, {"text": "head"}, "queue"))
    await async_wait_until(lambda: [t["text"] for t in state.turns] == ["head"], what="the head turn to start")
    assert await _inject(state, NOTICE, display_kind="hidden") is True
    assert await _inject(state, PLAIN) is True
    pending = {receipt["input_id"]: receipt for receipt in _pending(state)}
    notice_rows = [r for r in _pending(state) if r["automation"] and r["display_kind"] == "hidden"]
    assert [r["text"] for r in notice_rows] == [""]  # present and hidden, but its text is nobody's to read
    assert PLAIN in {r["text"] for r in pending.values()}  # an ordinary injection's receipt is unchanged
    assert NOTICE not in json.dumps(pending) and NOTICE not in json.dumps(state.frames)

    state.release.set()
    await async_wait_until(lambda: len(state.turns) == 3, what="the injected turns")
    await state.live.task
    turns = {turn["text"]: turn for turn in state.turns}
    assert turns[NOTICE]["kind"] == "hidden"
    assert turns[NOTICE]["metadata"].get(PLUGIN_NOTICE_METADATA_KEY) is True
    assert (turns[NOTICE]["internal"], turns[NOTICE]["control"]) == (True, False)  # as any plugin injection
    assert (turns[PLAIN]["kind"], PLUGIN_NOTICE_METADATA_KEY in turns[PLAIN]["metadata"]) == (
        "internal_notification", False)  # an ordinary injection is exactly what it was
    # Only a painted row declares whose words it shows; the hidden one is painted by no client.
    assert "presentation" not in turns[NOTICE]["metadata"]
    assert turns[PLAIN]["metadata"]["presentation"] == "user"
    started = [f for f in state.frames if f["params"]["type"] == "message.start"]
    assert len(started) == 3 and NOTICE not in json.dumps(state.frames)  # not in any message.start either

    rows = _rows(state)
    assert rows[NOTICE].payload["display_v1"] == {"kind": "hidden"}
    assert set(rows[NOTICE].payload) == {"text", "local_automation_v1", "display_v1"}
    assert set(rows[PLAIN].payload) == {"text", "local_automation_v1"}  # a default injection is untouched
    assert not any(k.startswith("display") for k in rows[NOTICE].payload["local_automation_v1"])


@pytest.mark.asyncio
async def test_the_next_human_turn_and_a_composers_hidden_send_are_not_marked(session):
    from gateway.session_contract import Submission

    state = session
    state.hold = None
    await _inject(state, NOTICE, display_kind="hidden")
    await state.authority.submit(state.viewer, Submission("typed", state.ref, {"text": "typed"}, "queue"))
    await state.authority.submit(state.viewer, Submission(
        "widget", state.ref, {"text": "widget intent", "display_kind": "hidden"}, "queue"))
    await async_wait_until(lambda: len(state.turns) == 3, what="the three turns")
    await state.live.task
    turns = {turn["text"]: turn for turn in state.turns}
    assert turns[NOTICE]["metadata"].get(PLUGIN_NOTICE_METADATA_KEY) is True
    assert (turns["typed"]["kind"], PLUGIN_NOTICE_METADATA_KEY in turns["typed"]["metadata"]) == (None, False)
    # Hidden alone is a person's widget send: presented hidden, never machinery.
    assert (turns["widget intent"]["kind"], PLUGIN_NOTICE_METADATA_KEY in turns["widget intent"]["metadata"]) == (
        "hidden", False)


@pytest.mark.asyncio
async def test_a_kanban_card_session_refuses_a_hidden_notice_before_admission(session, monkeypatch):
    """A card worker's prompt and exit code are the dispatcher's: a notice there can be neither hidden nor
    ended quietly, so it is refused before anything is committed."""
    import dataclasses

    from gateway import session_policy

    state = session
    state.hold = None
    real = session_policy.policy_for_source(state.runner, state.live.source)
    with monkeypatch.context() as card:
        card.setattr(session_policy, "policy_for_source",
                     lambda *_a: dataclasses.replace(real, kanban_json='{"task_id": "t"}'))
        assert await _inject(state, NOTICE, display_kind="hidden") is False
    assert NOTICE not in _rows(state)
    assert await _inject(state, NOTICE, display_kind="hidden") is True  # the same call on an ordinary session
    await async_wait_until(lambda: [t["text"] for t in state.turns] == [NOTICE], what="the notice's turn")


@pytest.mark.asyncio
async def test_the_scheduler_answers_false_at_once_for_a_hidden_notice_aimed_at_a_kanban_card_session(
        session, tmp_path, monkeypatch, caplog):
    """The plugin's own return value carries the refusal, for the explicit key and the bound key-less call
    alike, with the card policy registered on the local adapter as a launch registers it (it is found by the
    live session's own source object): no turn is scheduled and no admission row exists. An ordinary
    injection into the same card is untouched."""
    import dataclasses

    state = session
    state.hold = None
    state.runner._gateway_loop, state.runner._running = asyncio.get_running_loop(), True
    policies = state.runner._adapter_for_source(state.live.source).policies
    chat_id = state.live.source.chat_id
    monkeypatch.setitem(policies, chat_id, dataclasses.replace(policies[chat_id], kanban_json='{"task_id": "t"}'))
    schedule = state.runner._schedule_plugin_message_injection

    with caplog.at_level("WARNING"):
        assert schedule(session_key=state.live.route, content=NOTICE, plugin_id="desk", plugin_home=tmp_path,
                        display_kind="hidden") is False
        assert schedule(content=NOTICE, plugin_id="desk", plugin_home=tmp_path, keyless=True,
                        calling_session_key=state.live.route, display_kind="hidden") is False
    assert not state.runner._background_tasks
    assert NOTICE not in _rows(state) and NOTICE not in caplog.text
    assert caplog.text.count("Kanban card session") == 2 and "desk" in caplog.text

    assert schedule(session_key=state.live.route, content=PLAIN, plugin_id="desk", plugin_home=tmp_path) is True
    await async_wait_until(lambda: [t["text"] for t in state.turns] == [PLAIN], what="the ordinary turn")


@pytest.mark.asyncio
async def test_the_option_travels_the_scheduler_to_a_local_session_and_the_key_less_target(session, tmp_path):
    """Keyed (scheduler -> dispatch -> local injection) and key-less (``plugin_keyless_inject.admit``) both
    commit the hidden presentation; a default call commits none."""
    from gateway import plugin_keyless_inject

    state = session
    state.hold = None
    state.runner._gateway_loop, state.runner._running = asyncio.get_running_loop(), True
    assert state.runner._schedule_plugin_message_injection(
        session_key=state.live.route, content=NOTICE, plugin_id="desk", plugin_home=tmp_path,
        display_kind="hidden") is True
    assert await plugin_keyless_inject.admit(
        state.runner, state.authority, state.live, content="key-less notice", plugin_id="desk",
        display_kind="hidden") is True
    assert await plugin_keyless_inject.admit(
        state.runner, state.authority, state.live, content=PLAIN, plugin_id="desk") is True
    await async_wait_until(lambda: len(state.turns) == 3, what="the three injected turns")
    await state.live.task
    turns = {turn["text"]: turn for turn in state.turns}
    assert [turns[t]["kind"] for t in (NOTICE, "key-less notice", PLAIN)] == [
        "hidden", "hidden", "internal_notification"]
    assert [PLUGIN_NOTICE_METADATA_KEY in turns[t]["metadata"] for t in (NOTICE, "key-less notice", PLAIN)] == [
        True, True, False]
    assert "display_v1" not in _rows(state)[PLAIN].payload


@pytest.mark.asyncio
async def test_a_messaging_chats_hidden_plugin_turn_is_claimed_and_executed_hidden_and_marked(tmp_path, monkeypatch):
    """The native-text shape through a real claim and drain: ``display_v1`` sits beside the envelope (never in
    its automation descriptor), the pending receipt shows no text, and the event the claim restores is the one
    the execution scope binds, so the turn sees a hidden, marked row."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionRef
    from gateway.session_queued_controls import pending_rows
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    turns, release = [], asyncio.Event()

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="sent")

    async def turn(event, source, quick_key, run_generation):
        turns.append({"text": event.text, "kind": display_kind_for_event(event),
                      "metadata": persisted_user_metadata_for_event(event)})
        if event.text == "A":
            await release.wait()  # the human turn holds the FIFO, so the notice is seen queued
        captured = execution_result.get()
        if captured is not None:
            captured["result"] = {"final_response": "reply", "messages": []}
        return "reply"

    monkeypatch.setattr(adapter, "send", send)
    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    runner._gateway_loop, runner._running = asyncio.get_running_loop(), True
    try:
        source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
        await adapter.handle_message(MessageEvent(text="A", source=source, message_id="A"))
        await async_wait_until(lambda: [t["text"] for t in turns] == ["A"], what="the human turn")
        key = runner.session_store._generate_session_key(source)
        session_id = runner.session_store.lookup_by_session_key(key).session_id
        assert await runner._admit_plugin_injection(
            adapter, source, session_key=key, session_id=session_id, content=NOTICE, plugin_id="desk",
            display_kind="hidden") is True
        owner = authority.logical_owner(session_id)
        queued = [authority._pending_receipt(row) for row in pending_rows(authority, SessionRef(authority.profile_id, owner))]
        assert [r.text for r in queued if r.automation] == [""] and NOTICE not in json.dumps([asdict(r) for r in queued])
        release.set()
        await async_wait_until(lambda: [t["text"] for t in turns] == ["A", NOTICE], what="the notice's turn")
        await authority.sessions[owner].task
        row = next(r for r in authority.persistence.admissions.list(session_id=owner, pending_only=False)
                   if r.payload["text"] == NOTICE)
        assert row.payload["display_v1"] == {"kind": "hidden"}
        assert not any(k.startswith("display") for k in row.payload["native_text_v1"]["automation"])
    finally:
        runner._running = False
        runner.session_store.close_all_db_handles()
    notice = turns[1]
    assert notice["kind"] == "hidden" and notice["metadata"][PLUGIN_NOTICE_METADATA_KEY] is True
    assert turns[0]["kind"] is None and PLUGIN_NOTICE_METADATA_KEY not in turns[0]["metadata"]


@pytest.mark.parametrize("payload, notice", [
    ({"text": "x", "display_v1": {"kind": "hidden"}, "local_automation_v1": {"identity": '["plugin","d","k","1"]'}}, True),
    ({"text": "x", "display_v1": {"kind": "hidden"},
      "native_text_v1": {"automation": {"identity": '["plugin","d","k","1"]'}}}, True),
    ({"text": "x", "display_v1": {"kind": "hidden"}}, False),  # a Desktop composer's own hidden send
    ({"text": "x", "local_automation_v1": {"identity": '["plugin","d","k","1"]'}}, False),  # shown plugin turn
    ({"text": "x", "display_v1": {"kind": "hidden"}, "local_automation_v1": {"identity": '["completion","p","1"]'}},
     False),
])
def test_only_a_hidden_plugin_producer_row_is_a_plugin_notice(payload, notice):
    from gateway.session_display import plugin_notice_payload
    assert plugin_notice_payload(payload) is notice


def test_the_display_scope_binds_the_id_its_restorer_gives_the_event():
    """Each shape binds the copy its own restorer reads, so a descriptor and an envelope event that ever
    differed could not leave the turn unbound (visible, unmarked)."""
    from gateway.session_display import display_binding_id

    native = {"text": "x", "native_text_v1": {"event": {"message_id": "event-id"},
                                              "automation": {"identity": "descriptor-id"}}}
    local = {"text": "x", "local_automation_v1": {"identity": "descriptor-id"}}
    human = {"text": "x"}
    assert [display_binding_id({"admission_id": "adm", "payload": p}) for p in (native, local, human)] == [
        "event-id", "descriptor-id", "adm"]


def _worker_frame(**turn):
    request = {"turn_v1": {"finite": False, "unattended": False, "yolo": False, **turn}}
    return {"policy": {"request_json": json.dumps(request)}, "scope": {"execution_id": "exec-1"}, "route": "r"}


def test_the_managed_worker_child_persists_the_marker_beside_the_hidden_kind():
    from gateway.session_display import worker_display_kwargs
    from gateway.session_managed_worker import worker_turn_scope

    hidden = {"display_v1": {"kind": "hidden"}}
    with worker_turn_scope(_worker_frame(**hidden, plugin_notice_v1=True)):
        assert worker_display_kwargs() == {"persist_user_display_kind": "hidden",
                                           "persist_user_display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}
    with worker_turn_scope(_worker_frame(**hidden)):  # a composer's hidden send: hidden, never marked
        assert worker_display_kwargs() == {"persist_user_display_kind": "hidden"}
    for lone in (_worker_frame(plugin_notice_v1=True), _worker_frame(**hidden, plugin_notice_v1=False)):
        with pytest.raises(ValueError, match="invalid_managed_worker_bootstrap"):
            with worker_turn_scope(lone):
                pass


def test_a_managed_worker_keeps_a_local_plugin_notice_hidden_under_its_automation_kind():
    """A local automation turn's managed reply is settled under its automation kind; a plugin notice's row
    still persists hidden and marked, which no client paints, instead of a painted internal_notification."""
    from gateway import session_kanban
    from gateway.session_managed_worker import worker_turn_scope

    seen = {}

    class Agent:
        def run_conversation(self, text, **kwargs):
            seen.update(kwargs)
            return {}

    frame = {**_worker_frame(automation_kind="internal_notification", display_v1={"kind": "hidden"},
                             plugin_notice_v1=True), "text": "watcher stopped"}
    with worker_turn_scope(frame):
        session_kanban._run_worker_turns(Agent(), frame, [])
    assert seen["persist_user_display_kind"] == "hidden"
    assert seen["persist_user_display_metadata"] == {PLUGIN_NOTICE_METADATA_KEY: True}
    assert seen["hold_silence_reply"] is True


def test_a_real_daemon_stores_the_hidden_row_marked_and_answers_it_like_any_plugin_turn(tmp_path):
    """End to end through ``gateway.run``: the plugin's hidden notice reaches the model unchanged, its stored
    user row is hidden with the marker, the model's reply is an ordinary assistant row, and the person's next
    message is neither hidden nor marked."""
    import sqlite3

    from tests.gateway.test_cli_plugin_command_in_gateway import _Wire
    from tests.gateway.test_plugin_keyless_inject import keyless_gateway, landed_once, noted

    with keyless_gateway(tmp_path) as (desc, home, work, log, peer):
        wire = _Wire(home, desc)
        try:
            sid = wire.call("session.create", request_id="hidden-e2e", source="cli", toolsets=[],
                            cwd=str(work))["session_id"]
            wire.call("slash.exec", session_id=sid, command="/inj-hidden HIDDEN_TEXT")
            accepted = noted(log, "hidden", "HIDDEN_TEXT")
            session_id = landed_once(home, peer, "HIDDEN_TEXT")
            wire.call("prompt.submit", session_id=sid, input_id="human", text="HUMAN_TEXT")
            landed_once(home, peer, "HUMAN_TEXT")
        finally:
            wire.close()
        with sqlite3.connect(home / "state.db") as db:
            rows = db.execute("SELECT role, content, display_kind, display_metadata FROM messages "
                              "WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
    assert accepted is True
    by_text = {content: (kind, json.loads(meta) if meta else {}) for role, content, kind, meta in rows
               if role == "user"}
    assert by_text["HIDDEN_TEXT"][0] == "hidden" and by_text["HIDDEN_TEXT"][1][PLUGIN_NOTICE_METADATA_KEY] is True
    assert by_text["HUMAN_TEXT"] == (None, by_text["HUMAN_TEXT"][1]) and (
        PLUGIN_NOTICE_METADATA_KEY not in by_text["HUMAN_TEXT"][1])
    assert [content for role, content, *_ in rows if role == "assistant"][:1] == ["RECOVERY_ACK_HIDDEN_TEXT"]


class _SafetyFilter(Model):
    """The loopback model behind a provider's safety filter, which judges the whole request: a refused text left
    in the history would refuse every later turn too."""

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if b"REFUSED_TEXT" not in body:
            self.rfile = io.BytesIO(body)
            return super().do_POST()
        self.server.requests.append(json.loads(body))
        refusal = json.dumps({"error": {"code": "content_policy_violation", "message": "safety filter"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(refusal)))
        self.end_headers()
        self.wfile.write(refusal)


@pytest.mark.parametrize("command, kept", [
    ("inj-hidden", []),  # nobody was shown the notice, so nobody is shown that it was refused
    ("inj", [("user", "REFUSED_TEXT", "content_refused")]),
], ids=["hidden-notice", "ordinary-injection"])
def test_a_refused_injection_leaves_the_answered_exchange_before_it_alone(tmp_path, monkeypatch, command, kept):
    """End to end through ``gateway.run``: the provider refuses the turn a plugin started. Only that turn is
    rewound: what the person asked before it, and the answer, stay on screen and in the model's next request."""
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.gateway import test_plugin_keyless_inject as harness
    from tests.gateway.test_cli_plugin_command_in_gateway import _Wire

    monkeypatch.setattr(harness, "Model", _SafetyFilter)
    with harness.keyless_gateway(tmp_path) as (desc, home, work, _log, peer):
        wire = _Wire(home, desc)
        try:
            sid = wire.call("session.create", request_id="refused-e2e", source="cli", toolsets=[],
                            cwd=str(work))["session_id"]
            wire.call("prompt.submit", session_id=sid, input_id="before", text="BEFORE")
            session_id = harness.landed_once(home, peer, "BEFORE")
            wire.call("slash.exec", session_id=sid, command=f"/{command} REFUSED_TEXT")
            harness.landed_once(home, peer, "REFUSED_TEXT")
            wire.call("prompt.submit", session_id=sid, input_id="after", text="AFTER")
            harness.landed_once(home, peer, "AFTER")
        finally:
            wire.close()
    with open_persistence(profile_scope(home=home)) as store:
        shown = [(m["role"], m["content"], m.get("display_kind")) for m in conversation(
            store, session_id, ConversationRequest(view=TranscriptView.DISPLAY))]
    before = [("user", "BEFORE"), ("assistant", "RECOVERY_ACK_BEFORE")]
    assert [(m["role"], m["content"]) for m in peer.requests[-1]["messages"] if m["role"] != "system"] == [
        *before, ("user", "AFTER")]
    assert shown == [*((*row, None) for row in before), *kept,
                     ("user", "AFTER", None), ("assistant", "RECOVERY_ACK_AFTER", None)]


@pytest.mark.asyncio
async def test_only_a_plugin_producer_may_commit_a_hidden_presentation(session):
    from gateway.platforms.event import MessageEvent
    from gateway.session_display import PLUGIN_DISPLAY_METADATA
    from persistence.core.errors import AuthorityRefusal

    state = session

    def event(identity, value):
        return MessageEvent(text="x", source=state.live.source, internal=True, message_id=identity,
                            metadata={"gateway_session_key": state.live.route,
                                      "gateway_session_id": state.entry.session_id, PLUGIN_DISPLAY_METADATA: value})

    refused = ['["completion","p","1"]', '["plugin","desk","k","1"]']
    with pytest.raises(AuthorityRefusal):  # another producer's identity
        await state.authority.admit_automation(state.adapter, event(refused[0], "hidden"), refused[0])
    with pytest.raises(AuthorityRefusal):  # a presentation other than hidden
        await state.authority.admit_automation(state.adapter, event(refused[1], "internal_notification"), refused[1])
    assert _rows(state).get("x") is None
