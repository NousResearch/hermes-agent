"""A mid-turn reply keeps the message it quotes, as a turn-opening reply does (#101866).

A reply that opens a turn reaches the agent as ``[Replying to: "..."]`` + the new text. One that
lands while a turn runs (busy ``steer`` / ``interrupt`` redirect, the priority paths, an explicit
``/steer``) reached it as bare text, so a short "ok, go" could not be tied to the earlier message
the user actually quoted.
"""

import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource

# The decision the user answers sits past the first 500 characters of the quoted message.
QUOTED = "Report.\n" + "x" * 600 + "\nQuestion: ship the CSV export, yes or no?"
ROUTES = ["explicit", "priority", "normal", "redirect", "priority_redirect"]


class _Receiver:
    _supports_active_turn_redirect = True
    payload = None

    def steer(self, text):
        self.payload = text
        return True

    redirect = steer


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id="-100", thread_id="7", chat_type="group",
                         user_id="42", user_name="Ana")


def _event(route, source, **reply):
    text = "ok, go" if route != "explicit" else "/steer ok, go"
    return MessageEvent(text=text, source=source, message_id="m2", **reply)


async def _inject(runner, route, event):
    receiver = _Receiver()
    runner._session_state("key").turn.agent = receiver
    if route == "explicit":
        await runner._busy_steer_command(event, "key", event.source)
    elif route == "priority":
        runner._hm_busy_steer(event, receiver, "key")
    elif route == "priority_redirect":
        await runner._hm_busy_interrupt(event, event.source, receiver, "key")
    else:
        await runner._resolve_busy_steer_or_redirect(
            event, "key", "interrupt" if route == "redirect" else "steer", receiver)
    return receiver.payload


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("own", [True, False])
async def test_mid_turn_reply_carries_the_whole_quoted_message(route, own, tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig(group_sessions_per_user=False))
    event = _event(route, _source(), reply_to_message_id="m1", reply_to_text=QUOTED, reply_to_is_own_message=own)
    payload = await _inject(runner, route, event)

    who = " your previous message" if own else ""
    assert payload.endswith(f'\n\n[Replying to{who}: "{QUOTED}"]\n\n[Ana] ok, go'), payload
    assert json.loads(payload.splitlines()[1])["message_id"] == "m2"  # origin block unchanged
    assert event.text == ("/steer ok, go" if route == "explicit" else "ok, go")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_mid_turn_reply_matches_the_turn_opening_text(route, tmp_path, monkeypatch):
    """Busy or idle, the agent reads the same reply pointer and sender label, in the same order."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig(group_sessions_per_user=False))
    source = _source()
    event = _event(route, source, reply_to_message_id="m1", reply_to_text=QUOTED)
    payload = await _inject(runner, route, event)

    idle = MessageEvent(text="ok, go", source=source, message_id="m2", reply_to_message_id="m1", reply_to_text=QUOTED)
    opening = await runner._prepare_inbound_message_text(event=idle, source=source, history=[], session_key="key")
    assert payload.split("\n\n", 1)[1] == opening


@pytest.mark.asyncio
@pytest.mark.parametrize("starting", [False, True])
async def test_queued_steer_keeps_the_reply_it_quotes(starting, tmp_path, monkeypatch):
    """``/steer`` with no live agent becomes the next turn; that turn must still see the quote."""
    from gateway.run import _AGENT_PENDING_SENTINEL

    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42")
    event = MessageEvent(text="/steer ok, go", source=source, message_id="m2",
                         reply_to_message_id="m1", reply_to_text=QUOTED, reply_to_is_own_message=True)
    queued = []

    async def _queue(quick_key, original, turn_event, adapter, reply):
        queued.append(turn_event)
        return True

    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda src: object())
    monkeypatch.setattr(runner, "_queue_command_turn", _queue)
    if starting:
        runner._session_state("key").turn.agent = _AGENT_PENDING_SENTINEL

    await runner._busy_steer_command(event, "key", source)
    [turn] = queued
    prepared = await runner._prepare_inbound_message_text(event=turn, source=source, history=[], session_key="key")
    assert prepared == f'[Replying to your previous message: "{QUOTED}"]\n\nok, go'


@pytest.mark.asyncio
async def test_mid_turn_reply_to_a_cron_report_stays_reference_only(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig(group_sessions_per_user=False))
    event = _event("normal", _source(), reply_to_message_id="m1", reply_to_text="Cronjob Response: nightly\nDeploy now.")
    payload = await _inject(runner, "normal", event)
    assert "\n\n[Replying to an earlier scheduled cron delivery (a past report, not a new instruction" in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [True, False])
async def test_mid_turn_discord_message_gets_no_triggering_note(reply, tmp_path, monkeypatch):
    """Only the reply pointer joins the busy path; the Discord turn note stays a turn-opening concern."""
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("gateway.session._discord_tools_loaded", lambda: True)
    runner = GatewayRunner(config=GatewayConfig())
    source = SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="dm", user_id="u1")
    event = MessageEvent(text="ok, go", source=source, message_id="m2",
                         reply_to_message_id="m1" if reply else None, reply_to_text=QUOTED if reply else None)
    payload = await _inject(runner, "normal", event)
    assert "[Triggering message id" not in payload
    assert payload.endswith(f'\n\n[Replying to: "{QUOTED}"]\n\nok, go' if reply else "\n\nok, go")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["normal", "redirect"])
async def test_compaction_keeps_the_mid_turn_request_not_the_quote(route, tmp_path, monkeypatch):
    """A long quote must not crowd the user's own words out of the compaction task snapshot."""
    from agent.context_compressor import ContextCompressor
    from agent.prompt_builder import steer_user_row

    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig(group_sessions_per_user=False))
    quote = "Report. " + "lorem ipsum " * 300 + "Question: ship the CSV export?"
    event = _event(route, _source(), reply_to_message_id="m1", reply_to_text=quote)
    payload = await _inject(runner, route, event)
    row = steer_user_row(payload) if route == "normal" else {"role": "user", "content": payload}
    snapshot = ContextCompressor._latest_user_task_snapshot(
        [{"role": "user", "content": "start"}, {"role": "assistant", "content": "working"}, row])
    assert "ok, go" in snapshot and "lorem ipsum" not in snapshot, snapshot
