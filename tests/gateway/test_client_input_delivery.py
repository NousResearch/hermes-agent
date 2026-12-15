"""A client-submitted turn (a Hermes Desktop / WebSocket viewer prompt against a chat-bound session) is
that console's own conversation. With ``display.client_input_delivery: false`` its answer must not reach
the chat lane the session is bound to, and no progress lane may narrate the turn there either.

``run_turn`` stamps the event once (``_hermes_client_submission``) and ``deliver_response`` plus the
display resolution both consult ``client_input_delivery_allowed`` on it.
"""
import dataclasses
import inspect
import types

import pytest

import gateway.session_ingress as session_ingress
from gateway.config import Platform
from gateway.display_config import client_input_delivery_allowed
from gateway.run import GatewayRunner


def _source(platform=Platform.DISCORD):
    return types.SimpleNamespace(platform=platform, chat_id="1")


def _cfg(**display):
    return {"display": display}


def _event(source=None, stamped=False):
    return types.SimpleNamespace(
        platform=(source or _source()).platform, message_id="abc", source=source or _source(),
        voice_reply_consumed=False, voice_text_mirror=False,
        **({"_hermes_client_submission": True} if stamped else {}),
    )


class _RecordingAdapter:
    """Fails loudly if a client turn ever reaches the send path."""

    def __init__(self):
        self.sent = []

    def _unwrap_ephemeral(self, response):
        return response, 0

    async def _extract_response_content(self, *a, **k):
        raise AssertionError("client turn reached the send path")

    async def _send_final_text(self, *a, **k):
        raise AssertionError("client turn reached the send path")

    async def _deliver_attachments(self, *a, **k):
        raise AssertionError("client turn reached the send path")


@pytest.mark.parametrize("platform, display, expected", [
    (Platform.DISCORD, {"platforms": {"discord": {"client_input_delivery": False}}}, False),
    (Platform.DISCORD, {"platforms": {"discord": {"client_input_delivery": "off"}}}, False),
    (Platform.DISCORD, {"platforms": {"discord": {"client_input_delivery": True}}}, True),
    (Platform.DISCORD, {}, True),
    (Platform.TELEGRAM, {"client_input_delivery": False}, False),
    (Platform.TELEGRAM, {"platforms": {"discord": {"client_input_delivery": False}}}, True),
    # Not a chat lane: the client IS the reader, so an answer always goes out.
    (Platform.LOCAL, {"client_input_delivery": False}, True),
    (Platform.API_SERVER, {"client_input_delivery": False}, True),
])
def test_resolution(platform, display, expected):
    assert client_input_delivery_allowed(_source(platform), _cfg(**display)) is expected


def test_resolution_defaults_to_delivering_without_config():
    assert client_input_delivery_allowed(_source(Platform.DISCORD), _cfg()) is True


def test_client_turn_answer_stays_off_the_chat(monkeypatch):
    monkeypatch.setattr("gateway.display_config.client_input_delivery_allowed",
                        lambda source, user_config=None: False)
    adapter = _RecordingAdapter()
    assert asyncio_run(session_ingress.deliver_response(adapter, _event(stamped=True), "sk", "the answer")) is True


def test_chat_turn_still_delivers(monkeypatch):
    """An unstamped event is a message from the chat: the gate must not touch it."""
    seen = {}

    @contextlib_asynccontextmanager
    async def _scopes(adapter, event):
        yield

    class _Adapter:
        def _unwrap_ephemeral(self, response):
            return response, 0

        async def _extract_response_content(self, *a, **k):
            seen["extracted"] = True
            return types.SimpleNamespace(text_content="hi", attachments=[])

        async def _send_final_text(self, *a, **k):
            seen["sent"] = True
            a[-1](types.SimpleNamespace(success=True))  # (event, session_key, text, metadata, voice, ttl, record)

        async def _deliver_attachments(self, *a, **k):
            seen["attachments"] = True

    monkeypatch.setattr("gateway.profile_scope_prefetch.prefetched_delivery_scopes", _scopes)
    monkeypatch.setattr("gateway.platforms.base._thread_metadata_for_event", lambda event: {})
    monkeypatch.setattr("gateway.platforms.base._mark_notify_metadata", lambda metadata: metadata)
    verdict = asyncio_run(session_ingress.deliver_response(_Adapter(), _event(), "sk", "the answer"))
    assert verdict is True
    assert seen == {"extracted": True, "sent": True, "attachments": True}


def test_progress_lanes_off_for_a_client_turn():
    """Every field the client-turn drop replaces must exist on the dataclass (a typo here would raise
    inside a live turn, not in review)."""
    disp = GatewayRunner._RunAgentDisplay(
        tool_progress_enabled=True, interim_assistant_messages_enabled=True, _thinking_enabled=True,
        _native_slack_task_cards=True, needs_progress_queue=True, _live_status_mode="full",
        _live_status_adapter=object(), log_mode_enabled=True, log_queue=object(),
    )
    quiet = dataclasses.replace(
        disp, tool_progress_enabled=False, _thinking_enabled=False, _native_slack_task_cards=False,
        needs_progress_queue=False, interim_assistant_messages_enabled=False, _live_status_mode="off",
        _live_status_adapter=None, log_mode_enabled=False,
    )
    assert (quiet.tool_progress_enabled, quiet.interim_assistant_messages_enabled,
            quiet._thinking_enabled, quiet.needs_progress_queue, quiet._live_status_mode,
            quiet._live_status_adapter, quiet.log_mode_enabled) == (False, False, False, False, "off", None, False)


def test_flag_is_plumbed_into_the_agent_run():
    from gateway.run import GatewayRunner as Runner
    assert "client_submission" in inspect.signature(Runner._run_agent_inner).parameters
    assert "client_submission" in inspect.signature(Runner._run_agent_display_settings).parameters


# --- tiny helpers so the module needs no pytest plugins ---
def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)


def contextlib_asynccontextmanager(fn):
    import contextlib
    return contextlib.asynccontextmanager(fn)
