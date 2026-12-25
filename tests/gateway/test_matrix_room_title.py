"""Matrix room rename when Hermes auto-titles a session.

Titling is two-stage (a derived slice of the user\u0027s words, then the model\u0027s version). The
Matrix lane, like the Telegram topic and Discord thread lanes, spends its rename on the model\u0027s
title only. One room is one session, so there is no binding to verify: the room the turn answers
in is the room to name. ``MatrixAdapter.set_room_title`` is best-effort — a bot without power to
name the room (the default for a guest invited into a private chat) returns False, never raises.
"""

import types

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.run_topics import GatewayTopicThreadsMixin
from gateway.run_turn_runner import TurnRunner


def _attach(source, runner_fields=None):
    """Attach the title callback through the REAL lane predicate and the given runner doubles."""
    renames: list = []
    runner = types.SimpleNamespace(
        _recover_discord_auto_thread_source=lambda src, key: src,
        _is_telegram_topic_lane=lambda src: False,
        _is_discord_auto_thread_lane=lambda src: False,
        _is_relay_discord_channel_lane=lambda src: False,
        _schedule_telegram_topic_title_rename=lambda src, sid, title: renames.append(("tg", title)),
        _schedule_discord_semantic_thread_rename=lambda src, sid, title: renames.append(("dc", title)),
        _schedule_matrix_room_title_rename=lambda src, sid, title: renames.append(("mx", title)),
        **(runner_fields or {}),
    )
    runner._is_matrix_room_lane = types.MethodType(GatewayRunner._is_matrix_room_lane, runner)
    holder = types.SimpleNamespace(
        _runner=runner,
        _attach_session_title_callback=TurnRunner._attach_session_title_callback,
    )
    agent = types.SimpleNamespace(session_id="sess-1")
    holder._attach_session_title_callback(
        holder, agent, types.SimpleNamespace(source=source, session_key="key-1"),
    )
    return agent, renames


def test_the_rename_waits_for_the_model_title():
    source = types.SimpleNamespace(platform=Platform.MATRIX, chat_id="!room:example.org")
    agent, renames = _attach(source)

    agent._on_session_title("fix the flaky auth test in log", "derived")
    assert renames == []

    agent._on_session_title("Fix flaky auth test", "llm")
    assert renames == [("mx", "Fix flaky auth test")]


def test_a_room_without_an_id_gets_no_callback():
    agent, renames = _attach(types.SimpleNamespace(platform=Platform.MATRIX, chat_id=""))
    assert not hasattr(agent, "_on_session_title")
    assert renames == []


def test_a_detached_route_is_not_renamed():
    """A conversation the chat moved past keeps its name: the route belongs to its current session."""
    source = types.SimpleNamespace(platform=Platform.MATRIX, chat_id="!room:example.org", detached_route="key-1")
    agent, _ = _attach(source)
    assert not hasattr(agent, "_on_session_title")


class _Adapter:
    def __init__(self, title_result=True, raise_type_error=False):
        self.calls: list[tuple[str, str]] = []
        self._title_result = title_result
        self._raise_type_error = raise_type_error

    async def set_room_title(self, chat_id, title):
        self.calls.append((chat_id, title))
        if self._raise_type_error:
            raise TypeError("signature drift")
        return self._title_result


def _rename_runner(adapter, disabled=False):
    class Runner:
        _is_matrix_room_lane = GatewayRunner._is_matrix_room_lane
        _sanitize_matrix_room_title = GatewayRunner._sanitize_matrix_room_title
        _rename_matrix_room_for_session_title = GatewayRunner._rename_matrix_room_for_session_title
        _matrix_room_auto_rename_disabled = GatewayRunner._matrix_room_auto_rename_disabled
        _delivery_adapter_for = lambda self, source: adapter

        def __init__(self):
            self.adapters = {Platform.MATRIX: adapter}

    return Runner()


@pytest.mark.anyio
@pytest.mark.parametrize("applied", [True, False])
async def test_rename_goes_to_the_room_the_turn_answers_in(applied):
    adapter = _Adapter(title_result=applied)
    source = types.SimpleNamespace(platform=Platform.MATRIX, chat_id="!room:example.org")

    await _rename_runner(adapter)._rename_matrix_room_for_session_title(
        source, "  Semantic   Session\nTitle ",
    )
    assert adapter.calls == [("!room:example.org", "Semantic Session Title")]


@pytest.mark.anyio
async def test_rename_never_propagates_adapter_errors():
    """The title is cosmetic: a broken adapter contract or a transport error stays best-effort."""
    source = types.SimpleNamespace(platform=Platform.MATRIX, chat_id="!room:example.org")

    class Broken(_Adapter):
        async def set_room_title(self, chat_id, title):
            raise RuntimeError("M_FORBIDDEN")

    await _rename_runner(Broken())._rename_matrix_room_for_session_title(source, "Title")
    await _rename_runner(_Adapter(raise_type_error=True))._rename_matrix_room_for_session_title(source, "Title")


def test_operator_can_disable_the_room_rename():
    """``extra.disable_room_auto_rename`` keeps hand-named rooms as they are (Telegram\u0027s kill-switch)."""
    on = types.SimpleNamespace(config=PlatformConfig(enabled=True, extra={}))
    off = types.SimpleNamespace(config=PlatformConfig(enabled=True, extra={"disable_room_auto_rename": True}))
    source = types.SimpleNamespace(platform=Platform.MATRIX, chat_id="!room:example.org")
    assert _rename_runner(on)._matrix_room_auto_rename_disabled(source) is False
    assert _rename_runner(off)._matrix_room_auto_rename_disabled(source) is True


def test_room_titles_are_capped():
    sanitize = GatewayTopicThreadsMixin._sanitize_matrix_room_title
    assert sanitize(None, "  a \n b  ") == "a b"  # the mixin's method, unbound
    assert sanitize(None, "x" * 300) == "x" * 97 + "..."


# ── adapter ────────────────────────────────────────────────────────────────────────────────


def _make_adapter():
    from plugins.platforms.matrix.adapter import EventType, MatrixAdapter

    config = PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@hermes:example.org"},
    )
    return MatrixAdapter(config), EventType


@pytest.mark.anyio
async def test_set_room_title_sends_a_room_name_event():
    adapter, EventType = _make_adapter()
    sent: list = []

    class Client:
        async def send_state_event(self, room_id, event_type, content, state_key=""):
            sent.append((room_id, event_type, content, state_key))
            return "$event"

    adapter._client = Client()
    assert await adapter.set_room_title("!room:example.org", "  Fix   flaky\ntest ") is True
    [(room_id, event_type, content, state_key)] = sent
    assert (room_id, content, state_key) == ("!room:example.org", {"name": "Fix flaky test"}, "")
    assert event_type in ("m.room.name", EventType.ROOM_NAME)


@pytest.mark.anyio
async def test_set_room_title_is_best_effort():
    adapter, _ = _make_adapter()
    assert await adapter.set_room_title("!room:example.org", "Title") is False  # no client
    assert await adapter.set_room_title("", "Title") is False
    assert await adapter.set_room_title("!room:example.org", "   ") is False

    class Forbidden:
        async def send_state_event(self, *args, **kwargs):
            raise RuntimeError("M_FORBIDDEN: bot lacks power to name the room")

    adapter._client = Forbidden()
    assert await adapter.set_room_title("!room:example.org", "Title") is False
