"""Signal owner detection.

The owner is the sender on the admin list of the chat's scope: ``allow_admin_from`` in a DM,
``group_allow_admin_from`` in a group. A sender who hides their number is
listed by UUID.
Permission to talk to the bot (``SIGNAL_ALLOWED_USERS``) does not make anyone the owner. The durable inbound
envelope rebuilds the source without the verdict, so the turn settles it before anything renders it: an
``**Owner:**`` line in a single-user session, an owner-only ``[SYSTEM: sender NAME is the owner]`` marker
in a shared one, nothing without an admin list.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionContext, SessionSource, build_session_context_prompt, label_shared_sender
from gateway.session_envelope import restore_native_source

OWNER, GUEST = "+15550001111", "+15550002222"
OWNER_UUID = "0b8e2c1a-1111-4222-8333-444455556666"
GROUP = "group:g1"


def _runner(platform=Platform.SIGNAL, **extra):
    """A gateway whose config.yaml block for *platform* holds *extra*."""
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, extra=extra)})
    runner.adapters = {}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    return runner


def _source(user_id, *, chat_type="dm", platform=Platform.SIGNAL, is_owner=None):
    source = SessionSource(platform=platform, chat_id=user_id if chat_type == "dm" else GROUP, chat_type=chat_type,
                           user_id=user_id, user_name="Alice")
    source.is_owner = is_owner  # a per-turn verdict, never a constructor argument
    return source


def _through_envelope(source):
    """The source a turn runs on: encoded into the durable inbound envelope and restored."""
    return restore_native_source({"text": "hi", "native_text_v1": {"source": {**source.to_dict(), "is_bot": False}}})


def _verdict(runner, source):
    restored = _through_envelope(source)
    runner._resolve_owner_status(restored)
    return restored.is_owner


@pytest.mark.parametrize("lists, in_dm, in_group", [
    ({"allow_admin_from": [OWNER], "group_allow_admin_from": [OWNER]}, True, True),
    ({"allow_admin_from": [OWNER], "group_allow_admin_from": []}, True, False),
    ({"group_allow_admin_from": [OWNER]}, None, True),
    ({"allow_admin_from": ["*"], "group_allow_admin_from": ["*"]}, False, False),
    ({}, None, None),
])
def test_the_owner_is_on_the_admin_list_of_the_chats_scope(lists, in_dm, in_group):
    runner = _runner(**lists)
    assert _verdict(runner, _source(OWNER)) is in_dm
    assert _verdict(runner, _source(OWNER, chat_type="group")) is in_group


def test_an_owner_who_hides_the_number_is_listed_by_uuid():
    runner = _runner(group_allow_admin_from=[OWNER, OWNER_UUID])
    assert _verdict(runner, _source(OWNER_UUID, chat_type="group")) is True
    assert _verdict(runner, _source("9f1d0c2b-aaaa-4bbb-8ccc-ddddeeeeffff", chat_type="group")) is False


def test_permission_to_talk_to_the_bot_does_not_make_the_owner(monkeypatch):
    monkeypatch.setenv("SIGNAL_ALLOWED_USERS", f"{OWNER},{GUEST}")
    runner = _runner(allow_admin_from=[OWNER], group_allow_admin_from=[OWNER])
    for chat_type in ("dm", "group"):
        guest = _source(GUEST, chat_type=chat_type)
        assert runner._is_user_authorized(guest)
        assert _verdict(runner, guest) is False


def test_the_receiving_profiles_admin_list_decides():
    """Two profiles served by one gateway name different owners; neither list leaks into the other."""
    runner = _runner(allow_admin_from=[OWNER])
    runner.config.multiplex_profiles = True
    runner._profile_configs = {"work": _runner(allow_admin_from=[GUEST]).config}

    def verdict(user_id, profile):
        source = _source(user_id)
        source.profile = profile
        runner._resolve_owner_status(source)
        return source.is_owner

    assert (verdict(OWNER, None), verdict(GUEST, None)) == (True, False)
    assert (verdict(OWNER, "work"), verdict(GUEST, "work")) == (False, True)
    assert verdict(OWNER, "not-loaded") is False


def test_other_platforms_get_no_verdict():
    runner = _runner(Platform.TELEGRAM, allow_admin_from=["1"])
    source = _source("1", platform=Platform.TELEGRAM)
    runner._resolve_owner_status(source)
    assert source.is_owner is None


@pytest.mark.asyncio
async def test_the_turn_settles_owner_status_before_building_the_context_prompt(monkeypatch):
    """The envelope drops the verdict; ``_hmwa_prepare_turn`` must settle it first."""
    import gateway.run_turn_prepare as turn_prepare
    from approval import yolo as approval_yolo

    runner = _runner(allow_admin_from=[OWNER])
    runner._hmwa_open_session = AsyncMock(return_value=(False, False))
    monkeypatch.setattr(approval_yolo, "restore_gateway_yolo", lambda *args, **kwargs: None)
    seen = []

    class _ContextBuilt(Exception):
        pass

    def capture(source, *args, **kwargs):
        seen.append(source.is_owner)
        raise _ContextBuilt

    monkeypatch.setattr(turn_prepare, "build_session_context", capture)
    restored = _through_envelope(_source(OWNER, is_owner=True))
    assert restored.is_owner is None
    with pytest.raises(_ContextBuilt):
        await runner._hmwa_prepare_turn(MessageEvent(text="hi", source=restored), restored,
                                        SimpleNamespace(yolo=None), "key", "key", 1)
    assert seen == [True]


@pytest.mark.parametrize("is_owner, line", [(True, "**Owner:** yes"), (False, "**Owner:** no"), (None, None)])
def test_a_single_user_prompt_states_owner_status(is_owner, line):
    context = SessionContext(source=_source(OWNER, is_owner=is_owner), connected_platforms=[Platform.SIGNAL],
                             home_channels={})
    prompt = build_session_context_prompt(context)
    assert line in prompt if line else "**Owner:**" not in prompt


def test_a_shared_group_marks_only_the_owner():
    def label(user_id, is_owner):
        return label_shared_sender(_source(user_id, chat_type="group", is_owner=is_owner), "hi",
                                   group_sessions_per_user=False)

    assert label(OWNER, True) == "[SYSTEM: sender Alice is the owner] [Alice] hi"
    assert label(GUEST, False) == label(GUEST, None) == "[Alice] hi"


def test_an_owner_flip_rekeys_only_the_single_user_prompt_pin():
    from gateway.run import GatewayRunner

    def key(is_owner, shared):
        source = _source(OWNER, chat_type="group" if shared else "dm", is_owner=is_owner)
        context = SessionContext(source=source, connected_platforms=[Platform.SIGNAL], home_channels={},
                                 shared_multi_user_session=shared)
        return GatewayRunner._ephemeral_change_key(context, False)

    assert key(True, False) != key(False, False)
    assert key(True, True) == key(False, True)
