"""WhatsApp owner detection.

The owner is the sender on the admin list of the chat's scope: ``allow_admin_from`` in a DM,
``group_allow_admin_from`` in a group. A listed phone also matches its LID
through the bridge's lid-mapping files, so a group that shows the owner only by LID recognizes them.
Permission to talk to the bot (``WHATSAPP_ALLOWED_USERS``) does not make anyone the owner. The durable inbound
envelope rebuilds the source without the verdict, so the turn settles it before anything renders it: an
``**Owner:**`` line in a single-user session, an owner-only ``[SYSTEM: sender NAME is the owner]`` marker
in a shared one, nothing without an admin list.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionContext, SessionSource, build_session_context_prompt, label_shared_sender
from gateway.session_envelope import restore_native_source
from hermes_constants import get_hermes_home

OWNER_PHONE, OWNER_LID, GUEST_PHONE = "15550001111", "900000000000001", "15550002222"
OWNER_JID = f"{OWNER_PHONE}@s.whatsapp.net"
GROUP = "120363001234567890@g.us"


@pytest.fixture(autouse=True)
def owner_lid_mapping():
    """The bridge has mapped the owner's phone to the owner's LID."""
    session_dir = get_hermes_home() / "platforms" / "whatsapp" / "session"
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / f"lid-mapping-{OWNER_PHONE}.json").write_text(json.dumps(OWNER_LID), encoding="utf-8")
    (session_dir / f"lid-mapping-{OWNER_LID}_reverse.json").write_text(json.dumps(OWNER_PHONE), encoding="utf-8")


def _runner(platform=Platform.WHATSAPP, **extra):
    """A gateway whose config.yaml block for *platform* holds *extra*."""
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, extra=extra)})
    runner.adapters = {}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    return runner


def _source(user_id, *, chat_type="dm", platform=Platform.WHATSAPP, is_owner=None):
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
    ({"allow_admin_from": [OWNER_PHONE], "group_allow_admin_from": [OWNER_PHONE]}, True, True),
    ({"allow_admin_from": [OWNER_PHONE], "group_allow_admin_from": []}, True, False),
    ({"group_allow_admin_from": [OWNER_PHONE]}, None, True),
    ({"allow_admin_from": ["*"], "group_allow_admin_from": ["*"]}, False, False),
    ({}, None, None),
])
def test_the_owner_is_on_the_admin_list_of_the_chats_scope(lists, in_dm, in_group):
    runner = _runner(**lists)
    assert _verdict(runner, _source(OWNER_JID)) is in_dm
    assert _verdict(runner, _source(OWNER_JID, chat_type="group")) is in_group


@pytest.mark.parametrize("listed, sender, expected", [
    (OWNER_PHONE, f"{OWNER_LID}@lid", True),
    (f"{OWNER_LID}@lid", OWNER_JID, True),
    (OWNER_PHONE, "900000000000999@lid", False),
])
def test_the_owner_matches_across_phone_and_lid(listed, sender, expected):
    runner = _runner(group_allow_admin_from=[listed])
    assert _verdict(runner, _source(sender, chat_type="group")) is expected


def test_permission_to_talk_to_the_bot_does_not_make_the_owner(monkeypatch):
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", f"{OWNER_PHONE},{GUEST_PHONE}")
    runner = _runner(allow_admin_from=[OWNER_PHONE], group_allow_admin_from=[OWNER_PHONE])
    for chat_type in ("dm", "group"):
        guest = _source(f"{GUEST_PHONE}@s.whatsapp.net", chat_type=chat_type)
        assert runner._is_user_authorized(guest)
        assert _verdict(runner, guest) is False


def test_the_receiving_profiles_admin_list_decides():
    """Two profiles served by one gateway name different owners; neither list leaks into the other."""
    runner = _runner(allow_admin_from=[OWNER_PHONE])
    runner.config.multiplex_profiles = True
    runner._profile_configs = {"work": _runner(allow_admin_from=[GUEST_PHONE]).config}

    def verdict(user_id, profile):
        source = _source(user_id)
        source.profile = profile
        runner._resolve_owner_status(source)
        return source.is_owner

    assert (verdict(OWNER_JID, None), verdict(f"{GUEST_PHONE}@s.whatsapp.net", None)) == (True, False)
    assert (verdict(OWNER_JID, "work"), verdict(f"{GUEST_PHONE}@s.whatsapp.net", "work")) == (False, True)
    assert verdict(OWNER_JID, "not-loaded") is False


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

    runner = _runner(allow_admin_from=[OWNER_PHONE])
    runner._hmwa_open_session = AsyncMock(return_value=(False, False))
    monkeypatch.setattr(approval_yolo, "restore_gateway_yolo", lambda *args, **kwargs: None)
    seen = []

    class _ContextBuilt(Exception):
        pass

    def capture(source, *args, **kwargs):
        seen.append(source.is_owner)
        raise _ContextBuilt

    monkeypatch.setattr(turn_prepare, "build_session_context", capture)
    restored = _through_envelope(_source(OWNER_JID, is_owner=True))
    assert restored.is_owner is None
    with pytest.raises(_ContextBuilt):
        await runner._hmwa_prepare_turn(MessageEvent(text="hi", source=restored), restored,
                                        SimpleNamespace(yolo=None), "key", "key", 1)
    assert seen == [True]


@pytest.mark.parametrize("is_owner, line", [(True, "**Owner:** yes"), (False, "**Owner:** no"), (None, None)])
def test_a_single_user_prompt_states_owner_status(is_owner, line):
    context = SessionContext(source=_source(OWNER_JID, is_owner=is_owner), connected_platforms=[Platform.WHATSAPP],
                             home_channels={})
    prompt = build_session_context_prompt(context)
    assert line in prompt if line else "**Owner:**" not in prompt


def test_a_shared_group_marks_only_the_owner():
    def label(user_id, is_owner):
        return label_shared_sender(_source(user_id, chat_type="group", is_owner=is_owner), "hi",
                                   group_sessions_per_user=False)

    assert label(OWNER_JID, True) == "[SYSTEM: sender Alice is the owner] [Alice] hi"
    assert label(f"{GUEST_PHONE}@s.whatsapp.net", False) == label(f"{GUEST_PHONE}@s.whatsapp.net", None) == "[Alice] hi"


def test_an_owner_flip_rekeys_only_the_single_user_prompt_pin():
    from gateway.run import GatewayRunner

    def key(is_owner, shared):
        source = _source(OWNER_JID, chat_type="group" if shared else "dm", is_owner=is_owner)
        context = SessionContext(source=source, connected_platforms=[Platform.WHATSAPP], home_channels={},
                                 shared_multi_user_session=shared)
        return GatewayRunner._ephemeral_change_key(context, False)

    assert key(True, False) != key(False, False)
    assert key(True, True) == key(False, True)
