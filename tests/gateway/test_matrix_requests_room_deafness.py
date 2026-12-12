"""REQUESTS-room deafness gate (t_ead14519).

In a REQUESTS-class room the adapter must be deaf to everything except the
authority's traffic: an authority message counts when it lands in a thread this
adapter has participated in (unmentioned replies to approval asks) or explicitly
mentions the bot via MSC3952 ``m.mentions.user_ids``. Every other sender — above
all other agents, even when they mention this bot — is dropped before any turn
is created, so bridge echoes can no longer re-arm seats (the wake-loop of
requests-room Rule 7) and silence-marker rejections stop firing on noise.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


REQ_ROOM = "!req:example.org"
OTHER_ROOM = "!other:example.org"
BOT = "@bot:example.org"
AGENT = "@rorschach:example.org"
AUTHORITY = "@evan:example.org"


def _make_ctx_adapter(**extra):
    """Adapter wired just deep enough to exercise ``_resolve_message_context``."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    extra.setdefault("homeserver", "https://matrix.example.org")
    extra.setdefault("user_id", BOT)
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra=extra))
    adapter._user_id = BOT
    adapter._is_dm_room = AsyncMock(return_value=False)
    adapter._resolve_room_identity = AsyncMock(
        return_value=SimpleNamespace(display_name="Requests", room_topic=None, server_name=None))
    adapter._get_display_name = AsyncMock(return_value="Evan")
    adapter._background_read_receipt = MagicMock()
    return adapter


def _mark_thread(adapter, root: str) -> None:
    adapter._threads._threads[root] = None  # membership only; never touches disk


def _thread_relates(root: str) -> dict:
    return {"rel_type": "m.thread", "event_id": root}


def _text(body: str, *, mentions_self: bool = False) -> dict:
    content = {"msgtype": "m.text", "body": body}
    if mentions_self:
        content["m.mentions"] = {"user_ids": [BOT]}
    return content


async def _ctx(adapter, room_id: str, sender: str, body: str, content: dict, relates: dict):
    return await adapter._resolve_message_context(room_id, sender, "$evt1", body, content, relates)


class TestContractResolution:
    def test_no_contract_means_legacy(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.delenv("REQUESTS_EVAN_MXID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter()
        assert adapter._requests_room_id == ""
        assert adapter._requests_deaf is True  # armed, but dormant without a room

    def test_explicit_extra_room_wins(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        state = tmp_path / "state"
        state.mkdir()
        (state / "requests-room.json").write_text(
            json.dumps({"room_id": "!from-state:example.org"}), encoding="utf-8")
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id="!explicit:example.org")
        assert adapter._requests_room_id == "!explicit:example.org"

    def test_room_from_state_file_contract(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        state = tmp_path / "state"
        state.mkdir()
        (state / "requests-room.json").write_text(
            json.dumps({"room_id": REQ_ROOM, "authority": AUTHORITY}), encoding="utf-8")
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter()
        assert adapter._requests_room_id == REQ_ROOM

    def test_env_room_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MATRIX_REQUESTS_ROOM_ID", "!envroom:example.org")
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter()
        assert adapter._requests_room_id == "!envroom:example.org"

    def test_authority_defaults_to_allowed_evan_and_prefix_matches(self, tmp_path, monkeypatch):
        monkeypatch.delenv("REQUESTS_EVAN_MXID", raising=False)
        adapter = _make_ctx_adapter(allowed_users=f"{AGENT},{AUTHORITY}")
        assert adapter._is_requests_authority(AUTHORITY)
        assert adapter._is_requests_authority(AUTHORITY.upper().replace("@EVAN", "@evan"))
        assert not adapter._is_requests_authority(AGENT)

    def test_authority_env_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("REQUESTS_EVAN_MXID", "@boss:example.org")
        adapter = _make_ctx_adapter(allowed_users=AGENT)
        assert adapter._is_requests_authority("@boss:example.org")
        assert not adapter._is_requests_authority(AGENT)

    def test_authority_prefix_fallback_without_allowed_evans(self, tmp_path, monkeypatch):
        monkeypatch.delenv("REQUESTS_EVAN_MXID", raising=False)
        adapter = _make_ctx_adapter(allowed_users=AGENT)
        assert adapter._is_requests_authority("@evan:example.org")  # bare @evan prefix fallback
        assert adapter._is_requests_authority("@evan-alt:example.org")
        assert not adapter._is_requests_authority("@evildoer:example.org")  # prefix is '@evan:' or exact


class TestStrictHearing:
    @pytest.mark.asyncio
    async def test_agent_mention_in_known_thread_dropped(self, tmp_path, monkeypatch):
        """The wake-loop hole: an agent @mentions us inside a thread we touched. Deaf."""
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, thread_require_mention=True)
        _mark_thread(adapter, "$root")
        content = _text("hey @bot look at this", mentions_self=True)
        assert await _ctx(adapter, REQ_ROOM, AGENT, content["body"], content, _thread_relates("$root")) is None

    @pytest.mark.asyncio
    async def test_agent_plain_message_dropped(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM)
        assert await _ctx(adapter, REQ_ROOM, AGENT, "chatter", _text("chatter"), {}) is None

    @pytest.mark.asyncio
    async def test_drop_logs_with_reason(self, tmp_path, monkeypatch, caplog):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM)
        content = _text("ping @bot", mentions_self=True)
        with caplog.at_level("INFO"):
            assert await _ctx(adapter, REQ_ROOM, AGENT, content["body"], content, {}) is None
        assert any("requests-room" in rec.message for rec in caplog.records)

    @pytest.mark.asyncio
    async def test_authority_in_participated_thread_heard_without_mention(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, allowed_users=AUTHORITY)
        _mark_thread(adapter, "$root")
        content = _text("approve")
        result = await _ctx(adapter, REQ_ROOM, AUTHORITY, "approve", content, _thread_relates("$root"))
        assert result is not None
        assert result[0] == "approve"

    @pytest.mark.asyncio
    async def test_authority_root_mention_heard(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, allowed_users=AUTHORITY)
        content = _text("@bot stand down", mentions_self=True)
        result = await _ctx(adapter, REQ_ROOM, AUTHORITY, content["body"], content, {})
        assert result is not None

    @pytest.mark.asyncio
    async def test_authority_plain_root_noise_dropped(self, tmp_path, monkeypatch):
        """H3: unmentioned authority chatter must not create a turn (kills [SILENT] waste)."""
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, allowed_users=AUTHORITY)
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None

    @pytest.mark.asyncio
    async def test_authority_in_foreign_thread_dropped(self, tmp_path, monkeypatch):
        """A thread this adapter never touched is not ours to hear, even for the authority."""
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, allowed_users=AUTHORITY)
        content = _text("approve")
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "approve", content, _thread_relates("$other")) is None

    @pytest.mark.asyncio
    async def test_free_room_flag_does_not_pierce_deafness(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, free_response_rooms=REQ_ROOM)
        content = _text("echo @bot", mentions_self=True)
        assert await _ctx(adapter, REQ_ROOM, AGENT, content["body"], content, {}) is None


class TestBlastRadius:
    @pytest.mark.asyncio
    async def test_other_rooms_keep_legacy_thread_gating(self, tmp_path, monkeypatch):
        """Same event in a non-requests room behaves exactly as before: agent mention in a
        known bot thread is heard (thread_require_mention satisfied)."""
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM, thread_require_mention=True)
        _mark_thread(adapter, "$root")
        content = _text("hey @bot", mentions_self=True)
        result = await _ctx(adapter, OTHER_ROOM, AGENT, content["body"], content, _thread_relates("$root"))
        assert result is not None

    @pytest.mark.asyncio
    async def test_deafness_can_be_switched_off(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(
            requests_room_id=REQ_ROOM, requests_room_deafness=False, thread_require_mention=True)
        _mark_thread(adapter, "$root")
        content = _text("hey @bot", mentions_self=True)
        result = await _ctx(adapter, REQ_ROOM, AGENT, content["body"], content, _thread_relates("$root"))
        assert result is not None

    def test_voice_never_parks_in_requests_room(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        adapter = _make_ctx_adapter(requests_room_id=REQ_ROOM)
        voice = {"msgtype": "m.audio", "org.matrix.msc3245.voice": {}}
        assert adapter._voice_may_park(REQ_ROOM, "", voice, {}, False) is False
        # same voice elsewhere still parks (bare mention may follow)
        assert adapter._voice_may_park(OTHER_ROOM, "", voice, {}, False) is True


def _echo(event_id: str, *, sender: str = BOT, room: str = REQ_ROOM, content: dict | None = None):
    """A /sync timeline echo of an event (mautrix delivers our own account's
    out-of-band sends back through this same handler)."""
    return SimpleNamespace(room_id=room, sender=sender, event_id=event_id,
                           content=content if content is not None else _text("What: approval? Why: test."))


def _arm(tmp_path, monkeypatch, **extra):
    monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
    monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
    extra.setdefault("allowed_users", AUTHORITY)
    return _make_ctx_adapter(requests_room_id=REQ_ROOM, **extra)


class TestScriptRootedAskThreads:
    """t_05dbe1d3: requests_send.py files an ask with the SAME Matrix account as the
    adapter but straight against the client API, so the root never passes through the
    send path and its thread id never enters ``_threads``. The authority's plain
    thread reply was then dropped silently (live loss: event $Ma75i7K3_EfQhMMse8Q51M4nGG846fLpROHa-63SdaM,
    2026-12-11 23:11:02 UTC). Fix contract: the /sync echo of an own-account message
    in the requests room marks its thread identity in the participation tracker, so
    ``_requests_room_may_hear`` hears the authority in threads this ACCOUNT speaks in.
    """

    @pytest.mark.asyncio
    async def test_own_root_echo_learns_thread_membership(self, tmp_path, monkeypatch):
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$scriptroot"))
        assert "$scriptroot" in adapter._threads

    @pytest.mark.asyncio
    async def test_authority_plain_reply_in_script_rooted_thread_delivered(self, tmp_path, monkeypatch):
        """The incident replayed: script-rooted thread, authority answers plainly (no
        MSC3952 mention) — the verdict must reach the session, not die at the gate."""
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$scriptroot"))
        result = await _ctx(adapter, REQ_ROOM, AUTHORITY, "go", _text("go"), _thread_relates("$scriptroot"))
        assert result is not None
        assert result[0] == "go"

    @pytest.mark.asyncio
    async def test_agent_plain_reply_in_script_rooted_thread_stays_deaf(self, tmp_path, monkeypatch):
        """Anti-loop contract holds even after the root is learned: thread membership
        never widens WHO is audible — only the authority arm decides that."""
        adapter = _arm(tmp_path, monkeypatch, allowed_users=f"{AUTHORITY},{AGENT}")
        await adapter._on_room_message(_echo("$scriptroot"))
        assert await _ctx(adapter, REQ_ROOM, AGENT, "ping", _text("ping"),
                          _thread_relates("$scriptroot")) is None

    @pytest.mark.asyncio
    async def test_agent_mention_in_script_rooted_thread_stays_deaf(self, tmp_path, monkeypatch):
        adapter = _arm(tmp_path, monkeypatch, allowed_users=f"{AUTHORITY},{AGENT}")
        await adapter._on_room_message(_echo("$scriptroot"))
        content = _text("hey @bot", mentions_self=True)
        assert await _ctx(adapter, REQ_ROOM, AGENT, content["body"], content,
                          _thread_relates("$scriptroot")) is None

    @pytest.mark.asyncio
    async def test_foreign_root_echo_not_learned(self, tmp_path, monkeypatch):
        """Another agent's root is not our thread; learning it would route the
        authority's verdict to the wrong seat."""
        adapter = _arm(tmp_path, monkeypatch, allowed_users=f"{AUTHORITY},{AGENT}")
        adapter._is_allowed_matrix_room_event = AsyncMock(return_value=True)
        await adapter._on_room_message(_echo("$foreignroot", sender=AGENT))
        assert "$foreignroot" not in adapter._threads

    @pytest.mark.asyncio
    async def test_own_echo_in_other_room_not_learned(self, tmp_path, monkeypatch):
        """Blast radius: only the requests room learns; legacy rooms keep their exact
        require_mention semantics (an out-of-band send there must not open a free lane)."""
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$otherroot", room=OTHER_ROOM))
        assert "$otherroot" not in adapter._threads

    @pytest.mark.asyncio
    async def test_deafness_off_skips_learning(self, tmp_path, monkeypatch):
        """requests_room_deafness=false restores fully legacy behavior — including no
        new thread marks from own echoes."""
        adapter = _arm(tmp_path, monkeypatch, requests_room_deafness=False)
        await adapter._on_room_message(_echo("$scriptroot"))
        assert "$scriptroot" not in adapter._threads

    @pytest.mark.asyncio
    async def test_own_reaction_echo_not_learned(self, tmp_path, monkeypatch):
        reaction = {"msgtype": "m.reaction", "body": "\u2753",
                    "m.relates_to": {"rel_type": "m.annotation", "event_id": "$asked", "key": "\u2753"}}
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$re", content=reaction))
        assert "$re" not in adapter._threads and "$asked" not in adapter._threads

    @pytest.mark.asyncio
    async def test_own_edit_echo_not_learned(self, tmp_path, monkeypatch):
        edit = {"msgtype": "m.text", "body": "* fixed", "m.formatted_body": "* fixed",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$orig"}}
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$edit", content=edit))
        assert "$edit" not in adapter._threads and "$orig" not in adapter._threads

    @pytest.mark.asyncio
    async def test_own_thread_reply_echo_marks_root_not_reply(self, tmp_path, monkeypatch):
        reply = {"msgtype": "m.text", "body": "note",
                 "m.relates_to": {"rel_type": "m.thread", "event_id": "$r0", "is_falling_back": True},
                 "m.in_reply_to": {"event_id": "$r0"}}
        adapter = _arm(tmp_path, monkeypatch)
        await adapter._on_room_message(_echo("$reply1", content=reply))
        assert "$r0" in adapter._threads and "$reply1" not in adapter._threads

    @pytest.mark.asyncio
    async def test_stale_own_echo_learns_despite_startup_grace(self, tmp_path, monkeypatch):
        """Restart-resume: the ask root sent while the gateway was down arrives as
        backfill older than the startup grace window — it must still be learned
        (learning runs before the grace filter, so a restarted adapter keeps the
        hearing contract for asks that predate it)."""
        adapter = _arm(tmp_path, monkeypatch)
        adapter._startup_ts = 2_000_000_000.0
        stale = _echo("$oldroot")
        stale.origin_server_ts = 1_000_000_000_000  # ms, ~31 years before "startup"
        await adapter._on_room_message(stale)
        assert "$oldroot" in adapter._threads

    @pytest.mark.asyncio
    async def test_unresolved_user_id_does_not_learn(self, tmp_path, monkeypatch):
        """_is_self_sender fails closed (claims every sender is us) while our own MXID
        is unresolved; the learner must never guess ownership from that signal."""
        adapter = _arm(tmp_path, monkeypatch)
        adapter._user_id = ""
        await adapter._on_room_message(_echo("$any"))
        assert "$any" not in adapter._threads
