"""Matrix reaction input (t_2f2f190c): 👍/👎 approval aliases + opt-in reaction→message routing.

A Matrix ``m.reaction`` from a human used to reach exactly the three prompt consumers
(approval / model picker / choice picker); anything else was logged and dropped, so a 👍
never resolved an approval and never became a message. This suite pins the two fixes:

1. 👍 = ``once`` and 👎 = ``deny`` as approval-card aliases (ships ON; every existing
   guard — expiry, requester binding, approvals.approvers, offered-tier — must keep
   holding, including the Deny-only card contract).
2. ``matrix.reaction_triggers`` (default OFF, mirroring ``slack.reaction_triggers``)
   routes a human reaction as a synthetic ``reaction:added:<emoji>`` message into the
   reacted-to thread through the normal inbound gates: bot's own reactions never route,
   lifecycle markers (👀/✅/❌/❓) never route, the REQUESTS room stays deaf to anyone but
   its authority, and pickers keep consuming their own targets untouched.
"""
from __future__ import annotations
# pyright: reportAttributeAccessIssue=false
# The adapters here are wired by assigning AsyncMocks onto adapter attributes; the runtime
# asserts on those mocks (standard practice across tests/gateway/test_matrix_*.py).

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig

BOT = "@bot:example.org"
AUTHORITY = "@evan:example.org"
STRANGER = "@stranger:example.org"
REQ_ROOM = "!req:example.org"
ROOM = "!room:example.org"


@pytest.fixture(autouse=True)
def _clean_matrix_env(monkeypatch):
    for var in ("MATRIX_REACTION_TRIGGERS", "MATRIX_REACTION_TRIGGER_TARGET",
                "MATRIX_ALLOWED_USERS", "MATRIX_REQUESTS_ROOM_ID", "REQUESTS_EVAN_MXID"):
        monkeypatch.delenv(var, raising=False)


def _adapter(**extra):
    """Adapter wired just deep enough to run reactions through the real inbound gates
    (same shape as tests/gateway/test_matrix_requests_room_deafness.py)."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    extra.setdefault("homeserver", "https://matrix.example.org")
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra=extra))
    adapter._user_id = BOT
    adapter._is_dm_room = AsyncMock(return_value=False)
    adapter._resolve_room_identity = AsyncMock(
        return_value=SimpleNamespace(display_name="Room", room_topic=None, server_name=None))
    adapter._get_display_name = AsyncMock(return_value="Evan")
    adapter._background_read_receipt = MagicMock()
    adapter.send = AsyncMock(return_value=None)
    adapter.handle_message = AsyncMock()
    return adapter


def _reaction(key: str, sender: str = AUTHORITY, *, reacts_to="$target", room=ROOM, event_id="$react1",
              timestamp=0):
    return SimpleNamespace(
        sender=sender, event_id=event_id, room_id=room, timestamp=timestamp,
        content={"m.relates_to": {"event_id": reacts_to, "key": key}},
    )


def _client_with_origin(sender, *, content=None, error=None):
    """Fake mautrix client: get_event returns a deserialized Event for the reacted-to id
    (or raises ``error``)."""
    event = SimpleNamespace(sender=sender, content=content if content is not None else {})
    get_event = AsyncMock(side_effect=error) if error else AsyncMock(return_value=event)
    return SimpleNamespace(get_event=get_event)


def _capture_context(adapter, sink: dict):
    """Wrap ``_resolve_message_context`` so a test can read the synthetic content/relates_to
    the routing built, while the real gating still runs."""
    real = adapter._resolve_message_context

    async def _spy(room_id, sender, event_id, body, source_content, relates_to, *a, **k):
        sink["body"] = body
        sink["content"] = source_content
        sink["relates_to"] = relates_to
        return await real(room_id, sender, event_id, body, source_content, relates_to, *a, **k)

    adapter._resolve_message_context = _spy


def _approval_prompt(cls, **kw):
    from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
    defaults = dict(session_key="sess-1", chat_id=ROOM, message_id="$target", request_id="req-1")
    defaults.update(kw)
    return cls(**defaults)


class TestApprovalReactionAliases:
    """👍/👎 join the approval map as once/deny with every existing guard untouched."""

    async def _resolve_with(self, key, *, adapter=None, prompt=None, sender=AUTHORITY):
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        adapter = adapter or _adapter()
        adapter._allowed_user_ids = {sender}
        prompt = prompt or _approval_prompt(_MatrixApprovalPrompt)
        adapter._approval_prompts_by_event["$target"] = prompt
        adapter._approval_prompt_by_session["sess-1"] = "$target"
        with patch("tools.approval.resolve_gateway_approval_card", return_value=1) as resolve, \
                patch("plugins.platforms.matrix.adapter.approval_refusal", return_value=None):
            await adapter._on_reaction(_reaction(key, sender=sender))
        return adapter, prompt, resolve

    @pytest.mark.asyncio
    async def test_thumbs_up_approves_once(self):
        _a, prompt, resolve = await self._resolve_with("\U0001f44d")
        resolve.assert_called_once_with("sess-1", "once", "req-1", actor_id=AUTHORITY,
                                        extra=_a.config.extra)
        assert prompt.resolved is True

    @pytest.mark.asyncio
    async def test_thumbs_down_denies(self):
        _a, _p, resolve = await self._resolve_with("\U0001f44e")
        resolve.assert_called_once()
        assert resolve.call_args.args[1] == "deny"

    @pytest.mark.asyncio
    async def test_thumbs_up_on_deny_only_card_keeps_card_live(self):
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        card = _approval_prompt(_MatrixApprovalPrompt, offered=("deny",))
        adapter, prompt, resolve = await self._resolve_with("\U0001f44d", prompt=card)
        resolve.assert_not_called()
        assert prompt.resolved is False
        assert "$target" in adapter._approval_prompts_by_event
        adapter.send.assert_awaited()  # invalid-reaction feedback, card stays open

    @pytest.mark.asyncio
    async def test_thumbs_down_on_deny_only_card_denies(self):
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        card = _approval_prompt(_MatrixApprovalPrompt, offered=("deny",))
        _a, _p, resolve = await self._resolve_with("\U0001f44e", prompt=card)
        resolve.assert_called_once()
        assert resolve.call_args.args[1] == "deny"

    @pytest.mark.asyncio
    async def test_thumbs_up_by_non_requester_refused(self):
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        card = _approval_prompt(_MatrixApprovalPrompt, requester_user_id=AUTHORITY)
        adapter = _adapter()
        adapter._allowed_user_ids = {AUTHORITY, STRANGER}
        adapter._approval_prompts_by_event["$target"] = card
        adapter._approval_prompt_by_session["sess-1"] = "$target"
        with patch("tools.approval.resolve_gateway_approval_card", return_value=1) as resolve:
            await adapter._on_reaction(_reaction("\U0001f44d", sender=STRANGER))
        resolve.assert_not_called()
        assert card.resolved is False

    @pytest.mark.asyncio
    async def test_thumbs_up_by_non_approver_refused_by_approvals_list(self):
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        card = _approval_prompt(_MatrixApprovalPrompt)
        adapter = _adapter()
        adapter._allowed_user_ids = {STRANGER}
        adapter._approval_prompts_by_event["$target"] = card
        with patch("tools.approval.resolve_gateway_approval_card", return_value=1) as resolve, \
                patch("plugins.platforms.matrix.adapter.approval_refusal", return_value=AUTHORITY):
            await adapter._on_reaction(_reaction("\U0001f44d", sender=STRANGER))
        resolve.assert_not_called()
        assert card.resolved is False

    @pytest.mark.asyncio
    async def test_approval_card_reaction_never_dual_routes(self):
        """With triggers ON, a consumed approval reaction must NOT also become a message."""
        from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt
        adapter = _adapter(reaction_triggers="\U0001f44d")
        adapter._allowed_user_ids = {AUTHORITY}
        prompt = _approval_prompt(_MatrixApprovalPrompt)
        adapter._approval_prompts_by_event["$target"] = prompt
        adapter._approval_prompt_by_session["sess-1"] = "sess-1"
        adapter._client = _client_with_origin(BOT)
        with patch("tools.approval.resolve_gateway_approval_card", return_value=1), \
                patch("plugins.platforms.matrix.adapter.approval_refusal", return_value=None):
            await adapter._on_reaction(_reaction("\U0001f44d"))
        adapter.handle_message.assert_not_awaited()


class TestTriggerConfig:
    """``matrix.reaction_triggers`` opt-in parsing mirrors Slack: None = off (default)."""

    def _triggers(self, **extra):
        return _adapter(**extra)._reaction_triggers()

    def test_default_disabled(self):
        assert self._triggers() is None

    def test_false_strings_disabled(self):
        for raw in (False, "false", "0", "no", "off", ""):
            assert self._triggers(reaction_triggers=raw) is None, raw

    def test_true_is_empty_set_all_emoji(self):
        assert self._triggers(reaction_triggers=True) == set()
        assert self._triggers(reaction_triggers="all") == set()

    def test_list_allowlist(self):
        assert self._triggers(reaction_triggers=["👍", ":+1:"]) == {"👍", "+1"}

    def test_csv_allowlist(self):
        assert self._triggers(reaction_triggers="👍, 🎉") == {"👍", "🎉"}

    def test_env_when_extra_absent(self, monkeypatch):
        monkeypatch.setenv("MATRIX_REACTION_TRIGGERS", "👍")
        assert _adapter()._reaction_triggers() == {"👍"}

    def test_extra_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("MATRIX_REACTION_TRIGGERS", "👍")
        assert _adapter(reaction_triggers="🎉")._reaction_triggers() == {"🎉"}

    def test_target_default_empty(self):
        assert _adapter()._reaction_trigger_target() == ("", "")

    def test_target_room_only(self):
        assert _adapter(reaction_trigger_target="!here:example.org")._reaction_trigger_target() \
            == ("!here:example.org", "")

    def test_target_room_and_thread_env(self, monkeypatch):
        monkeypatch.setenv("MATRIX_REACTION_TRIGGER_TARGET", "!here:example.org|$thread")
        assert _adapter()._reaction_trigger_target() == ("!here:example.org", "$thread")


class TestReactionInputRouting:
    """Opt-in human-reaction → synthetic message routing with anti-echo exclusions."""

    async def _react(self, adapter, key, sender=AUTHORITY, **kw):
        await adapter._on_reaction(_reaction(key, sender=sender, **kw))

    @pytest.mark.asyncio
    async def test_dropped_by_default(self):
        adapter = _adapter()
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_not_awaited()
        adapter._client.get_event.assert_not_awaited()  # off = zero extra API traffic

    @pytest.mark.asyncio
    async def test_own_reaction_never_routes(self):
        adapter = _adapter(reaction_triggers="all")
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d", sender=BOT)
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_lifecycle_markers_never_route_even_when_allowlisted(self):
        for emoji in ("👀", "✅", "❌", "❓"):
            adapter = _adapter(reaction_triggers=emoji)
            adapter._allowed_user_ids = {AUTHORITY}
            adapter._client = _client_with_origin(BOT)
            await self._react(adapter, emoji)
            adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_own_message_routes_with_threading_contract(self):
        adapter = _adapter(reaction_triggers="\U0001f44d")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(BOT)
        sink: dict = {}
        _capture_context(adapter, sink)
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.text == "reaction:added:\U0001f44d"
        assert event.source.user_id == AUTHORITY
        assert event.source.thread_id == "$target"       # reacted-to message is the thread root
        assert event.reply_to_message_id == "$target"
        rel = sink["relates_to"]
        assert rel["rel_type"] == "m.thread" and rel["event_id"] == "$target"
        assert rel["is_falling_back"] is True
        assert rel["m.in_reply_to"] == {"event_id": "$target"}
        # Reaction addressed to the bot that authored the reacted-to message: MSC3952 stamp.
        assert sink["content"]["m.mentions"]["user_ids"] == [BOT]

    @pytest.mark.asyncio
    async def test_threaded_target_keeps_root(self):
        adapter = _adapter(reaction_triggers="all")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(
            BOT, content={"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}})
        sink: dict = {}
        _capture_context(adapter, sink)
        await self._react(adapter, "🎉")
        event = adapter.handle_message.await_args.args[0]
        assert event.source.thread_id == "$root"
        assert event.reply_to_message_id == "$target"  # fallback points at the reacted-to event

    @pytest.mark.asyncio
    async def test_implicit_mode_drops_reactions_on_others_messages(self):
        adapter = _adapter(reaction_triggers=True)  # empty set = all emoji, own messages only
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(AUTHORITY)  # human's own message: not ours
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_explicit_allowlist_routes_reactions_on_others_messages(self):
        adapter = _adapter(reaction_triggers="\U0001f44d")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(AUTHORITY)
        sink: dict = {}
        _capture_context(adapter, sink)
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_awaited_once()
        assert "m.mentions" not in sink["content"]  # not addressed to us: no MSC3952 stamp

    @pytest.mark.asyncio
    async def test_allowlist_filters_other_emoji(self):
        adapter = _adapter(reaction_triggers="🎉")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_lookup_failure_routes_at_target(self):
        """Homeserver lookup down: Slack parity — the reacted-to message is the parent."""
        adapter = _adapter(reaction_triggers="\U0001f44d")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._client = _client_with_origin(None, error=RuntimeError("homeserver down"))
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.source.thread_id == "$target"

    @pytest.mark.asyncio
    async def test_handoff_target_routes_into_other_room(self):
        adapter = _adapter(reaction_triggers="all",
                           reaction_trigger_target="!other:example.org|$hand")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._is_dm_room = AsyncMock(return_value=False)
        adapter._client = _client_with_origin(BOT)
        sink: dict = {}
        _capture_context(adapter, sink)
        await self._react(adapter, "🎉")
        event = adapter.handle_message.await_args.args[0]
        assert event.source.chat_id == "!other:example.org"
        assert event.source.thread_id == "$hand"
        assert "m.relates_to" not in sink["content"] or "m.in_reply_to" not in sink["relates_to"]  # cross-room: no invalid reply linkage

    @pytest.mark.asyncio
    async def test_ignored_sender_dropped(self):
        """The entry gates _on_room_message runs must also gate the synthetic path."""
        adapter = _adapter(reaction_triggers="all", ignore_user_patterns=r"@stranger:")
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d", sender=STRANGER)
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unallowlisted_room_dropped(self):
        adapter = _adapter(reaction_triggers="all", allowed_rooms="!elsewhere:example.org")
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d")
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_backfilled_old_reaction_dropped(self):
        """Initial-sync backfill of a stale reaction must not trigger a turn (startup grace,
        same contract as _on_room_message; _startup_ts is armed at connect)."""
        import time
        adapter = _adapter(reaction_triggers="all")
        adapter._startup_ts = time.time()
        adapter._client = _client_with_origin(BOT)
        old_ms = (time.time() - 3600.0) * 1000.0
        await self._react(adapter, "\U0001f44d", timestamp=old_ms)
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fresh_reaction_survives_grace(self):
        import time
        adapter = _adapter(reaction_triggers="all")
        adapter._startup_ts = time.time()
        adapter._client = _client_with_origin(BOT)
        await self._react(adapter, "\U0001f44d", timestamp=time.time() * 1000.0)
        adapter.handle_message.assert_awaited_once()


class TestRequestsRoomHearing:
    """The synthetic event rides the strict REQUESTS gate: authority + participated thread."""

    def _requests_adapter(self, **extra):
        extra.setdefault("requests_room_id", REQ_ROOM)
        adapter = _adapter(**extra)
        adapter._threads._threads["$askroot"] = None  # this adapter participates in the ask
        return adapter

    @pytest.mark.asyncio
    async def test_authority_reaction_on_own_ask_heard(self, tmp_path, monkeypatch):
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", AUTHORITY)
        adapter = self._requests_adapter(reaction_triggers="\U0001f44d")
        adapter._client = _client_with_origin(BOT)  # ask root is the bot's own message
        await adapter._on_reaction(_reaction("\U0001f44d", reacts_to="$askroot", room=REQ_ROOM))
        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.await_args.args[0]
        assert event.source.thread_id == "$askroot"
        assert event.source.chat_id == REQ_ROOM

    @pytest.mark.asyncio
    async def test_stranger_reaction_in_requests_room_deaf(self, tmp_path, monkeypatch):
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", AUTHORITY)
        adapter = self._requests_adapter(reaction_triggers="\U0001f44d")
        adapter._allowed_user_ids = {AUTHORITY, STRANGER}
        adapter._client = _client_with_origin(BOT)
        await adapter._on_reaction(
            _reaction("\U0001f44d", sender=STRANGER, reacts_to="$askroot", room=REQ_ROOM))
        adapter.handle_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_authority_reaction_on_foreign_thread_deaf(self, tmp_path, monkeypatch):
        monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", AUTHORITY)
        adapter = self._requests_adapter(reaction_triggers="\U0001f44d")
        adapter._client = _client_with_origin(STRANGER)  # not our message, thread not ours
        await adapter._on_reaction(
            _reaction("\U0001f44d", reacts_to="$foreign", room=REQ_ROOM))
        adapter.handle_message.assert_not_awaited()


class TestPickersUnaffected:
    """Picker prompts keep consuming their targets; a 👍 on a picker card gets feedback,
    never a routed synthetic message."""

    @pytest.mark.asyncio
    async def test_picker_card_reaction_consumed_not_routed(self):
        from plugins.platforms.matrix.adapter import _MatrixPickerPrompt

        async def _select(room_id, model):  # no prompt_authority: never refused
            return "ok"

        adapter = _adapter(reaction_triggers="all")
        adapter._allowed_user_ids = {AUTHORITY}
        adapter._model_picker_prompts_by_event["$target"] = _MatrixPickerPrompt(
            chat_id=ROOM, message_id="$target", session_key="sess-1",
            choices={"1️⃣": ("m1", "p1")}, on_selected=_select)
        adapter._client = _client_with_origin(BOT)
        await adapter._on_reaction(_reaction("\U0001f44d"))
        adapter.handle_message.assert_not_awaited()
        adapter.send.assert_awaited()  # invalid-reaction feedback for the picker card
