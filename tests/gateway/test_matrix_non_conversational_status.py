"""Matrix suppression of the gateway's lifecycle status family (t_01d82e41).

Background-review summaries ("💾 Self-improvement review: ..."), post-update results
("✅ Hermes update finished ..."), and gateway-restart/online bumps ("♻️ Gateway ...")
are lifecycle status, not conversation. They reach the Matrix adapter through the
gateway's status lane (``_send_status_text`` -> ``adapter.send``), bypassing every
``display.*`` knob, so shared rooms received machine chatter no config could turn off.

Contract pinned here — deliberately scoped after the round-1 review, which measured
that tagging the BROAD ``non_conversational`` flag on Matrix silently killed four
knob-governed lanes (⏳ heartbeat, tool-progress bubbles, interim assistant text,
watcher completions):

* The drop family is ``metadata["non_conversational_family"] == "lifecycle"``, which
  ``gateway.run._non_conversational_metadata`` sets ONLY at lifecycle call sites
  (``lifecycle=True``). A bare ``non_conversational`` tag is NOT a drop trigger.
* The knob-governed lanes and the interactive update watcher (streamed output and
  update prompts) compose through the SAME gateway helper; their Matrix metadata is
  pinned untagged HERE, via the real composition, so a re-broadened tag reddens.
* Family-shaped texts WITHOUT any metadata (pre-tagging traffic) drop through the
  upgrade-bridge regexes.
* ``platforms.matrix.extra.deliver_non_conversational: true``
  (or ``MATRIX_DELIVER_NON_CONVERSATIONAL``) opts the profile back in.
* A turn-final send (``metadata["notify"]``) is never dropped, even when its text
  happens to look like the family — the user's answer always outranks the heuristic.
* Discord's broad tagging is unchanged: its gate only hides sends from channel
  history, it does not suppress delivery.
"""

import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult

REVIEW_LINE = "💾 Self-improvement review: Memory updated"
LEGACY_REVIEW_LINE = "💾 Skill 'hermes-gateway-display-config' patched"
UPDATE_LINE = "✅ Hermes update finished (exit 0)"
UPDATE_FAILED_LINE = "❌ Hermes update failed (exit 1)"
RESTART_LINE = "♻️ Gateway restarted successfully"
ONLINE_LINE = "♻️ Gateway online — Hermes is back and ready."
WORKING_LINE = "⏳ Working — 3 min"
PROGRESS_LINE = "🔧 terminal: ls -la"
BACKGROUND_LINE = "[Background process proc_1 finished with exit code 0]"
NORMAL_LINE = "Deploy is live on llmbox; the gate went green at 22:31."

ROOM = "!room1:example.org"

# The metadata keys the lifecycle family carries. A knob-lane composition must carry
# NEITHER on Matrix — that is what makes the round-1 defect class fail here.
_FAMILY_KEYS = ("non_conversational", "non_conversational_family")


def _make_adapter(**extra):
    """MatrixAdapter with a mocked client; ``_send_room_message`` is the wire spy.

    Mirrors ``tests/gateway/test_matrix_handoff_thread.py``: no live mautrix needed.
    """
    from plugins.platforms.matrix.adapter import MatrixAdapter

    config = PlatformConfig(
        enabled=True,
        token="syt_test_token",
        extra={
            "homeserver": "https://matrix.example.org",
            "user_id": "@hermes:example.org",
            **extra,
        },
    )
    adapter = MatrixAdapter(config)
    adapter._client = MagicMock()  # truthy: a client is connected
    adapter._send_room_message = AsyncMock(return_value="$evt1")
    return adapter


def _wire_calls(adapter):
    return adapter._send_room_message.await_args_list


def _send(adapter, content, metadata=None):
    return asyncio.run(adapter.send(ROOM, content, metadata=metadata))


# ---------------------------------------------------------------------------
# Real emitter compositions (round-1 review finding 2: tests must compose
# metadata the way the gateway does, or they cannot fail on the defect class).
# ---------------------------------------------------------------------------

def _heartbeat_metadata():
    """run_turn.py heartbeat: ``_interim_metadata(_non_conversational_metadata(...))``."""
    from gateway.run import _interim_metadata, _non_conversational_metadata
    return _interim_metadata(_non_conversational_metadata({"thread_id": "$t"}, platform=Platform.MATRIX))


def _progress_metadata():
    """run_turn.py ``_progress_metadata`` (tool-progress bubbles + interim text)."""
    from gateway.run import _non_conversational_metadata
    meta = _non_conversational_metadata(
        {"thread_id": "$t", "reply_to": "$evt"}, platform=Platform.MATRIX)
    assert isinstance(meta, dict)
    return meta


def _watcher_metadata():
    """run_notifications.py watcher completions pass the platform NAME (a str)."""
    from gateway.run import _non_conversational_metadata
    meta = _non_conversational_metadata({"thread_id": "$t"}, platform="matrix")
    assert isinstance(meta, dict)
    return meta


def _bg_review_metadata():
    """run_turn_runner.py background-review deliver (the incident's lane)."""
    from gateway.run import _interim_metadata, _non_conversational_metadata
    return _interim_metadata(_non_conversational_metadata(
        {"thread_id": "$t"}, platform=Platform.MATRIX, lifecycle=True))


class TestKnobLaneCompositionsDeliver:
    """⏳ heartbeat, 🔧 progress bubbles, interim text, watcher completions: the real
    gateway composition for Matrix carries no family and no broad tag, so the adapter
    gate leaves them for their own display.* knobs to govern (wire must see them)."""

    def test_heartbeat_composition_is_untagged_and_delivers(self):
        meta = _heartbeat_metadata()
        assert not any(key in meta for key in _FAMILY_KEYS)
        assert meta["_interim_send"] is True
        adapter = _make_adapter()
        result = _send(adapter, WORKING_LINE, metadata=meta)
        assert result.success is True and result.message_id == "$evt1"
        assert len(_wire_calls(adapter)) == 1

    def test_progress_bubble_composition_delivers(self):
        meta = _progress_metadata()
        assert not any(key in meta for key in _FAMILY_KEYS)
        adapter = _make_adapter()
        _send(adapter, PROGRESS_LINE, metadata=meta)
        assert len(_wire_calls(adapter)) == 1

    def test_interim_assistant_text_composition_delivers(self):
        """Interim assistant text rides the same _progress_metadata + interim wrapper."""
        from gateway.run import _interim_metadata
        adapter = _make_adapter()
        _send(adapter, "Halfway there — checking the migrations next.",
              metadata=_interim_metadata(_progress_metadata()))
        assert len(_wire_calls(adapter)) == 1

    def test_watcher_completion_composition_delivers(self):
        meta = _watcher_metadata()
        assert not any(key in meta for key in _FAMILY_KEYS)
        adapter = _make_adapter()
        _send(adapter, BACKGROUND_LINE, metadata=meta)
        assert len(_wire_calls(adapter)) == 1


class TestLifecycleCompositionsDrop:
    """The lifecycle family tags through the same helper and is dropped by default."""

    def test_bg_review_composition_tags_family_and_drops(self):
        meta = _bg_review_metadata()
        assert meta["non_conversational_family"] == "lifecycle"
        assert meta["non_conversational"] is True
        adapter = _make_adapter()
        result = _send(adapter, REVIEW_LINE, metadata=meta)
        assert result.success is True
        assert result.message_id is None
        assert not _wire_calls(adapter)

    def test_family_tagged_arbitrary_status_text_drops(self):
        """The family key is the carrier; the text shape does not need to match a regex."""
        adapter = _make_adapter()
        _send(adapter, "Rebuilding the prompt-cache index…",
              metadata={"non_conversational_family": "lifecycle"})
        assert not _wire_calls(adapter)

    @pytest.mark.parametrize("content", [REVIEW_LINE, LEGACY_REVIEW_LINE, UPDATE_LINE,
                                         UPDATE_FAILED_LINE, RESTART_LINE, ONLINE_LINE])
    def test_untagged_bridge_covers_the_family(self, content):
        """Pre-tagging (legacy) traffic with no metadata is recognized by shape."""
        adapter = _make_adapter()
        result = _send(adapter, content, metadata=None)
        assert result.success is True
        assert not _wire_calls(adapter)

    def test_thread_metadata_without_tag_still_drops_by_shape(self):
        adapter = _make_adapter()
        _send(adapter, REVIEW_LINE, metadata={"thread_id": "$root"})
        assert not _wire_calls(adapter)


class TestBareTagIsNotTheDropTrigger:
    """Round-1 defect class guard: the gate keys on the FAMILY, never the broad flag.

    The gateway composes ``non_conversational: True`` around knob-governed lanes on
    other platforms; a Matrix gate that consumed the bare flag would silently kill
    them. This cell is what mutation of the gate back to a bare-flag check reddens."""

    def test_bare_tagged_arbitrary_text_delivers(self):
        adapter = _make_adapter()
        result = _send(adapter, "Rebuilding the prompt-cache index…",
                       metadata={"non_conversational": True})
        assert result.success is True
        assert result.message_id == "$evt1"
        assert len(_wire_calls(adapter)) == 1

    def test_bare_tagged_knob_lane_texts_deliver(self):
        adapter = _make_adapter()
        for content in (WORKING_LINE, PROGRESS_LINE, BACKGROUND_LINE):
            _send(adapter, content, metadata={"non_conversational": True})
        assert len(_wire_calls(adapter)) == 3

    def test_unknown_family_delivers_and_weird_family_cannot_crash(self):
        adapter = _make_adapter()
        _send(adapter, PROGRESS_LINE, metadata={"non_conversational_family": "some-new-family"})
        _send(adapter, PROGRESS_LINE, metadata={"non_conversational_family": {"unhashable": ["dict"]}})
        assert len(_wire_calls(adapter)) == 2


class TestOptIn:
    """``deliver_non_conversational`` restores delivery."""

    @pytest.mark.parametrize("value", [True, "true", "yes", "1"])
    def test_opt_in_values_deliver(self, value):
        adapter = _make_adapter(deliver_non_conversational=value)
        result = _send(adapter, REVIEW_LINE, metadata=_bg_review_metadata())
        assert result.success is True
        assert result.message_id == "$evt1"
        assert len(_wire_calls(adapter)) == 1

    def test_opt_in_false_keeps_the_drop(self):
        adapter = _make_adapter(deliver_non_conversational="false")
        _send(adapter, REVIEW_LINE, metadata=_bg_review_metadata())
        assert not _wire_calls(adapter)


class TestNeverDropped:
    """What must NOT be dropped: answers, normal chatter, untagged text."""

    def test_normal_message_delivered(self):
        adapter = _make_adapter()
        result = _send(adapter, NORMAL_LINE)
        assert result.success is True
        assert len(_wire_calls(adapter)) == 1

    def test_turn_final_reply_never_dropped(self):
        """A final answer whose text mimics the family still reaches the user."""
        adapter = _make_adapter()
        _send(adapter, REVIEW_LINE, metadata={"notify": True})
        assert len(_wire_calls(adapter)) == 1

    def test_family_tag_cannot_outrank_a_turn_final_notify_send(self):
        """Even a lifecycle-tagged send is exempt once marked notify (belt and braces)."""
        adapter = _make_adapter()
        meta = _bg_review_metadata()
        meta["notify"] = True
        _send(adapter, REVIEW_LINE, metadata=meta)
        assert len(_wire_calls(adapter)) == 1


class TestGatewayMetadataTagging:
    """``_non_conversational_metadata``: Discord unchanged-broad; Matrix family-only."""

    def test_discord_tags_broadly_and_never_sets_the_family_key(self):
        from gateway.run import _non_conversational_metadata
        meta = _non_conversational_metadata({"thread_id": "$t"}, platform="discord")
        assert meta["non_conversational"] is True
        assert "non_conversational_family" not in meta  # byte-parity with pre-PR main

    def test_discord_ignores_the_lifecycle_flag(self):
        from gateway.run import _non_conversational_metadata
        meta = _non_conversational_metadata({"a": 1}, platform=Platform.DISCORD, lifecycle=True)
        assert meta == {"a": 1, "non_conversational": True}

    def test_matrix_lifecycle_tags_both_keys(self):
        from gateway.run import _non_conversational_metadata
        meta = _non_conversational_metadata({"thread_id": "$t"}, platform=Platform.MATRIX,
                                            lifecycle=True)
        assert meta["non_conversational"] is True
        assert meta["non_conversational_family"] == "lifecycle"
        assert meta["thread_id"] == "$t"

    @pytest.mark.parametrize("platform", ["matrix", Platform.MATRIX])
    def test_matrix_without_lifecycle_is_untouched(self, platform):
        """Main parity: without the explicit lifecycle opt-in the metadata is returned
        unchanged — no broad tag, no family. This is the knob lanes' guarantee."""
        from gateway.run import _non_conversational_metadata
        assert _non_conversational_metadata({"a": 1}, platform=platform) == {"a": 1}
        assert _non_conversational_metadata(None, platform=platform) is None

    @pytest.mark.parametrize("platform", ["telegram", Platform.TELEGRAM, None])
    def test_untagged_platforms_untouched(self, platform):
        from gateway.run import _non_conversational_metadata
        assert _non_conversational_metadata({"a": 1}, platform=platform) == {"a": 1}
        assert _non_conversational_metadata(None, platform=platform) is None


class TestEmitterSiteDrills:
    """Real emitter call sites, driven directly: who opts into the drop family."""

    @staticmethod
    def _home_channel_send(message, *, platform=Platform.MATRIX, **kwargs):
        """Call ``GatewayNotificationsMixin._send_home_channel_message`` with stubs;
        return the metadata the transport actually received."""
        from gateway.run_notifications import GatewayNotificationsMixin

        seen = {}

        async def _transport_send(platform_arg, chat_id_arg, content, metadata=None):
            seen.update(platform=platform_arg, chat_id=chat_id_arg, content=content,
                        metadata=metadata)
            return SendResult(success=True, message_id="$evt1")

        self_stub = SimpleNamespace(
            _thread_metadata_for_target=lambda *a, **k: {"thread_id": "$home"})
        transport = SimpleNamespace(is_relay=False, adapter=MagicMock(), send=_transport_send)
        home = SimpleNamespace(chat_id=ROOM, thread_id=None, user_id=None, scope_id=None)
        ok = asyncio.run(GatewayNotificationsMixin._send_home_channel_message(
            cast(Any, self_stub), platform, home, transport, message, "failed %s %s %s", **kwargs))
        assert ok is True
        meta = seen["metadata"]
        assert isinstance(meta, dict)
        return meta

    def test_startup_online_notice_joins_the_lifecycle_family(self):
        meta = self._home_channel_send(ONLINE_LINE, lifecycle=True)
        assert meta["non_conversational_family"] == "lifecycle"

    def test_state_db_warning_never_joins_the_family(self):
        """Operational warnings are exactly what the operator must see on Matrix."""
        meta = self._home_channel_send(
            "⚠️ state.db is corrupt — /resume, /history and session_search are broken.")
        assert not any(key in meta for key in _FAMILY_KEYS)
        adapter = _make_adapter()
        assert adapter._drops_non_conversational_send(
            "⚠️ state.db is corrupt — /resume, /history and session_search are broken.", meta) is False

    def test_home_channel_tagging_keeps_discord_parity(self):
        meta = self._home_channel_send(ONLINE_LINE, platform=Platform.DISCORD)
        assert meta["non_conversational"] is True
        assert "non_conversational_family" not in meta

    def test_update_watcher_carrier_never_joins_the_family(self):
        """``_UpdateTarget`` streams update output and forwards interactive update
        prompts; tagging those would stall the update flow behind an unseen prompt."""
        from gateway.run_notifications_update import GatewayUpdateNotificationsMixin as U

        target = U._UpdateTarget(
            pinned_adapter=MagicMock(), chat_id=ROOM, session_key="s1",
            metadata={"thread_id": "$u"}, platform=Platform.MATRIX)
        meta = target.send_metadata()
        assert not any(key in meta for key in _FAMILY_KEYS)

        target_discord = U._UpdateTarget(
            pinned_adapter=MagicMock(), chat_id="c1", session_key="s1",
            metadata={"thread_id": "$u"}, platform=Platform.DISCORD)
        assert target_discord.send_metadata()["non_conversational"] is True

    def test_bg_review_site_delivers_summary_with_the_lifecycle_family(self):
        """The incident's own lane: ``TurnRunner._make_bg_review_callbacks`` -> release ->
        ``_send_status_text`` must carry the family. Dropping ``lifecycle=True`` at this
        site (or a future refactor off the helper) reddens here."""
        from gateway.run_turn_runner import TurnRunner

        sent = []
        runner = TurnRunner.__new__(TurnRunner)
        runner._approval_owner = None
        runner._ctx = SimpleNamespace(
            source=SimpleNamespace(platform=Platform.MATRIX),
            _status_thread_metadata={"thread_id": "$t"},
            user_config=None,
        )
        runner._status_live = lambda: True
        runner._send_status_text = lambda message, metadata, label: sent.append((message, metadata))

        send, release = runner._make_bg_review_callbacks()
        send(REVIEW_LINE)
        assert not sent  # held until the post-delivery hook releases
        release()
        assert len(sent) == 1
        message, meta = sent[0]
        assert message == REVIEW_LINE
        assert meta["non_conversational_family"] == "lifecycle"
        assert meta["_interim_send"] is True
