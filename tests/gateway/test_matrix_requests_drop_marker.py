"""Never-silent floor for dropped authority messages (t_e50efda9).

The requests-room gate (t_ead14519) drops authority traffic it may not hear —
today silently. Evan posts into the fleet's ask channel and gets no sign the
message went nowhere. The floor: when the gate drops a message whose sender is
the authority AND no seat could have heard it (top-level, nobody addressed via
m.mentions.user_ids), stamp exactly one warning reaction on the event. Threaded
drops stay log-only: the seat that opened that thread hears them (t_05dbe1d3
#357), so warning there would lie on answered traffic. Non-authority drops stay
silent: a reaction to agent traffic would open a fresh agent-to-agent path.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from gateway.config import PlatformConfig

REQ_ROOM = "!req:example.org"
OTHER_ROOM = "!other:example.org"
BOT = "@bot:example.org"
AGENT = "@rorschach:example.org"
OTHER_BOT = "@ops:example.org"
AUTHORITY = "@evan:example.org"
WARNING = "\u26a0\ufe0f"  # the drop stamp; distinct from the ask ❓ and verdict 👍


def _make_ctx_adapter(**extra):
    """Adapter wired just deep enough to exercise ``_resolve_message_context``;
    ``_send_reaction`` is mocked so the floor's stamp is observable without a client."""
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
    adapter._send_reaction = AsyncMock(return_value="$reaction")
    return adapter


def _arm(tmp_path, monkeypatch, **extra):
    monkeypatch.delenv("MATRIX_REQUESTS_ROOM_ID", raising=False)
    monkeypatch.setattr("plugins.platforms.matrix.echo_guard.get_hermes_home", lambda: tmp_path)
    extra.setdefault("allowed_users", AUTHORITY)
    return _make_ctx_adapter(requests_room_id=REQ_ROOM, **extra)


def _text(body: str, *, mentions: list | None = None) -> dict:
    content = {"msgtype": "m.text", "body": body}
    if mentions is not None:
        content["m.mentions"] = {"user_ids": mentions}
    return content


def _thread_relates(root: str) -> dict:
    return {"rel_type": "m.thread", "event_id": root}


async def _ctx(adapter, room_id: str, sender: str, body: str, content: dict, relates: dict,
               event_id: str = "$evt1"):
    return await adapter._resolve_message_context(room_id, sender, event_id, body, content, relates)


async def _drain(adapter):
    """Await every marker task the floor scheduled (fire-and-forget bookkeeping)."""
    state = getattr(adapter, "_drop_marker_state", None)
    tasks = list(getattr(state, "tasks", ()))
    if tasks:
        await asyncio.gather(*tasks)


class TestNeverSilentFloor:
    @pytest.mark.asyncio
    async def test_authority_top_level_drop_gets_one_warning_reaction(self, tmp_path, monkeypatch):
        """The incident shape: authority posts a top-level unaddressed message; the gate
        drops it and the floor stamps it — Evan now sees where his message went."""
        adapter = _arm(tmp_path, monkeypatch)
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None
        await _drain(adapter)
        assert adapter._send_reaction.await_args_list == [call(REQ_ROOM, "$evt1", WARNING)]

    @pytest.mark.asyncio
    async def test_same_event_twice_marks_once(self, tmp_path, monkeypatch):
        """Sync redelivers the same event id; the stamp must not duplicate."""
        adapter = _arm(tmp_path, monkeypatch)
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None
        await _drain(adapter)
        assert adapter._send_reaction.await_count == 1

    @pytest.mark.asyncio
    async def test_distinct_authority_drops_each_marked(self, tmp_path, monkeypatch):
        """Dedup is per event, not global amnesia: two dropped messages, two stamps."""
        adapter = _arm(tmp_path, monkeypatch)
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "a", _text("a"), {}, "$evt1") is None
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "b", _text("b"), {}, "$evt2") is None
        await _drain(adapter)
        assert adapter._send_reaction.await_count == 2

    @pytest.mark.asyncio
    async def test_non_authority_drop_never_marks(self, tmp_path, monkeypatch):
        """Deafness to agents stays SILENT by contract: reacting to agent traffic would
        open the agent-to-agent signal path the requests-room rules forbid."""
        adapter = _arm(tmp_path, monkeypatch, allowed_users=f"{AUTHORITY},{AGENT}")
        assert await _ctx(adapter, REQ_ROOM, AGENT, "chatter", _text("chatter"), {}) is None
        await _drain(adapter)
        adapter._send_reaction.assert_not_awaited()
        assert getattr(adapter, "_drop_marker_state", None) is None  # no state for deaf traffic

    @pytest.mark.asyncio
    async def test_authority_threaded_drop_not_marked(self, tmp_path, monkeypatch):
        """A plain reply in a foreign thread: the seat that opened that thread HEARS it
        (t_05dbe1d3 / #357). Stamping here would warn Evan on messages that were answered."""
        adapter = _arm(tmp_path, monkeypatch)
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "go", _text("go"),
                          _thread_relates("$other")) is None
        await _drain(adapter)
        adapter._send_reaction.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_authority_drop_addressed_to_another_bot_not_marked(self, tmp_path, monkeypatch):
        """Top-level but explicitly addressed (MSC3952 user_ids list a different bot):
        that bot's seat hears — the message is not silently gone."""
        adapter = _arm(tmp_path, monkeypatch)
        content = _text("ops: stand down", mentions=[OTHER_BOT])
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, content["body"], content, {}) is None
        await _drain(adapter)
        adapter._send_reaction.assert_not_awaited()


class TestRateLimit:
    @pytest.mark.asyncio
    async def test_burst_capped_at_window_limit(self, tmp_path, monkeypatch):
        """Even a storm of distinct dropped authority events cannot stamp the room
        without bound."""
        from plugins.platforms.matrix import drop_marker

        monkeypatch.setattr(drop_marker, "_MAX_MARKERS_PER_WINDOW", 3)
        adapter = _arm(tmp_path, monkeypatch)
        for i in range(6):
            body = f"n{i}"
            assert await _ctx(adapter, REQ_ROOM, AUTHORITY, body, _text(body), {}, f"$e{i}") is None
        await _drain(adapter)
        assert adapter._send_reaction.await_count == 3


class TestBlastRadius:
    @pytest.mark.asyncio
    async def test_drop_log_line_survives_the_move(self, tmp_path, monkeypatch, caplog):
        """The t_ead14519 observability contract: the requests-room drop INFO line and the
        thread note keep firing verbatim, now from the sibling module."""
        adapter = _arm(tmp_path, monkeypatch)
        with caplog.at_level("INFO"):
            assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}, "$evtZ") is None
            assert await _ctx(adapter, REQ_ROOM, AGENT, "x", _text("x"),
                              _thread_relates("$thr")) is None
        lines = [rec.getMessage() for rec in caplog.records]
        assert any("requests-room drop" in m and "$evtZ" in m for m in lines)
        assert any("requests-room drop" in m and "in thread $thr" in m for m in lines)

    @pytest.mark.asyncio
    async def test_other_rooms_untouched(self, tmp_path, monkeypatch):
        """Legacy gating elsewhere unchanged, and no floor stamps outside the requests room."""
        adapter = _arm(tmp_path, monkeypatch, allowed_users=f"{AUTHORITY},{AGENT}")
        assert await _ctx(adapter, OTHER_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None
        await _drain(adapter)
        adapter._send_reaction.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stamp_failure_never_breaks_the_drop(self, tmp_path, monkeypatch):
        """The stamp is best-effort: a homeserver error must not raise into the sync loop."""
        adapter = _arm(tmp_path, monkeypatch)
        adapter._send_reaction = AsyncMock(side_effect=RuntimeError("homeserver down"))
        assert await _ctx(adapter, REQ_ROOM, AUTHORITY, "hmm", _text("hmm"), {}) is None
        await _drain(adapter)  # must not raise
        assert adapter._send_reaction.await_count == 1
