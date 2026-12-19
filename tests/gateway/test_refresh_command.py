"""Tests for the gateway /refresh slash command (prompt-refresh request surface).

Mirrors tests/agent/test_session_prompt_refresh.py's store semantics at the gateway seam:
the handler only records the epoch request in the serving profile's store; the rebuild
itself is the per-turn probe in agent/prompt_refresh.py.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import gateway.run as gateway_run
from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from hermes_cli.commands import resolve_command


def _make_event(text: str, chat_id: str = "555000111") -> MessageEvent:
    source = SessionSource(
        platform=Platform.TELEGRAM,
        user_id=f"user-{chat_id}",
        chat_id=chat_id,
        user_name="tester",
        chat_type="dm",
    )
    return MessageEvent(text=text, source=source)


class _FakeSessions:
    """The handle's ``sessions`` repository: the CLI verb's own surface (``_cmd_refresh_prompts``)."""

    def __init__(self, db: "_FakeDB") -> None:
        self._db = db

    def resolve_id(self, prefix: str):
        if prefix.startswith("a"):
            return "sess-a1"  # a session already at its tip (no compression child)
        if prefix.startswith("r"):
            return "sess-root"  # an ended root with a compression child
        return None

    def get(self, session_id: str):
        return SimpleNamespace(system_prompt="p") if self._db.stored_prompt else None

    def request_prompt_refresh(self, session_id):
        self._db.requests.append(session_id)
        return len(self._db.requests)

    def count_with_stored_prompt(self) -> int:
        return 7 if self._db.stored_prompt else 0


class _FakeLineage:
    def tip(self, session_id: str):
        if session_id == "sess-a1":
            return None
        if session_id == "sess-root":
            return "sess-tip"
        return None


class _FakeDB:
    """A serving profile's handle: records request_prompt_refresh calls; resolves a canned prefix."""

    def __init__(self, stored_prompt: bool = True) -> None:
        self.requests: list[str | None] = []
        self.stored_prompt = stored_prompt
        self.sessions = _FakeSessions(self)
        self.lineage = _FakeLineage()


class TestRegistry:
    @pytest.mark.parametrize(
        ("field", "expected"),
        [("gateway_only", True), ("busy_policy", "reject"), ("busy_handler", "refresh")],
    )
    def test_refresh_registered_gateway_only_and_busy_rejected(self, field, expected):
        cmd = resolve_command("refresh")
        assert cmd is not None, "/refresh must be a known command"
        assert getattr(cmd, field) == expected

    def test_refresh_composed_onto_runner(self):
        assert hasattr(gateway_run.GatewayRunner, "_handle_refresh_command")

    def test_every_refresh_form_is_mid_run_rejected_with_the_busy_text(self):
        """Busy means busy: the registry declares /refresh rejected while a turn runs, and the busy
        dispatcher answers its own catalog key — not the idle-path /refresh-all hint, not a confirm."""
        runner = object.__new__(gateway_run.GatewayRunner)
        assert runner._busy_slash_route(resolve_command("refresh")) == (
            "reject", None)
        assert t("gateway.busy.slash_rejected", command="refresh") == (
            "⏳ Agent is running — `/refresh` can't run mid-turn. Wait for the current response or "
            "`/stop` first.")


def _make_runner(fake_db: _FakeDB, stored_session: str = "sess-conv-1") -> Any:
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store = None
    runner.config = None

    async def get_or_create_session(source):
        return SimpleNamespace(session_id=stored_session)

    runner._async_session_store = SimpleNamespace(_store=None, get_or_create_session=get_or_create_session)
    runner._open_session_db_for_active_scope = lambda: fake_db
    return runner


class TestTargetedScopes:
    @pytest.mark.asyncio
    async def test_bare_refresh_names_the_commanding_session(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        assert db.requests == ["sess-conv-1"]
        assert "sess-conv-1" in reply

    @pytest.mark.asyncio
    async def test_prefix_redirects_compression_tip_and_respects_the_tip(self):
        """A request keyed on an ended root must land on the tip, like the CLI verb;
        a session already at its tip is requested as-is."""
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh root-2026"))
        assert db.requests == ["sess-tip"]
        assert "sess-tip" in reply

        db = _FakeDB()
        runner = _make_runner(db)
        await runner._handle_refresh_command(_make_event("/refresh atip-1"))
        assert db.requests == ["sess-a1"]

    @pytest.mark.asyncio
    async def test_unknown_prefix_is_rejected(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh nope-99"))
        assert db.requests == []
        assert "nope-99" in reply

    @pytest.mark.asyncio
    async def test_reply_states_the_next_turn_contract(self):
        db = _FakeDB()
        runner = _make_runner(db)
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        low = reply.lower()
        assert "next turn" in low
        assert "history is kept" in low


class TestProfileWideScope:
    @pytest.mark.asyncio
    async def test_bare_refresh_never_reaches_the_profile_wide_scope(self):
        """The bare form is this session only: it must not count, confirm or request profile-wide,
        whatever its store returns — every all-scope surface raises if it is touched at all."""
        db = _FakeDB()
        bombed = []

        def never_all():
            bombed.append("count_with_stored_prompt")
            raise AssertionError("bare /refresh touched the /refresh all scope")

        db.sessions.count_with_stored_prompt = never_all
        runner = _make_runner(db)

        async def never_confirm(**kwargs):
            bombed.append("confirm")
            raise AssertionError("bare /refresh reached the destructive-slash confirm")

        runner._maybe_confirm_destructive_slash = never_confirm
        reply = await runner._handle_refresh_command(_make_event("/refresh"))
        assert bombed == []
        assert db.requests == ["sess-conv-1"]  # one session id, never None (profile-wide)
        assert "sess-conv-1" in reply and "1 session(s)" in reply, reply
        assert t("gateway.refresh.scope_profile") not in reply, reply

    @pytest.mark.asyncio
    async def test_all_goes_through_destructive_confirmation(self):
        """/refresh all must never fire without the destructive-slash confirm pass."""
        db = _FakeDB()
        runner = _make_runner(db)
        seen = {}

        async def fake_confirm(*, event, command, title, detail, execute):
            seen.update(command=command, title=title, count_in_detail="7" in detail)
            return await execute()

        runner._maybe_confirm_destructive_slash = fake_confirm
        reply = await runner._handle_refresh_command(_make_event("/refresh all"))
        assert seen == {"command": "refresh", "title": "/refresh all", "count_in_detail": True}
        assert db.requests == [None]  # None = profile-wide (same as the CLI verb)
        assert reply  # confirm path returned the queued reply
        assert "7 session(s)" in reply and t("gateway.refresh.scope_profile") in reply, reply
