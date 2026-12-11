"""Listings fill visible pages and decorate only authorized Matrix rows."""

import dataclasses

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from hermes_cli.session_listing import query_session_listing
from tests.gateway import test_resume_authorization as resume_fixtures
from tests.gateway.test_resume_authorization import origin, runner_for, seed_origin

store = resume_fixtures.store


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["resume", "sessions"])
async def test_pages_past_newer_invisible_and_unnamed_rows(store, command):
    caller = origin()
    seed_origin(store, "visible", caller, title="Visible")
    for i in range(55):
        seed_origin(store, f"unnamed-{i}", caller)
        # Same stored lane, contradictory durable origin: rejected after SQL's lane filter.
        seed_origin(store, f"foreign-{i}", dataclasses.replace(caller, user_id="other"),
                    title=f"Foreign {i}", user_id="123")
    runner = runner_for(store, caller)
    reply = await runner._handle_resume_command(MessageEvent(text=f"/{command}", source=caller))
    assert "Visible" in reply
    assert "Foreign" not in reply
    # The shared helper must also page past the unnamed tail for CLI callers.
    rows = query_session_listing(None, persistence=store, source="telegram", search_query="Visible")
    assert [row["id"] for row in rows] == ["visible"]


def test_shared_listing_pages_past_unnamed_rows(store):
    caller = origin()
    seed_origin(store, "visible", caller, title="Visible")
    for i in range(45):
        seed_origin(store, f"unnamed-{i}", caller)
    rows = query_session_listing(None, persistence=store, source="telegram", limit=1)
    assert [row["id"] for row in rows] == ["visible"]


@pytest.mark.asyncio
async def test_only_sessions_all_discovers_other_platforms(store):
    caller = origin()
    seed_origin(store, "discord", origin(Platform.DISCORD), title="Discord")
    runner = runner_for(store, caller, admin=True)
    resume = await runner._handle_resume_command(MessageEvent(text="/resume all full", source=caller))
    sessions = await runner._handle_resume_command(MessageEvent(text="/sessions all full", source=caller))
    assert "Discord" not in resume
    assert "Discord" in sessions


@pytest.mark.asyncio
async def test_matrix_labels_use_persisted_origin_without_mutating_rows(store):
    caller = origin(Platform.MATRIX, chat_type="group", chat_name="Project Room")
    seed_origin(store, "matrix", caller, title="Plan")
    runner = runner_for(store, caller, admin=True)
    rows, _, _ = await runner._resume_listing_rows(caller, runner._session_key_for_source(caller), True, False, None)
    before = [dict(row) for row in rows]
    reply = await runner._handle_resume_command(MessageEvent(text="/sessions all", source=caller))
    assert "Project Room" in reply
    assert rows == before
    assert store.sessions.get_title("matrix") == "Plan"
