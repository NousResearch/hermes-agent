"""Listings fill visible pages and decorate only authorized Matrix rows."""

import dataclasses

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from hermes_cli.session_listing import format_gateway_session_listing, query_session_listing
from tests.fixtures.storage_seed import seed_messages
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


@pytest.mark.asyncio
async def test_search_pages_past_matching_invisible_rows(store):
    caller = origin()
    seed_origin(store, "visible", caller, title="Project mine")
    for i in range(55):
        seed_origin(store, f"foreign-{i}", dataclasses.replace(caller, user_id="other"),
                    title=f"Project secret {i}", user_id="123")
    reply = await runner_for(store, caller)._handle_resume_command(
        MessageEvent(text="/resume search Project", source=caller))
    assert "Project mine" in reply and "secret" not in reply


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
@pytest.mark.parametrize("global_listing", [False, True])
async def test_stored_listing_text_is_inert_across_origins(store, global_listing):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from plugins.platforms.slack.adapter import SlackAdapter

    caller = origin(Platform.MATRIX)
    author = origin(Platform.DISCORD) if global_listing else caller
    title = "Ops ** <@U012ABC> @mallory:example.org [plan](https://example.org)"
    preview = "_ <@&123> @username @victim:example.org"
    seed_origin(store, "work_1", author, title=title)
    seed_messages(store, "work_1", {"role": "user", "content": preview})
    runner = runner_for(store, caller, admin=global_listing)
    command = "/sessions all" if global_listing else "/sessions"
    reply = await runner._handle_resume_command(MessageEvent(text=command, source=caller))

    source = " `discord`" if global_listing else ""
    matrix = MatrixAdapter.__new__(MatrixAdapter)
    matrix._allow_room_mentions = True
    content = matrix._build_text_message_content(matrix.format_message(reply))
    assert "m.mentions" not in content
    assert "<a " not in content.get("formatted_body", "")
    assert "@" not in SlackAdapter.__new__(SlackAdapter).format_message(reply)
    assert reply.splitlines()[2] == (
        "1. **Ops ∗∗ ‹ⓐU012ABC› ⓐmallory∶example·org ⟦plan⟧(https∶∕∕example·org)**"
        f"{source} — `work_1` — _‐ ‹ⓐ⅋123› ⓐusername ⓐvictim∶example·org_"
    )
    assert store.sessions.get_title("work_1") == title


@pytest.mark.asyncio
async def test_stored_listing_room_is_plain_text(store):
    caller = origin(Platform.MATRIX)
    room = origin(Platform.MATRIX, chat_type="group", chat_name="Lab\n`@room` <!channel> &lt;tag&gt;")
    seed_origin(store, "matrix", room, title="Plan")
    runner = runner_for(store, caller, admin=True)
    reply = await runner._handle_resume_command(MessageEvent(text="/sessions all", source=caller))
    assert reply.splitlines()[2] == "1. **Plan — Lab ′ⓐroom′ ‹!channel› ⅋lt;tag⅋gt;** `matrix` — `matrix`"


@pytest.mark.parametrize("command", ["/resume full", None])
def test_changed_labels_only_advertise_reusable_handles(command):
    reply = format_gateway_session_listing([{"title": "Plan_v2.0", "id": "saved_1"}], resume_command=command)
    assert "Plan‐v2·0" in reply and "Plan_v2.0" not in reply
    assert "/resume <title>" not in reply
    assert "`/resume <ID>`" in reply
    assert ("`/resume full 1`" in reply) is bool(command)


def test_stored_listing_labels_cannot_break_the_row_or_its_code_spans():
    row = {
        "title": "Café\r\n#team\u202e~~x~~|\\", "source": "chat` <#123> @here",
        "id": "slot` @everyone", "preview": "a" * 39 + "@hidden",
    }
    before = row.copy()
    reply = format_gateway_session_listing([row], include_source=True)
    assert reply.splitlines()[2] == (
        "1. **Café ♯team ∼∼x∼∼∣∖** `chat′ ‹♯123› ⓐhere` — `slot′ ⓐeveryone` — _" + "a" * 39 + "ⓐ_"
    )
    assert row == before


@pytest.mark.asyncio
async def test_matrix_labels_use_persisted_origin_without_mutating_rows(store):
    caller = origin(Platform.MATRIX, chat_type="group", chat_name="Project Room")
    seed_origin(store, "matrix", caller, title="Plan")
    runner = runner_for(store, caller, admin=True)
    rows, _, _ = await runner._resume_listing_rows(caller, runner._session_key_for_source(caller), True, False, None)
    before = [dict(row) for row in rows]
    reply = await runner._handle_resume_command(MessageEvent(text="/sessions all", source=caller))
    assert "Project Room" in reply and "/resume <title>" not in reply
    assert rows == before
    assert store.sessions.get_title("matrix") == "Plan"

    runner._gateway_session_origin_for_id = lambda _sid: dataclasses.replace(
        caller, chat_id="previous", chat_name="Stale Room")
    reply = await runner._handle_resume_command(MessageEvent(text="/sessions all", source=caller))
    assert "Project Room" in reply and "Stale Room" not in reply


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["/sessions", "/resume", "/resume 1"])
async def test_empty_listing_or_invalid_pick_does_not_create_a_route(store, text):
    caller = origin()
    runner = runner_for(store, caller)
    runner.session_store.lookup_by_session_key.return_value = None
    reply = await runner._handle_resume_command(MessageEvent(text=text, source=caller))
    assert reply
    runner.session_store.get_or_create_session.assert_not_called()
    runner.session_store.switch_session.assert_not_called()
    runner._release_running_agent_state.assert_not_called()
