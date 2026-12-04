"""Scheduled results are model context in Bot Chat (regression for #163528)."""

from copy import deepcopy
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cron.scheduler_delivery import bot_chat_message
from hermes_cli.web_routers.sessions import _project_for_display, manage_router
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway.server import _history_to_messages


@pytest.mark.parametrize("project", [_project_for_display, _history_to_messages])
@pytest.mark.parametrize(
    ("reply", "visible_reply"),
    [("[SILENT]", []), ("NO_REPLY", []), ("The check needs attention.", ["The check needs attention."])],
)
def test_bot_chat_cron_history(project, reply, visible_reply):
    handoff = bot_chat_message({"name": 'Check "publishing"'}, "Job output")
    other_notice = "An unrelated internal notice."
    rows = [
        {"role": "user", "content": handoff, "display_kind": "internal_notification"},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": handoff},
        {"role": "assistant", "content": "You pasted the job output."},
        {"role": "user", "content": other_notice, "display_kind": "internal_notification"},
        {"role": "assistant", "content": "[SILENT]"},
    ]
    original = deepcopy(rows)

    projected = project(rows)
    visible = [
        row.get("display_content", row.get("text", row.get("content")))
        for row in projected
        if row.get("display_kind") != "hidden"
    ]

    assert visible == [*visible_reply, handoff, "You pasted the job output.", other_notice, "[SILENT]"]
    assert rows == original


@pytest.mark.parametrize("tool_rounds", [0, 20])
def test_silent_cron_reply_stays_hidden_across_rest_page_boundary(tmp_path, monkeypatch, tool_rounds):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    sid = "bot-cron-history"
    handoff = bot_chat_message({"name": "Check publishing"}, "Job output")
    rows = [
        {"role": "user", "content": "Human prompt"},
        {"role": "assistant", "content": "Human reply"},
        {"role": "user", "content": handoff, "display_kind": "internal_notification"},
    ]
    for index in range(tool_rounds):
        call_id = f"call-{index}"
        rows.extend([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
            ]},
            {"role": "tool", "content": "Checked.", "tool_call_id": call_id},
        ])
    rows.append({"role": "assistant", "content": "[SILENT]"})
    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as store, TestClient(app) as client:
        seed_session(store, sid, "desktop")
        store.messages.append_batch(sid, [NewMessage.from_live(row) for row in rows])
        for paging in ("order=latest", f"order=oldest&offset={len(rows) - 1}"):
            result = client.get(f"/api/sessions/{sid}/messages?limit=1&{paging}")
            assert result.status_code == 200
            [reply] = result.json()["messages"]
            assert reply["content"] == "[SILENT]"
            assert reply["display_kind"] == "hidden"
            assert reply["display_content"] == ""

        timeline = client.get(f"/api/sessions/{sid}/timeline")
        assert timeline.status_code == 200
        assert [entry["preview"] for entry in timeline.json()["entries"]] == ["Human prompt"]
