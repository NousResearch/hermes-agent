"""The history routes Desktop reads hide a credential an older version stored with a failed turn."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent import redact
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

SECRET = "Q7wE9rT2" * 5
ERROR = f"401 for url https://api.test/v1/models?key={SECRET}"
SURFACE = {"code": "usage_window", "message": ERROR, "usage_limit": {"message": ERROR, "scope": "all"}}


@pytest.mark.parametrize("path", [
    "messages?limit=10&order=oldest", "messages/around?row_id={prompt}", "messages/{failed}",
], ids=["page", "around", "one row"])
def test_a_stored_failed_turn_hides_the_credential(tmp_path, monkeypatch, path):
    from hermes_cli.web_routers.sessions import manage_router

    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)  # the user's opt-out does not cover the wire
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "chat", "desktop")
        prompt, failed = seed_messages(
            store, "chat", {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "The turn failed.", "display_kind": "failed_turn",
             "display_metadata": {"error": ERROR, "error_surface": SURFACE}})
    app = FastAPI()
    app.include_router(manage_router)
    with TestClient(app) as client:
        reply = client.get("/api/sessions/chat/" + path.format(prompt=prompt, failed=failed))

    assert reply.status_code == 200 and SECRET not in reply.text
    body = reply.json()
    row = body["messages"][-1] if "messages" in body else body["message"]
    shown = row["display_metadata"]
    assert shown["error"].startswith("401 for url https://api.test/v1/models?key=")
    assert shown["error_surface"] == {"code": "usage_window", "message": shown["error"],
                                      "usage_limit": {"message": shown["error"], "scope": "all"}}
