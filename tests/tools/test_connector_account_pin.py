"""``@app:<slug>/<alias>`` pins one hosted account for a session; the execute boundary holds to it."""

import pytest

from agent.context_references import preprocess_context_references_async
from tools.connectors import account_pin
from tools.connectors.gateway import bridge
from tools.connectors.gateway.merge import partition_calls

SID = "sess-pin"


def _accounts():
    return [
        {"connectionId": "ca_work", "connector": "googledrive", "alias": "work", "label": "w@x", "status": "active",
         "disabled": False, "updatedAt": "2026-12-01T00:00:00Z"},
        {"connectionId": "ca_home", "connector": "googledrive", "alias": "home", "label": "h@x", "status": "active",
         "disabled": False, "updatedAt": "2026-12-02T00:00:00Z"},
    ]


@pytest.fixture
def directory(monkeypatch):
    rows = _accounts()
    monkeypatch.setattr(account_pin, "_default_accounts", lambda: [dict(r) for r in rows])
    monkeypatch.setattr("tools.connectors.gateway.client.agent_off", lambda: frozenset())
    account_pin.clear(SID)
    yield rows
    account_pin.clear(SID)


class _Client:
    def __init__(self):
        self.sent = []

    def execute(self, planned, **_):
        self.sent.extend(planned)
        return [{"data": {"ok": True}, "error": None} for _ in planned]


def _run(monkeypatch, alias=None, sid=SID):
    client = _Client()
    monkeypatch.setattr(bridge, "execute_with_files", lambda c, planned, task_id: c.execute(planned))
    monkeypatch.setattr(account_pin, "current_session_id", lambda: sid)
    args = {"q": "x", **({"connector_alias": alias} if alias else {})}
    planned = partition_calls([{"name": "connectors__googledrive__search", "arguments": args}]).remote
    entries = bridge.run_remote(list(planned), "call-1", availability=lambda: True, client_factory=lambda: client)
    return entries, client.sent


@pytest.mark.asyncio
async def test_picked_account_binds_and_boundary_refuses_any_other(directory, monkeypatch, tmp_path):
    token = account_pin.completion_items("googledrive/wo")[0]["text"]
    result = await preprocess_context_references_async(f"find the budget {token}", cwd=tmp_path, context_length=100000,
                                                       session_id=SID)
    assert not result.blocked and account_pin.pins_for(SID)["googledrive"].connection_id == "ca_work"

    entries, sent = _run(monkeypatch)  # the model named no account: the pinned one is sent, not the newest
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "work"
    entries, sent = _run(monkeypatch, alias="home")
    assert entries[0]["error"]["code"] == "ACCOUNT_PINNED" and sent == []


@pytest.mark.asyncio
async def test_reconnect_after_pick_demands_reconfirmation(directory, monkeypatch, tmp_path):
    token = account_pin.completion_items("googledrive/work")[0]["text"]
    directory[0].update(connectionId="ca_work2", updatedAt="2026-12-17T00:00:00Z")  # reconnected before send
    result = await preprocess_context_references_async(f"use {token}", cwd=tmp_path, context_length=100000,
                                                       session_id=SID)
    assert result.blocked and "pick it again" in result.warnings[0] and not account_pin.pins_for(SID)

    await preprocess_context_references_async("use @app:googledrive/work", cwd=tmp_path, context_length=100000,
                                              session_id=SID)
    directory[0].update(updatedAt="2026-12-18T00:00:00Z")  # repaired mid-session
    entries, sent = _run(monkeypatch)
    assert entries[0]["error"]["code"] == "ACCOUNT_RECONFIRM_REQUIRED" and sent == []


@pytest.mark.asyncio
async def test_pin_follows_compression_stays_in_profile_and_ends_only_when_the_user_says(
        directory, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from agent.conversation_compression import _carry_session_state_to_child

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    await preprocess_context_references_async("use @app:googledrive/work", cwd=tmp_path, context_length=100000,
                                              session_id=SID)
    # Compression rotates the session id; the production carry moves the choice to the continuation.
    _carry_session_state_to_child(SimpleNamespace(session_id="sess-child", _session_db=None), SID, None)
    assert not account_pin.pins_for(SID)
    entries, sent = _run(monkeypatch, sid="sess-child")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "work"
    entries, sent = _run(monkeypatch, alias="home", sid="sess-child")
    assert entries[0]["error"]["code"] == "ACCOUNT_PINNED" and sent == []
    # No conversation bound while this profile pins the app: refused, never the default account.
    entries, sent = _run(monkeypatch, sid="")
    assert entries[0]["error"]["code"] == "ACCOUNT_SCOPE_MISSING" and sent == []

    # Another profile with the same session id sees no pin and cannot clear this one.
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert not account_pin.pins_for("sess-child")
    account_pin.clear("sess-child")
    entries, sent = _run(monkeypatch, alias="home", sid="")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert account_pin.pins_for("sess-child")["googledrive"].alias == "work"
    # A new conversation starts unpinned.
    assert not account_pin.pins_for("sess-new")

    # Explicit unpin: the user lets the app use any account again.
    result = await preprocess_context_references_async("@app:googledrive/* any is fine", cwd=tmp_path,
                                                       context_length=100000, session_id="sess-child")
    assert not result.blocked and not account_pin.pins_for("sess-child")
    entries, sent = _run(monkeypatch, alias="home", sid="sess-child")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"
    account_pin.clear("sess-child")
