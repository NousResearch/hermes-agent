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


def _run(monkeypatch, alias=None):
    client = _Client()
    monkeypatch.setattr(bridge, "execute_with_files", lambda c, planned, task_id: c.execute(planned))
    monkeypatch.setattr(account_pin, "current_session_id", lambda: SID)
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
