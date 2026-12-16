"""Outbound-first sends are booked in the delivery ledger.

The two callers of the ``send_message_tool`` entrypoint - the ``hermes send`` CLI
and the opt-in MCP server - route through ``_handle_send``; until now they left no
trace in ``delivery_obligations``, so delivery accounting saw only the
gateway-response half of outbound traffic (production receipt: a
``hermes send -t weixin`` approval push invisible in the ledger, gateway.log AND
the session mirror on the same day). Cron standalone sends and the kanban notifier
dial ``_send_to_platform``/``adapter.send`` directly and stay out of scope here,
matching ``_ledger_outbound_send``'s docstring. These tests drive the real
``send_message_tool`` entrypoint against a temp-HERMES_HOME ledger.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import gateway.delivery_ledger as dl
from gateway.config import Platform
from gateway.outbound.send import send_message_tool
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

CHAT_ID = "c1-home"


@pytest.fixture
def ledger_db(tmp_path, monkeypatch):
    """Isolated launch home for the ledger's store, with the config gate forced on."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    return home


def _send(message, *, ok=True):
    """Invoke the real tool entrypoint against a patched standalone send path."""
    config = SimpleNamespace(
        platforms={Platform.SIGNAL: SimpleNamespace(enabled=True, token=None, extra={})},
        get_home_channel=lambda _p: SimpleNamespace(chat_id=CHAT_ID),
    )

    async def _record(platform, pconfig, chat_id, message, **kwargs):
        if ok:
            return {"success": True, "message_id": "m1"}
        return {"error": "connection refused"}

    with patch("gateway.config.load_gateway_config", return_value=config), patch(
        "tools.context.is_interrupted", return_value=False
    ), patch("gateway.outbound.send.run_async", side_effect=lambda c: asyncio.run(c)), patch(
        "gateway.outbound.send._send_to_platform", side_effect=_record
    ), patch("gateway.mirror.mirror_to_session", return_value=False):
        return json.loads(
            send_message_tool({"action": "send", "target": "signal", "message": message})
        )


def _select(home, columns):
    """``columns`` of every booked row. A send that books nothing must leave the ledger empty —
    including the never-created-table case, since the store only creates it on the first write."""
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'"
        ).fetchone():
            return []
        return [tuple(row) for row in conn.execute(f"SELECT {columns} FROM delivery_obligations")]


def _rows(home):
    return _select(home, "platform, chat_id, thread_id, state, attempts, content")


def test_successful_outbound_send_books_delivered_ledger_row(ledger_db):
    result = _send("deploy finished")
    assert result["success"] is True
    assert _rows(ledger_db) == [("signal", CHAT_ID, None, "delivered", 0, "deploy finished")]


def test_failed_outbound_send_books_no_row(ledger_db):
    result = _send("deploy finished", ok=False)
    assert "error" in result
    assert _rows(ledger_db) == []


def test_ledger_disabled_books_no_row(ledger_db, monkeypatch):
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: False)  # override the fixture's on
    result = _send("deploy finished")
    assert result["success"] is True
    assert _rows(ledger_db) == []


def test_identical_sends_book_distinct_rows(ledger_db):
    """The obligation id carries a per-send random ref (``outbound-{uuid4().hex[:12]}``), so two
    identical sends are two audit events. Pins the key's width: the row is written with INSERT OR
    REPLACE keyed on obligation_id, so a constant ref would silently collapse duplicate sends
    into one audit record while every single-send test stays green."""
    assert _send("deploy finished")["success"] is True
    assert _send("deploy finished")["success"] is True
    rows = _rows(ledger_db)
    assert len(rows) == 2, rows
    assert rows[0] == rows[1]  # same family fields — the rows differ only in obligation id


def test_outbound_row_carries_session_profile(ledger_db, monkeypatch):
    """The row attributes the muxed profile the sending agent ran under (session env), so a
    multiplexed gateway can tell the outbound families apart; a bare CLI send — no session
    profile bound — lands as 'default'."""
    monkeypatch.setenv("HERMES_SESSION_PROFILE", "team-a")
    assert _send("deploy finished")["success"] is True
    assert _select(ledger_db, "adapter_profile") == [("team-a",)]


def test_outbound_row_defaults_profile_without_session(ledger_db, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_PROFILE", raising=False)
    assert _send("deploy finished")["success"] is True
    assert _select(ledger_db, "adapter_profile") == [("default",)]


def test_outbound_row_attributes_scoped_profile_without_session(ledger_db, monkeypatch):
    """A multiplexed host runs ``send`` for another profile under a home override, with no session
    profile bound; the row sits in the launch store and must still name that profile."""
    monkeypatch.delenv("HERMES_SESSION_PROFILE", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(ledger_db))
    scoped = ledger_db / "profiles" / "team-b"
    scoped.mkdir(parents=True)
    token = set_hermes_home_override(scoped)
    try:
        assert _send("deploy finished")["success"] is True
    finally:
        reset_hermes_home_override(token)
    assert _select(ledger_db, "adapter_profile") == [("team-b",)]
