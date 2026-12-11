"""``/reload mcp`` consent is decided once, in ``approval.slash_confirm``: the word typed after the command,
the ``approvals.mcp_reload_confirm`` gate and the ``always`` opt-out. The canonical gateway's ``reload.mcp``
reads that gate from the authority's own profile like the TUI gateway does, instead of refusing every call
that lacks ``confirm``."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from approval import slash_confirm
from gateway import session_ancillary
from hermes_constants import get_hermes_home
from persistence.core.errors import AuthorityRefusal


def _confirm_gate(on: bool) -> None:
    (get_hermes_home() / "config.yaml").write_text(
        f"approvals:\n  mcp_reload_confirm: {'true' if on else 'false'}\n", encoding="utf-8")


@pytest.mark.parametrize(("params", "gate", "refused"), [
    ({}, True, True),
    ({"answer": "later"}, True, True),
    ({"answer": "cancel"}, True, True),
    ({"answer": "now"}, True, False),
    ({"answer": " Approve "}, True, False),
    ({"answer": "always"}, True, False),
    ({"confirm": True}, True, False),
    ({"always": True}, True, False),
    ({}, False, False),
])
def test_one_parser_decides_reload_consent(params, gate, refused):
    _confirm_gate(gate)

    refusal = slash_confirm.mcp_reload_refusal(params)

    assert (refusal is not None) is refused
    if refused:
        assert refusal == {"status": "confirm_required", "message": slash_confirm.MCP_RELOAD_CONFIRM_MESSAGE}


@pytest.mark.parametrize(("params", "landed", "opted_out"), [
    ({"answer": "always"}, True, True),
    ({"always": True}, True, True),
    ({"answer": "always"}, False, False),
    ({"answer": "now"}, True, False),
    ({"confirm": True}, True, False),
])
def test_only_an_always_consent_that_landed_reports_the_opt_out(monkeypatch, params, landed, opted_out):
    import cli

    saved = []
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or landed)

    assert slash_confirm.mcp_reload_opt_out(params) is opted_out
    expect_write = params.get("always") is True or params.get("answer") == "always"
    assert saved == ([("approvals.mcp_reload_confirm", False)] if expect_write else [])


def _connection():
    return SimpleNamespace(actor=SimpleNamespace(capabilities={"session:control"}),
                           authority=SimpleNamespace(profile_id=str(get_hermes_home())))


@pytest.mark.parametrize("params", [{"session_id": "s1"}, {"session_id": "s1", "answer": "later"}])
def test_canonical_reload_without_consent_asks_with_the_shared_message(params):
    _confirm_gate(True)

    result = asyncio.run(session_ancillary.reload_mcp(_connection(), SimpleNamespace(session_id="s1"), params))

    assert result == {"status": "confirm_required", "message": slash_confirm.MCP_RELOAD_CONFIRM_MESSAGE}


def test_canonical_reload_refuses_an_unknown_param():
    with pytest.raises(AuthorityRefusal):
        asyncio.run(session_ancillary.reload_mcp(_connection(), SimpleNamespace(session_id="s1"), {"bogus": 1}))
