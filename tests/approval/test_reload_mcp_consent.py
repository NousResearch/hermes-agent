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


@pytest.mark.parametrize(("params", "opted_out"), [
    ({"answer": "always"}, True),
    ({"always": True}, True),
    ({"answer": "now"}, False),
    ({"confirm": True}, False),
])
def test_an_always_consent_writes_the_opt_out_to_the_profile_config(params, opted_out):
    _confirm_gate(True)

    assert slash_confirm.mcp_reload_opt_out(params) is opted_out
    # The next bare /reload mcp asks again only when the opt-out was not written.
    assert (slash_confirm.mcp_reload_refusal({}) is None) is opted_out


def test_an_always_consent_that_could_not_be_saved_does_not_report_the_opt_out(monkeypatch):
    """``--ignore-user-config`` refuses every config write."""
    _confirm_gate(True)
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")

    assert slash_confirm.mcp_reload_opt_out({"answer": "always"}) is False

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG")
    assert slash_confirm.mcp_reload_refusal({}) is not None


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
