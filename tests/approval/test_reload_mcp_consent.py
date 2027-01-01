"""Typed confirm answers have one parser (``approval.slash_confirm.typed_choice``), and ``/reload mcp`` consent
is decided there once: the word typed after the command, the ``approvals.mcp_reload_confirm`` gate and the
``always`` opt-out. The canonical gateway's ``reload.mcp``
reads that gate from the authority's own profile like the TUI gateway does."""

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


@pytest.mark.parametrize(("raw", "allowed", "choice"), [
    (" Approve ", None, "once"),
    ("y", None, "once"),
    ("approve once", None, "once"),
    ("remember", None, "always"),
    ("n", None, "cancel"),
    ("deny", None, "cancel"),
    ("2", None, None),  # a chat reply has no numbered rows
    ("2", ["once", "always", "cancel"], "always"),
    ("yes", ["cancel", "yes"], "yes"),  # a modal's own id wins over a word that names a choice it lacks
    ("1", ["cancel", "yes"], "cancel"),  # a row number picks that modal's own row
    ("²", ["once", "always", "cancel"], None),  # a superscript is a digit to str.isdigit, not a row
    ("2", ["once", "cancel"], "cancel"),
    ("5", ["5", "10", "25", "custom", "cancel"], "5"),  # an id wins: a picked $5 preset is not row 5 (cancel)
    ("2", ["5", "10", "25", "custom", "cancel"], "10"),
    ("3", ["once", "cancel"], None),
    ("later", None, None),
])
def test_one_parser_reads_every_typed_confirm_answer(raw, allowed, choice):
    assert slash_confirm.typed_choice(raw, allowed) == choice


@pytest.mark.parametrize(("params", "choice"), [
    ({}, None),
    ({"answer": "later"}, None),
    ({"answer": "now"}, "once"),
    ({"answer": "cancel"}, "cancel"),
    ({"answer": "always"}, "always"),
    ({"confirm": True}, "once"),
    ({"always": True, "answer": "cancel"}, "always"),
])
def test_reload_consent_is_parsed_from_the_call(params, choice):
    assert slash_confirm.mcp_reload_choice(params) == choice


@pytest.mark.parametrize(("choice", "gate", "status"), [
    (None, True, "confirm_required"),
    ("cancel", True, "cancelled"),
    ("cancel", False, "cancelled"),  # a typed cancel is a cancel even with the prompt off
    ("once", True, None),
    ("always", True, None),
    (None, False, None),
])
def test_reload_consent_decides_the_refusal(choice, gate, status):
    _confirm_gate(gate)

    refusal = slash_confirm.mcp_reload_refusal(choice)

    assert (refusal or {}).get("status") == status
    if status == "confirm_required":
        assert refusal == {"status": "confirm_required", "message": slash_confirm.MCP_RELOAD_CONFIRM_MESSAGE}


@pytest.mark.parametrize(("choice", "opted_out"), [("always", True), ("once", False), (None, False)])
def test_an_always_consent_writes_the_opt_out_to_the_profile_config(choice, opted_out):
    _confirm_gate(True)

    from agent.i18n import t

    saved, line = slash_confirm.mcp_reload_opt_out(choice)

    assert saved is opted_out
    assert line == (t("gateway.reload_mcp.always_followup") if opted_out else "")
    # The next bare /reload mcp asks again only when the opt-out was not written.
    assert (slash_confirm.mcp_reload_refusal(None) is None) is opted_out


def test_an_always_consent_that_could_not_be_saved_does_not_report_the_opt_out(monkeypatch):
    """``--ignore-user-config`` refuses every config write."""
    _confirm_gate(True)
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")

    from agent.i18n import t

    assert slash_confirm.mcp_reload_opt_out("always") == (False, t("gateway.reload_mcp.always_save_failed"))

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG")
    assert slash_confirm.mcp_reload_refusal(None) is not None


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
