"""Behaviour contracts for ``hermes connectors``."""

from __future__ import annotations

import argparse

import pytest

from hermes_cli.connectors_cmd import cmd_connectors
from hermes_cli.subcommands.connectors import build_connectors_parser


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    build_connectors_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


@pytest.fixture
def portal(monkeypatch):
    calls: list[tuple[str, str]] = []

    class FakePortal:
        def list_accounts(self):
            return [
                {"connectionId": "conn-work", "connector": "gmail", "status": "active", "label": "a@x.test",
                 "alias": "work", "active": True},
                {"connectionId": "conn-home", "connector": "gmail", "status": "active", "label": "b@x.test",
                 "alias": "home", "active": True},
                {"connectionId": "conn-old", "connector": "gmail", "status": "revoked", "label": "c@x.test",
                 "alias": None, "active": False},
                {"connectionId": "conn-retired", "connector": "gmail", "status": "inactive", "label": "d@x.test",
                 "alias": None, "active": False, "disabled": True},
            ]

        def delete_account(self, connection_id):
            calls.append((connection_id, "deleted"))
            return {"connectionId": connection_id, "connector": "gmail", "status": "removed"}

        def rename_account(self, connection_id, alias):
            calls.append((connection_id, alias))
            return {"connectionId": connection_id, "connector": "gmail", "alias": alias, "label": "a@x.test"}

    monkeypatch.setattr("tools.connectors.portal.client.PortalConnectorClient", FakePortal)
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True, raising=False)
    return calls


def test_rename_parses_app_name_and_new_name(portal):
    args = _parse("connectors", "rename", "gmail", "work", "--to", "home")

    assert (args.connectors_action, args.app, args.name, args.to) == ("rename", "gmail", "work", "home")
    assert args.func(args) == 0
    assert portal == [("conn-work", "home")]


def test_rename_targets_the_named_account(portal, capsys):
    rc = cmd_connectors(_parse("connectors", "rename", "gmail", "work", "--to", "office"))

    assert rc == 0
    assert portal == [("conn-work", "office")]
    assert "office" in capsys.readouterr().out


def test_rename_to_an_invalid_name_calls_nothing(portal, capsys):
    rc = cmd_connectors(_parse("connectors", "rename", "gmail", "work", "--to", "Bad Name"))

    assert rc == 1
    assert portal == []
    assert "lowercase" in capsys.readouterr().err


def test_reconnect_repairs_an_unnamed_account_by_its_id(portal, monkeypatch):
    from tools.connectors import account

    started: list[dict] = []

    def stop_after_start(names, **kwargs):
        started.append({"names": names, **kwargs})
        raise KeyboardInterrupt

    monkeypatch.setattr(account, "find_or_start_operation", stop_after_start)
    with pytest.raises(KeyboardInterrupt):
        cmd_connectors(_parse("connectors", "connect", "gmail", "--reconnect", "--alias", "c@x.test"))

    assert started == [{"names": ["gmail"], "action": "reconnect", "profile_home": None, "repair_id": "conn-old"}]


def test_reconnect_on_a_connected_account_starts_nothing(portal, monkeypatch, capsys):
    from tools.connectors import account

    started: list[dict] = []
    monkeypatch.setattr(account, "find_or_start_operation", lambda names, **kw: started.append(kw))

    rc = cmd_connectors(_parse("connectors", "connect", "gmail", "--reconnect", "--alias", "work"))

    assert rc == 0
    assert started == []
    assert "is connected" in capsys.readouterr().out


def test_forced_reconnect_on_a_connected_account_repairs_it_by_id(portal, monkeypatch):
    from tools.connectors import account

    started: list[dict] = []

    def stop_after_start(names, **kwargs):
        started.append(kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(account, "find_or_start_operation", stop_after_start)
    with pytest.raises(KeyboardInterrupt):
        cmd_connectors(_parse("connectors", "connect", "gmail", "--reconnect", "--force", "--alias", "work"))

    assert started[0]["repair_id"] == "conn-work"


def test_disconnect_can_remove_a_retired_account_by_its_label(portal):
    rc = cmd_connectors(_parse("connectors", "disconnect", "gmail", "--alias", "d@x.test", "--yes"))

    assert rc == 0
    assert portal == [("conn-retired", "deleted")]


def _explain_portal(monkeypatch, *, org_disabled_tools: list[str], account_status: str, token: str = ""):
    """A read-only portal stub: one Drive write action, an org layer, one account. Any write call fails."""
    from tools.connectors.portal.wire import ConnectorPolicyResponse, ConnectorToolsListing

    class ExplainPortal:
        def tools(self, slug):
            return ConnectorToolsListing.model_validate({"connector": slug, "toolkitVersion": "1", "etag": "e", "tools": [
                {"slug": "GOOGLEDRIVE_UPLOAD_FILE", "name": "Upload", "description": "", "facet": "write",
                 "hints": ["write"], "categories": [], "noAuth": False, "deprecated": False}]})

        def policy(self):
            return ConnectorPolicyResponse.model_validate({
                "layers": [{"kind": "org", "id": "acme", "revision": "r1", "body": {
                    "mode": "deny", "disabledConnectors": [],
                    "tools": {"googledrive": {"disable": org_disabled_tools}}}}],
                "effective": {"version": 1, "revision": "r1", "issuedAtMs": 1, "mode": "unrestricted"}})

        def list_accounts(self):
            return [{"connectionId": "conn-1", "connector": "googledrive", "status": account_status,
                     "statusReason": f"grant changed access_token={token}" if token else None,
                     "label": "me@acme.test", "alias": "work", "active": True}]

        def __getattr__(self, name):  # rename/delete/set_policy: explain must never reach them
            raise AssertionError(f"explain called {name}")

    monkeypatch.setattr("tools.connectors.portal.client.PortalConnectorClient", ExplainPortal)
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True, raising=False)


@pytest.mark.parametrize(("org_off", "status", "want", "never"), [
    (["GOOGLEDRIVE_UPLOAD_FILE"], "active",
     ["Organization policy acme: it turns this action off", "work: active", "ask your organization admin"],
     ["--reconnect"]),
    ([], "revoked", ["Policy:   allowed", "work: revoked", "hermes connectors connect googledrive --reconnect"],
     ["organization admin"]),
])
def test_explain_separates_org_policy_from_a_revoked_grant(monkeypatch, capsys, org_off, status, want, never):
    _explain_portal(monkeypatch, org_disabled_tools=org_off, account_status=status)

    rc = cmd_connectors(_parse("connectors", "explain", "googledrive", "GOOGLEDRIVE_UPLOAD_FILE"))

    out = capsys.readouterr().out
    assert rc == 0
    assert all(line in out for line in want), out
    assert not any(line in out for line in never), out
    # The provider's grant is never readable from Hermes, so it is never claimed granted.
    assert "Provider: unknown" in out and "needs write access" in out


def test_explain_says_unknown_when_a_read_fails_and_never_prints_a_token(monkeypatch, capsys):
    from tools.connectors.gateway.errors import ToolGatewayError

    secret = "ya29.a0AfH6SMBx7qZ_fake_token_value_1234567890"
    _explain_portal(monkeypatch, org_disabled_tools=[], account_status="expired", token=secret)

    def down(_self, *_a):
        raise ToolGatewayError("portal down", status=503)

    from tools.connectors.portal import client
    monkeypatch.setattr(client.PortalConnectorClient, "policy", down)
    monkeypatch.setattr(client.PortalConnectorClient, "tools", down)

    rc = cmd_connectors(_parse("connectors", "explain", "googledrive", "GOOGLEDRIVE_UPLOAD_FILE"))

    out = capsys.readouterr().out
    assert rc == 0
    assert "Policy:   unknown" in out and "needs unknown access" in out and "allowed" not in out
    assert secret not in out
