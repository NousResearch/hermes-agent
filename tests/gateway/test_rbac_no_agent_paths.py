"""Req 9 / design §7: every TUI/Desktop control-plane RPC that can execute commands or change
permissions answers to the owner definition (design §3, Req 14).

Invariants exercised here (operator addendum 31.12.2026):
* I1 fail-closed: missing, unverified, stale or forged identity -> deny + exactly one WARN;
  an unreadable / invalid policy denies as well.
* I2 central core: the decision comes from ``gateway.toolset_access.is_owner``; no module
  carries a second role table.
* I3 no bypass: the method entry is gated (dispatch table and direct setter alike) and the
  ``manage_connections`` direct tool call carries the AccessSubject into P2.
* I4 compatibility: without a ``toolset_rbac`` block every RPC behaves exactly as today.
* I5 no asserted identity: caller-supplied fields and OS/host-owner stamps never count.
"""

import json
import logging
from types import SimpleNamespace

import pytest

import tui_gateway.server as srv
from gateway.toolset_access import AccessSubject
from tui_gateway.transport import bind_transport, reset_transport

LOGIN = 'auth:v1:["basic","hermes","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","hermes","bob"]'
OWNER_MSG = "Restricted to the owner while a toolset_rbac policy is active."


def _rbac_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": {LOGIN: "owner", MEMBER_LOGIN: "member"}},
            "default_role": "member",
        }
    }


def _warnings(caplog):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


@pytest.fixture
def gating_on(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: _rbac_config())


@pytest.fixture
def gating_off(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {})


def _as(identity):
    """Bind a transport whose server-minted login identity is *identity* (surface tui)."""
    if identity is None:
        return SimpleNamespace(auth_identity=None)
    return SimpleNamespace(auth_identity=identity)


def _as_login(login):
    """A transport whose server-minted identity is the canonical login string *login*."""
    from gateway.session_identity import parse_authenticated_subject

    provider, issuer, user = parse_authenticated_subject(login)
    return _as({"user_id": user, "provider": provider, "issuer": issuer})


def _login(transport):
    """Context manager: run the body with *transport* as the calling transport."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        token = bind_transport(transport)
        try:
            yield transport
        finally:
            reset_transport(token)
    return _ctx()


def _call(method, rid=1, **params):
    return srv._methods[method](rid, params)


def _session(sid, auth_user_id=None, **extra):
    session = {"session_key": sid, "auth_user_id": auth_user_id, "profile_home": None,
               "running": False, "transport": None, "agent": None, **extra}
    return session


# --- shell.exec (design §3/§7: is_owner, else 4005) ----------------------------------------

def test_shell_exec_without_login_is_4005(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="echo hi")
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


def test_shell_exec_non_owner_is_4005(gating_on, caplog):
    member = {"user_id": "bob", "provider": "basic", "issuer": "hermes"}
    with _login(_as(member)), caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="echo hi")
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


def test_shell_exec_owner_passes_the_gate(gating_on, caplog):
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="")
    # The gate let the owner through to the body's own validation, nothing ran.
    assert out["error"]["code"] == 4004
    assert _warnings(caplog) == []


def test_shell_exec_gating_off_keeps_the_blocklist(gating_off):
    out = _call("shell.exec", command="")
    assert out["error"]["code"] == 4004
    out = _call("shell.exec", command="rm -rf / --no-preserve-root")
    assert out["error"]["code"] == 4005
    assert "blocked" in out["error"]["message"]


# --- config.set / _set_yolo ----------------------------------------------------------------

def test_config_set_non_owner_session_is_denied(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_login(MEMBER_LOGIN)), caplog.at_level(logging.WARNING):
        out = _call("config.set", session_id="s-bob", key="theme", value="dark")
    assert out["error"]["code"] == 4035 and out["error"]["message"] == OWNER_MSG
    assert len(_warnings(caplog)) == 1


def test_config_set_owner_session_passes_the_gate(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_login(LOGIN)), caplog.at_level(logging.WARNING):
        out = _call("config.set", session_id="s-frank", key="no_such_key", value="x")
    assert out["error"]["code"] == 4002
    assert _warnings(caplog) == []


def test_config_set_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("config.set", key="theme", value="dark")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_set_yolo_direct_caller_is_gated(gating_on, caplog, monkeypatch):
    """I3: the yolo setter is gated itself, not only through ``config.set``."""
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_login(MEMBER_LOGIN)), caplog.at_level(logging.WARNING):
        out = srv._CONFIG_SETTERS["yolo"](1, {"scope": "global"}, "yolo", "1", srv._sessions["s-bob"])
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_set_yolo_owner_global_write_passes(gating_on, caplog, monkeypatch):
    writes = []
    monkeypatch.setattr(srv, "_write_config_key", lambda key, value: writes.append((key, value)))
    monkeypatch.setattr(srv, "_emit_all_session_info", lambda: None)
    session = _session("s-frank", LOGIN)
    with _login(_as_login(LOGIN)), caplog.at_level(logging.WARNING):
        out = srv._CONFIG_SETTERS["yolo"](1, {"scope": "global"}, "yolo", "1", session)
    assert out["result"] == {"key": "yolo", "value": "1", "scope": "global"}
    assert writes == [("approvals.mode", "off")]


def test_toolset_rbac_key_is_not_settable(gating_on, monkeypatch):
    """The policy block is not writable over the RPC (no setter for it, 4002 before any save)."""
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_login(LOGIN)):
        out = _call("config.set", session_id="s-frank", key="toolset_rbac", value={"toolset_roles": {"owner": ["*"]}})
    assert out["error"]["code"] == 4002
    assert "unknown config key" in out["error"]["message"]


def test_config_set_gating_off_is_unchanged(gating_off):
    out = _call("config.set", key="no_such_key", value="x")
    assert out["error"]["code"] == 4002
    assert "unknown config key" in out["error"]["message"]


# --- tools.configure -------------------------------------------------------------------------

def test_tools_configure_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("tools.configure", action="enable", names=["web"])
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_tools_configure_non_owner_is_denied(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-bob", _session("s-bob", MEMBER_LOGIN))
    with _login(_as_login(MEMBER_LOGIN)), caplog.at_level(logging.WARNING):
        out = _call("tools.configure", session_id="s-bob", action="enable", names=["web"])
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_tools_configure_owner_passes_the_gate(gating_on, caplog, monkeypatch):
    monkeypatch.setitem(srv._sessions, "s-frank", _session("s-frank", LOGIN))
    with _login(_as_login(LOGIN)), caplog.at_level(logging.WARNING):
        out = _call("tools.configure", session_id="s-frank", action="bogus", names=["web"])
    assert out["error"]["code"] == 4017
    assert _warnings(caplog) == []


def test_tools_configure_gating_off_is_unchanged(gating_off):
    out = _call("tools.configure", action="bogus", names=["web"])
    assert out["error"]["code"] == 4017


# --- vault.source.set -----------------------------------------------------------------------

def test_vault_source_set_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("vault.source.set", name="bitwarden", enabled=True)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_vault_source_set_non_owner_is_denied(gating_on, caplog):
    member = {"user_id": "bob", "provider": "basic", "issuer": "hermes"}
    with _login(_as(member)), caplog.at_level(logging.WARNING):
        out = _call("vault.source.set", name="bitwarden", enabled=True)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_vault_source_set_owner_passes_the_gate(gating_on, caplog):
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("vault.source.set", name="nope-not-a-source", enabled=True)
    assert out["error"]["code"] == 5095
    assert "unknown vault source" in out["error"]["message"]
    assert _warnings(caplog) == []


def test_vault_source_set_gating_off_is_unchanged(gating_off):
    out = _call("vault.source.set", name="nope-not-a-source", enabled=True)
    assert out["error"]["code"] == 5095


# --- reload.mcp / skills.manage / plugins.manage -------------------------------------------

def test_reload_mcp_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("reload.mcp")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_reload_mcp_owner_passes_the_gate(gating_on, caplog, monkeypatch):
    from approval import slash_confirm

    monkeypatch.setattr(slash_confirm, "mcp_reload_choice", lambda params: {})
    monkeypatch.setattr(slash_confirm, "mcp_reload_refusal", lambda consent: "confirm first")
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("reload.mcp")
    assert out["result"] == "confirm first"
    assert _warnings(caplog) == []


def test_skills_manage_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("skills.manage", action="list")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_skills_manage_owner_passes_the_gate(gating_on, caplog):
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("skills.manage", action="bogus")
    assert out["error"]["code"] == 4017
    assert _warnings(caplog) == []


def test_skills_manage_gating_off_is_unchanged(gating_off):
    out = _call("skills.manage", action="bogus")
    assert out["error"]["code"] == 4017


def test_plugins_manage_without_login_is_denied(gating_on, caplog):
    with caplog.at_level(logging.WARNING):
        out = _call("plugins.manage", action="list")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_plugins_manage_owner_passes_the_gate(gating_on, caplog):
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("plugins.manage", action="bogus")
    assert out["error"]["code"] == 4017
    assert _warnings(caplog) == []


def test_plugins_manage_gating_off_is_unchanged(gating_off):
    out = _call("plugins.manage", action="bogus")
    assert out["error"]["code"] == 4017


# --- manage_connections (is_owner AND AccessSubject into P2) --------------------------------

def _conn_request(sid):
    return SimpleNamespace(owner=SimpleNamespace(session_id=sid), connectors=[], reconnect=False)


def test_manage_connections_without_subject_is_denied(gating_on, caplog):
    session = _session("s-anon", None)
    with caplog.at_level(logging.WARNING):
        out = srv._session_connector_rpc(1, _conn_request("s-anon"), session, "status")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_manage_connections_carries_the_subject_into_p2(gating_on, caplog, monkeypatch):
    seen = {}

    def fake_handle_function_call(name, args, **kwargs):
        seen["name"], seen["kwargs"] = name, kwargs
        return json.dumps({"connectors": []})

    monkeypatch.setattr("tools.calls.handle_function_call", fake_handle_function_call)
    monkeypatch.setattr(srv, "_session_connector_gate", lambda rid, session, action, **kw: ([], None, None))
    monkeypatch.setattr(srv, "_connector_owner_matches", lambda sid, session, home: True)
    session = _session("s-frank", LOGIN)
    with _login(_as_login(LOGIN)), caplog.at_level(logging.WARNING):
        out = srv._session_connector_rpc(1, _conn_request("s-frank"), session, "status")
    assert "result" in out
    assert seen["name"] == "manage_connections"
    subject = seen["kwargs"]["rbac_subject"]
    assert isinstance(subject, AccessSubject)
    assert subject.surface == "tui" and subject.subject_id == LOGIN and subject.verified is True
    assert _warnings(caplog) == []


# --- I1 fail-closed -------------------------------------------------------------------------

def test_policy_load_error_denies_fail_closed(monkeypatch, caplog):
    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="")
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


def test_invalid_policy_block_denies_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {"toolset_rbac": {}})
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)), caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="")
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


def test_unverified_identity_denies_with_one_warning(gating_on, caplog):
    transport = SimpleNamespace(auth_identity={"user_id": "", "provider": "basic"})
    with _login(transport), caplog.at_level(logging.WARNING):
        out = _call("vault.source.set", name="bitwarden", enabled=True)
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


# --- I2 central core -------------------------------------------------------------------------

def test_gate_decides_through_the_central_policy_core(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner

    def spy(policy, subject):
        seen.append(subject)
        return real(policy, subject)

    monkeypatch.setattr(core, "is_owner", spy)
    owner = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
    with _login(_as(owner)):
        out = _call("shell.exec", command="")
    assert out["error"]["code"] == 4004
    assert len(seen) == 1 and seen[0].surface == "tui" and seen[0].subject_id == LOGIN

    monkeypatch.setattr(core, "is_owner", lambda policy, subject: False)
    member = {"user_id": "bob", "provider": "basic", "issuer": "hermes"}
    with _login(_as(member)):
        out = _call("shell.exec", command="")
    assert out["error"]["code"] == 4005


# --- I5 no asserted identity -------------------------------------------------------------------

def test_caller_supplied_identity_fields_never_count(gating_on, caplog):
    forged = {
        "command": "", "user_id": LOGIN, "auth_user_id": LOGIN, "subject": LOGIN,
        "principal_subject": LOGIN, "host_owner_subject": LOGIN,
        "headers": {"X-User": LOGIN, "X-Forwarded-User": LOGIN},
    }
    with caplog.at_level(logging.WARNING):
        out = srv._methods["shell.exec"](1, forged)
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("stamp", ["sid:S-1-5-21-1000", "uid:1000", "frank", "principal:dashboard:abc"])
def test_os_and_host_owner_stamps_are_never_owner(gating_on, caplog, monkeypatch, stamp):
    monkeypatch.setitem(srv._sessions, "s-x", _session("s-x", stamp))
    peer = SimpleNamespace(auth_identity={"user_id": stamp, "provider": "local"})
    with _login(peer), caplog.at_level(logging.WARNING):
        out = _call("config.set", session_id="s-x", key="theme", value="dark")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


def test_host_owner_subject_in_config_rejects_the_whole_policy():
    from gateway.toolset_access import is_owner, load_policy_from_config

    config = {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"]},
            "subjects": {"tui": {"sid:S-1-5-21-1000": "owner"}},
        }
    }
    import logging as _logging

    record_logger = _logging.getLogger("gateway.toolset_access")
    policy = load_policy_from_config(config)
    assert record_logger is not None
    assert policy is not None and policy.invalid is True
    assert is_owner(policy, AccessSubject("tui", "sid:S-1-5-21-1000", True, "host-owner")) is False


# --- I3 / I4 cross-checks -----------------------------------------------------------------------

def test_stale_or_forged_session_stamp_cannot_become_owner(gating_on, caplog, monkeypatch):
    """A session stamped with an unknown login denies even when the login looks right."""
    forged = 'auth:v1:["basic","hermes","mallory"]'
    monkeypatch.setitem(srv._sessions, "s-m", _session("s-m", forged))
    with _login(_as_login(forged)), caplog.at_level(logging.WARNING):
        out = _call("config.set", session_id="s-m", key="theme", value="dark")
    assert out["error"]["code"] == 4035
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("method,params,expected", [
    ("shell.exec", {"command": ""}, 4004),
    ("config.set", {"key": "no_such_key", "value": "x"}, 4002),
    ("tools.configure", {"action": "bogus", "names": ["web"]}, 4017),
    ("vault.source.set", {"name": "nope-not-a-source", "enabled": True}, 5095),
    ("skills.manage", {"action": "bogus"}, 4017),
    ("plugins.manage", {"action": "bogus"}, 4017),
])
def test_gating_off_behaves_exactly_as_today(gating_off, method, params, expected):
    out = srv._methods[method](1, params)
    assert out["error"]["code"] == expected
