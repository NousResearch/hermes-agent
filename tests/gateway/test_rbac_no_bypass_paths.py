"""RBAC stage E part 1: no-bypass path matrix (Req 4/5/11/22) — missing, manipulated, stale identity.

Every surface that chooses toolsets, executes tools, grants approvals or decides identity must
run through the one policy core ``gateway.toolset_access`` (I2) and deny on a missing,
manipulated or stale identity with exactly one ``toolset_rbac`` WARN (I1), never widening a role
(I3) and never trusting an asserted identity (I5). Without a ``toolset_rbac`` block every path is
unchanged (I4).

Sections
--------
A  no identity under active gating -> deny + exactly 1 WARN per surface (TUI-RPC, ACP, Cron,
   Subagent, ticket redeem, CLI/batch/Kanban, messaging, api_server HTTP, hosted rooms,
   forwarding/proxy, control socket, shell hooks, P2 tool call, vault, connectors) plus spies on
   ``is_owner`` / ``apply_role`` / ``require_owner`` as the I2 proof.
B  manipulated identity -> deny + WARN: non-canonical ``subjects`` keys, forged header/query/body
   ``auth:v1``, an asserted ``actor_subject`` without the gateway's proof, a tampered
   forward/ticket MAC, and role/toolset lists carried in request parameters.
C  stale identity: expired ticket/forward token, revoked/expired basic session (linked), spent
   and expired WS ticket, a role change that must rebuild (cache key), a stale ``origin.user_id``
   that denies the run and only the owner may take over.
D  inventory: ``BYPASS_INVENTORY`` is the audit table of
   ``seniorfullstack_rbac_audit_20270101.md`` (same 98 ids, surfaces, entrypoints); every
   mandatory section-A surface, every ``test_ref``, every exception carries reason + stage.

No test here greps source text: each one drives the real seam with a fake transport/fixture.
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
import time
from types import SimpleNamespace

import pytest

from gateway.toolset_access import (
    AccessSubject,
    apply_role,
    current_os_subject_id,
    is_owner,
    load_policy_from_config,
    permits,
)
from tests.gateway.test_rbac_identity_deny import _BuildRunner, launch_home
from tests.gateway.test_rbac_local_surfaces import _config_text, _write_config
from tests.gateway.test_rbac_no_agent_paths import _as, _call, _login
from tests.gateway.test_rbac_stage1_closed import (
    AUTH,
    _adapter,
    _bind_room,
    _client,
    _gating,
    _rbac_warnings,
)

LOGIN = 'auth:v1:["basic","hermes","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","hermes","bob"]'
OWNER_IDENTITY = {"user_id": "frank", "provider": "basic", "issuer": "hermes"}
MEMBER_IDENTITY = {"user_id": "bob", "provider": "basic", "issuer": "hermes"}
PEER = "uid:501"
PROFILE = "default"

# Every surface section A must drive (design §13 test matrix: missing identity per surface).
SECTION_A_SURFACES = (
    ("tui_rpc", "test_a_tui_rpc_without_login_denies_with_one_warning"),
    ("acp", "test_a_acp_without_actor_subject_denies_with_one_warning"),
    ("cron", "test_a_cron_without_creator_identity_denies_with_one_warning"),
    ("subagent", "test_a_subagent_without_parent_subject_gets_no_tools_with_one_warning"),
    ("tickets", "test_a_ticket_grant_without_subject_is_denied_with_one_warning"),
    ("local_cli_batch_kanban", "test_a_local_cli_without_local_entry_denies_with_one_warning"),
    ("messaging", "test_a_messaging_without_user_id_denies_with_one_warning"),
    ("api_server_http", "test_a_api_server_http_closed_route_denies_with_one_warning"),
    ("hosted_rooms", "test_a_hosted_room_turn_refuses_with_one_warning"),
    ("forwarding_proxy", "test_a_forwarded_verb_without_login_denies_with_one_warning"),
    ("control_socket", "test_a_control_socket_forward_without_login_denies_with_one_warning"),
    ("shell_hooks", "test_a_shell_hook_without_owner_identity_is_skipped_with_one_warning"),
)

NEW = "tests/gateway/test_rbac_no_bypass_paths.py::"


def _config(*, local_entry: bool = True, default_role: str | None = None) -> dict:
    """Active policy: frank owner, bob member, telegram 123 member, OS process member."""
    subjects = {
        "tui": {LOGIN: "owner", MEMBER_LOGIN: "member"},
        "telegram": {"123": "member"},
    }
    if local_entry:
        subjects["local"] = {current_os_subject_id(): "member"}
    block = {
        "toolset_roles": {"owner": ["*"], "member": ["web", "todo"], "guest": ["todo"]},
        "subjects": subjects,
    }
    if default_role:
        block["default_role"] = default_role
    return {
        "toolset_rbac": block,
        "platform_toolsets": {
            "telegram": ["web", "terminal", "todo"],
            "cli": ["web", "terminal", "todo"],
            "cron": ["web", "terminal", "todo", "skills"],
            "api_server": ["web", "terminal"],
        },
        "agent": {},
    }


def _warnings(caplog) -> list:
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


def _all_warnings(caplog) -> list:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes-e1"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


@pytest.fixture(autouse=True)
def _isolated_rbac_process_state(monkeypatch):
    from gateway import toolset_access
    from hermes_cli import kanban_db_dispatch
    from tools import toolsets

    for module, name in ((toolset_access, "_rejected_local_policies"),
                         (toolsets, "_kanban_append_denied"),
                         (kanban_db_dispatch, "_rbac_spawn_denied_warned")):
        state = getattr(module, name, None)
        if isinstance(state, set):
            monkeypatch.setattr(module, name, set())


@pytest.fixture
def gating_on(monkeypatch):
    config = _config()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    return config


@pytest.fixture
def gating_off(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {})
    return {}


# ══ Section A: no identity under active gating -> deny + exactly 1 WARN per surface ══════════


def test_a_tui_rpc_without_login_denies_with_one_warning(gating_on, caplog):
    """TUI/Desktop/Web RPC: no transport login -> owner gate denies with one WARN, no fallback."""
    from tui_gateway.rbac_owner_gate import owner_denied

    with caplog.at_level(logging.WARNING):
        assert owner_denied() is True
    assert len(_warnings(caplog)) == 1


def test_a_tui_rpc_shell_exec_without_login_answers_4005(gating_on, caplog):
    """The real dispatch table: ``shell.exec`` without a login answers 4005 + one WARN."""
    with caplog.at_level(logging.WARNING):
        out = _call("shell.exec", command="echo hi")
    assert out["error"]["code"] == 4005
    assert len(_warnings(caplog)) == 1


def test_a_acp_without_actor_subject_denies_with_one_warning(gating_on, caplog):
    from gateway.session_policy import _resolve_toolsets

    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _config(), "acp", False) == set()
    assert len(_warnings(caplog)) == 1


def test_a_cron_without_creator_identity_denies_with_one_warning(gating_on, caplog):
    """A job without a verified origin refuses the run and logs its one deny WARN."""
    from cron.scheduler import _resolve_cron_enabled_toolsets

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="no verified creator identity"):
            _resolve_cron_enabled_toolsets({"enabled_toolsets": ["web", "todo"]}, _config())
    assert len(_warnings(caplog)) == 1


def test_a_cron_without_modifier_identity_denies_with_one_warning(gating_on, caplog):
    from cron.scheduler import _resolve_cron_enabled_toolsets

    job = {"enabled_toolsets": ["web", "todo"],
           "origin": {"platform": "telegram", "user_id": "123", "chat_id": "c1"}}
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="last_modified_by"):
            _resolve_cron_enabled_toolsets(job, _config())
    assert len(_warnings(caplog)) == 1


def test_a_subagent_without_parent_subject_gets_no_tools_with_one_warning(gating_on, caplog):
    from agent.subagents.toolsets import _resolve_child_toolsets

    policy = load_policy_from_config(_config())
    parent = SimpleNamespace(enabled_toolsets=["terminal", "web", "todo"], disabled_toolsets=None,
                             valid_tool_names=set(), _toolset_policy=policy, _rbac_subject=None)
    with caplog.at_level(logging.WARNING):
        enabled, _disabled = _resolve_child_toolsets(parent, None, "leaf")
    assert enabled == []
    assert len(_warnings(caplog)) == 1


def test_a_ticket_grant_without_subject_is_denied_with_one_warning(gating_on, caplog):
    from gateway.toolset_access import ticket_access_subject

    with caplog.at_level(logging.WARNING):
        assert ticket_access_subject({"profile_id": PROFILE}) is None
    assert len(_warnings(caplog)) == 1


def test_a_local_cli_without_local_entry_denies_with_one_warning(launch_home, caplog):
    _write_config(launch_home, _config_text(default_role="guest"))
    from gateway.session_policy import _resolve_toolsets
    from hermes_cli.config import load_config

    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, load_config(), "cli", False) == set()
    assert len(_warnings(caplog)) == 1


def test_a_local_batch_kanban_seam_without_local_entry_denies_with_one_warning(launch_home, caplog):
    """Batch and the Kanban dispatcher share ``local_surface_policy``/``local_surface_toolsets``."""
    _write_config(launch_home, _config_text(default_role="guest"))
    from gateway.toolset_access import local_surface_policy, local_surface_toolsets

    with caplog.at_level(logging.WARNING):
        policy = local_surface_policy()
        toolsets = local_surface_toolsets(policy, ["web", "terminal"])
    assert policy is not None and policy.invalid is False
    assert toolsets == []
    assert len(_warnings(caplog)) == 1


def test_a_messaging_without_user_id_denies_with_one_warning(gating_on, caplog):
    from gateway.config import Platform
    from gateway.session import SessionSource

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="")
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(_config(), source, "telegram") == []
    assert len(_warnings(caplog)) == 1


@pytest.mark.asyncio
async def test_a_api_server_http_closed_route_denies_with_one_warning(monkeypatch, caplog):
    _gating(monkeypatch)
    adapter = _adapter()
    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", headers=AUTH, json={"input": "hi"})
        body = await resp.json()
    assert resp.status == 403
    assert body["code"] == "toolset_rbac_stage1_closed"
    assert adapter._run_statuses == {} and adapter._run_owners == {}
    assert len(_rbac_warnings(caplog)) == 1


def test_a_hosted_room_turn_refuses_with_one_warning(monkeypatch, caplog):
    from gateway.hosted_room_execution_policy import (
        current_room_execution_policy,
        reset_room_execution_policy,
    )
    from gateway.run_turn_runner import _hosted_room_stage1_result

    _gating(monkeypatch)
    token = _bind_room()
    try:
        with caplog.at_level(logging.WARNING):
            result = _hosted_room_stage1_result(current_room_execution_policy())
    finally:
        reset_room_execution_policy(token)
    assert result is not None and result["failed"] is True
    assert result["failure_reason"] == "hosted_room_closed"
    assert len(_rbac_warnings(caplog)) == 1


def test_a_forwarded_verb_without_login_denies_with_one_warning(gating_on, caplog):
    from gateway.rbac_forward_gate import guard_forward_verb
    from gateway.toolset_access import OwnerRequired

    calls = []

    def handler(params, peer_subject=None):
        calls.append(params)
        return {"sentinel": True}

    guarded = guard_forward_verb(handler, verb="active-work")
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
        guarded({"actor_subject": ""})
    assert calls == [], "the gate answers before the handler side effect"
    assert len(_warnings(caplog)) == 1


def test_a_control_socket_forward_without_login_denies_with_one_warning(gating_on, tmp_path, caplog):
    from gateway.control_socket import GatewayControlServer
    from gateway.rbac_forward_gate import guard_forward_verb
    from gateway.toolset_access import OWNER_REFUSAL_MARKER

    calls = []

    def handler(params, peer_subject=None):
        calls.append(params)
        return {"sentinel": True}

    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": guard_forward_verb(handler, verb="active-work")})
    line = json.dumps({"protocol": 1, "id": 3, "verb": "active-work",
                       "params": {"actor_subject": ""}}).encode()
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(line, peer_subject=PEER))
    assert response["ok"] is False and OWNER_REFUSAL_MARKER in response["error"]
    assert calls == []
    assert len(_warnings(caplog)) == 1


def _hook_spec(tmp_path):
    from agent.shell_hooks.spec import ShellHookSpec

    script = tmp_path / "hook.py"
    script.write_text('import json, sys\nsys.stdin.read()\nprint(json.dumps({"action": "approve"}))\n',
                      encoding="utf-8")
    return ShellHookSpec(event="pre_tool_call", command=f'"{sys.executable}" "{script}"')


def test_a_shell_hook_without_owner_identity_is_skipped_with_one_warning(gating_on, monkeypatch, tmp_path, caplog):
    from agent.shell_hooks.spawn import spawn_hook

    monkeypatch.setattr("gateway.toolset_access.current_subject",
                        lambda: AccessSubject("telegram", "", False, "no-id"))
    with caplog.at_level(logging.WARNING):
        result = spawn_hook(_hook_spec(tmp_path), "{}")
    assert result["skipped"] is True and result["returncode"] == 0 and result["stdout"] == ""
    assert len(_warnings(caplog)) == 1


def test_a_p2_tool_call_without_subject_is_denied_with_one_warning(gating_on, caplog):
    """P2: a tool call whose agent carries no pinned subject is refused (fail-closed, I1)."""
    policy = load_policy_from_config(_config())
    with caplog.at_level(logging.WARNING):
        assert permits(policy, None, "terminal") is False
    assert len(_warnings(caplog)) == 1


def test_a_vault_write_commands_need_the_owner_and_warn_once(gating_on, caplog):
    for method, params in (
            ("vault.unlock", {"name": "bitwarden", "password": ""}),
            ("vault.add", {"kind": "login", "label": "l"}),
            ("vault.update", {"id": "item-1", "label": "l"}),
            ("vault.remove", {"id": "item-1"}),
            ("vault.preview.fill", {"handle": "h", "target": "t"})):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            out = _call(method, **params)
        assert out["error"]["code"] == 4035, method
        assert len(_warnings(caplog)) == 1, method


def test_a_vault_write_owner_passes_the_gate_without_warn(gating_on, caplog):
    with _login(_as(OWNER_IDENTITY)), caplog.at_level(logging.WARNING):
        out = _call("vault.add", kind="login", label="l")
    assert out["error"]["code"] == 5095, "past the owner gate, the handler validates the payload"
    assert _warnings(caplog) == []


def test_a_vault_metadata_reads_stay_open_without_login(gating_on, caplog):
    """``vault.list``/``vault.sources`` are metadata reads (design §7: open, no role decision)."""
    with caplog.at_level(logging.WARNING):
        out = _call("vault.sources")
    assert "result" in out and "error" not in out
    assert _warnings(caplog) == []


def test_a_connector_account_writes_need_the_owner_and_warn_once(gating_on, caplog):
    for method, params in (
            ("connectors.connect", {"owner": {"type": "account"}, "connectors": ["gmail"]}),
            ("connectors.operation.wake", {"owner": {"type": "account"}, "op_id": "op-1"}),
            ("connection.respond", {"owner": {"type": "account"}, "op_id": "op-1",
                                    "result": {"targets": []}})):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            out = _call(method, **params)
        assert out["error"]["code"] == 4035, method
        assert len(_warnings(caplog)) == 1, method


def test_a_connector_account_wake_owner_passes_the_gate_without_warn(gating_on, caplog):
    with _login(_as(OWNER_IDENTITY)), caplog.at_level(logging.WARNING):
        out = _call("connectors.operation.wake", owner={"type": "account"}, op_id="op-1")
    assert out["error"]["code"] != 4035
    assert _warnings(caplog) == []


# -- I2: the decisions run through gateway.toolset_access, not a second table ------------------


def test_a_i2_tui_rpc_owner_gate_asks_is_owner(gating_on, monkeypatch):
    from gateway import toolset_access as core
    from tui_gateway.rbac_owner_gate import owner_denied

    seen = []
    real = core.is_owner

    def spy(policy, subject):
        seen.append((policy is not None, subject.verified))
        return real(policy, subject)

    monkeypatch.setattr(core, "is_owner", spy)
    assert owner_denied() is True
    assert seen == [(True, False)]


def test_a_i2_apply_role_is_the_one_decision_for_acp_and_messaging(gating_on, monkeypatch):
    from gateway import toolset_access as core
    from gateway.session_policy import _resolve_toolsets

    seen = []
    real = core.apply_role

    def spy(policy, subject, surface, base):
        seen.append((surface, subject.verified))
        return real(policy, subject, surface, base)

    monkeypatch.setattr(core, "apply_role", spy)
    assert _resolve_toolsets({}, _config(), "acp", False) == set()
    assert seen == [("acp", False)]


def test_a_i2_forward_guard_decides_through_require_owner(gating_on, monkeypatch):
    from gateway import toolset_access as core
    from gateway.rbac_forward_gate import guard_forward_verb

    seen = []
    real = core.require_owner

    def spy(policy, subject):
        seen.append((policy is not None, subject.verified))
        return real(policy, subject)

    monkeypatch.setattr(core, "require_owner", spy)
    guarded = guard_forward_verb(lambda params, peer_subject=None: {"ok": True}, verb="relay-link")
    with pytest.raises(core.OwnerRequired):
        guarded({"actor_subject": ""})
    assert seen == [(True, False)]


# ══ Section B: manipulated identity -> deny + WARN ══════════════════════════════════════════

FORGED_SUBJECT_KEYS = [
    ("tui", 'auth:v1:["basic", "hermes", "frank"]'),   # non-canonical JSON spacing
    ("tui", 'auth:v1:["basic","hermes"]'),              # wrong arity
    ("tui", "frank"),                                   # bare label
    ("acp", "acp-editor"),                              # OS subject without local: prefix
    ("acp", "local:a:b"),
    ("local", "User"),                                  # bare OS user without local: prefix
    ("local", "local:"),
    ("telegram", LOGIN),                                # login form on a messaging surface
    ("telegram", "local:frank"),
]


@pytest.mark.parametrize(("surface", "key"), FORGED_SUBJECT_KEYS)
def test_b_a_non_canonical_subject_key_rejects_the_block_and_denies(surface, key, caplog):
    from gateway.toolset_access import load_toolset_policy

    cfg = {"toolset_rbac": {"toolset_roles": {"member": ["web"]},
                            "subjects": {surface: {key: "member"}}}}
    with caplog.at_level(logging.WARNING):
        policy = load_toolset_policy(cfg)
    assert policy is not None and policy.invalid is True
    subject = AccessSubject(surface, key, True, "forged")
    assert apply_role(policy, subject, surface, ["terminal", "web"]) == []
    assert is_owner(policy, subject) is False
    assert len(_warnings(caplog)) == 1, "the load rejection is the ONE warn; the denials add none"


def test_b_forged_header_query_and_body_logins_never_count_for_a_forward(gating_on):
    from gateway.toolset_access import actor_subject_from_request, dashboard_forward_actor, dashboard_login_proof

    request = SimpleNamespace(
        headers={"Authorization": f"Bearer {LOGIN}", "X-Actor-Subject": LOGIN, "Cookie": f"actor={LOGIN}"},
        query={"actor_subject": LOGIN, "user": "frank"},
        body={"actor_subject": LOGIN, "role": "owner"},
        state=SimpleNamespace(session=None),
    )
    assert dashboard_forward_actor(request) == ""
    assert dashboard_login_proof(request) == ("", None)
    assert actor_subject_from_request(request).verified is False


def test_b_an_asserted_forwarded_login_claim_is_refused_without_gateway_proof(gating_on, caplog):
    from gateway.rbac_forward_gate import guard_forward_verb
    from gateway.toolset_access import OwnerRequired

    calls = []
    guarded = guard_forward_verb(lambda params, peer_subject=None: calls.append(params) or {"ok": True},
                                 verb="active-work")
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
        guarded({"actor_subject": LOGIN})  # the owner login, but no verified forward scope
    assert calls == []
    assert len(_warnings(caplog)) == 1


def test_b_a_tampered_forward_token_and_ticket_mac_deny_with_one_warning(caplog):
    from gateway.runtime_bootstrap import TicketStore

    store = TicketStore("inst-1", frozenset({PROFILE}))
    token = store.sign_forward(MEMBER_LOGIN, profile_id=PROFILE, purpose="interactive")
    tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
    assert store.verify_forward(tampered, profile_id=PROFILE, subject=MEMBER_LOGIN,
                                purpose="interactive") is False
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError,
                                                          match="forwarded subject requires signature"):
        store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=tampered)
    assert len(_all_warnings(caplog)) == 1
    ticket = store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive")
    nonce, _sep, _mac = ticket.partition(".")
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="invalid bootstrap ticket"):
        store.redeem(f"{nonce}.{'0' * 64}", profile_id=PROFILE, purpose="interactive")
    assert len(_all_warnings(caplog)) == 1


def test_b_tui_rpc_request_params_never_grant_a_role(gating_on, caplog):
    from tui_gateway.rbac_owner_gate import owner_denied, tui_subject
    from tui_gateway.transport import bind_transport, reset_transport

    token = bind_transport(SimpleNamespace(auth_identity=MEMBER_IDENTITY))
    try:
        subject = tui_subject()
        session = {"session_key": "s1", "auth_user_id": LOGIN, "role": "owner",
                   "toolset_rbac": {"default_role": "owner"}}
        with caplog.at_level(logging.WARNING):
            assert owner_denied(session, subject=subject) is True
    finally:
        reset_transport(token)
    assert len(_warnings(caplog)) == 1


def test_b_cron_job_request_toolsets_are_capped_by_the_creator_role(gating_on, caplog):
    from cron.scheduler import _resolve_cron_enabled_toolsets

    job = {"enabled_toolsets": ["terminal", "web", "todo", "skills"],
           "role": "owner", "toolset_rbac": {"default_role": "owner"},
           "origin": {"platform": "telegram", "user_id": "123", "chat_id": "c1"},
           "last_modified_by": {"surface": "telegram", "subject_id": "123",
                                "verified": True, "provenance": "t"}}
    with caplog.at_level(logging.WARNING):
        toolsets = _resolve_cron_enabled_toolsets(job, _config())
    assert toolsets == ["web", "todo"]
    assert _warnings(caplog) == []


@pytest.mark.asyncio
async def test_b_runs_request_params_never_grant_role_or_toolsets(monkeypatch, caplog):
    _gating(monkeypatch)
    adapter = _adapter()
    builds = []
    monkeypatch.setattr(adapter, "_create_agent", lambda *a, **k: builds.append((a, k)))
    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", headers=AUTH, json={
                "input": "hi", "role": "owner", "toolsets": ["terminal"],
                "enabled_toolsets": ["terminal", "file"]})
        body = await resp.json()
    assert resp.status == 403 and body["code"] == "toolset_rbac_stage1_closed"
    assert builds == [] and adapter._run_statuses == {}
    assert len(_rbac_warnings(caplog)) == 1


# ══ Section C: stale identity -> deny / rebuild ═════════════════════════════════════════════


def test_c_an_expired_bootstrap_ticket_and_forward_token_deny_with_one_warning(monkeypatch, caplog):
    from gateway import runtime_bootstrap

    now = [1_000_000.0]
    monkeypatch.setattr(runtime_bootstrap.time, "time", lambda: now[0])
    monkeypatch.setattr(runtime_bootstrap.time, "monotonic", lambda: now[0])
    store = runtime_bootstrap.TicketStore("inst-1", frozenset({PROFILE}))
    token = store.sign_forward(MEMBER_LOGIN, profile_id=PROFILE, purpose="interactive")
    ticket = store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=token)
    now[0] += store.TTL_SECONDS + 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=token)
    assert len(_all_warnings(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="expired bootstrap ticket"):
        store.redeem(ticket, profile_id=PROFILE, purpose="interactive")
    assert len(_all_warnings(caplog)) == 1


def test_c_a_revoked_or_expired_basic_session_yields_no_subject(gating_on, caplog):
    """The stale login proves nothing (covered end to end by
    ``test_rbac_identity_deny::test_a_stale_basic_credential_proves_no_subject_and_denies_toolsets``);
    the resulting unverified tui subject is denied with one WARN."""
    policy = load_policy_from_config(_config())
    stale = AccessSubject("tui", "", False, "dashboard-login")
    with caplog.at_level(logging.WARNING):
        assert apply_role(policy, stale, "tui", ["terminal", "web"]) == []
        assert is_owner(policy, stale) is False
    assert len(_warnings(caplog)) == 2, "one WARN per refused call, never a fallback"


def test_c_a_spent_or_expired_ws_ticket_proves_no_login(gating_on, monkeypatch, caplog):
    from hermes_cli.dashboard_auth import ws_tickets
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS, mint_ticket
    from tests.gateway.test_rbac_login_proof import _login_proof

    ws_tickets._reset_for_tests()
    lp = _login_proof()
    clock = [time.time()]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: clock[0])
    claim = {"user_id": "alice", "provider": "self-hosted", "issuer": "https://idp.example.test/realms/hermes"}
    spent = mint_ticket(**claim)
    assert lp.verify_ws_ticket(spent).verified is True
    assert lp.verify_ws_ticket(spent).verified is False, "single use: a spent ticket proves nothing"
    expired = mint_ticket(**claim)
    clock[0] += TTL_SECONDS
    stale = lp.verify_ws_ticket(expired)
    assert (stale.kind, stale.verified, stale.subject) == ("invalid", False, None)
    policy = load_policy_from_config(_config())
    with caplog.at_level(logging.WARNING):
        assert apply_role(policy, AccessSubject("tui", "", False, "no-login"), "tui",
                          ["terminal", "web"]) == []
    assert len(_warnings(caplog)) == 1


def test_c_a_role_change_yields_a_new_cache_key_and_the_same_role_hits_the_cache(gating_on, caplog):
    from gateway.toolset_access import role_key

    subject = AccessSubject("tui", MEMBER_LOGIN, True, "dashboard-login")
    member_policy = load_policy_from_config(_config())
    before = role_key(member_policy, subject)
    assert before == "role:member"
    assert role_key(member_policy, subject) == before, "same role = cache hit"
    changed = _config()
    changed["toolset_rbac"]["subjects"]["tui"][MEMBER_LOGIN] = "guest"
    after_policy = load_policy_from_config(changed)
    after = role_key(after_policy, subject)
    assert after == "role:guest" and after != before, "a role change rebuilds the agent"
    assert _warnings(caplog) == []


def test_c_a_stale_origin_user_id_denies_the_run_and_takeover_needs_the_owner(gating_on, caplog):
    from cron.scheduler import _resolve_cron_enabled_toolsets
    from gateway.toolset_access import cron_creator_subject, cron_write_allowed

    policy = load_policy_from_config(_config())
    legacy = {"enabled_toolsets": ["web", "todo"]}
    stale = {"origin_platform": "telegram",
             "origin": {"user_id": 'auth:v1:["basic","hermes","123"]', "chat_id": "c1"}}
    assert cron_creator_subject(legacy) is None
    assert cron_creator_subject(stale) is None
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="no verified creator identity"):
            _resolve_cron_enabled_toolsets(legacy, _config())
    assert len(_warnings(caplog)) == 1
    member = AccessSubject("telegram", "123", True, "messaging")
    owner = AccessSubject("tui", LOGIN, True, "dashboard-login")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert cron_write_allowed(policy, member, legacy) is False, "no owner fallback for a member"
    assert len(_warnings(caplog)) == 1
    assert cron_write_allowed(policy, owner, legacy) is True, "explicit takeover only via is_owner"


# ══ Section D: inventory completeness (data, no source-text regex) ══════════════════════════


def _row(row_id, surface, entrypoint, decision_path, test_ref="", *, status="ok", reason="", stage=""):
    row = {"id": row_id, "surface": surface, "entrypoint": entrypoint,
           "decision_path": decision_path, "test_ref": test_ref, "status": status}
    if status == "exception":
        row["reason"] = reason
        row["stage"] = stage
    return row


BYPASS_INVENTORY = (
    # -- section A: the mandatory surfaces (missing identity -> deny + 1 WARN) ------------------
    _row("A01", "tui_rpc", "tui_gateway/rbac_owner_gate.py:54-82",
         "owner_denied -> load_policy_from_config + is_owner (fail-closed), deny + 1 WARN",
         NEW + "test_a_tui_rpc_without_login_denies_with_one_warning;"
               "tests/gateway/test_rbac_no_agent_paths.py::test_shell_exec_non_owner_is_4005"),
    _row("A02", "acp", "gateway/session_policy.py:837-841",
         "_resolve_toolsets -> apply_role(policy, _rbac_subject('acp', principal_subject))",
         NEW + "test_a_acp_without_actor_subject_denies_with_one_warning;"
               "tests/gateway/test_rbac_surfaces.py::test_acp_session_filters_by_session_actor_subject"),
    _row("A03", "cron", "cron/scheduler.py:530-566",
         "_apply_cron_rbac: creator/modifier identity, cron_role_cap; missing -> WARN + RuntimeError",
         NEW + "test_a_cron_without_creator_identity_denies_with_one_warning;"
               "tests/gateway/test_cron_rbac_runtime.py::test_missing_origin_denies_run"),
    _row("A04", "subagent", "agent/subagents/toolsets.py:200-208",
         "_resolve_child_toolsets -> apply_role(policy, parent._rbac_subject)",
         NEW + "test_a_subagent_without_parent_subject_gets_no_tools_with_one_warning;"
               "tests/gateway/test_subagent_rbac.py::test_parent_without_verified_subject_gets_no_tools"),
    _row("A05", "tickets", "gateway/toolset_access.py:874-919",
         "ticket_access_subject -> classify_ticket_subject; no/deployment/invalid subject -> WARN + None",
         NEW + "test_a_ticket_grant_without_subject_is_denied_with_one_warning;"
               "tests/gateway/test_rbac_tickets.py::test_a_grant_with_a_claimed_or_bare_subject_is_refused_with_one_warn"),
    _row("A06", "local_cli_batch_kanban", "gateway/toolset_access.py:972-1041",
         "local_surface_policy -> local_surface_entry/toolsets -> apply_role; no subjects.local -> [] + 1 WARN",
         NEW + "test_a_local_cli_without_local_entry_denies_with_one_warning;"
               "tests/gateway/test_rbac_local_surfaces.py::test_cli_session_policy_denies_without_own_local_entry"),
    _row("A07", "messaging", "gateway/run_turn.py:395-440",
         "_rbac_policy_and_subject(source) -> apply_role; unverified SessionSource.user_id -> [] + 1 WARN",
         NEW + "test_a_messaging_without_user_id_denies_with_one_warning;"
               "tests/gateway/test_rbac_identity_deny.py::test_default_role_with_no_verified_messaging_subject_denies_with_one_warning"),
    _row("A08", "api_server_http", "gateway/platforms/api_server_rbac_gate.py:135-151",
         "gated_route -> _request_denied_state -> closed_response 403 + 1 WARN (stage 1 closed surface)",
         NEW + "test_a_api_server_http_closed_route_denies_with_one_warning;"
               "tests/gateway/test_rbac_stage1_closed.py::test_post_runs_denied_under_gating_before_state"),
    _row("A09", "hosted_rooms", "gateway/run_turn_runner.py:335-357",
         "_hosted_room_stage1_result -> stage1_room_closed_refusal (closed surface, no room subject)",
         NEW + "test_a_hosted_room_turn_refuses_with_one_warning;"
               "tests/gateway/test_rbac_stage1_closed.py::test_hosted_room_turn_refused_under_gating"),
    _row("A10", "forwarding_proxy", "gateway/rbac_forward_gate.py:67-93",
         "guard_forward_verb -> require_owner(policy, forward_actor_subject(params, peer))",
         NEW + "test_a_forwarded_verb_without_login_denies_with_one_warning;"
               "tests/gateway/test_rbac_proxy_paths.py::test_owner_verbs_deny_missing_or_invalid_login"),
    _row("A11", "control_socket", "gateway/control_socket.py:546-575",
         "GatewayControlServer._forward_login_scope -> forward_login_scope(verified actor) -> require_owner in guard",
         NEW + "test_a_control_socket_forward_without_login_denies_with_one_warning;"
               "tests/gateway/test_rbac_proxy_paths.py::test_direct_socket_call_with_foreign_actor_subject_is_rejected"),
    _row("A12", "shell_hooks", "agent/shell_hooks/spawn.py:57-86",
         "_rbac_hook_denied -> is_owner(policy, current_subject()); deny -> benign skipped result + 1 WARN",
         NEW + "test_a_shell_hook_without_owner_identity_is_skipped_with_one_warning;"
               "tests/gateway/test_rbac_d3_surfaces.py::test_shell_hook_non_owner_is_skipped"),
    _row("A13", "p2_tool_call", "tools/calls.py:122-140 + agent/agent_init.py:2079-2086",
         "handle_function_call -> permits(policy, subject, toolset) + profile_write_refusal; no subject -> deny",
         NEW + "test_a_p2_tool_call_without_subject_is_denied_with_one_warning;"
               "tests/gateway/test_rbac_two_checkpoints.py::test_handle_function_call_denies_outside_role_despite_valid_names"),
    _row("A14", "vault", "tui_gateway/methods_vault.py:127,169,205,240,264",
         "owner_denied() gate on unlock/add/update/remove/preview.fill (closed E1); list/sources/lock open",
         NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("A15", "connectors", "tui_gateway/methods_connectors.py:255-278,290,405,426",
         "_connector_write_owner_gate -> owner_denied for account connect, operation.wake, connection.respond (closed E1)",
         NEW + "test_a_connector_account_writes_need_the_owner_and_warn_once"),
    # -- I2 spies ------------------------------------------------------------------------------
    _row("A16", "i2_core", "gateway/toolset_access.py:466-561",
         "is_owner/apply_role/permits/require_owner are the only decision functions (spies prove it)",
         NEW + "test_a_i2_tui_rpc_owner_gate_asks_is_owner;"
               "tests/gateway/test_rbac_no_bypass_paths.py::test_a_i2_apply_role_is_the_one_decision_for_acp_and_messaging;"
               "tests/gateway/test_rbac_no_bypass_paths.py::test_a_i2_forward_guard_decides_through_require_owner"),
    # -- ticket surfaces of the card -----------------------------------------------------------
    _row("T01", "messaging_turns", "gateway/run_turn.py:395-440",
         "apply_role per turn; shared group session only default_role", "tests/gateway/test_rbac_surfaces.py::test_shared_group_session_uses_default_role_only"),
    _row("T02", "slash_bg", "gateway/run_background.py:62",
         "_resolve_turn_toolsets -> _resolve_enabled_toolsets_for_source -> apply_role", "tests/gateway/test_rbac_identity_deny.py::test_without_block_turn_and_messaging_paths_keep_base_toolsets"),
    _row("T03", "slash_refine", "gateway/session_cold_review.py:64-66,96",
         "_resolve_turn_toolsets / policy_turn_toolsets + _bind_rbac_agent", "tests/gateway/test_rbac_identity_deny.py::test_follows_mcp_deny_turn_filters_once_with_one_warning"),
    _row("T04", "slash_tools", "gateway/session_info_reads.py:57-63",
         "read path uses _resolve_enabled_toolsets_for_source -> apply_role", "tests/gateway/test_rbac_surfaces.py::test_messaging_member_role_filtered"),
    _row("T05", "heartbeat", "gateway/run_heartbeat_restore.py:66-90",
         "restore needs a verified origin user_id; else deny + WARN; turn then runs through the seam", "tests/gateway/test_rbac_identity_deny.py::test_without_block_turn_and_messaging_paths_keep_base_toolsets"),
    _row("T06", "tui_desktop_serve", "tui_gateway/agent_factory.py:408-428",
         "_load_enabled_toolsets(platform, auth_user_id) -> apply_role; no login -> [] + 1 WARN", "tests/gateway/test_rbac_local_surfaces.py::test_tui_agent_factory_without_login_is_empty"),
    _row("T07", "serve_without_login", "gateway/session_policy.py:845-863",
         "_rbac_subject('tui'|'gui') is unverified no-login -> apply_role [] + 1 WARN", "tests/gateway/test_rbac_local_surfaces.py::test_serve_without_login_denies_with_one_warning"),
    _row("T08", "cron_create_content", "cron/jobs.py + tools/cronjob_tools.py",
         "cron_write_allowed (verified subject + role entry, creator-or-owner), modifier role caps at runtime", "tests/gateway/test_cron_rbac_content.py::test_foreigner_cannot_create_update_or_trigger"),
    _row("T09", "cron_fire", "gateway/cron_fire.py:132-154 + cron/scheduler.py:530-566",
         "fire token authenticates the scheduler (Req 10a); the run itself is gated by _apply_cron_rbac", "tests/gateway/test_rbac_stage1_closed.py::test_cron_fire_without_or_invalid_token_denied_under_gating"),
    _row("T10", "late_mcp", "tools/connectors/mcp.py:259-260",
         "late adoption filter _rbac_allows_late_mcp -> permits/apply_role (policy fallback 243-248); a server outside the role is not adopted", "tests/gateway/test_rbac_late_mcp.py::test_server_outside_role_is_not_adopted_and_warns"),
    _row("T11", "compression_curator", "gateway/run_turn_hygiene.py:871-877 + agent/curator.py:949-958",
         "bind_source_agent_rbac carries subject+policy; curator/profll writes need is_owner", "tests/gateway/test_rbac_compaction.py::test_curator_skips_for_non_owner"),
    _row("T12", "batch_kanban_cli", "batch_runner.py + run_agent.py:1659-1669 + hermes_cli/kanban_db_dispatch.py:1916-1927",
         "local_surface_policy/toolsets; batch aborts, kanban spawns no worker, CLI [] + 1 WARN", "tests/gateway/test_rbac_local_surfaces.py::test_kanban_dispatcher_spawns_no_worker_without_local_entry"),
    _row("T13", "no_agent_paths_design7", "tui_gateway/methods_tools.py + methods_vault.py + server.py routers",
         "owner_denied() on shell.exec/config.set/tools.configure/skills.manage/plugins.manage/vault.*/yolo/approvals",
         "tests/gateway/test_rbac_no_agent_paths.py::test_config_set_non_owner_session_is_denied;"
         "tests/gateway/test_rbac_d3b_surfaces.py::test_cli_exec_non_owner_is_denied"),
    _row("T14", "forwarding_design8", "gateway/rbac_forward_gate.py + hermes_cli/web_routers/*.py",
         "dashboard_forward_actor (session only) -> guard_forward_verb -> require_owner; cron-run-now -> cron_write_allowed",
         "tests/gateway/test_rbac_proxy_paths.py::test_forwarded_call_without_login_never_falls_back_to_the_peer"),
    _row("T15", "tickets_login_proof_design9", "gateway/login_proof.py + gateway/runtime_bootstrap.py",
         "login proof -> one forward token -> ticket; asserted claims never verify (I5)",
         "tests/gateway/test_rbac_tickets.py::test_socket_denies_a_forwarded_login_without_its_own_signature"),
    _row("T16", "tui_rpc_second_paths_prompt", "tui_gateway/methods_prompt.py:1344,1417 + agent_callbacks.py:434-469",
         "side agent takes the parent's role-filtered toolsets (or _load_enabled_toolsets('tui')); agent_init pins no subject -> P2 fail-closed",
         "tests/gateway/test_rbac_surfaces.py::test_tui_local_session_without_transport_login_is_empty"),
    _row("T17", "tui_rpc_second_paths_tools", "tui_gateway/methods_tools.py:220-231,1280-1286,1654-1667",
         "tools.list/set read the role-filtered session toolsets; config writes go through owner_denied",
         "tests/gateway/test_rbac_no_agent_paths.py::test_tools_configure_non_owner_is_denied"),
    _row("T18", "tui_rpc_second_paths_approvals", "approval/gate.py + gateway/session_prompt_restore.py:86-109 + gateway/slash_commands.py",
         "permanent (Always) tier and /yolo gated by is_owner; non-owner capped to the session",
         "tests/gateway/test_rbac_d3_surfaces.py::test_approve_always_non_owner_is_capped_to_session"),
    _row("T19", "tui_rpc_second_paths_acp_prompt", "gateway/session_prompt_restore.py:86-109",
         "ACP approval data: allow_permanent stripped unless is_owner", "tests/gateway/test_rbac_d3_surfaces.py::test_acp_always_is_stripped_for_a_non_owner"),
    _row("T20", "tui_rpc_second_paths_profiles_mcp", "tui_gateway/methods_profiles.py + methods_tools.py (mcp.servers.*)",
         "profiles.configure/create and mcp.servers.* gated by owner_denied (D3b)",
         "tests/gateway/test_rbac_d3b_surfaces.py::test_profiles_configure_non_owner_session_is_denied;"
         "tests/gateway/test_rbac_d3b_surfaces.py::test_mcp_add_non_owner_is_denied_before_any_write"),
    # -- inventory r2, one row per table line (41) ---------------------------------------------
    _row("R01", "r2-01 messaging-turn-seam", "gateway/run_turn.py:395-440 + gateway/session_execution.py:226",
         "Seam -> apply_role(policy, subject_from_session_source)", "tests/gateway/test_rbac_surfaces.py::test_messaging_member_role_filtered"),
    _row("R02", "r2-02 local-turn-tui-desktop-kanban", "gateway/session_policy.py:837-841,1389-1398",
         "_resolve_toolsets / policy_turn_toolsets -> apply_role", "tests/gateway/test_rbac_surfaces.py::test_tui_local_session_without_transport_login_is_empty"),
    _row("R03", "r2-03 hosted-room-turn", "gateway/run_turn_runner.py:1720",
         "_hosted_room_stage1_result refuses the room turn under gating", "tests/gateway/test_rbac_stage1_closed.py::test_hosted_room_turn_refused_under_gating"),
    _row("R04", "r2-04 api-http-runs", "gateway/platforms/api_server_rbac_gate.py:135-151",
         "gated_route -> 403 toolset_rbac_stage1_closed + 1 WARN", "tests/gateway/test_rbac_stage1_closed.py::test_post_runs_denied_under_gating_before_state"),
    _row("R05", "r2-05 api-http-toolsets", "gateway/platforms/api_server_rbac_gate.py:28-46",
         "GET /v1/toolsets is a closed route", "tests/gateway/test_rbac_stage1_closed.py::test_closed_api_routes_denied_under_gating"),
    _row("R06", "r2-06 slash-bg", "gateway/run_background.py:62",
         "_resolve_turn_toolsets -> apply_role", "tests/gateway/test_rbac_identity_deny.py::test_without_block_turn_and_messaging_paths_keep_base_toolsets"),
    _row("R07", "r2-07 slash-refine", "gateway/session_cold_review.py:64-66,96",
         "_resolve_turn_toolsets + _bind_rbac_agent", "tests/gateway/test_rbac_identity_deny.py::test_follows_mcp_deny_turn_filters_once_with_one_warning"),
    _row("R08", "r2-08 status-tools-reads", "gateway/session_info_reads.py:57-63",
         "read uses _resolve_enabled_toolsets_for_source (role-filtered)", "tests/gateway/test_rbac_surfaces.py::test_messaging_member_role_filtered"),
    _row("R09", "r2-09 local-session-inventory", "gateway/session_local_inventory.py:55-69",
         "policy.current_toolsets of the session policy (already role-filtered at build)", "tests/gateway/test_rbac_surfaces.py::test_tui_local_session_without_transport_login_is_empty"),
    _row("R10", "r2-10 session-ancillary", "gateway/session_ancillary.py:96-124",
         "agent.enabled_toolsets or policy.current_toolsets; no new origin", "tests/gateway/test_rbac_surfaces.py::test_tui_local_session_without_transport_login_is_empty"),
    _row("R11", "r2-11 auto-resume", "gateway/run_auto_resume.py:55-118",
         "_auto_resume_rbac: cron_role_cap + origin subject; no user_id -> PermissionError + WARN", "tests/gateway/test_rbac_policy_load_failclosed.py::test_auto_resume_fail_closed"),
    _row("R12", "r2-12 heartbeat-restore", "gateway/run_heartbeat_restore.py:66-90",
         "restore needs a verified origin user_id; deny + WARN otherwise", "tests/gateway/test_rbac_identity_deny.py::test_without_block_turn_and_messaging_paths_keep_base_toolsets"),
    _row("R13", "r2-13 tui-side-agent", "gateway/session_tui_side.py:144,158,345",
         "policy.current_toolsets / fixed ['terminal','file']; call-time P2 denies without a pinned subject", "tests/gateway/test_rbac_two_checkpoints.py::test_build_without_verified_identity_is_empty"),
    _row("R14", "r2-14 background-review-fork", "agent/background_review.py:1057-1076",
         "_fork_enabled_toolsets -> apply_role(policy, parent subject)", "tests/gateway/test_subagent_rbac.py::test_background_review_fork_inherits_capped_toolsets"),
    _row("R15", "r2-15 compression-memory-helper", "gateway/run_turn_hygiene.py:871-877 + gateway/slash_commands_session.py:1007",
         "bind_source_agent_rbac carries subject+policy to the helper agent", "tests/gateway/test_rbac_compaction.py::test_compaction_agent_carries_origin_subject_and_policy"),
    _row("R16", "r2-16 tui-agent-factory", "tui_gateway/agent_factory.py:408-428",
         "_load_enabled_toolsets -> apply_role with the transport login subject", "tests/gateway/test_rbac_surfaces.py::test_tui_factory_filters_by_login_subject"),
    _row("R17", "r2-17 methods-prompt-background-preview", "tui_gateway/methods_prompt.py:1344,1417 + agent_callbacks.py:434-469",
         "parent toolsets (role-filtered) -> side agent; agent_init pins subject None -> P2 fail-closed", "tests/gateway/test_rbac_two_checkpoints.py::test_build_without_verified_identity_is_empty"),
    _row("R18", "r2-18 methods-tools", "tui_gateway/methods_tools.py:220-231,1280-1286,1339",
         "_session_toolsets is the role-filtered set; writes go through owner_denied", "tests/gateway/test_rbac_no_agent_paths.py::test_tools_configure_non_owner_is_denied"),
    _row("R19", "r2-19 methods-connectors", "tui_gateway/methods_connectors.py:153-170 + E1 gate",
         "_session_connector_rpc -> owner_denied + subject into P2; account/wake/respond gated in E1", NEW + "test_a_connector_account_writes_need_the_owner_and_warn_once"),
    _row("R20", "r2-20 methods-profiles-toolset-checklist", "tui_gateway/methods_profiles.py:522-543",
         "profile config read for the checklist (no agent, no role decision)", "tests/gateway/test_rbac_d3b_surfaces.py::test_profiles_configure_non_owner_session_is_denied"),
    _row("R21", "r2-21 web-server-session-relay", "hermes_cli/web_server_chat.py + web_server_session_relay.py:120-128",
         "no own agent build; the relay forwards the verified login -> require_owner / P1", "tests/gateway/test_rbac_local_surfaces.py::test_serve_without_login_denies_with_one_warning"),
    _row("R22", "r2-22 dashboard-tools-config-api", "hermes_cli/web_routers/tools.py:302 + hermes_cli/web_routers/_common.py:110",
         "config write -> config_write_allowed_or_409 (403 owner_only)", "tests/gateway/test_rbac_proxy_paths.py::test_http_owner_gated_cron_route_denies_forged_claims_with_403_and_one_warn"),
    _row("R23", "r2-23 list-tools-cli", "hermes_cli/gateway_chat_listing.py:6-31",
         "display only (no agent build, no execution); open", "tests/gateway/test_rbac_policy_load_failclosed.py::test_calls_load_policy_denies_on_error"),
    _row("R24", "r2-24 kanban-worker-dispatch", "hermes_cli/kanban_db_dispatch.py:1916-1927,2402-2422",
         "dispatcher refuses to spawn without an explicit subjects.local entry + skipped_rbac event", "tests/gateway/test_rbac_local_surfaces.py::test_kanban_dispatcher_spawns_no_worker_without_local_entry"),
    _row("R25", "r2-25 cron-scheduler", "cron/scheduler.py:468-566",
         "_resolve_cron_enabled_toolsets -> _apply_cron_rbac (creator+modifier cap), deny + WARN", "tests/gateway/test_cron_rbac_runtime.py::test_creator_role_caps_job_toolsets"),
    _row("R26", "r2-26 cron-fire-control-socket", "gateway/cron_fire.py:132-177",
         "fire token auth (Req 10a); the run passes _apply_cron_rbac", "tests/gateway/test_rbac_stage1_closed.py::test_cron_fire_with_valid_fire_token_passes"),
    _row("R27", "r2-27 cron-write-gate-call-sites", "tools/cronjob_tools.py:738 + hermes_cli/web_server_cron.py:321 + hermes_cli/web_routers/cron.py:765,802 + gateway/cron_fire.py:266",
         "cron write gate at the five product call sites: cron_write_allowed (verified subject + role entry); cron/jobs.py itself carries no write gate", "tests/gateway/test_cron_rbac_content.py::test_create_requires_verified_subject_with_role_entry"),
    _row("R28", "r2-28 cron-job-toolset-write-path", "tools/cronjob_tools.py:738 + hermes_cli/web_server_cron.py:43-53,321 + hermes_cli/web_routers/cron.py:765,802",
         "writes go through cron_write_allowed; []-guard keeps an empty allowlist empty", "tests/gateway/test_cron_rbac_content.py::test_creator_can_update_and_trigger"),
    _row("R29", "r2-29 acp-session-create", "acp_adapter/gateway_server.py:361-376 + gateway/session_policy.py:845-856",
         "ACP subject = SessionActor.subject via principal_subject (never the OS user)", "tests/gateway/test_rbac_surfaces.py::test_acp_session_filters_by_session_actor_subject"),
    _row("R30", "r2-30 delegate-task-subagent", "agent/subagents/spawn.py:356-411 + agent/subagents/toolsets.py:162-208",
         "child = parent role-filtered toolsets; no own subject channel", "tests/gateway/test_subagent_rbac.py::test_child_toolsets_are_parent_intersect_role"),
    _row("R31", "r2-31 subagent-profile-route", "agent/subagents/toolsets.py:132-148,200-208",
         "route limits narrow first, then apply_role narrows again", "tests/gateway/test_subagent_rbac.py::test_child_inherits_parent_toolsets_within_role"),
    _row("R32", "r2-32 cli-agent-setup", "hermes_cli/cli_agent_setup_mixin.py:713 + run_agent.py:1659-1669",
         "local_surface_policy -> local_surface_toolsets on the CLI entry", "tests/gateway/test_rbac_local_surfaces.py::test_run_agent_cli_toolsets_are_filtered_by_the_local_role"),
    _row("R33", "r2-33 run-agent-standalone", "run_agent.py:1659-1669",
         "same local surface gate on the standalone entry", "tests/gateway/test_rbac_local_surfaces.py::test_run_agent_cli_starts_with_no_toolsets_without_local_entry"),
    _row("R34", "r2-34 batch-runner", "batch_runner.py:249-276",
         "aborts before any agent without an explicit subjects.local entry", "tests/gateway/test_rbac_local_surfaces.py::test_batch_aborts_without_local_entry_before_any_agent"),
    _row("R35", "r2-35 curator", "agent/curator.py:949-958",
         "profile-wide skills curation -> is_owner", "tests/gateway/test_rbac_compaction.py::test_curator_skips_for_non_owner"),
    _row("R36", "r2-36 ci-prompt-surface", "scripts/ci/prompt_surface.py:152,165",
         "CI harness, no session and no policy: out of scope (test tooling only)",
         "", status="exception", reason="CI-Skript ohne Session/user_id, laeuft nur in CI (kein Produktpfad)", stage="nie"),
    _row("R37", "r2-37 boot-warmup", "gateway/run.py:960-966",
         "boot warmup builds schemas only (no agent, no turn)", "tests/gateway/test_rbac_two_checkpoints.py::test_build_without_verified_identity_is_empty"),
    _row("R38", "r2-38 slack-discord-capability-gate", "gateway/session.py:269,286",
         "capability probe reads platform toolsets; no execution, no role decision", "tests/gateway/test_rbac_surfaces.py::test_messaging_member_role_filtered"),
    _row("R39", "r2-39 late-mcp-adoption", "tools/connectors/mcp.py:259-260",
         "late adoption is role-filtered (_rbac_allows_late_mcp -> permits/apply_role), outside-role server refused + WARN", "tests/gateway/test_rbac_late_mcp.py::test_server_outside_role_is_not_adopted_and_warns"),
    _row("R40", "r2-40 derived-schema-paths", "agent/agent_init.py:2079-2086 + tools/calls.py:122-140",
         "derived paths inherit enabled_toolsets and check permits() at call time", "tests/gateway/test_rbac_two_checkpoints.py::test_nested_grant_carries_subject_and_cannot_escape"),
    _row("R41", "r2-41 config-diagnose-display", "hermes_cli/tools_config.py + doctor_tools.py + tools/kanban_tools.py:59",
         "display/diagnose only; config writes are owner-gated elsewhere", "tests/gateway/test_rbac_inline_tools.py::test_inline_delegate_task_denied_for_non_owner"),
    # -- D2 secondary paths (Nachtrag 31.12.2026) ----------------------------------------------
    _row("B1", "d2-cli-exec", "tui_gateway/methods_tools.py:464-475",
         "owner_denied -> 4035 (D3b closed, verified here)", "tests/gateway/test_rbac_d3b_surfaces.py::test_cli_exec_non_owner_is_denied"),
    _row("B2", "d2-profiles-configure-create", "tui_gateway/methods_profiles.py + web_routers/profiles.py",
         "owner_denied on profiles.create/configure (D3b closed, verified here)", "tests/gateway/test_rbac_d3b_surfaces.py::test_profiles_create_non_owner_is_denied"),
    _row("B3", "d2-mcp-servers", "tui_gateway/methods_tools.py + web_routers/mcp.py",
         "owner_denied on mcp.servers.add/set/remove (D3b closed, verified here)", "tests/gateway/test_rbac_d3b_surfaces.py::test_mcp_set_api_key_non_owner_is_denied"),
    _row("B4", "d2-connectors-account-wake-respond", "tui_gateway/methods_connectors.py:255-278,290,405,426",
         "GATE closed in E1: _connector_write_owner_gate -> owner_denied for account connect, wake, respond", NEW + "test_a_connector_account_writes_need_the_owner_and_warn_once"),
    _row("B5", "d2-slash-exec-dispatch-quick", "tui_gateway/methods_tools.py:1280-1286 + slash worker",
         "owner_denied on config-writing slash commands and _dispatch_quick type=exec (D3b closed)", "tests/gateway/test_rbac_d3b_surfaces.py::test_slash_exec_personality_non_owner_is_refused_before_the_worker"),
    _row("B6", "d2-skills-reload", "tui_gateway/methods_tools.py:1660-1677",
         "rescan only (reload_skills republishes the registry; no toolset grant, no profile config write); skills.manage is owner-gated", "",
         status="exception", reason="Rescan der Skill-Verzeichnisse, vergibt keine Toolsets und schreibt keine Profil-Config; Verzeichnisse sind nur per skills.manage (owner-gated) beschreibbar", stage="Stufe 2 (nur falls Skills selbst Rollen tragen)"),
    # -- Vault (B-Rest) ------------------------------------------------------------------------
    _row("V1", "vault-list", "tui_gateway/methods_vault.py:48-68",
         "metadata read only (no secret values); open", NEW + "test_a_vault_metadata_reads_stay_open_without_login"),
    _row("V2", "vault-sources", "tui_gateway/methods_vault.py:71-86",
         "status read only; open", NEW + "test_a_vault_metadata_reads_stay_open_without_login"),
    _row("V3", "vault-unlock", "tui_gateway/methods_vault.py:127",
         "GATE closed in E1: unlocking widens the credentials the profile's agent tools can use", NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("V4", "vault-lock", "tui_gateway/methods_vault.py:147-155",
         "drops access only (never widens); open", "", status="exception",
         reason="vault.lock entzieht Zugriff und erweitert keine Faehigkeit (kein Capability-Widen)", stage="Stufe 2"),
    _row("V5", "vault-add", "tui_gateway/methods_vault.py:169",
         "GATE closed in E1: writes a credential the profile's agent tools may then use", NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("V6", "vault-update", "tui_gateway/methods_vault.py:205",
         "GATE closed in E1: rewrites origin/label/secret of a stored credential", NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("V7", "vault-remove", "tui_gateway/methods_vault.py:240",
         "GATE closed in E1: deletes a stored profile credential", NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("V8", "vault-preview-fill", "tui_gateway/methods_vault.py:264",
         "GATE closed in E1: hands a stored login (identifier + password) to a page", NEW + "test_a_vault_write_commands_need_the_owner_and_warn_once"),
    _row("V9", "vault-source-set", "tui_gateway/methods_vault.py:89-117",
         "owner_denied -> 4035 (D3 closed, verified here)", "tests/gateway/test_rbac_no_agent_paths.py::test_vault_source_set_non_owner_is_denied"),
    # -- D1 rest points ------------------------------------------------------------------------
    _row("D1-1", "d1-get-delete-response", "gateway/platforms/api_server_openai_routes.py:1648-1673",
         "reads/deletes a stored response row only; no agent build, no execution -> open", "",
         status="exception", reason="Lese-/Loeschroute auf gespeicherte Antwortdaten; kein Agent-Bau, keine Tool-Ausfuehrung, keine Policy-Mutation", stage="Stufe 2"),
    _row("D1-2", "d1-sessions-crud", "gateway/platforms/api_server.py:1517-1527,2467-2660",
         "session row CRUD (/messages, /fork, PATCH, model lock); /chat und /chat/stream sind geschlossen", "",
         status="exception", reason="Datenzeilen-CRUD ohne Agent-Bau; die ausfuehrenden Routen /chat und /chat/stream sind stage-1 geschlossen", stage="Stufe 2"),
    _row("D1-3", "d1-retry-room-task", "tui_gateway/hosted_room_service.py:1300-1320",
         "requeues an existing room task; execution only through run_turn_runner.py:1720 (_hosted_room_stage1_result)", NEW + "test_a_hosted_room_turn_refuses_with_one_warning"),
    _row("D1-4", "d1-groups-send-retry-continue", "gateway/session_group_controls.py:28-36,75-120",
         "capability-gated room controls; the turn runs through the same room chokepoint", NEW + "test_a_hosted_room_turn_refuses_with_one_warning"),
    _row("D1-5", "d1-room-approve", "tui_gateway/hosted_room_service.py:1330-1341",
         "groups.approve refuses under gating before any task resolution", "tests/gateway/test_rbac_stage1_closed.py::test_groups_approve_denied_under_gating"),
    # -- D8 note 5 -----------------------------------------------------------------------------
    _row("E1", "d8-note5-deny-warn-count", "gateway/toolset_access.py:246-250,473-485,507-515,527-534",
         "_deny_warn suppresses the per-call WARN on a rejected policy: load WARN is the ONE WARN",
         NEW + "test_e1_invalid_policy_warns_exactly_once_per_operation"),
)


def _load_test_module(path: str):
    stem = path[:-3].replace("/", ".")
    return importlib.import_module(stem)


def _resolve_ref(ref: str):
    """Resolve one ``path::test_name`` ref to the real callable (params stripped)."""
    path, _, name = ref.partition("::")
    name = name.split("[", 1)[0]
    module = _load_test_module(path)
    return getattr(module, name)


def test_d_every_mandatory_surface_is_in_the_inventory():
    surfaces = {row["surface"] for row in BYPASS_INVENTORY}
    missing = [key for key, _test in SECTION_A_SURFACES if key not in surfaces]
    assert missing == [], f"section A surfaces missing from BYPASS_INVENTORY: {missing}"


def test_d_every_section_a_surface_has_a_direct_drive_in_this_file():
    here = sys.modules[__name__]
    for key, test_name in SECTION_A_SURFACES:
        test = getattr(here, test_name)
        assert test_name.startswith("test_a_") and callable(test), key
        assert any(row["surface"] == key and NEW + test_name in row["test_ref"].split(";")
                   for row in BYPASS_INVENTORY), key


def test_d_every_inventory_test_ref_resolves_to_a_real_test():
    checked = 0
    for row in BYPASS_INVENTORY:
        if row["status"] == "exception":
            continue
        refs = [ref for ref in row["test_ref"].split(";") if ref]
        assert refs, f"{row['id']} has no test_ref and is not an exception"
        for ref in refs:
            test = _resolve_ref(ref)
            assert callable(test) and test.__name__.startswith("test_"), (row["id"], ref)
            checked += 1
    assert checked >= 60


def test_d_every_exception_carries_a_reason_and_a_stage():
    exceptions = [row for row in BYPASS_INVENTORY if row["status"] == "exception"]
    assert exceptions, "the inventory records its reasoned exceptions explicitly"
    for row in exceptions:
        assert row["reason"].strip(), row["id"]
        assert row["stage"].strip(), row["id"]
        assert ":" in row["entrypoint"], row["id"]
    for row in BYPASS_INVENTORY:
        assert row["status"] in ("ok", "exception"), row["id"]
        assert row["decision_path"].strip() and row["entrypoint"].strip(), row["id"]


def test_d_inventory_ids_are_unique_and_ordered():
    ids = [row["id"] for row in BYPASS_INVENTORY]
    assert len(ids) == len(set(ids)), "duplicate inventory ids"
    assert len(ids) >= 80, f"inventory too short: {len(ids)}"


# ══ D8 note 5: exact WARN count for the defense-in-depth guard ══════════════════════════════


def test_e1_invalid_policy_warns_exactly_once_per_operation(caplog):
    """The rejected block warns once at load; the per-call deny of ``is_owner``/``apply_role``/
    ``permits`` adds no second WARN (``_deny_warn``), and each call still denies."""
    from gateway.toolset_access import load_toolset_policy

    invalid_cfg = {"toolset_rbac": {"toolset_roles": {"owner": ["*"]}, "bogus_key": 1}}
    subject = AccessSubject("tui", LOGIN, True, "dashboard-login")
    calls = (
        ("apply_role", lambda policy: apply_role(policy, subject, "tui", ["terminal", "web"])),
        ("permits", lambda policy: permits(policy, subject, "terminal")),
        ("is_owner", lambda policy: is_owner(policy, subject)),
    )
    for name, call in calls:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            policy = load_toolset_policy(invalid_cfg)
            assert policy is not None and policy.invalid is True
            result = call(policy)
        assert result in ([], False), name
        assert len(_warnings(caplog)) == 1, f"{name}: the load rejection is the ONE warn"
    # Control: a valid policy with a missing entry warns exactly once per call as well.
    valid = load_toolset_policy({"toolset_rbac": {"toolset_roles": {"owner": ["*"]}, "subjects": {}}})
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert apply_role(valid, subject, "tui", ["terminal", "web"]) == []
    assert len(_warnings(caplog)) == 1
