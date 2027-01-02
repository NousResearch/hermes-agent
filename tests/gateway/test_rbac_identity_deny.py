"""RBAC stage D part 7 (D7-3): identity deny matrix — missing, manipulated, stale (Req 4/5/11/22).

Design §13 row Req 4 + Nachtrag test matrix (31.12.2026).  One generic rule decides every
case: an identity without a proof the gateway itself ran carries NO role, NO ``default_role``
and NO owner fallback — deny + exactly one WARN.

- ``default_role`` with no verified subject denies on the messaging/turn seams; a verified
  subject without an explicit entry still takes ``default_role`` (contrast), a shared group
  session only ``default_role`` (Req 24). ``default_role=owner``/wildcard is rejected at load.
- ``api_server`` stays closed with a VALID profile bearer token, ``default_role`` set and
  owner entries on ``subjects.local``/``subjects.tui``: 403, no agent build, the surface
  subject is never owner (Req 4/6/11).
- Missing (no ``user_id``/no login/no ACP actor), manipulated (forged ``auth:v1`` user id or
  alt id, forged dashboard session stamps, ``principal_subject``/``host_owner_subject``) and
  stale identities (expired/revoked basic credential, expired/spent WS ticket) deny at the
  toolset seam; asserted identity channels never count (I5).
- A local profile config that cannot be read or parsed keeps gating ACTIVE with deny and one
  WARN (batch aborts, CLI ``[]``, Kanban lifecycle append refused) — D7-1 local surfaces.
- Without a ``toolset_rbac`` block the checked paths behave exactly as today (I4).

Invariants: I1 fail-closed, I2 central core (``gateway.toolset_access``), I3 no bypass,
I4 no block = unchanged, I5 claimed/asserted identities never count.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn import GatewayTurnMixin
from gateway.session import SessionSource
from gateway.toolset_access import (
    AccessSubject,
    apply_role,
    current_os_subject_id,
    is_owner,
    load_policy_from_config,
)
from tests.gateway.test_rbac_login_proof import (
    BASIC_LOGIN,
    _basic_provider,
    _basic_session,
    _login_proof,
)
from tests.gateway.test_rbac_stage1_closed import (
    AUTH,
    _adapter,
    _client,
    _create_agent_scaffolding,
    _gating,
)

OS_SUBJECT = current_os_subject_id()
MALFORMED_CONFIG_TEXT = "toolset_rbac: [unclosed\n  broken: : :\n"

# Missing / manipulated / foreign identity strings on a messaging source.
DENY_USER_IDS = {
    "missing": None,
    "empty": "",
    "forged_login": BASIC_LOGIN,
    "foreign_local": "local:someone-else",
}


def _warnings(caplog) -> list:
    return [r for r in caplog.records if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


def _identity_config(*, default_role: str | None = "guest") -> dict:
    """Policy with owner entries on local/tui/telegram and a non-owner ``default_role``."""
    block = {
        "toolset_roles": {"owner": ["*"], "member": ["web", "todo"], "guest": ["todo"]},
        "subjects": {
            "telegram": {"123": "owner", "alt-777": "owner"},
            "tui": {BASIC_LOGIN: "owner"},
            "local": {OS_SUBJECT: "owner"},
        },
    }
    if default_role is not None:
        block["default_role"] = default_role
    return {
        "toolset_rbac": block,
        "platform_toolsets": {
            "telegram": ["web", "terminal", "todo"],
            "cli": ["web", "terminal", "todo"],
            "api_server": ["web", "terminal"],
        },
        "agent": {},
    }


class _BuildRunner(GatewayTurnMixin):
    def _delivery_adapter_for(self, source):
        return None


class _PolicyStub:
    """The fields ``policy_turn_toolsets`` reads from a ``LocalSessionPolicy``."""

    follows_mcp = False

    def __init__(self, source: str, toolsets, principal_subject: str = ""):
        self.source = source
        self.principal_subject = principal_subject
        self._toolsets = tuple(toolsets)
        self.request_json = "{}"

    def current_toolsets(self, config):
        return self._toolsets


@pytest.fixture(autouse=True)
def _isolated_rbac_process_state(monkeypatch):
    """Clear process-wide RBAC log-dedupe sets so each test sees its own one WARN (I1)."""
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
def launch_home(tmp_path, monkeypatch):
    """Temp HERMES_HOME (launch profile) with HOME anchored to the same tmp tree."""
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return root


@pytest.fixture
def basic_provider(launch_home):
    """A real configured BasicAuthProvider registered in the dashboard-auth registry."""
    from hermes_cli.dashboard_auth import registry

    provider = _basic_provider()
    previous = registry.snapshot_registration(provider.name)
    registry.register_global_provider(provider)
    try:
        yield provider
    finally:
        registry.restore_registration(provider.name, registry.get_provider(provider.name), previous)


def _bearer_request(headers) -> SimpleNamespace:
    return SimpleNamespace(headers=headers, remote="loopback", method="POST", path="/v1/runs")


# -- Pflichtfall 1: default_role + no verified subject -> [] (Req 4) ----------------------------


@pytest.mark.parametrize("variant", sorted(DENY_USER_IDS))
def test_default_role_with_no_verified_messaging_subject_denies_with_one_warning(
        variant, monkeypatch, caplog):
    """``default_role`` never stands in for a missing or unverifiable messaging identity, even
    with owner entries on ``subjects.local``/``subjects.tui``/another telegram user: ``[]`` +
    exactly one WARN, and the cache role key is the pin of the unverified surface (Req 4, I1)."""
    from gateway.toolset_access import role_key

    cfg = _identity_config(default_role="guest")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id=DENY_USER_IDS[variant])
    subject = _BuildRunner()._rbac_subject_for_source(source)
    assert subject.verified is False
    policy = load_policy_from_config(cfg)
    assert role_key(policy, subject, subject.surface) == "unverified:telegram"
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []
    assert len(_warnings(caplog)) == 1


def test_default_role_applies_to_a_verified_messaging_subject_without_an_entry(caplog):
    """Contrast: a verified messaging subject with no explicit entry takes ``default_role``
    (design §1) — the deny above is about the missing proof, not about ``default_role`` being dead."""
    cfg = _identity_config(default_role="guest")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="999")
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == ["todo"]
    assert _warnings(caplog) == []


def test_shared_group_session_without_default_role_denies_with_one_warning(caplog):
    """A shared group session uses ``default_role`` only — the speaker's owner entry never
    applies and no default role means deny + one WARN (Req 4/24, I3)."""
    cfg = _identity_config(default_role=None)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="group-1", user_id="123",
                           chat_type="group", shared_session=True)
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []
    assert len(_warnings(caplog)) == 1


def test_policy_turn_toolsets_denies_unverified_tui_and_local_with_default_role_set(caplog):
    """The local-turn seam (``policy_turn_toolsets``) denies a TUI policy without a transport
    login and a CLI policy without its own ``subjects.local`` entry — ``default_role`` never
    rescues either (Req 4, design §1) — while the explicit local owner entry filters as usual."""
    from gateway.session_policy import policy_turn_toolsets

    cfg = _identity_config(default_role="guest")
    with caplog.at_level(logging.WARNING):
        assert policy_turn_toolsets(None, _PolicyStub("tui", ["terminal", "web"]), cfg, "s1") == []
    assert len(_warnings(caplog)) == 1

    caplog.clear()
    local_cfg = _identity_config(default_role="guest")
    local_cfg["toolset_rbac"]["subjects"].pop("local")
    with caplog.at_level(logging.WARNING):
        assert policy_turn_toolsets(None, _PolicyStub("cli", ["terminal", "web"]), local_cfg, "s1") == []
    assert len(_warnings(caplog)) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert policy_turn_toolsets(None, _PolicyStub("cli", ["terminal", "web"]), cfg, "s1") == [
            "terminal", "web"]
    assert _warnings(caplog) == []


@pytest.mark.parametrize("source", ["cli", "tui"])
def test_follows_mcp_deny_turn_filters_once_with_one_warning(source, tmp_path, monkeypatch, caplog):
    """D7-8-N2/I1: a following local turn (``follows_mcp``) takes the role-filtered profile
    selection from ``policy.current_toolsets`` only - one policy load, no second ``apply_role``
    and exactly ONE ``toolset_rbac`` WARN for the deny turn (active block, no role entry)."""
    from gateway import toolset_access
    from gateway.session_policy import build_policy, policy_turn_toolsets

    cfg = _identity_config(default_role="guest")
    cfg["toolset_rbac"]["subjects"].pop("local" if source == "cli" else "tui")
    policy = build_policy({"source": source, "cwd": str(tmp_path), "follow_profile_config": True}, cfg)
    assert policy.follows_mcp is True
    loads: list = []
    real_load = toolset_access.load_policy_from_config

    def _counting_load(config):
        loads.append(config)
        return real_load(config)

    monkeypatch.setattr(toolset_access, "load_policy_from_config", _counting_load)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert policy_turn_toolsets(None, policy, cfg, "s1") == []
    assert len(_warnings(caplog)) == 1
    assert len(loads) == 1, "one policy load per deny turn (no second load in policy_turn_toolsets)"


def test_acp_session_without_actor_subject_denies_with_default_role_set(caplog):
    """An ACP session without its ``SessionActor.subject`` is unverified: ``[]`` + one WARN
    even with ``default_role`` set (Req 4/5)."""
    from gateway.session_policy import _resolve_toolsets

    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, _identity_config(default_role="guest"), "acp", False) == set()
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(("default_role", "roles"), [
    ("owner", {"owner": ["*"], "member": ["web", "todo"]}),
    ("*", {"*": ["web"], "owner": ["*"]}),
    ("guest", {"owner": ["*"], "guest": ["*"], "member": ["web"]}),
], ids=["owner-name", "wildcard-name", "wildcard-role"])
def test_default_role_owner_or_wildcard_is_rejected_and_never_grants(
        default_role, roles, monkeypatch, caplog):
    """``default_role`` naming owner or a wildcard role rejects the whole block at load (one
    WARN, never bent to owner/default) and the seams stay closed (Req 19, I1)."""
    cfg = {
        "toolset_rbac": {"toolset_roles": roles, "subjects": {"telegram": {"123": "member"}},
                         "default_role": default_role},
        "platform_toolsets": {"telegram": ["web", "terminal", "todo"]},
        "agent": {},
    }
    with caplog.at_level(logging.WARNING):
        policy = load_policy_from_config(cfg)
    assert policy is not None and policy.invalid is True and policy.default_role is None
    assert len(_warnings(caplog)) == 1
    assert "default_role" in _warnings(caplog)[0].getMessage()

    caplog.clear()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="123")
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []
    assert _warnings(caplog), "the rejected block is active deny, never switched off"


# -- Pflichtfall 2: api_server with a valid bearer -> deny, no owner fallback (Req 4/6/11) ------


API_IDENTITY_CONFIG = _identity_config(default_role="member")


@pytest.mark.asyncio
async def test_api_server_valid_bearer_with_default_role_and_owner_entries_is_denied(monkeypatch, caplog):
    """The api_server surface stays closed with its VALID profile bearer token, ``default_role``
    set and owner entries on ``subjects.local``/``subjects.tui``: 403 before any run state, no
    agent build, claimed headers/query never matter, one WARN per refused request (Req 4/6/11)."""
    from gateway.platforms.api_server_rbac_gate import config_closes_surface, request_denied

    _gating(monkeypatch, API_IDENTITY_CONFIG)
    adapter = _adapter()
    assert adapter._check_auth(_bearer_request(AUTH)) is None, "AUTH is the adapter's valid profile bearer"
    assert config_closes_surface(API_IDENTITY_CONFIG) is True
    assert request_denied() is True
    builds: list = []
    monkeypatch.setattr(adapter, "_create_agent", lambda *a, **k: builds.append((a, k)))
    claimed = {**AUTH, "X-Hermes-Subject": BASIC_LOGIN, "X-Forwarded-User": BASIC_LOGIN,
               "X-Remote-User": BASIC_LOGIN, "Forwarded": f"for={BASIC_LOGIN}"}

    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", params={"actor_subject": BASIC_LOGIN},
                                  headers=claimed, json={"input": "hello"})
        body = await resp.json()
        assert resp.status == 403 and body["code"] == "toolset_rbac_stage1_closed"
        assert adapter._run_statuses == {} and adapter._run_owners == {}
        assert len(_warnings(caplog)) == 1

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            listed = await cli.get("/v1/toolsets", headers=claimed)
        assert listed.status == 403 and (await listed.json())["code"] == "toolset_rbac_stage1_closed"
        assert len(_warnings(caplog)) == 1
    assert builds == [], "no agent is built behind the 403"


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", ["Bearer wrong-token-value", ""], ids=["wrong", "empty"])
async def test_api_server_stale_or_missing_bearer_with_claim_headers_is_denied(
        monkeypatch, caplog, authorization):
    """An invalid/expired or empty bearer plus a claimed login stays 403 (never a toolset, never a
    handler answer): the closed surface does not depend on credentials (Req 6/11, I1)."""
    _gating(monkeypatch, API_IDENTITY_CONFIG)
    adapter = _adapter()
    headers = {"X-Hermes-Subject": BASIC_LOGIN, "Forwarded": f"for={BASIC_LOGIN}",
               "Authorization": authorization}
    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post(
                "/v1/chat/completions", headers=headers,
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        body = await resp.json()
    assert resp.status == 403 and body["code"] == "toolset_rbac_stage1_closed"
    assert adapter._run_statuses == {}
    assert len(_warnings(caplog)) == 1


def test_api_server_create_agent_refused_with_default_role_and_owner_entries(monkeypatch):
    """The ``_create_agent`` backstop refuses the build with ``default_role`` and owner entries
    present: no agent (not even an empty-toolset one) is constructed (Req 6/11 backstop)."""
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    built = _create_agent_scaffolding(monkeypatch, API_IDENTITY_CONFIG)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    with pytest.raises(PermissionError, match="toolset_rbac"):
        adapter._create_agent(session_id="s1")
    assert built == {}


# -- Pflichtfall 3: test matrix missing / manipulated / stale (Nachtrag) ------------------------


def test_messaging_alt_id_is_not_the_subject_channel(caplog):
    """Only ``SessionSource.user_id`` is the messaging subject: an owner entry matching
    ``user_id_alt`` never verifies or grants while ``user_id`` is missing (I5)."""
    cfg = _identity_config(default_role="guest")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id=None, user_id_alt="alt-777")
    assert _BuildRunner()._rbac_subject_for_source(source).verified is False
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []
    assert len(_warnings(caplog)) == 1


def test_messaging_subject_never_reads_host_owner_or_principal_subject(monkeypatch, caplog):
    """``host_owner_subject``/``principal_subject`` are never consulted for a messaging subject:
    even when they answer with an owner's user id, a source without ``user_id`` stays deny (I5)."""
    from gateway import owner_identity

    touched: list = []
    monkeypatch.setattr(owner_identity, "host_owner_subject",
                        lambda: touched.append("host_owner_subject") or "123")
    monkeypatch.setattr(owner_identity, "principal_subject",
                        lambda *a, **k: touched.append("principal_subject") or "123")
    cfg = _identity_config(default_role="guest")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id=None)
    with caplog.at_level(logging.WARNING):
        assert _BuildRunner()._resolve_enabled_toolsets_for_source(cfg, source, "telegram") == []
    assert touched == []
    assert len(_warnings(caplog)) == 1


def test_principal_subject_counts_only_for_the_acp_actor_channel(caplog):
    """``principal_subject`` carries the ACP ``SessionActor.subject`` only: the same value on a
    TUI session policy or a TUI-format login claim on ACP never verifies (I5)."""
    from gateway.session_policy import _resolve_toolsets

    cfg = _identity_config(default_role="guest")
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, cfg, "tui", False, principal_subject=BASIC_LOGIN) == set()
    assert len(_warnings(caplog)) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _resolve_toolsets({}, cfg, "acp", False, principal_subject=BASIC_LOGIN) == set()
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("stamp", [
    SimpleNamespace(auth_user_id=BASIC_LOGIN),
    SimpleNamespace(user_id=BASIC_LOGIN, provider="session-token", issuer=""),
    SimpleNamespace(user_id="uid:0", provider="basic", issuer=""),
    SimpleNamespace(user_id="deployment-token", provider="session-token", issuer=""),
], ids=["bare-login-stamp", "login-string-deployment-provider", "peer-label-basic", "deployment-token"])
def test_forged_dashboard_session_stamps_never_verify_at_the_policy_seam(stamp, caplog):
    """A manipulated dashboard session stamp (a bare ``auth_user_id``, a login string under a
    deployment provider, a peer label, a deployment token) and asserted claim channels never
    verify; the subject denies ``apply_role`` with one WARN, never rescued by ``default_role``."""
    policy = load_policy_from_config(API_IDENTITY_CONFIG)
    assert policy is not None and policy.invalid is False
    request = SimpleNamespace(
        state=SimpleNamespace(session=stamp),
        headers={"X-Hermes-Subject": BASIC_LOGIN, "X-Forwarded-User": BASIC_LOGIN,
                 "Forwarded": f"for={BASIC_LOGIN}"},
        query_params={"actor_subject": BASIC_LOGIN, "subject": BASIC_LOGIN},
        body={"actor_subject": BASIC_LOGIN},
    )
    from gateway.toolset_access import actor_subject_from_request, dashboard_forward_actor

    subject = actor_subject_from_request(request)
    assert subject.verified is False
    assert dashboard_forward_actor(request) == ""
    with caplog.at_level(logging.WARNING):
        assert apply_role(policy, subject, "tui", ["terminal", "web"]) == []
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("kind", ["expired", "revoked"])
def test_a_stale_basic_credential_proves_no_subject_and_denies_toolsets(
        kind, basic_provider, monkeypatch, caplog):
    """An expired or revoked Basic session credential verifies to no login, so the request
    carries no verified session and the unverified dashboard subject is denied (Req 21b, I1)."""
    provider = basic_provider
    _, session = _basic_session(provider)
    if kind == "expired":
        now = time.time()
        monkeypatch.setattr("plugins.dashboard_auth.basic.time.time",
                            lambda: now + provider._ttl + 120)
    else:
        arg = "refresh" + "_token"
        provider.revoke_session(**{arg: getattr(session, arg)})
    proof = _login_proof().verify_login_credential(credential=session.access_token, provider="basic")
    assert (proof.kind, proof.verified, proof.subject) == ("invalid", False, None)

    from gateway.toolset_access import actor_subject_from_request

    request = SimpleNamespace(state=SimpleNamespace(session=None))
    subject = actor_subject_from_request(request)
    assert subject.verified is False
    policy = load_policy_from_config(API_IDENTITY_CONFIG)
    with caplog.at_level(logging.WARNING):
        assert apply_role(policy, subject, "tui", ["terminal", "web"]) == []
    assert len(_warnings(caplog)) == 1


def test_an_expired_or_spent_ws_ticket_proves_no_login_and_denies_toolsets(monkeypatch, caplog):
    """A WS ticket is single-use and expires at its exact second: a spent or expired one proves
    no login and the resulting unverified subject is denied (Req 21b, I1)."""
    from hermes_cli.dashboard_auth import ws_tickets
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS, mint_ticket

    ws_tickets._reset_for_tests()
    lp = _login_proof()
    clock = [time.time()]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: clock[0])
    claim = {"user_id": "alice", "provider": "self-hosted", "issuer": "https://idp.example.test/realms/hermes"}
    spent = mint_ticket(**claim)
    live = lp.verify_ws_ticket(spent)
    assert live.verified is True and live.subject
    assert lp.verify_ws_ticket(spent).verified is False

    expired = mint_ticket(**claim)
    clock[0] += TTL_SECONDS
    stale = lp.verify_ws_ticket(expired)
    assert (stale.kind, stale.verified, stale.subject) == ("invalid", False, None)

    policy = load_policy_from_config(API_IDENTITY_CONFIG)
    subject = AccessSubject("tui", "", False, "no-login")
    with caplog.at_level(logging.WARNING):
        assert apply_role(policy, subject, "tui", ["terminal", "web"]) == []
    assert len(_warnings(caplog)) == 1


# -- Pflichtfall 4: no owner fallback (Req 4/14, I1/I5) ----------------------------------------


def test_no_owner_fallback_for_unverified_or_missing_subjects(caplog):
    """``is_owner`` is true only for a VERIFIED explicit owner entry: unverified subjects, an
    entry alone, ``default_role`` and the closed api_server surface are never owner (one WARN
    each); the verified explicit owner entry stays the control."""
    policy = load_policy_from_config(API_IDENTITY_CONFIG)
    assert policy is not None and policy.invalid is False
    never_owner = [
        AccessSubject("tui", "", False, "no-login"),
        AccessSubject("telegram", "123", False, "no-id"),  # explicit owner entry, unverified
        AccessSubject("local", OS_SUBJECT, False, "os-process"),  # explicit owner entry, unverified
        AccessSubject("telegram", "999", True, "messaging"),  # verified, only default_role
        AccessSubject("api_server", "profile-bearer", True, "bearer"),  # closed surface
    ]
    for subject in never_owner:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert is_owner(policy, subject) is False, subject
        assert len(_warnings(caplog)) == 1, subject

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert is_owner(policy, AccessSubject("local", OS_SUBJECT, True, "os-process")) is True
    assert _warnings(caplog) == []


# -- Pflichtfall 5: I4 — without a toolset_rbac block behaviour is exactly as today ------------


def test_without_block_turn_and_messaging_paths_keep_base_toolsets(caplog):
    """No ``toolset_rbac`` block: the messaging build, the session policy and the turn seam
    keep today's toolsets, no policy is built and nothing is warned (I4)."""
    from gateway.session_policy import _resolve_toolsets, policy_turn_toolsets

    config = {"platform_toolsets": {"telegram": ["web", "terminal", "todo"],
                                    "cli": ["web", "terminal", "todo"]}, "agent": {}}
    assert load_policy_from_config(config) is None
    for user_id in (None, "123"):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id=user_id)
        assert set(_BuildRunner()._resolve_enabled_toolsets_for_source(config, source, "telegram")) == {
            "terminal", "todo", "web"}
    assert {"web", "terminal", "todo"} <= _resolve_toolsets(
        {}, config, "tui", False, principal_subject=BASIC_LOGIN)
    assert policy_turn_toolsets(None, _PolicyStub("tui", ["web", "terminal"]), config, "s1") == [
        "web", "terminal"]
    assert _warnings(caplog) == []


def test_without_block_the_api_server_gate_is_off(monkeypatch):
    """No block: neither ``config_closes_surface`` nor the HTTP ``request_denied`` closes the
    surface (the route-level gating-off proof lives in ``test_rbac_stage1_closed.py``) (I4)."""
    from gateway.platforms.api_server_rbac_gate import config_closes_surface, request_denied

    config = {"platform_toolsets": {"api_server": ["web", "terminal"]}}
    assert config_closes_surface(config) is False
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    assert request_denied() is False


# -- D7-1 local surfaces: an unreadable/unparseable profile config keeps gating ACTIVE ---------


@pytest.mark.parametrize("failure", ["malformed-yaml", "load-raises", "backend-unavailable"])
def test_unreadable_local_config_keeps_local_gating_active_with_deny(
        failure, launch_home, monkeypatch, caplog):
    """A local profile config that cannot be read or parsed is ACTIVE gating: deny policy,
    empty toolsets and exactly one WARN — never "switched off" (I1, D7-1 local surfaces)."""
    from gateway.toolset_access import local_surface_policy, local_surface_toolsets

    if failure == "malformed-yaml":
        (launch_home / "config.yaml").write_text(MALFORMED_CONFIG_TEXT, encoding="utf-8")
    else:
        from hermes_cli import config as hermes_config

        if failure == "load-raises":
            def _gone(*a, **k):
                raise RuntimeError("config backend gone")
        else:
            from hermes_cli.config_backend import ConfigBackendUnavailable

            def _gone(*a, **k):
                raise ConfigBackendUnavailable("config backend gone")
        monkeypatch.setattr(hermes_config, "load_config", _gone)

    with caplog.at_level(logging.WARNING):
        policy = local_surface_policy()
        toolsets = local_surface_toolsets(policy, ["web", "terminal"])
    assert policy is not None and policy.invalid is True
    assert toolsets == []
    assert len(_warnings(caplog)) == 1


def test_unparseable_local_config_aborts_batch_before_any_agent(launch_home, tmp_path, monkeypatch, caplog):
    """An unparseable profile config keeps the batch closed: it aborts before any ``AIAgent``
    or worker pool exists, naming ``subjects.local``, with one WARN (I1, D7-1)."""
    (launch_home / "config.yaml").write_text(MALFORMED_CONFIG_TEXT, encoding="utf-8")
    import batch_runner

    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runner = batch_runner.BatchRunner(dataset_file=str(dataset), batch_size=1,
                                      run_name="rbac-local-unreadable", num_workers=1)
    built: list = []
    pools: list = []
    monkeypatch.setattr(batch_runner, "AIAgent", lambda **kw: built.append(kw))
    monkeypatch.setattr(batch_runner, "Pool", lambda *a, **k: pools.append((a, k)))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="subjects.local"):
            runner.run()
    assert built == [] and pools == []
    assert len(_warnings(caplog)) == 1


def test_unparseable_local_config_starts_cli_without_toolsets(launch_home, monkeypatch, caplog):
    """An unparseable profile config makes ``run_agent.main`` start with ``[]`` and one WARN,
    binding the deny policy to the agent (I1, D7-1)."""
    (launch_home / "config.yaml").write_text(MALFORMED_CONFIG_TEXT, encoding="utf-8")
    import run_agent

    monkeypatch.setattr("agent.ssl_verify.install_truststore", lambda: True)
    built: list = []

    class _Capture:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            built.append(self)

        def run_conversation(self, prompt, task_id=None):
            return {"completed": True, "api_calls": 0, "messages": [], "final_response": ""}

    monkeypatch.setattr(run_agent, "AIAgent", _Capture)
    with caplog.at_level(logging.WARNING):
        run_agent.main(query="hi")
    assert len(built) == 1
    assert built[0].kwargs["enabled_toolsets"] == []
    assert built[0]._toolset_policy is not None and built[0]._toolset_policy.invalid is True
    assert len(_warnings(caplog)) == 1


def test_unreadable_local_config_denies_the_kanban_lifecycle_append(launch_home, monkeypatch, caplog):
    """An unreadable profile config refuses the dispatcher-worker ``kanban`` lifecycle append:
    the deny is active and the tools never enter the selection (I3, D7-1)."""
    (launch_home / "config.yaml").write_text(MALFORMED_CONFIG_TEXT, encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_rbac_unreadable")
    from tools.toolsets import _select_tool_names, resolve_toolset

    kanban_tools = set(resolve_toolset("kanban"))
    assert kanban_tools, "the kanban toolset must resolve to tools"
    with caplog.at_level(logging.WARNING):
        tools = _select_tool_names(["web"], None, True)
    assert not (kanban_tools & tools)
    assert len(_warnings(caplog)) == 1


# -- D8-1: a refreshed session policy carries the ACP actor subject into its toolsets ------

ACP_SUBJECT = "local:acp-editor"


def _refresh_policy(source, toolsets=("web",)):
    """A local-session policy with a verified ACP actor subject, awaiting its config refresh."""
    from gateway.session_policy import LocalSessionPolicy

    return LocalSessionPolicy(
        source=source, platform="cli", cwd="/", model="m", toolsets=tuple(toolsets),
        config_json=json.dumps({}), request_json=json.dumps({"source": source}),
        terminal_json=json.dumps({}), principal_subject=ACP_SUBJECT)


def _refresh_live():
    """The profile's live config: an active toolset_rbac block with an explicit subjects.acp entry."""
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "todo"]},
            "subjects": {"acp": {ACP_SUBJECT: "member"}},
        },
        "platform_toolsets": {
            "acp": ["web", "terminal", "todo"],
            "cli": ["web", "terminal", "todo"],
            "tui": ["web", "terminal", "todo"],
        },
        "agent": {},
    }


def test_refreshed_acp_policy_resolves_toolsets_as_its_actor_subject():
    """The config refresh of an ACP session passes its verified ``principal_subject`` into the
    RBAC role view: the ``subjects.acp`` role filters the profile's toolsets (not empty)."""
    from gateway.session_policy_refresh import refreshed_policy

    refreshed, _, _ = refreshed_policy(
        _refresh_policy("acp", toolsets=("web",)), _refresh_live(), {"TERMINAL_ENV": "local"})
    assert set(refreshed.toolsets) == {"todo", "web"}


@pytest.mark.parametrize("source", ["cli", "tui"])
def test_refreshed_non_acp_policy_ignores_principal_subject(source):
    """The same ``principal_subject`` on a CLI or TUI policy is not a subject (Req 22): the
    refresh stays denied with no toolsets (no ``subjects.local``/``subjects.tui`` entry)."""
    from gateway.session_policy_refresh import refreshed_policy

    refreshed, _, _ = refreshed_policy(
        _refresh_policy(source, toolsets=("web", "todo")), _refresh_live(), {"TERMINAL_ENV": "local"})
    assert refreshed.toolsets == ()
