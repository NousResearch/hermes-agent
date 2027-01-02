"""Stage D part 4 (Req 17): forwarded dashboard verbs answer to the signed-in login, never the OS user.

The dashboard forwards its verified login as ``params["actor_subject"]`` on the control-socket
verbs of the eight-way table (``gateway/run_bootstrap.py``): ``migrate-profile-identity``,
``purge-profile-identity``, ``active-work``, ``reload-plugins``, ``reconcile-platforms``,
``reconcile-plugin-platforms``, ``relay-link`` (public) and ``room-link-target`` (private), plus
``cron-run-now`` (creator-or-owner, Req 10c). ``/api/cron/fire`` (``cron-fire``) stays the one
unchanged exception (Req 10a).

Invariants exercised here (operator addendum 31.12.2026):

* I1 fail-closed: missing, unverified, forged or foreign identity -> deny + exactly one WARN;
  an unreadable or invalid policy denies as well.
* I2 central core: every decision comes from ``gateway.toolset_access``
  (``is_owner`` / ``require_owner`` / ``cron_write_allowed``), no second table.
* I3 no bypass: the gate sits before the handler's side effect; a direct socket call with a
  foreign ``actor_subject`` is refused; a forward without a login never falls back to the
  webserver's peer OS user.
* I4 compatibility: without a ``toolset_rbac`` block every verb behaves exactly as today.
* I5 no asserted identity: ``dashboard_forward_actor`` reads only ``request.state.session``;
  headers, body, query, cookies and ``Forwarded`` never count, and ``local:`` /
  ``host_owner_subject`` / ``principal_subject`` values in ``actor_subject`` never verify.

The decision is host-symmetric (POSIX and Windows): the same tests run on both families and
never patch ``sys.platform``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.toolset_access import AccessSubject, OwnerRequired

# Symmetric on POSIX and Windows: run for real on both host families, no sys.platform fake.
pytestmark = pytest.mark.platforms("posix", "windows")

LOGIN = 'auth:v1:["basic","hermes","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","hermes","bob"]'
FOREIGN_LOGIN = 'auth:v1:["basic","hermes","mallory"]'
# A local:<os-user> entry the policy itself grants owner: a forwarded actor_subject must still
# never verify as that OS user (substitution rule, Req 17).
LOCAL_OS_OWNER = "local:webserver-os-user"

# The eight-way table guarded with owner_only=True in gateway/run_bootstrap.py.
OWNER_VERBS = (
    "migrate-profile-identity",
    "purge-profile-identity",
    "active-work",
    "reload-plugins",
    "reconcile-platforms",
    "reconcile-plugin-platforms",
    "relay-link",
    "room-link-target",
)

_MISSING_OR_INVALID = ("no-login", "bare-label", "malformed-auth", "non-canonical-auth")
_FORGED_OR_FOREIGN = ("local-os-user", "host-owner", "principal", "foreign-login", "member-login")


def _guard(handler, *, verb: str, owner_only: bool = True):
    """The Stage D4 guard under test; imported lazily so a basis without D4 fails per test."""
    from gateway.rbac_forward_gate import guard_forward_verb

    return guard_forward_verb(handler, verb=verb, owner_only=owner_only)


def _owner_refusal_marker() -> str:
    from gateway.toolset_access import OWNER_REFUSAL_MARKER

    return OWNER_REFUSAL_MARKER


def _rbac_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {
                "tui": {LOGIN: "owner", MEMBER_LOGIN: "member", FOREIGN_LOGIN: "member"},
                "local": {LOCAL_OS_OWNER: "owner"},
            },
            "default_role": "member",
        }
    }


def _actor_for(kind: str) -> str:
    if kind == "no-login":
        return ""
    if kind == "bare-label":
        return "frank"
    if kind == "malformed-auth":
        return 'auth:v1:["basic","hermes"]'
    if kind == "non-canonical-auth":
        # Non-canonical JSON spacing: session_identity mints the compact form, so this is forged.
        return 'auth:v1:["basic", "hermes", "frank"]'
    if kind == "local-os-user":
        return LOCAL_OS_OWNER
    if kind == "host-owner":
        from gateway.owner_identity import host_owner_subject

        return host_owner_subject()
    if kind == "principal":
        from gateway.owner_identity import principal_subject

        return principal_subject({"user_id": "frank", "provider": "basic", "issuer": "hermes"})
    if kind == "foreign-login":
        return FOREIGN_LOGIN
    if kind == "member-login":
        return MEMBER_LOGIN
    raise AssertionError(kind)


def _warnings(caplog):
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and "toolset_rbac" in r.getMessage()]


class _Sentinel:
    """Handler whose only job is to record whether the gate let the call through."""

    def __init__(self):
        self.calls = []

    def __call__(self, params, peer_subject=None):
        self.calls.append((dict(params), peer_subject))
        return {"sentinel": True}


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


def _verified_local_peer(monkeypatch, subject_id: str = LOCAL_OS_OWNER):
    """Simulate a same-user control-socket peer that the policy WOULD accept as local owner."""
    monkeypatch.setattr(
        "gateway.toolset_access.peer_actor_subject",
        lambda peer_subject: AccessSubject("local", subject_id, True, "control-peer"),
    )


def _socket_line(verb: str, params: dict) -> bytes:
    return json.dumps({"protocol": 1, "id": 7, "verb": verb, "params": params}).encode()


# --- subject helpers (design sections 2 and 8) --------------------------------------------


def test_login_subject_from_forward_verifies_only_the_canonical_auth_format():
    from gateway.toolset_access import forward_login_scope, login_subject_from_forward

    # Req 21b: a forwarded login claim without the gateway-verified context is NEVER an identity.
    assert login_subject_from_forward(LOGIN) == AccessSubject("tui", "", False, "dashboard-forward")
    with forward_login_scope(LOGIN):
        assert login_subject_from_forward(LOGIN) == AccessSubject("tui", LOGIN, True, "dashboard-forward")
        for kind in _MISSING_OR_INVALID + ("local-os-user", "host-owner", "principal", "foreign-login"):
            other = login_subject_from_forward(_actor_for(kind))
            assert other == AccessSubject("tui", "", False, "dashboard-forward"), kind
    # A structurally valid login the gateway verified is verified whatever the role.
    for other_login in (MEMBER_LOGIN, FOREIGN_LOGIN):
        with forward_login_scope(other_login):
            assert login_subject_from_forward(other_login) == AccessSubject(
                "tui", other_login, True, "dashboard-forward")


def test_forward_actor_subject_judges_only_the_forwarded_login_key():
    from gateway.toolset_access import forward_actor_subject, forward_login_scope

    with forward_login_scope(LOGIN):
        assert forward_actor_subject({"actor_subject": LOGIN}, peer_subject="uid:0") == (
            AccessSubject("tui", LOGIN, True, "dashboard-forward"))
    # The same claim without the gateway-signed token context is unverified.
    assert forward_actor_subject({"actor_subject": LOGIN}, peer_subject="uid:0") == (
        AccessSubject("tui", "", False, "dashboard-forward"))
    assert forward_actor_subject({"actor_subject": ""}, peer_subject="uid:0") == (
        AccessSubject("tui", "", False, "dashboard-forward"))
    assert forward_actor_subject({}, peer_subject=None) == AccessSubject("local", "", False, "no-peer")


@pytest.mark.parametrize("peer", [None, "", "sid:S-1-5-21-1000", "not-a-uid"])
def test_peer_actor_subject_is_unverified_without_a_resolvable_posix_peer(peer):
    from gateway.toolset_access import peer_actor_subject

    subject = peer_actor_subject(peer)
    assert subject.verified is False


# --- I1: deny paths across the eight-way table -------------------------------------------


@pytest.mark.parametrize("kind", _MISSING_OR_INVALID)
@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_deny_missing_or_invalid_login(gating_on, caplog, verb, kind):
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired, match="owner-only action"):
        guarded({"actor_subject": _actor_for(kind)}, peer_subject="uid:0")
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("kind", _FORGED_OR_FOREIGN)
@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_deny_forged_or_foreign_identity(gating_on, caplog, verb, kind):
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired, match="owner-only action"):
        guarded({"actor_subject": _actor_for(kind)}, peer_subject="uid:0")
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("config_or_error", ["load-error", "invalid-block"])
@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_fail_closed_on_unreadable_or_invalid_policy(
        gating_on, monkeypatch, caplog, verb, config_or_error):
    if config_or_error == "load-error":
        def _boom(*a, **k):
            raise RuntimeError("config store unavailable")

        monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    else:
        monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {"toolset_rbac": {}})
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired, match="owner-only action"):
        guarded({"actor_subject": LOGIN})
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


# --- owner positive and gating-off parity -------------------------------------------------


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_allow_the_signed_in_owner(gating_on, caplog, verb):
    from gateway.toolset_access import forward_login_scope

    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), forward_login_scope(LOGIN):
        result = guarded({"actor_subject": LOGIN}, peer_subject="uid:0")
    assert result == {"sentinel": True}
    assert len(sentinel.calls) == 1 and sentinel.calls[0][0] == {"actor_subject": LOGIN}
    assert _warnings(caplog) == []


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_gating_off_runs_the_handler_unchanged(gating_off, caplog, verb):
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING):
        result = guarded({"actor_subject": ""}, peer_subject="uid:0")
    assert result == {"sentinel": True} and len(sentinel.calls) == 1
    assert _warnings(caplog) == []


def test_guard_keeps_a_one_argument_handler_callable(gating_on):
    calls = []

    def handler(params):
        calls.append(dict(params))
        return {"single": True}

    from gateway.toolset_access import forward_login_scope

    guarded = _guard(handler, verb="relay-link")
    with forward_login_scope(LOGIN):
        assert guarded({"actor_subject": LOGIN}, peer_subject="uid:0") == {"single": True}
    assert calls == [{"actor_subject": LOGIN}]


# --- substitution rule: never fall back to the webserver's peer OS user -------------------


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_direct_call_without_actor_subject_keeps_the_peer_path(gating_on, monkeypatch, caplog, verb):
    _verified_local_peer(monkeypatch)  # config grants LOCAL_OS_OWNER the owner role
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING):
        result = guarded({}, peer_subject="uid:0")
    assert result == {"sentinel": True} and len(sentinel.calls) == 1
    assert _warnings(caplog) == []


@pytest.mark.parametrize("actor", ["", LOCAL_OS_OWNER, FOREIGN_LOGIN])
@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_forwarded_call_without_login_never_falls_back_to_the_peer(
        gating_on, monkeypatch, caplog, verb, actor):
    _verified_local_peer(monkeypatch)  # a verified local owner peer is available and must NOT be used
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired, match="owner-only action"):
        guarded({"actor_subject": actor}, peer_subject="uid:0")
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


# --- POSIX/Windows symmetry ---------------------------------------------------------------

_PEER_SHAPES = (
    None,
    "",
    "uid:0",
    "sid:S-1-5-21-1000",
    SimpleNamespace(login_uid=0),
    SimpleNamespace(login_uid=1000),
)


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_decision_is_identical_with_and_without_peer(gating_on, caplog, verb):
    from gateway.toolset_access import forward_login_scope

    allowed, denied = [], []
    for peer in _PEER_SHAPES:
        allow = _Sentinel()
        guarded = _guard(allow, verb=verb)
        with caplog.at_level(logging.WARNING), forward_login_scope(LOGIN):
            guarded({"actor_subject": LOGIN}, peer_subject=peer)
        allowed.append(len(allow.calls) == 1)

        deny = _Sentinel()
        with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
            _guard(deny, verb=verb)({"actor_subject": ""}, peer_subject=peer)
        denied.append(deny.calls == [])
    assert allowed == [True] * len(_PEER_SHAPES)
    assert denied == [True] * len(_PEER_SHAPES)


# --- I2: the decision runs through gateway.toolset_access ---------------------------------


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_owner_verbs_decide_through_the_central_policy_core(gating_on, monkeypatch, verb):
    import gateway.toolset_access as core

    seen = []
    real = core.is_owner
    monkeypatch.setattr(core, "is_owner", lambda policy, subject: (seen.append(subject), real(policy, subject))[1])
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)

    with core.forward_login_scope(LOGIN):
        guarded({"actor_subject": LOGIN})
    assert seen == [AccessSubject("tui", LOGIN, True, "dashboard-forward")]

    seen.clear()
    with core.forward_login_scope(MEMBER_LOGIN), pytest.raises(OwnerRequired):
        guarded({"actor_subject": MEMBER_LOGIN})
    assert seen == [AccessSubject("tui", MEMBER_LOGIN, True, "dashboard-forward")]
    assert len(sentinel.calls) == 1


def test_guard_decides_through_require_owner(gating_on, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.require_owner

    def spy(policy, subject):
        seen.append(subject)
        return real(policy, subject)

    monkeypatch.setattr(core, "require_owner", spy)
    sentinel = _Sentinel()
    with core.forward_login_scope(LOGIN):
        _guard(sentinel, verb="relay-link")({"actor_subject": LOGIN})
    assert seen == [AccessSubject("tui", LOGIN, True, "dashboard-forward")]


# --- I3: direct socket calls and handler side-effect ordering ------------------------------


@pytest.mark.parametrize("verb", OWNER_VERBS)
def test_deny_never_runs_the_handler_side_effect(gating_on, caplog, verb):
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb=verb)
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
        guarded({"actor_subject": ""})
    assert sentinel.calls == []


def test_direct_socket_call_with_foreign_actor_subject_is_rejected(gating_on, tmp_path, caplog):
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", {"actor_subject": FOREIGN_LOGIN}), peer_subject="uid:0"))
    assert response["ok"] is False and _owner_refusal_marker() in response["error"]
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


def _signed_params(server, subject, *, purpose: str = "interactive"):
    """Forwarded params carrying a gateway-signed actor_subject_token from *server*'s store."""
    from gateway.runtime_bootstrap import TicketStore

    if server.ticket_store is None:
        server.ticket_store = TicketStore("inst-test", frozenset({"default"}))
    token = server.ticket_store.sign_forward(subject, profile_id="default", purpose=purpose)
    return {"actor_subject": subject, "actor_subject_token": token}


def test_direct_socket_call_with_owner_login_passes(gating_on, tmp_path, caplog):
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", _signed_params(server, LOGIN)), peer_subject="uid:0"))
    assert response["ok"] is True and response["result"] == {"sentinel": True}
    assert len(sentinel.calls) == 1 and _warnings(caplog) == []


def test_direct_socket_call_with_token_for_another_subject_is_rejected(gating_on, tmp_path, caplog):
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    params = _signed_params(server, LOGIN)
    params["actor_subject"] = FOREIGN_LOGIN  # token bound to LOGIN, claim swapped
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", params), peer_subject="uid:0"))
    assert response["ok"] is False and _owner_refusal_marker() in response["error"]
    assert sentinel.calls == [] and len(_warnings(caplog)) == 1


def test_private_verb_direct_socket_call_with_foreign_login_is_rejected(gating_on, tmp_path, caplog):
    sentinel = _Sentinel()
    server = GatewayControlServer(tmp_path)
    server.private_handlers["room-link-target"] = _guard(sentinel, verb="room-link-target")
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("room-link-target", {"actor_subject": FOREIGN_LOGIN}), peer_subject="uid:0"))
    assert response["ok"] is False and _owner_refusal_marker() in response["error"]
    assert sentinel.calls == []
    assert len(_warnings(caplog)) == 1


def test_forwarded_verb_token_is_single_use(gating_on, tmp_path, caplog):
    """N4/Req 21b: the gateway verifies ``actor_subject_token`` once per call; the very same
    signed call replayed inside the 30 s window is refused with exactly one WARN."""
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    params = _signed_params(server, LOGIN)
    with caplog.at_level(logging.WARNING):
        first = json.loads(server.handle_request_line(
            _socket_line("active-work", params), peer_subject="uid:0"))
        second = json.loads(server.handle_request_line(
            _socket_line("active-work", params), peer_subject="uid:0"))
    assert first["ok"] is True and len(sentinel.calls) == 1
    assert second["ok"] is False and _owner_refusal_marker() in second["error"]
    assert len(sentinel.calls) == 1
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("kind", ["no-token", "wrong-purpose", "expired", "foreign-store"])
def test_forwarded_verb_refuses_an_unusable_token_with_one_warn(
        gating_on, tmp_path, monkeypatch, caplog, kind):
    """Req 21b/I1: missing, wrong-purpose, expired or foreign-instance tokens never verify a
    forwarded login; the handler stays untouched and the core WARNs exactly once."""
    from gateway.runtime_bootstrap import TicketStore

    clock = [1_000_000.0]
    monkeypatch.setattr("gateway.runtime_bootstrap.time.time", lambda: clock[0])
    monkeypatch.setattr("gateway.runtime_bootstrap.time.monotonic", lambda: clock[0])
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    if kind == "no-token":
        params = {"actor_subject": LOGIN}
    elif kind == "wrong-purpose":
        params = _signed_params(server, LOGIN, purpose="native-http")
    elif kind == "expired":
        params = _signed_params(server, LOGIN)
        clock[0] += server.ticket_store.TTL_SECONDS + 1
    else:
        foreign = TicketStore("inst-other", frozenset({"default"}))
        params = {"actor_subject": LOGIN, "actor_subject_token": foreign.sign_forward(
            LOGIN, profile_id="default", purpose="interactive")}
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", params), peer_subject="uid:0"))
    assert response["ok"] is False and _owner_refusal_marker() in response["error"], kind
    assert sentinel.calls == [], kind
    assert len(_warnings(caplog)) == 1, kind


def test_forwarded_verb_never_accepts_the_token_as_the_subject(gating_on, tmp_path, caplog):
    """Req 21b: ``actor_subject_token`` is never an identity; a token in the subject field (or a
    token alone) stays unverified and never reaches the policy core as a login."""
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    token = _signed_params(server, LOGIN)["actor_subject_token"]
    for params in ({"actor_subject": token, "actor_subject_token": token},
                   {"actor_subject_token": token}):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            response = json.loads(server.handle_request_line(
                _socket_line("active-work", params), peer_subject=None))
        assert response["ok"] is False and _owner_refusal_marker() in response["error"], params
        assert len(_warnings(caplog)) == 1, params
    assert sentinel.calls == []


def test_forwarded_verb_without_a_ticket_store_denies_fail_closed(gating_on, tmp_path, caplog):
    """Req 21b/I1: a gateway without a ticket store can never verify a forwarded login; the
    claim is denied fail-closed (no crash, no peer fallback) with one WARN."""
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    assert server.ticket_store is None
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", {"actor_subject": LOGIN, "actor_subject_token": "nonce.mac"}),
            peer_subject="uid:0"))
    assert response["ok"] is False and _owner_refusal_marker() in response["error"]
    assert sentinel.calls == [] and len(_warnings(caplog)) == 1


def test_private_forwarded_verb_sees_the_verified_login_through_the_core(gating_on, tmp_path, caplog):
    """Req 21b: the private dispatch enters ``forward_login_scope`` with the login it verified;
    the handler's own ``forward_actor_subject`` reads it from the server-set ContextVar."""
    from gateway.toolset_access import forward_actor_subject

    seen = []

    def handler(params, peer_subject=None):
        seen.append(forward_actor_subject(params, peer_subject))
        return {"seen": True}

    server = GatewayControlServer(tmp_path)
    server.private_handlers["room-link-target"] = _guard(handler, verb="room-link-target")
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("room-link-target", _signed_params(server, LOGIN)), peer_subject="uid:0"))
    assert response["ok"] is True and response["result"] == {"seen": True}
    assert seen == [AccessSubject("tui", LOGIN, True, "dashboard-forward")]
    assert _warnings(caplog) == []


def test_cron_run_now_private_chain_uses_the_verified_login(gating_on, cron_job, tmp_path, caplog):
    """Req 10c + 21b: ``cron-run-now`` (owner_only=False) decides on the gateway-verified login
    the private dispatch hands to ``_run_now_rbac_refusal``; an unsigned claim is refused once."""
    from gateway.cron_fire import RUN_NOW_VERB, _run_now_rbac_refusal

    def handler(params, peer_subject=None):
        return {"refusal": _run_now_rbac_refusal(params["job_id"], params, peer_subject)}

    server = GatewayControlServer(tmp_path)
    server.private_handlers[RUN_NOW_VERB] = _guard(handler, verb=RUN_NOW_VERB, owner_only=False)
    with caplog.at_level(logging.WARNING):
        allowed = json.loads(server.handle_request_line(
            _socket_line(RUN_NOW_VERB, {**_signed_params(server, LOGIN), "job_id": "job-1"}),
            peer_subject="uid:0"))
    assert allowed["ok"] is True and allowed["result"]["refusal"] is None
    assert _warnings(caplog) == []
    caplog.clear()
    for claim in (LOGIN, MEMBER_LOGIN):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            refused = json.loads(server.handle_request_line(
                _socket_line(RUN_NOW_VERB, {"actor_subject": claim, "job_id": "job-1"}),
                peer_subject="uid:0"))
        assert refused["ok"] is True
        assert refused["result"]["refusal"] == "cron run refused: creator or owner required"
        assert len(_warnings(caplog)) == 1, claim


def test_forwarded_verb_gating_off_ignores_a_missing_signature(gating_off, tmp_path, caplog):
    """I4/Req 2: without a ``toolset_rbac`` block the forwarded verb behaves exactly as today."""
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"active-work": _guard(sentinel, verb="active-work")})
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("active-work", {"actor_subject": LOGIN}), peer_subject="uid:0"))
    assert response["ok"] is True and response["result"] == {"sentinel": True}
    assert len(sentinel.calls) == 1 and _warnings(caplog) == []


def test_public_verb_handler_receives_the_socket_peer(gating_on, tmp_path, monkeypatch, caplog):
    # The public dispatch passes the authenticated peer to guarded handlers (control_socket),
    # so a direct socket call without actor_subject keeps the peer path on public verbs too.
    _verified_local_peer(monkeypatch)
    sentinel = _Sentinel()
    server = GatewayControlServer(
        tmp_path, verb_handlers={"relay-link": _guard(sentinel, verb="relay-link")})
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("relay-link", {}), peer_subject="uid:0"))
    assert response["ok"] is True and sentinel.calls[0][1] == "uid:0"
    assert _warnings(caplog) == []


# --- bootstrap wiring: eight-way table guarded, /api/cron/fire untouched (Req 10a) ---------


def test_bootstrap_wires_eight_way_table_and_not_cron_fire(monkeypatch):
    import gateway.run_bootstrap as boot
    from gateway.cron_fire import FIRE_VERB, RUN_NOW_VERB

    captured = {}

    class _FakeControlServer:
        def __init__(self, home=None, *, verb_handlers=None):
            self.verb_handlers = dict(verb_handlers or {})
            self.private_handlers = {}
            captured["server"] = self

        async def start(self):
            return False

        def cleanup_files(self):
            pass

    monkeypatch.setattr("gateway.control_socket.GatewayControlServer", _FakeControlServer)
    monkeypatch.setattr("gateway.webapp_listener.register_control_verbs", lambda *a, **k: None)
    monkeypatch.setattr("gateway.drain_control.drain_control_handlers", lambda home: {})
    runner = SimpleNamespace(
        session_runtime_descriptor={},
        config=SimpleNamespace(multiplex_profiles=False),
        session_ticket_store=None,
        _served_profile_homes={},
        served_profile_names=list,
    )
    assert asyncio.run(boot._start_gateway_start_control_socket(runner)) is None
    server = captured["server"]

    for verb in OWNER_VERBS:
        if verb == "room-link-target":
            handler = server.private_handlers.get(verb)
        else:
            handler = server.verb_handlers.get(verb)
        assert handler is not None, verb
        assert getattr(handler, "rbac_forward_verb", None) == verb, verb
    assert getattr(server.private_handlers.get(RUN_NOW_VERB), "rbac_forward_verb", None) == RUN_NOW_VERB
    # Req 10a: /api/cron/fire (cron-fire) stays the one unchanged exception, never owner-gated.
    fire_handler = server.verb_handlers.get(FIRE_VERB)
    assert fire_handler is not None
    assert getattr(fire_handler, "rbac_forward_verb", None) is None


# --- cron-run-now (Req 10c): creator or owner, no owner-only wrapper ----------------------


@pytest.fixture
def cron_job(monkeypatch):
    job = {"id": "job-1", "origin": {"platform": "tui", "user_id": MEMBER_LOGIN, "chat_id": "c1"}}
    monkeypatch.setattr("cron.jobs.resolve_job_ref", lambda ref: job)
    return job


def test_cron_run_now_creator_non_owner_is_allowed(gating_on, cron_job):
    from gateway.cron_fire import _run_now_rbac_refusal
    from gateway.toolset_access import forward_login_scope

    with forward_login_scope(MEMBER_LOGIN):
        assert _run_now_rbac_refusal("job-1", {"actor_subject": MEMBER_LOGIN}, None) is None


def test_cron_run_now_foreign_non_owner_is_refused(gating_on, cron_job, caplog):
    from gateway.cron_fire import _run_now_rbac_refusal

    with caplog.at_level(logging.WARNING):
        refusal = _run_now_rbac_refusal("job-1", {"actor_subject": FOREIGN_LOGIN}, "uid:0")
    assert refusal == "cron run refused: creator or owner required"
    assert len(_warnings(caplog)) >= 1


def test_cron_run_now_owner_is_allowed(gating_on, cron_job, caplog):
    from gateway.cron_fire import _run_now_rbac_refusal
    from gateway.toolset_access import forward_login_scope

    with caplog.at_level(logging.WARNING), forward_login_scope(LOGIN):
        assert _run_now_rbac_refusal("job-1", {"actor_subject": LOGIN}, None) is None
    assert _warnings(caplog) == []


def test_cron_run_now_without_login_never_falls_back_to_the_peer(gating_on, cron_job):
    from gateway.cron_fire import _run_now_rbac_refusal

    assert _run_now_rbac_refusal("job-1", {"actor_subject": ""}, "uid:0") == (
        "cron run refused: creator or owner required")


def test_cron_run_now_gating_off_allows_any_actor(gating_off, cron_job, caplog):
    from gateway.cron_fire import _run_now_rbac_refusal

    with caplog.at_level(logging.WARNING):
        assert _run_now_rbac_refusal("job-1", {"actor_subject": ""}, None) is None
    assert _warnings(caplog) == []


def test_cron_run_now_policy_load_error_is_refused_fail_closed(cron_job, monkeypatch, caplog):
    def _boom(*a, **k):
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    from gateway.cron_fire import _run_now_rbac_refusal

    with caplog.at_level(logging.WARNING):
        refusal = _run_now_rbac_refusal("job-1", {"actor_subject": LOGIN}, None)
    assert refusal == "cron run refused: toolset_rbac policy unavailable"
    assert len(_warnings(caplog)) == 1


def test_cron_run_now_decides_through_cron_write_allowed(gating_on, cron_job, monkeypatch):
    import gateway.toolset_access as core

    seen = []
    real = core.cron_write_allowed
    monkeypatch.setattr(core, "cron_write_allowed",
                        lambda policy, actor, job=None: (seen.append((actor, job)), real(policy, actor, job))[1])
    from gateway.cron_fire import _run_now_rbac_refusal

    with core.forward_login_scope(MEMBER_LOGIN):
        assert _run_now_rbac_refusal("job-1", {"actor_subject": MEMBER_LOGIN}, None) is None
    assert len(seen) == 1
    assert seen[0][0] == AccessSubject("tui", MEMBER_LOGIN, True, "dashboard-forward")
    assert seen[0][1] is cron_job


def test_cron_run_now_guard_leaves_the_decision_to_the_verb(gating_on, caplog):
    sentinel = _Sentinel()
    guarded = _guard(sentinel, verb="cron-run-now", owner_only=False)
    with caplog.at_level(logging.WARNING):
        out = guarded({"actor_subject": MEMBER_LOGIN}, peer_subject="uid:0")
    assert out == {"sentinel": True} and len(sentinel.calls) == 1
    assert _warnings(caplog) == []


def test_cron_run_now_guard_does_not_apply_the_owner_only_gate(gating_on, caplog):
    sentinel = _Sentinel()
    with caplog.at_level(logging.WARNING):
        _guard(sentinel, verb="cron-run-now", owner_only=False)({"actor_subject": ""})
    # The wrapper decides nothing; cron_write_allowed inside the verb refuses (Req 10c).
    assert len(sentinel.calls) == 1
    assert _warnings(caplog) == []


# --- I5: the webserver helper reads only request.state.session ----------------------------


def _request_with_session():
    session = SimpleNamespace(user_id="frank", provider="basic", issuer="hermes")
    return SimpleNamespace(
        state=SimpleNamespace(session=session),
        headers={"X-User": LOGIN, "X-Forwarded-User": FOREIGN_LOGIN, "Forwarded": f"for={FOREIGN_LOGIN}"},
        query_params={"actor_subject": FOREIGN_LOGIN},
        cookies={"actor_subject": FOREIGN_LOGIN},
        client=("loopback", 50000),
    )


def _forged_request():
    """A request without a verified session carrying a forged login claim everywhere (I5).

    Header (``X-Hermes-Subject``), body (``{"actor_subject": ...}``), query
    (``?subject=auth:v1:...``) and cookies all name the owner login; none of them may count.
    """
    forged_body = {"actor_subject": LOGIN, "subject": LOGIN}

    async def _json():
        return dict(forged_body)

    return SimpleNamespace(
        state=SimpleNamespace(session=None),
        headers={"Authorization": "Bearer test-token", "X-User": LOGIN, "X-Forwarded-User": LOGIN,
                 "X-Remote-User": LOGIN, "X-Hermes-Subject": LOGIN, "Forwarded": f"for={LOGIN}"},
        query_params={"actor_subject": LOGIN, "subject": LOGIN, "user": "frank"},
        cookies={"actor_subject": LOGIN, "session": LOGIN},
        body=forged_body,
        json=_json,
        client=("loopback", 50000),
    )


def test_dashboard_forward_actor_reads_only_the_verified_session():
    from gateway.toolset_access import dashboard_forward_actor

    assert dashboard_forward_actor(_request_with_session()) == LOGIN
    assert dashboard_forward_actor(_forged_request()) == ""
    assert dashboard_forward_actor(SimpleNamespace(state=SimpleNamespace())) == ""
    assert dashboard_forward_actor(SimpleNamespace()) == ""
    assert dashboard_forward_actor(None) == ""


def test_dashboard_forward_actor_ignores_other_session_stamps():
    from gateway.toolset_access import dashboard_forward_actor

    session = SimpleNamespace(
        user_id="frank", provider="basic", issuer="hermes",
        principal_subject=FOREIGN_LOGIN, host_owner_subject=FOREIGN_LOGIN, os_user="root",
    )
    request = SimpleNamespace(state=SimpleNamespace(session=session))
    assert dashboard_forward_actor(request) == LOGIN


def test_dashboard_login_proof_and_subject_from_request_read_only_the_session():
    """D6d/I5: the proof and the subject come only from ``request.state.session``.

    A request without a session carrying the forged login in header, body, query and cookies
    answers unverified; a verified person-login session answers its canonical login and token;
    non-person sessions (deployment token, loopback) and a missing token never yield one.
    """
    from gateway.toolset_access import actor_subject_from_request, dashboard_login_proof

    assert dashboard_login_proof(_forged_request()) == ("", None)
    forged = actor_subject_from_request(_forged_request())
    assert (forged.surface, forged.subject_id, forged.verified) == ("tui", "", False)
    # Header/query/cookie claims are ignored even beside a verified session.
    assert dashboard_login_proof(_request_with_session()) == (LOGIN, None)

    credential = "access-token-for-test"
    session = SimpleNamespace(user_id="frank", provider="basic", issuer="hermes", access_token=credential)
    request = SimpleNamespace(state=SimpleNamespace(session=session),
                              headers={"X-Hermes-Subject": FOREIGN_LOGIN},
                              query_params={"subject": FOREIGN_LOGIN},
                              body={"actor_subject": FOREIGN_LOGIN})
    assert dashboard_login_proof(request) == (LOGIN, credential)
    assert actor_subject_from_request(request) == AccessSubject("tui", LOGIN, True, "dashboard-login")
    for provider, user in (("session-token", "frank"), ("local", "local:frank"), ("server-internal", "child")):
        session = SimpleNamespace(user_id=user, provider=provider, issuer="hermes", access_token=credential)
        request = SimpleNamespace(state=SimpleNamespace(session=session))
        assert dashboard_login_proof(request) == ("", None), provider
        assert actor_subject_from_request(request).verified is False, provider
    request = SimpleNamespace(state=SimpleNamespace(session=SimpleNamespace(
        user_id="frank", provider="basic", issuer="hermes")))
    assert dashboard_login_proof(request) == (LOGIN, None)


def test_http_owner_gated_cron_route_denies_forged_claims_with_403_and_one_warn(
        gating_on, caplog, monkeypatch):
    """Decision 1: an owner-gated HTTP route reads identity only from ``request.state.session``.

    A forged header/body/query claim without a verified session -> 403 and exactly one WARN from
    the core, the store never mutated; with a verified person-login session the owner passes.
    """
    from fastapi import HTTPException
    from gateway.toolset_access import load_toolset_policy
    from hermes_cli import web_server_cron
    from hermes_cli.web_routers import cron as cron_router

    calls = []
    job = {"id": "job-1", "enabled": True,
           "origin": {"platform": "tui", "user_id": LOGIN, "chat_id": "c1"}}
    monkeypatch.setattr(cron_router, "_job_profile", lambda job_id, profile, exact=False: "default")
    monkeypatch.setattr(web_server_cron, "_cron_rbac_policy_for_profile",
                        lambda profile: load_toolset_policy(_rbac_config()))
    monkeypatch.setattr(web_server_cron, "_notify_cron_provider_for_profile", lambda profile: None)

    def _store_call(profile, func_name, *args, **kwargs):
        calls.append(func_name)
        return job if func_name == "get_job" else {**job, "enabled": False}

    monkeypatch.setattr(web_server_cron, "_call_cron_for_profile", _store_call)

    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(HTTPException) as refused:
        asyncio.run(cron_router.pause_cron_job("job-1", request=_forged_request()))
    assert refused.value.status_code == 403
    assert len(_warnings(caplog)) == 1
    assert "pause_job" not in calls

    caplog.clear()
    calls.clear()
    with caplog.at_level(logging.WARNING):
        asyncio.run(cron_router.pause_cron_job("job-1", request=_request_with_session()))
    assert "pause_job" in calls
    assert _warnings(caplog) == []


# --- webserver forwards always carry the login key (also empty) ---------------------------


def test_cron_trigger_forward_always_carries_the_login_key(monkeypatch):
    from hermes_cli.web_routers import cron as cron_router

    forwarded = []
    job = {"id": "job-1", "enabled": True, "last_run_at": None}
    monkeypatch.setattr(cron_router, "_job_profile", lambda job_id, profile, exact=False: "default")
    monkeypatch.setattr(cron_router, "_call_cron_for_profile",
                        lambda profile, action, *a, **k: job if action == "resolve_job_ref"
                        else {**job, "last_run_at": 1})
    monkeypatch.setattr(cron_router, "_cron_rbac_policy_for_profile", lambda profile: None)
    monkeypatch.setattr(
        cron_router, "_run_cron_job_on_gateway",
        lambda profile, job_id, *, force, relay=None, actor_subject=None, credential=None:
        forwarded.append(actor_subject) or True)
    app = SimpleNamespace(state=SimpleNamespace(session_relay=object()))
    cron_router._trigger_cron_job_sync("job-1", app=app, forwarded_actor="")
    cron_router._trigger_cron_job_sync("job-1", app=app, forwarded_actor=LOGIN)
    cron_router._trigger_cron_job_sync("job-1", app=app)
    assert forwarded == ["", LOGIN, ""]


def test_messaging_relay_forwards_the_login_on_every_call(monkeypatch):
    from hermes_cli.web_routers import messaging_relay

    seen = []
    monkeypatch.setattr(messaging_relay, "_ask_gateway", lambda params: seen.append(dict(params)) or {"ok": True})
    asyncio.run(messaging_relay._call({"action": "status"}, _request_with_session()))
    asyncio.run(messaging_relay._call({"action": "status"}, _forged_request()))
    assert seen[0]["actor_subject"] == LOGIN
    assert "actor_subject" in seen[1] and seen[1]["actor_subject"] == ""


def test_room_link_target_forwards_the_login_and_home(monkeypatch, tmp_path):
    from gateway.room_link_listener import TARGET_VERB
    from hermes_cli import web_server_cron
    from hermes_cli.web_routers import room_link

    seen = []
    monkeypatch.setattr(web_server_cron, "_cron_profile_home", lambda profile: ("default", str(tmp_path)))
    monkeypatch.setattr(web_server_cron, "_gateway_listener", lambda name, home: (False, None, tmp_path))
    monkeypatch.setattr(
        "gateway.control_socket.query_gateway_control_checked",
        lambda home, verb, params=None, timeout=None: (
            seen.append((verb, dict(params or {}))) or ({"base": "http://127.0.0.1:9"}, True)))
    assert room_link._target(None, LOGIN) == "http://127.0.0.1:9"
    assert seen[0] == (TARGET_VERB, {"home": str(tmp_path), "actor_subject": LOGIN})
    seen.clear()
    room_link._target(None, None)
    assert seen[0][1]["actor_subject"] == ""
