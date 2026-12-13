"""ADR-002 grants: per-peer agent grants enforced on every A2A surface.

Two halves, same contract. The unit half pins parsing, precedence, the defaults and ``describe()``
against ``GrantTable`` directly. The live half starts the real adapter on an ephemeral loopback
port and drives it over HTTP with two credentials, because the contract is about what a *peer*
sees: an ungranted route must be indistinguishable from a route that does not exist, on every
surface (``GET /``, the per-agent card, SendMessage, ``tasks/*``, ``hermes.session.*``,
push-config, ``/metrics``, ``/health``), and a granted one must behave exactly as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import urllib.error
import urllib.request

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.a2a import grants, protocol, security
from plugins.platforms.a2a.adapter import A2AAdapter

#: Every A2A env var that would otherwise leak in from the developer's shell (a leaked token makes
#: grants scoped, a leaked A2A_PEER_GRANTS overrides the table under test).
_ENV = (
    "A2A_BEARER_TOKEN", "A2A_PEER_TOKENS", "A2A_TRUSTED_PEERS", "A2A_ALLOW_ALL_USERS", "A2A_HOST",
    "A2A_PORT", "A2A_PUBLIC_URL", "A2A_AGENT_NAME", "A2A_AGENT_DESCRIPTION", "A2A_ADVERTISED_TOOLSETS",
    "A2A_RATE_LIMIT", "A2A_PEER_GRANTS", "A2A_DEFAULT_GRANTS", "A2A_REPLY_TIMEOUT",
)

TOK_A, TOK_B, TOK_C, TOK_D = "grant-token-a-71c4", "grant-token-b-93f2", "grant-token-c-06ab", "grant-token-d-5e18"
#: Two served agents with distinct tenants, the shape an operator's table has.
AGENTS = {
    "dev": {"profile": "default", "tenant": "dev-team"},
    "research": {"profile": "research", "tenant": "research-team"},
}
_PEER_TOKENS = f"alice:{TOK_A},bob:{TOK_B},carol:{TOK_C},dave:{TOK_D}"
_ALL = {"Authorization": f"Bearer {TOK_A}"}
_ONLY_DEV = {"Authorization": f"Bearer {TOK_C}"}
_NOBODY = {"Authorization": f"Bearer {TOK_B}"}
_DAVE = {"Authorization": f"Bearer {TOK_D}"}


def _env(**values: str):
    """A ``scoped_env`` callable over a literal mapping (``""`` = unset, like ``_startup_env``)."""
    return lambda name: values.get(name, "")


def _scoped(extra: dict, **env: str) -> grants.GrantTable:
    """A table built against a token-bearing environment, i.e. one where grants actually bind."""
    return grants.GrantTable.from_config(extra, _env(**{"A2A_PEER_TOKENS": "alice:tok-a", **env}))


# ---------------------------------------------------------------------------- parsing / loading


class TestParsing:
    def test_wildcard_is_a_wildcard_over_the_table_not_a_snapshot(self):
        table = _scoped({"default_grants": ["*"]})
        assert table.grants_for("anyone") == frozenset({"*"})
        # An agent added later is covered without re-reading the config.
        later = {"": {"slug": "", "path": ""}, "new": {"slug": "new", "path": "/new"}}
        assert set(table.view("anyone", later)) == {"", "new"}

    def test_a_list_and_a_comma_string_and_a_pipe_string_all_parse(self):
        listed = _scoped({"peers": {"alice": {"agents": ["default", "research"]}}})
        assert listed.grants_for("alice") == frozenset({"default", "research"})
        comma = _scoped({"peers": {"alice": {"agents": "default, research"}}})
        assert comma.grants_for("alice") == frozenset({"default", "research"})
        piped = _scoped({"peers": {"alice": "default|research"}})
        assert piped.grants_for("alice") == frozenset({"default", "research"})

    def test_a_list_containing_a_star_is_the_wildcard(self):
        table = _scoped({"peers": {"alice": {"agents": ["research", "*"]}}})
        assert table.grants_for("alice") == frozenset({"*"})
        assert table.is_granted("alice", "anything-at-all") is True

    def test_root_spellings_normalize_to_default(self):
        for spelling in ("", "default", "root", "/"):
            table = _scoped({"peers": {"alice": {"agents": [spelling]}}})
            assert table.grants_for("alice") == frozenset({"default"}), spelling
            assert table.is_granted("alice", "") is True
            assert table.is_granted("alice", "root") is True
            assert table.is_granted("alice", "default") is True
            assert table.is_granted("alice", "research") is False

    def test_an_unknown_slug_is_kept_and_logged_once(self, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({"agents": {"dev": {"profile": "default"}},
                             "peers": {"alice": {"agents": ["dev", "not-served-yet"]}}})
        # Kept: a grant may name an agent that is not served yet, and grants nothing until it is.
        assert table.grants_for("alice") == frozenset({"dev", "not-served-yet"})
        assert table.unknown == frozenset({"not-served-yet"})
        assert table.is_granted("alice", "not-served-yet") is True
        warnings = [r for r in caplog.records if "unserved agent" in r.getMessage()]
        assert len(warnings) == 1
        assert "not-served-yet" in warnings[0].getMessage()

    @pytest.mark.parametrize("garbage", [{"agents": 42}, {"agents": {"default": True}}, {"agents": ["ok", 7]},
                                         {"agents": "default research"}])
    def test_an_unparsable_grant_fails_closed_to_empty_with_one_warning(self, garbage, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({"peers": {"alice": garbage}})
        assert table.grants_for("alice") == frozenset()
        assert table.is_granted("alice", "default") is False
        assert table.view("alice", {"": {}, "dev": {}}) == {}
        warnings = [r for r in caplog.records if "unparsable" in r.getMessage()]
        assert len(warnings) == 1, [r.getMessage() for r in caplog.records]

    def test_an_unparsable_default_fails_closed_to_empty(self, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({"default_grants": {"agents": "*"}})
        assert table.grants_for("stranger") == frozenset()
        assert [r for r in caplog.records if "unparsable" in r.getMessage()]

    def test_peers_must_be_a_mapping(self, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({"peers": ["alice"], "default_grants": ["default"]})
        assert table.grants_for("alice") == frozenset({"default"})


class TestPrecedence:
    def test_file_only(self):
        table = _scoped({"peers": {"alice": {"agents": ["dev"]}}})
        assert table.grants_for("alice") == frozenset({"dev"})

    def test_env_only(self):
        table = _scoped({}, A2A_PEER_GRANTS="alice:dev|research")
        assert table.grants_for("alice") == frozenset({"dev", "research"})

    def test_env_wins_for_the_identity_it_names_and_the_file_supplies_the_rest(self):
        table = _scoped({"peers": {"alice": {"agents": "*"}, "bob": {"agents": ["dev"]}}},
                        A2A_PEER_GRANTS="alice:dev")
        # A merge, not a replacement: an operator can tighten one client without restating the table.
        assert table.grants_for("alice") == frozenset({"dev"})
        assert table.grants_for("bob") == frozenset({"dev"})
        assert table.is_granted("alice", "research") is False

    def test_env_default_overrides_the_file_default(self):
        assert _scoped({"default_grants": ["dev"]}, A2A_DEFAULT_GRANTS="*").grants_for("x") == frozenset({"*"})
        assert _scoped({"default_grants": ["*"]}, A2A_DEFAULT_GRANTS="dev").grants_for("x") == frozenset({"dev"})

    def test_an_ip_identity_keeps_its_colon(self):
        table = _scoped({}, A2A_PEER_GRANTS="ip:100.64.0.9:default,alice:*")
        assert table.grants_for("ip:100.64.0.9") == frozenset({"default"})
        assert table.grants_for("alice") == frozenset({"*"})

    def test_a_garbage_env_entry_fails_closed_for_that_identity(self, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({}, A2A_PEER_GRANTS="alice:not a slug,bob:dev,nonsense")
        assert table.grants_for("alice") == frozenset()
        assert table.grants_for("bob") == frozenset({"dev"})
        assert table.grants_for("nonsense") == frozenset()  # absent, so the (empty) default
        assert [r for r in caplog.records if "A2A_PEER_GRANTS" in r.getMessage()]

    def test_an_unparsable_env_default_fails_closed(self, caplog):
        with caplog.at_level(logging.WARNING, logger="plugins.platforms.a2a.grants"):
            table = _scoped({"default_grants": ["*"]}, A2A_DEFAULT_GRANTS="default athena")
        assert table.grants_for("x") == frozenset()


class TestDefaults:
    def test_no_peers_and_no_env_means_default_grants(self):
        assert _scoped({"default_grants": ["default"]}).grants_for("never-named") == frozenset({"default"})

    def test_a_new_peer_with_no_entry_and_no_default_gets_nothing(self):
        table = _scoped({"peers": {"alice": {"agents": "*"}}, "default_grants": []})
        assert table.grants_for("brand-new-peer") == frozenset()
        assert table.is_granted("brand-new-peer", "dev") is False
        assert table.view("brand-new-peer", {"": {}, "dev": {}}) == {}

    def test_default_grants_absent_means_empty(self):
        table = _scoped({"peers": {"alice": {"agents": "*"}}})
        assert table.grants_for("bob") == frozenset()

    def test_localhost_only_never_consults_grants(self):
        """No token at all: the socket is the credential, exactly as ``is_trusted_peer()`` has it."""
        table = grants.GrantTable.from_config({"default_grants": [], "peers": {"alice": {"agents": []}}}, _env())
        assert table.is_granted("ip:127.0.0.1", "anything") is True
        assert set(table.view("ip:127.0.0.1", {"": {}, "dev": {}})) == {"", "dev"}

    def test_describe_names_the_mode_in_one_line(self):
        assert grants.GrantTable.from_config({"default_grants": ["*"],
                                              "peers": {"a": {"agents": "*"}}}, _env()).describe() == \
            "A2A grants: 1 explicit peers, default=*, localhost_only=True"
        assert _scoped({"default_grants": []}).describe() == \
            "A2A grants: 0 explicit peers, default=none, localhost_only=False"
        assert _scoped({"default_grants": ["dev", "default"]}).describe() == \
            "A2A grants: 0 explicit peers, default=default,dev, localhost_only=False"


class TestSecurityContextCapture:
    def test_capture_builds_the_table_from_extra(self, monkeypatch):
        for name in _ENV:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("A2A_PEER_TOKENS", "alice:tok-a")
        context = security.A2ASecurityContext.capture(extra={"peers": {"alice": {"agents": ["dev"]}},
                                                            "default_grants": []})
        assert context.grants.grants_for("alice") == frozenset({"dev"})
        assert context.grants.grants_for("bob") == frozenset()
        # A context built without ``extra`` still has a table (and still fails closed).
        assert security.A2ASecurityContext.capture().grants.grants_for("alice") == frozenset()


# ---------------------------------------------------------------------------- live server harness


def _get(url: str, headers: dict | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _post(url: str, payload: dict, headers: dict | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _rpc(method: str, params: dict | None = None, req_id: str = "1") -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params if params is not None else {}}


class _Server(str):
    """The adapter's base URL, carrying the adapter it belongs to (``str`` so URL work stays natural)."""

    adapter: A2AAdapter


@pytest.fixture
def live(monkeypatch, tmp_path):
    """Start real adapters on ephemeral loopback ports; tear them down after the test."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    started: list[A2AAdapter] = []

    def start(*, extra: dict | None = None, peer_tokens: str | None = _PEER_TOKENS) -> _Server:
        if peer_tokens:
            monkeypatch.setenv("A2A_PEER_TOKENS", peer_tokens)
        adapter = A2AAdapter(PlatformConfig(enabled=True, extra={"port": 0, "agents": AGENTS, **(extra or {})}))
        adapter._message_handler = object()  # present, never used: no dispatch in these tests
        if not asyncio.run(adapter.connect()):
            raise AssertionError(f"the A2A adapter could not bind on an ephemeral port: {adapter!r}")
        started.append(adapter)
        server = _Server(f"http://127.0.0.1:{adapter._httpd.server_address[1]}")
        server.adapter = adapter
        return server

    yield start
    for adapter in reversed(started):
        with contextlib.suppress(Exception):
            asyncio.run(adapter.disconnect())


#: alice may use everything, bob nothing explicit, carol only ``dev``.
_STANDARD_TABLE = {
    "default_grants": [],
    "peers": {"alice": {"agents": "*"}, "carol": {"agents": ["dev"]}},
}


def _json_body(raw: bytes) -> dict:
    return json.loads(raw.decode())


# ---------------------------------------------------------------------------- the route gate


class TestRouteGate:
    def test_a_granted_route_is_served_normally(self, live):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _post(base + "/dev/", _rpc("tasks/list"), _ONLY_DEV)
        assert status == 200
        assert _json_body(raw)["result"]["tasks"] == []

    def test_an_ungranted_route_answers_method_not_found_at_http_200(self, live):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _post(base + "/research/", _rpc("SendMessage", {"message": protocol.text_message(
            protocol.ROLE_USER, "hi")}), _ONLY_DEV)
        assert status == 200
        assert _json_body(raw) == {"jsonrpc": "2.0", "id": "1",
                                   "error": {"code": protocol.ERR_METHOD_NOT_FOUND,
                                             "message": "method not found: SendMessage"}}

    def test_an_ungranted_route_is_byte_identical_to_a_route_that_does_not_exist(self, live):
        """The whole point of ADR-002 §c: the answer must not reveal that the agent exists."""
        base = live(extra=_STANDARD_TABLE)
        body = _rpc("tasks/list")
        denied = _post(base + "/research/", body, _ONLY_DEV)
        missing = _post(base + "/not-a-served-agent/", body, _ONLY_DEV)
        assert denied == missing
        # ... and on GET, where the answer is the plain 404 body.
        assert _get(base + "/research/.well-known/agent-card.json", _ONLY_DEV) \
            == _get(base + "/not-a-served-agent/.well-known/agent-card.json", _ONLY_DEV) \
            == (404, b'{"error": "not found"}')

    def test_an_ungranted_agent_card_never_serves_the_root_card(self, live):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _get(base + "/research/.well-known/agent-card.json", _ONLY_DEV)
        assert status == 404 and _json_body(raw) == {"error": "not found"}
        # The granted route's own card still answers, with its own URL.
        status, raw = _get(base + "/dev/.well-known/agent-card.json", _ONLY_DEV)
        assert status == 200 and _json_body(raw)["url"].endswith("/dev/")

    def test_a_peer_granted_only_a_named_agent_keeps_a_public_root_card_but_no_root_rpc(self, live):
        """ADR-002 Discovery amendment: the root card is public discovery; root RPCs stay gated."""
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/", _rpc("tasks/list"), _ONLY_DEV) == (
            200, b'{"jsonrpc": "2.0", "id": "1", "error": {"code": -32601, '
                 b'"message": "method not found: tasks/list"}}')
        status, raw = _get(base + "/.well-known/agent-card.json", _ONLY_DEV)
        assert status == 200 and _json_body(raw)["url"] == base + "/"
        assert _post(base + "/dev/", _rpc("tasks/list"), _ONLY_DEV)[0] == 200
        # The front door still answers, with exactly what this peer may use (discovery is not an
        # agent route, and its body is the caller's own view).
        status, raw = _get(base + "/", _ONLY_DEV)
        assert status == 200 and [a["slug"] for a in _json_body(raw)["served_agents"]] == ["dev"]

    def test_a_wildcard_peer_keeps_the_root_fallback(self, live):
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/", _rpc("tasks/list"), _ALL)[0] == 200
        # Any unmatched prefix still falls back to the root agent, exactly as before ADR-002.
        assert _post(base + "/whatever", _rpc("tasks/list"), _ALL)[0] == 200
        assert _get(base + "/", _ALL)[0] == 200

    def test_raw_metrics_and_health_answer_every_caller(self, live):
        """A counter snapshot and a liveness string carry no topology: no grant is consulted."""
        base = live(extra=_STANDARD_TABLE)
        assert _get(base + "/metrics")[0] == 200                     # no credential at all
        assert _get(base + "/health")[0] == 200
        assert _get(base + "/metrics", _NOBODY)[0] == 200             # a peer granted nothing
        assert _get(base + "/health", _NOBODY)[0] == 200
        # The per-agent spelling is an ordinary route: gated like everything else.
        assert _get(base + "/research/metrics", _NOBODY) == (404, b'{"error": "not found"}')
        assert _get(base + "/dev/metrics", _ONLY_DEV)[0] == 200

    def test_a_method_the_server_does_not_serve_is_unchanged_on_a_granted_route(self, live):
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/dev/", _rpc("nope/nothing"), _ONLY_DEV) == (
            200, b'{"jsonrpc": "2.0", "id": "1", "error": {"code": -32601, '
                 b'"message": "method not found: nope/nothing"}}')

    @pytest.mark.parametrize("method", ["tasks/pushNotificationConfig/list", "tasks/pushNotificationConfig/get",
                                        "tasks/pushNotificationConfig/create", "tasks/pushNotificationConfig/delete"])
    def test_push_config_is_gated_by_the_route_like_every_other_method(self, live, method):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _post(base + "/research/", _rpc(method, {"taskId": "task-1"}), _ONLY_DEV)
        assert status == 200
        assert _json_body(raw)["error"] == {"code": protocol.ERR_METHOD_NOT_FOUND,
                                            "message": f"method not found: {method}"}
        # On a granted route the method exists: it fails on its own terms (unknown task / params).
        _, raw = _post(base + "/dev/", _rpc(method, {"taskId": "task-1"}), _ONLY_DEV)
        assert _json_body(raw).get("error", {}).get("code") != protocol.ERR_METHOD_NOT_FOUND

    def test_rate_limiting_stays_ahead_of_the_grant_check(self, live, monkeypatch):
        """A denied peer spends budget like any other peer (no shape difference to measure)."""
        monkeypatch.setenv("A2A_RATE_LIMIT", "1")
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/research/", _rpc("tasks/list"), _ONLY_DEV)[0] == 200
        status, raw = _post(base + "/research/", _rpc("tasks/list"), _ONLY_DEV)
        assert status == 429
        assert _json_body(raw)["error"]["code"] == protocol.ERR_RATE_LIMITED


class TestTenantRouting:
    def test_a_tenant_of_an_ungranted_agent_is_never_disclosed_as_a_mismatch(self, live):
        """Tenant routing runs over the granted view only: an ungranted tenant is simply no match."""
        base = live(extra={"default_grants": [], "peers": {
            "alice": {"agents": "*"}, "dave": {"agents": ["default", "dev"]}}})
        # dave has the root route but not ``research``: the research tenant does not match, so the
        # root agent serves the request — never "tenant 'research-team' does not match ...".
        status, raw = _post(base + "/", _rpc("tasks/list", {"tenant": "research-team"}), _DAVE)
        assert status == 200 and "error" not in _json_body(raw)
        # ... whereas an agent whose tenant does match, and is granted, is routed to it.
        status, raw = _post(base + "/", _rpc("tasks/list", {"tenant": "dev-team"}), _DAVE)
        assert status == 200 and _json_body(raw)["result"]["totalSize"] == 0
        # A wildcard peer routes on any tenant.
        status, raw = _post(base + "/", _rpc("tasks/list", {"tenant": "research-team"}), _ALL)
        assert status == 200 and "error" not in _json_body(raw)

    def test_no_root_route_means_no_tenant_routing(self, live):
        """Tenant routing is a property of the root route; without it there is nothing to route."""
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/", _rpc("tasks/list", {"tenant": "dev-team"}), _ONLY_DEV) == (
            200, b'{"jsonrpc": "2.0", "id": "1", "error": {"code": -32601, '
                 b'"message": "method not found: tasks/list"}}')


# ---------------------------------------------------------------------------- discovery


class TestDiscovery:
    """ADR-002 Discovery amendment: the root card is public, per-agent cards are grant-scoped."""

    @pytest.mark.parametrize("suffix", ["/.well-known/agent-card.json", "/.well-known/agent.json"])
    def test_an_unauthenticated_root_card_is_served_with_no_agent_list(self, live, suffix):
        """A2A discovery reads ``securitySchemes`` before it holds a credential.

        The root card therefore answers every caller, and describes only the root agent: no
        ``served_agents``/``agents`` member, and no evidence of any other served route.
        """
        base = live(extra=_STANDARD_TABLE)
        status, raw = _get(base + suffix)          # no Authorization header at all
        assert status == 200, raw
        card = _json_body(raw)
        assert card["url"] == base + "/"
        for key in ("served_agents", "agents", "tenants", "profiles"):
            assert key not in card, key
        rendered = json.dumps(card)
        for slug in ("dev", "research"):
            assert f"/{slug}/" not in rendered, rendered

    def test_the_public_root_card_still_advertises_its_security_schemes(self, live):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _get(base + "/.well-known/agent-card.json")
        assert status == 200
        card = _json_body(raw)
        # Discovery is only useful if it says how to authenticate.
        assert card["securitySchemes"]["bearer"]["scheme"] == "bearer"
        assert card["security"] == [{"bearer": []}]

    @pytest.mark.parametrize("headers", [None, _ONLY_DEV], ids=["anonymous", "ungranted-peer"])
    def test_an_ungranted_per_agent_card_is_identical_to_a_nonexistent_one(self, live, headers):
        """The public root card does not loosen the per-agent gate (ADR-002 §c)."""
        base = live(extra=_STANDARD_TABLE)
        denied = _get(base + "/research/.well-known/agent-card.json", headers)
        denied_json = _get(base + "/research/.well-known/agent.json", headers)
        missing = _get(base + "/not-a-served-agent/.well-known/agent-card.json", headers)
        assert denied == denied_json == missing == (404, b'{"error": "not found"}')

    def test_served_agents_is_the_callers_granted_view(self, live):
        base = live(extra=_STANDARD_TABLE)
        _, raw = _get(base + "/", _ALL)
        assert {a["slug"] for a in _json_body(raw)["served_agents"]} == {"default", "dev", "research"}
        _, raw = _get(base + "/", _ONLY_DEV)
        assert {a["slug"] for a in _json_body(raw)["served_agents"]} == {"dev"}

    def test_an_ungranted_agent_is_absent_from_the_root_card_list_too(self, live):
        base = live(extra={"default_grants": ["default"]})
        _, raw = _get(base + "/", _ALL)
        assert [a["slug"] for a in _json_body(raw)["served_agents"]] == ["default"]

    def test_an_unauthenticated_get_still_carries_no_list(self, live):
        base = live(extra=_STANDARD_TABLE)
        status, raw = _get(base + "/health")
        assert status == 200 and "served_agents" not in _json_body(raw)


# ---------------------------------------------------------------------------- forwarding guard


class TestForwardGuard:
    def test_forward_to_profile_refuses_an_ungranted_route_called_directly(self, live):
        """Belt and braces at the one function that crosses a profile boundary."""
        server = live(extra=_STANDARD_TABLE)
        adapter = server.adapter
        research = adapter._agents["research"]
        assert adapter._forward_to_profile(research, "carol", "ctx-1", "hello") == (
            "[route unavailable]", protocol.STATE_FAILED)
        # A granted slug is not refused here: it reaches the owner path, which fails in this test
        # only because the destination profile has no gateway of its own.
        dev = adapter._agents["dev"]
        assert adapter._forward_to_profile(dev, "carol", "ctx-2", "hello") != (
            "[route unavailable]", protocol.STATE_FAILED)

    def test_a_wildcard_peer_is_never_refused_by_the_forward_guard(self, live):
        server = live(extra=_STANDARD_TABLE)
        adapter = server.adapter
        research = adapter._agents["research"]
        assert adapter._forward_to_profile(research, "alice", "ctx-3", "hello") != (
            "[route unavailable]", protocol.STATE_FAILED)


# ---------------------------------------------------------------------------- sessions / tasks


class TestSessionsAndTasks:
    def test_a_session_opened_on_a_granted_route_is_scoped_to_it(self, live):
        base = live(extra={"default_grants": ["*"]})
        status, raw = _post(base + "/dev/", _rpc("hermes.session.open"), _ALL)
        assert status == 200
        handle = _json_body(raw)["result"]["contextId"]
        _, raw = _post(base + "/dev/", _rpc("hermes.session.list"), _ALL)
        assert [s["contextId"] for s in _json_body(raw)["result"]["sessions"]] == [handle]
        # Another granted route does not see it: ADR-001 ownership scoping still applies, so the
        # answer is indistinguishable from an unknown handle.
        _, raw = _post(base + "/research/", _rpc("hermes.session.close", {"contextId": handle}), _ALL)
        assert _json_body(raw)["error"] == {"code": protocol.ERR_CONTEXT_NOT_FOUND, "message": "context not found"}

    def test_tasks_are_scoped_to_the_granted_route(self, live):
        base = live(extra={"default_grants": ["*"]})
        _, raw = _post(base + "/dev/", _rpc("tasks/get", {"taskId": "task-nope"}), _ALL)
        assert _json_body(raw)["error"]["code"] == protocol.ERR_TASK_NOT_FOUND


# ---------------------------------------------------------------------------- metrics and audit


class TestMetricsAndAudit:
    def test_one_denial_counts_once_and_audits_once(self, live, tmp_path):
        base = live(extra=_STANDARD_TABLE)
        before = protocol.metrics.a2a_grants_denied_total
        before_peer = protocol.metrics.per_peer_snapshot().get("carol", {}).get("denied", 0)
        _post(base + "/research/", _rpc("tasks/list"), _ONLY_DEV)
        assert protocol.metrics.a2a_grants_denied_total == before + 1
        assert protocol.metrics.per_peer_snapshot()["carol"]["denied"] == before_peer + 1
        lines = [json.loads(line) for line in (tmp_path / "a2a_audit.jsonl").read_text().splitlines() if line]
        denials = [line for line in lines if line["direction"] == "grant"]
        assert len(denials) == 1
        assert denials[0]["peer"] == "carol"
        assert denials[0]["summary"] == "denied agent=research method=tasks/list path=/research/"

    def test_a_denied_card_read_is_counted_too(self, live):
        """GET denials count when they hit a real agent surface; a random 404 does not."""
        base = live(extra=_STANDARD_TABLE)
        before = protocol.metrics.a2a_grants_denied_total
        assert _get(base + "/research/.well-known/agent-card.json", _ONLY_DEV)[0] == 404
        assert protocol.metrics.a2a_grants_denied_total == before + 1
        # A path that is not an agent surface is a plain 404, not a grant denial.
        assert _get(base + "/favicon.ico", _ONLY_DEV)[0] == 404
        assert protocol.metrics.a2a_grants_denied_total == before + 1

    def test_the_denial_counter_and_map_reach_the_metrics_snapshot(self, live):
        base = live(extra=_STANDARD_TABLE)
        _get(base + "/research/.well-known/agent-card.json", _ONLY_DEV)
        snapshot = protocol.metrics.snapshot()
        assert snapshot["a2a_grants_denied_total"] >= 1
        assert snapshot["per_peer"]["carol"]["denied"] >= 1

    def test_the_text_exposition_skips_the_per_peer_map(self):
        protocol.metrics.per_peer_incr("someone", "denied")
        text = protocol.prometheus_exposition(protocol.metrics.snapshot())
        assert "per_peer" not in text
        assert "# TYPE a2a_grants_denied_total counter" in text
        assert "# TYPE a2a_memory_searches_total counter" in text
        for line in text.splitlines():
            assert line.startswith("#") or len(line.split(" ")) == 2, line

    def test_the_per_peer_map_is_bounded(self):
        metrics = protocol.Metrics()
        for index in range(metrics._PER_PEER_MAX + 8):
            metrics.per_peer_incr(f"peer-{index}", "denied")
        rows = metrics.per_peer_snapshot()
        assert len(rows) == metrics._PER_PEER_MAX
        assert "peer-0" not in rows          # least-recently-seen evicted
        assert f"peer-{metrics._PER_PEER_MAX + 7}" in rows

    def test_startup_logs_one_grants_line(self, live, caplog):
        with caplog.at_level(logging.INFO, logger="plugins.platforms.a2a.adapter"):
            live(extra=_STANDARD_TABLE)
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("A2A grants:")]
        assert lines == ["A2A grants: 2 explicit peers, default=none, localhost_only=False"]


# ---------------------------------------------------------------------------- memory hook


class _EmptyBackend:
    """The one surface ``memory_rpc._search_all`` uses: ``search(query, limit) -> [Hit]``."""

    def search(self, query: str, limit: int) -> list:
        return []


class TestMemoryHook:
    def test_memory_search_is_method_not_found_in_a_grants_only_build(self, live, monkeypatch):
        """A build without ``memory_rpc`` never pretends the method exists.

        This tree has both streams; a grants-only build is simulated at the exact seam the adapter
        imports through — ``from . import memory_rpc`` inside ``_rpc_memory_search`` — by halting
        that module and dropping the package attribute the ``from ... import`` would otherwise
        find without touching ``sys.modules``.
        """
        import sys

        import plugins.platforms.a2a as a2a_package

        monkeypatch.setitem(sys.modules, "plugins.platforms.a2a.memory_rpc", None)
        monkeypatch.delattr(a2a_package, "memory_rpc", raising=False)
        base = live(extra=_STANDARD_TABLE)
        status, raw = _post(base + "/dev/", _rpc("hermes.memory.search", {"query": "anything"}), _ONLY_DEV)
        assert status == 200
        assert _json_body(raw) == {"jsonrpc": "2.0", "id": "1",
                                   "error": {"code": protocol.ERR_METHOD_NOT_FOUND,
                                             "message": "method not found: hermes.memory.search"}}

    def test_memory_search_is_served_with_the_grant_view_as_its_scope(self, live, monkeypatch):
        """With ``memory_rpc`` present the same request returns a result, scoped by grants."""
        import sys

        from plugins.platforms.a2a import memory_rpc

        assert sys.modules.get("plugins.platforms.a2a.memory_rpc") is memory_rpc
        monkeypatch.setattr(memory_rpc, "_backend_for",
                            lambda slug, agent, caps: _EmptyBackend(), raising=True)
        base = live(extra=_STANDARD_TABLE)
        status, raw = _post(base + "/dev/", _rpc("hermes.memory.search", {"query": "anything"}),
                            _ONLY_DEV)
        assert status == 200
        body = _json_body(raw)
        assert "error" not in body, body
        result = body["result"]
        # carol is granted ``dev`` only: the root route and ``research`` are out of scope even
        # though the request arrived on a granted route (ADR-002 §3).
        assert result["agents_searched"] == ["dev"]
        assert result["count"] == 0
        # Asking for an ungranted agent is the same answer as asking for one that does not exist.
        status, raw = _post(base + "/dev/",
                            _rpc("hermes.memory.search", {"query": "x", "agents": ["research"]}),
                            _ONLY_DEV)
        assert status == 200
        assert _json_body(raw)["error"]["code"] == protocol.ERR_TASK_NOT_FOUND
        assert _json_body(raw)["error"]["message"] == "agent not found"

    def test_memory_search_on_an_ungranted_route_is_the_same_denial_as_any_method(self, live):
        base = live(extra=_STANDARD_TABLE)
        assert _post(base + "/research/", _rpc("hermes.memory.search", {"query": "x"}), _ONLY_DEV) == (
            200, b'{"jsonrpc": "2.0", "id": "1", "error": {"code": -32601, '
                 b'"message": "method not found: hermes.memory.search"}}')
