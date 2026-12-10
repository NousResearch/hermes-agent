"""Behaviour tests for the bundled ``external-approval`` plugin.

The plugin is loaded through real plugin discovery (temp ``HERMES_HOME``,
config-file enablement) and its ``external-http`` transport is driven through
the host's ``invoke_approval_transport`` validator against a scripted approval
service on 127.0.0.1. Every failure mode must fail closed: the host records a
transport failure and the decision is deny — never an approval.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import hermes_yaml as yaml
import pytest

import hermes_cli.config as hc
from hermes_cli.approval_transport import (
    ApprovalRequest,
    invoke_approval_transport,
)
from hermes_cli.plugins import PluginManager

# A slow-dribbling peer sends the first bytes of a body one at a time,
# each just inside a generous per-recv timeout. The tick event is never
# set; wait() only paces the simulated peer.
_DRIBBLE_BYTES = 20
_DRIBBLE_INTERVAL_SECONDS = 0.3
_dribble_tick = threading.Event()


class _ServiceState:
    def __init__(self):
        self.mode = "approve"
        self.posts = []
        self.authorizations = []
        self.get_counts = {}
        self.redirect_hits = 0


def _make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean
            pass

        def _send_json(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_empty(self, code):
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send_dribbled_json(self, code, payload):
            # Headers promise the full body at once; the first bytes then
            # arrive one at a time. A reader bounded only per recv() is
            # held for the whole dribble (~6s); a reader bounded by an
            # absolute deadline gives up at the deadline instead.
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                for byte in body[:_DRIBBLE_BYTES]:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    _dribble_tick.wait(_DRIBBLE_INTERVAL_SECONDS)
                self.wfile.write(body[_DRIBBLE_BYTES:])
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client gave up at its deadline and hung up

        def do_POST(self):
            if self.path == "/redirect-target":
                state.redirect_hits += 1
                state.authorizations.append(self.headers.get("Authorization"))
                self._send_empty(200)
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            state.authorizations.append(self.headers.get("Authorization"))
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            state.posts.append(body)
            mode = state.mode
            if mode == "immediate":
                self._send_json(200, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })
            elif mode == "decided_202":
                # 202 means "stored as pending": a decided body contradicts
                # the status line. The pair is the contract — the transport
                # must fail, not believe the body.
                self._send_json(202, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })
            elif mode == "pending_200":
                # 200 promises an immediate decision; a pending body breaks
                # the pair. (The fixture's GET would decide "once", so a
                # rejection here proves the create answer itself was refused
                # rather than the request silently dropping into polling.)
                self._send_json(200, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "pending",
                })
            elif mode == "unbound_202":
                # 202 with a pending body that is not bound to the request
                # (wrong digest): the binding check applies to the create
                # answer too, not only to poll answers.
                self._send_json(202, {
                    "request_id": body.get("request_id"),
                    "request_digest": "f" * 64,
                    "status": "pending",
                })
            elif mode == "expired_202":
                # 202 means pending; an expired body is a non-pending body
                # and breaks the pair the same way a decided body does.
                self._send_json(202, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "expired",
                })
            elif mode == "expired_200":
                # 200 promises a decision; an expired body is not one.
                # (The fixture's GET would decide "once", so a rejection
                # here proves the create answer itself was refused.)
                self._send_json(200, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "expired",
                })
            elif mode == "decided_201":
                # Only 200 and 202 are create answers in the protocol; a
                # decided body on any other status is not a decision.
                self._send_json(201, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })
            elif mode == "dribble_create":
                self._send_dribbled_json(200, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })
            elif mode == "empty_200":
                self._send_empty(200)
            elif mode == "empty_202":
                self._send_empty(202)
            elif mode == "redirect":
                self.send_response(302)
                self.send_header("Location", "/redirect-target")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send_json(202, {
                    "request_id": body.get("request_id"),
                    "request_digest": body.get("request_digest"),
                    "status": "pending",
                })

        def do_GET(self):
            if self.path == "/redirect-target":
                state.redirect_hits += 1
                state.authorizations.append(self.headers.get("Authorization"))
                self._send_empty(200)
                return
            request_id = self.path.rsplit("/", 1)[-1]
            count = state.get_counts.get(request_id, 0) + 1
            state.get_counts[request_id] = count
            posted = next(
                (p for p in state.posts if p.get("request_id") == request_id), {}
            )
            base = {
                "request_id": request_id,
                "request_digest": posted.get("request_digest"),
            }
            mode = state.mode
            if mode == "always_pending" or (
                mode == "pending_then_approve" and count < 3
            ):
                self._send_json(200, {**base, "status": "pending"})
            elif mode == "pending_unbound":
                # A pending response that does not echo the digest is not
                # bound to this request: the transport must refuse it.
                self._send_json(200, {"request_id": request_id, "status": "pending"})
            elif mode == "oversize":
                self._send_json(200, {
                    **base, "status": "decided", "choice": "once",
                    "decided_by": "test-authority", "pad": "x" * 70000,
                })
            elif mode == "expired":
                self._send_json(200, {**base, "status": "expired"})
            elif mode == "wrong_digest":
                self._send_json(200, {
                    **base, "status": "decided", "choice": "once",
                    "request_digest": "f" * 64, "decided_by": "test-authority",
                })
            elif mode == "wrong_id":
                self._send_json(200, {
                    **base, "status": "decided", "choice": "once",
                    "request_id": "not-the-request", "decided_by": "test-authority",
                })
            elif mode == "disallowed":
                self._send_json(200, {
                    **base, "status": "decided", "choice": "always",
                    "decided_by": "test-authority",
                })
            elif mode == "deny":
                self._send_json(200, {
                    **base, "status": "decided", "choice": "deny",
                    "decided_by": "test-authority",
                })
            elif mode == "dribble":
                self._send_dribbled_json(200, {
                    **base, "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })
            else:  # approve / pending_then_approve (count >= 3)
                self._send_json(200, {
                    **base, "status": "decided", "choice": "once",
                    "decided_by": "test-authority",
                })

    return Handler


@pytest.fixture
def service():
    state = _ServiceState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def plugin_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    yield home
    hc._LOAD_CONFIG_CACHE.clear()


def _write_config(home, settings=None, enabled=True):
    entries = {}
    if settings is not None:
        entries["external-approval"] = {"settings": settings}
    config = {
        "plugins": {
            "enabled": ["external-approval"] if enabled else [],
            "entries": entries,
        }
    }
    (home / "config.yaml").write_text(yaml.safe_dump(config))
    hc._LOAD_CONFIG_CACHE.clear()


def _load_transport(home, settings, enabled=True):
    _write_config(home, settings=settings, enabled=enabled)
    manager = PluginManager()
    manager.discover_and_load()
    return manager.get_approval_transport("external-http")


def _request(**overrides):
    kwargs = dict(
        command="rm -rf /tmp/hermes-external-approval-test",
        description="recursive delete",
        pattern_key="recursive delete",
        pattern_keys=("recursive delete",),
        session_key="session-a",
        surface="cli",
        allow_session=True,
        allow_permanent=True,
        timeout_seconds=5,
    )
    kwargs.update(overrides)
    return ApprovalRequest.create(**kwargs)


def _settings(endpoint):
    # The fixture service is a loopback authority: tokenless operation with
    # the explicit opt-in the transport requires for it.
    return {
        "endpoint": endpoint,
        "poll_interval_seconds": 0.05,
        "allow_unauthenticated": True,
    }


def _token_settings(endpoint):
    return {
        "endpoint": endpoint,
        "poll_interval_seconds": 0.05,
        "token_env": "EXTERNAL_APPROVAL_TOKEN",
    }


def test_transport_registers_through_real_discovery(service, plugin_home):
    _state, endpoint = service
    registered = _load_transport(plugin_home, _settings(endpoint))
    assert registered is not None
    assert registered.name == "external-http"


def test_plugin_not_enabled_registers_nothing(service, plugin_home):
    _state, endpoint = service
    registered = _load_transport(plugin_home, _settings(endpoint), enabled=False)
    assert registered is None


def test_service_approve_approves_and_binds_identity(service, plugin_home, monkeypatch):
    state, endpoint = service
    monkeypatch.setenv("EXTERNAL_APPROVAL_TOKEN", "test-token")
    registered = _load_transport(plugin_home, _token_settings(endpoint))
    request = _request()
    result = invoke_approval_transport(registered.present, request, timeout_seconds=5)

    assert result.choice == "once"
    assert result.failure is None
    assert len(state.posts) == 1
    posted = state.posts[0]
    assert posted["schema_version"] == 1
    assert posted["request_id"] == request.request_id
    assert posted["request_digest"] == request.digest
    assert posted["command"] == request.command
    assert posted["pattern_keys"] == ["recursive delete"]
    assert posted["allowed_choices"] == list(request.allowed_choices)
    assert state.authorizations == ["Bearer test-token"]


def test_service_deny_denies(service, plugin_home):
    state, endpoint = service
    state.mode = "deny"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is None


def test_pending_then_approve_within_window(service, plugin_home):
    state, endpoint = service
    state.mode = "pending_then_approve"
    registered = _load_transport(plugin_home, _settings(endpoint))
    request = _request()
    result = invoke_approval_transport(registered.present, request, timeout_seconds=5)
    assert result.choice == "once"
    assert result.failure is None
    assert state.get_counts[request.request_id] >= 3


def test_unreachable_endpoint_fails_closed(plugin_home):
    # Port 1 on loopback is closed; the transport must raise, and the host
    # validator must turn that into a deny with a recorded failure.
    registered = _load_transport(plugin_home, _settings("http://127.0.0.1:1"))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"


def test_wrong_digest_decision_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "wrong_digest"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None


def test_wrong_request_id_decision_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "wrong_id"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None


def test_choice_outside_allowed_set_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "disallowed"
    registered = _load_transport(plugin_home, _settings(endpoint))
    # One-shot request: "always" is not among the offered choices.
    request = _request(allow_session=False, allow_permanent=False)
    assert "always" not in request.allowed_choices
    result = invoke_approval_transport(registered.present, request, timeout_seconds=5)
    assert result.choice == "deny"
    assert result.failure is not None


def test_expired_request_fails_closed(service, plugin_home):
    state, endpoint = service
    state.mode = "expired"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None


def test_deadline_without_decision_fails_closed(service, plugin_home):
    state, endpoint = service
    state.mode = "always_pending"
    registered = _load_transport(plugin_home, _settings(endpoint))
    request = _request(timeout_seconds=2)
    started = time.monotonic()
    result = invoke_approval_transport(registered.present, request, timeout_seconds=2)
    elapsed = time.monotonic() - started
    assert result.choice == "deny"
    assert result.failure is not None
    assert elapsed < 10  # the plugin gives up at its own deadline, not the host's cap


def test_missing_endpoint_fails_closed(plugin_home):
    registered = _load_transport(plugin_home, {})
    assert registered is not None  # registration itself is inert without config
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"


def test_immediate_decision_on_create_needs_no_poll(service, plugin_home):
    state, endpoint = service
    state.mode = "immediate"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "once"
    assert result.failure is None
    assert state.get_counts == {}


def test_empty_202_body_means_pending_then_poll_decides(service, plugin_home):
    state, endpoint = service
    state.mode = "empty_202"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "once"
    assert result.failure is None
    assert state.get_counts  # the decision came from polling


def test_decided_body_on_202_is_rejected(service, plugin_home):
    # The create contract pairs status and body: 202 = stored as pending.
    # A decided body on a 202 is a protocol violation — the transport fails
    # instead of acting on a decision the status line says does not exist,
    # and it does not fall through to polling either.
    state, endpoint = service
    state.mode = "decided_202"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_pending_body_on_200_is_rejected(service, plugin_home):
    # 200 = an immediate decision. A pending body on a 200 breaks the pair;
    # the transport must fail at the create answer rather than silently
    # dropping into the poll loop (where this fixture would approve).
    state, endpoint = service
    state.mode = "pending_200"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_empty_body_on_200_is_rejected(service, plugin_home):
    # 200 with no body at all: the promised decision is absent, which is
    # the same pair violation as a pending body.
    state, endpoint = service
    state.mode = "empty_200"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_unbound_body_on_202_is_rejected(service, plugin_home):
    # A 202's body, when present, must still be bound to the request: an
    # unbound "pending" could park the gate on a request the service
    # never stored.
    state, endpoint = service
    state.mode = "unbound_202"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_expired_body_on_202_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "expired_202"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_expired_body_on_200_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "expired_200"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_decision_on_201_is_rejected(service, plugin_home):
    # The protocol's create answers are 200 and 202 only; a decided body
    # on a 201 is an unexpected status, not a decision.
    state, endpoint = service
    state.mode = "decided_201"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure is not None
    assert state.get_counts == {}


def test_redirect_is_refused_and_token_never_forwarded(service, plugin_home, monkeypatch):
    state, endpoint = service
    state.mode = "redirect"
    monkeypatch.setenv("EXTERNAL_APPROVAL_TOKEN", "test-token")
    registered = _load_transport(plugin_home, _token_settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"
    assert state.redirect_hits == 0  # the redirect target was never contacted


def test_unbound_pending_response_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "pending_unbound"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"


def test_oversize_response_is_rejected(service, plugin_home):
    state, endpoint = service
    state.mode = "oversize"
    registered = _load_transport(plugin_home, _settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"


def test_unscoped_configured_token_fails_explicitly(service, plugin_home):
    """token_env is configured but no secret scope is bound (the multiplexed
    gateway's worker context): the transport must fail, not fall back to an
    unauthenticated call."""
    from agent.secret_scope import set_multiplex_active

    state, endpoint = service
    registered = _load_transport(plugin_home, _token_settings(endpoint))
    set_multiplex_active(True)
    try:
        result = invoke_approval_transport(
            registered.present, _request(), timeout_seconds=5
        )
    finally:
        set_multiplex_active(False)
    assert result.choice == "deny"
    assert result.failure == "error"
    assert state.posts == []  # the service was never called


def test_configured_token_missing_fails_before_any_call(service, plugin_home, monkeypatch):
    state, endpoint = service
    monkeypatch.delenv("EXTERNAL_APPROVAL_TOKEN", raising=False)
    registered = _load_transport(plugin_home, _token_settings(endpoint))
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"
    assert state.posts == []


def test_tokenless_requires_explicit_opt_in(service, plugin_home):
    state, endpoint = service
    settings = {"endpoint": endpoint, "poll_interval_seconds": 0.05}
    registered = _load_transport(plugin_home, settings)
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"
    assert state.posts == []


def test_tokenless_non_loopback_endpoint_is_refused(plugin_home):
    settings = {
        "endpoint": "https://203.0.113.10",
        "poll_interval_seconds": 0.05,
        "allow_unauthenticated": True,
    }
    registered = _load_transport(plugin_home, settings)
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "deny"
    assert result.failure == "error"


def test_dribbling_create_response_fails_closed_at_deadline(service, plugin_home):
    # The create answer's body arrives one byte at a time, each byte just
    # inside the per-recv socket timeout. A read bounded only per recv()
    # would be held for the whole dribble (~6s) and then act on a decision
    # that completed long past the plugin's deadline; the transport must
    # instead fail closed at its own deadline. The host cap is set far
    # beyond the dribble so the result shows the plugin's own behaviour,
    # not the host discarding a late answer.
    state, endpoint = service
    state.mode = "dribble_create"
    registered = _load_transport(plugin_home, _settings(endpoint))
    request = _request(timeout_seconds=2)
    started = time.monotonic()
    result = invoke_approval_transport(
        registered.present, request, timeout_seconds=30
    )
    elapsed = time.monotonic() - started
    assert result.choice == "deny"
    assert result.failure is not None
    assert elapsed < 8  # gave up at the plugin deadline, not after the dribble


def test_dribbling_poll_response_fails_closed_and_recovers(service, plugin_home):
    # Same dribble on the poll answer. Failing closed is only half the
    # contract: the read must also END at the deadline so the transport
    # worker slot is released — a subsequent ordinary request still gets
    # served instead of the pool leaking one slot per dribbling service.
    state, endpoint = service
    state.mode = "dribble"
    registered = _load_transport(plugin_home, _settings(endpoint))
    request = _request(timeout_seconds=2)
    started = time.monotonic()
    result = invoke_approval_transport(
        registered.present, request, timeout_seconds=30
    )
    elapsed = time.monotonic() - started
    assert result.choice == "deny"
    assert result.failure is not None
    assert elapsed < 8

    state.mode = "approve"
    result = invoke_approval_transport(
        registered.present, _request(), timeout_seconds=5
    )
    assert result.choice == "once"
    assert result.failure is None
