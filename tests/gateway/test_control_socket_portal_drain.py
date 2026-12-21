"""Contract tests for portal status fields and private drain verbs on the control socket."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.control_socket import (
    CONTROL_PROTOCOL_VERSION,
    GatewayControlServer,
    _read_peer_access,
    build_status_payload,
    query_gateway_control,
    query_gateway_control_checked,
    resolve_client_socket_path,
)
from gateway.drain_control import (
    _parse_drain_principal,
    drain_notification_suppressed,
    drain_request_path,
    drain_requested,
    read_drain_request,
)
from gateway.runtime_bootstrap import TicketStore
from gateway.status import _get_runtime_status_path
from gateway.status_report.public import merge_profile_gateway_platforms
from hermes_cli import isolated_scope, web_server_gateway
from hermes_cli.dashboard_auth.registry import clear_providers, register_global_provider
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

_PORTAL_KEYS = frozenset({
    "gateway_exit_reason",
    "gateway_busy",
    "gateway_drainable",
    "restart_drain_timeout",
    "profiles",
    "peer_access",
    "gateway_platforms",
})


@pytest.fixture(autouse=True)
def _reset_shared_caches(monkeypatch):
    def _clear_topology() -> None:
        web_server_gateway._TOPOLOGY_CACHE.update(ts=0.0, data=None, fn=None)

    _clear_topology()
    clear_providers()
    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", None)
    yield
    _clear_topology()
    clear_providers()


@pytest.fixture()
def home(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / ".hermes"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root.resolve()


def _write_state(home: Path, payload: dict) -> None:
    path = _get_runtime_status_path()
    assert path.parent.resolve() == home
    path.write_text(json.dumps(payload), encoding="utf-8")


def _send_line(server: GatewayControlServer, request: dict, peer: str | None = None) -> dict:
    raw = json.dumps(request).encode("utf-8")
    return json.loads(server.handle_request_line(raw, peer).decode("utf-8"))


def _create_profile(home: Path, name: str, *, parked: bool = False, standalone: bool = False) -> Path:
    pdir = home / "profiles" / name
    pdir.mkdir(parents=True, mode=0o700)
    cfg = "model: {default: test-model}\n"
    if standalone:
        cfg += "gateway:\n  standalone: true\n"
    (pdir / "config.yaml").write_text(cfg, encoding="utf-8")
    if parked:
        (pdir / "gateway.parked").write_text("parked\n", encoding="utf-8")
    return pdir


def _boot_runner(home: Path):
    home_str = str(home)
    descriptor = {
        "instance_id": "inst-1",
        "runtime_protocol": 1,
        "authority_epoch": 1,
        "state": "ready",
        "api_origin": "http://127.0.0.1:9119",
        "served_profiles": [{"home": home_str, "profile_id": home_str}],
        "capabilities": ["session-authority-v1"],
    }
    return SimpleNamespace(
        session_runtime_descriptor=descriptor,
        _draining=False,
        session_ticket_store=TicketStore("inst-1", frozenset({home_str})),
        config=SimpleNamespace(multiplex_profiles=False),
    )


def _unix_roundtrip(home: Path, request: dict) -> dict:
    sock_path = resolve_client_socket_path(home)
    assert sock_path is not None
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5.0)
        conn.connect(str(sock_path))
        conn.sendall(json.dumps(request).encode("utf-8") + b"\n")
        chunks: list[bytes] = []
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
    return json.loads(b"".join(chunks).decode("utf-8"))


# ---------------------------------------------------------------------------
# status verb: backward compatibility & param validation
# ---------------------------------------------------------------------------


def test_status_without_portal_keeps_exact_legacy_keys(home: Path):
    _write_state(home, {
        "gateway_state": "running",
        "exit_reason": "raw prose should stay untouched",
        "active_agents": 1,
        "updated_at": 1700000000.0,
        "platforms": {"telegram": {"state": "connected", "writer_pid": os.getpid()}},
    })
    expected_keys = {
        "gateway_state", "exit_reason", "active_agents", "updated_at", "platforms",
        "protocol", "answered_at", "answering_pid",
    }
    for params in (None, {}, {"portal": False}):
        payload = build_status_payload() if params is None else build_status_payload(params)
        assert set(payload) == expected_keys
        assert not (_PORTAL_KEYS & set(payload))
        assert payload["updated_at"] == 1700000000.0

    server = GatewayControlServer(home)
    for req in (
        {"protocol": 1, "id": 1, "verb": "status"},
        {"protocol": 1, "id": 2, "verb": "status", "params": {}},
        {"protocol": 1, "id": 3, "verb": "status", "params": {"portal": False}},
    ):
        reply = _send_line(server, req)
        assert reply["ok"] is True
        assert set(reply["result"]) == expected_keys


@pytest.mark.parametrize("bad_portal", ["true", "false", 1, 0, None, [], {}])
def test_status_rejects_non_bool_portal_param(home: Path, bad_portal):
    server = GatewayControlServer(home)
    reply = _send_line(server, {"protocol": 1, "id": 9, "verb": "status", "params": {"portal": bad_portal}})
    assert reply["ok"] is False
    assert reply["protocol"] == CONTROL_PROTOCOL_VERSION
    assert reply["id"] == 9
    assert "ValueError: portal must be a boolean" in reply["error"]


# ---------------------------------------------------------------------------
# status verb: portal=True fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "agents", "want_busy", "want_drainable"),
    [
        ("running", 2, True, True),
        ("running", 0, False, True),
        ("degraded", 0, False, True),
        ("draining", 2, False, False),
        ("starting", 1, False, False),
        ("stopped", 1, False, False),
        ("startup_failed", 0, False, False),
    ],
)
def test_status_portal_busy_and_drainable_matrix(home: Path, monkeypatch, state, agents, want_busy, want_drainable):
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)
    _write_state(home, {"gateway_state": state, "active_agents": agents, "platforms": {}})
    result = build_status_payload({"portal": True})
    assert result["gateway_busy"] is want_busy
    assert result["gateway_drainable"] is want_drainable


def test_status_portal_exit_reason_projection(home: Path, monkeypatch):
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)

    _write_state(home, {"gateway_state": "stopped", "exit_reason": "telegram_polling_conflict"})
    assert build_status_payload({"portal": True})["gateway_exit_reason"] is None

    _write_state(home, {"gateway_state": "degraded", "exit_reason": "loop_liveness_watchdog"})
    assert build_status_payload({"portal": True})["gateway_exit_reason"] == "loop_liveness_watchdog"

    secret_prose = "Fatal crash with token=super-secret-value"
    _write_state(home, {"gateway_state": "degraded", "exit_reason": secret_prose})
    reason = build_status_payload({"portal": True})["gateway_exit_reason"]
    assert reason != secret_prose
    assert "super-secret-value" not in str(reason)


def test_status_portal_platforms_profiles_timeout_and_peer_access(home: Path, monkeypatch):
    _create_profile(home, "alpha")
    _create_profile(home, "beta", parked=True)
    _create_profile(home, "gamma", standalone=True)
    monkeypatch.setenv("HERMES_RESTART_DRAIN_TIMEOUT", "45")
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", lambda: {"telegram"})
    monkeypatch.setattr(
        web_server_gateway,
        "_collect_profile_gateway_topology",
        lambda: {
            "profiles": ["default", "alpha", "beta", "gamma"],
            "gateway_mode": "multiple",
            "gateways": [],
            "profile_platforms": {
                "gamma": {
                    "discord": {
                        "state": "connected",
                        "writer_pid": 999,
                        "writer_start_time": 123.0,
                        "error_message": "internal detail",
                    }
                }
            },
        },
    )
    _write_state(home, {
        "gateway_state": "running",
        "active_agents": 1,
        "updated_at": 1700000000.0,
        "code_version": "1.2.3",
        "platforms": {
            "telegram": {
                "state": "connected",
                "error_code": "telegram_polling_conflict",
                "error_message": "leaked url https://internal.invalid/secret",
                "needs_attention": True,
                "updated_at": "2026-12-19T00:00:00Z",
                "writer_pid": os.getpid(),
                "writer_start_time": 10.0,
                "metrics": {"sent": 5},
                "ingress_url": "http://127.0.0.1:8000",
            },
            "unconfigured": {"state": "connected"},
            "alpha:slack": {"state": "retrying", "retrying_since": "2026-12-19T01:00:00Z"},
            "bad key!": {"state": "connected"},
            "../evil:slack": {"state": "connected"},
            "alpha:odd": {"state": "bogus_state"},
        },
    })

    result = build_status_payload({"portal": True})
    assert _PORTAL_KEYS <= set(result)
    assert result["restart_drain_timeout"] == 45.0
    assert result["profiles"] == ["default", "alpha", "beta", "gamma"]
    assert result["peer_access"] == 0
    assert result["updated_at"] == "2023-11-14T22:13:20+00:00"
    assert result["active_agents"] == 1
    assert result["gateway_platforms"] == {
        "telegram": {
            "state": "connected",
            "error_code": "telegram_polling_conflict",
            "needs_attention": True,
            "updated_at": "2026-12-19T00:00:00+00:00",
        },
        "alpha:slack": {
            "state": "retrying",
            "retrying_since": "2026-12-19T01:00:00+00:00",
        },
        "alpha:odd": {"state": "unknown"},
        "gamma:discord": {"state": "connected"},
    }

    class _PeerProvider(StubAuthProvider):
        name = "peer-stub"
        supports_peer_pass = True

    register_global_provider(_PeerProvider())
    assert build_status_payload({"portal": True})["peer_access"] == 1

    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", "alpha")
    assert build_status_payload({"portal": True})["profiles"] == ["alpha"]


def test_status_portal_handles_missing_runtime_file_cleanly(home: Path, monkeypatch):
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)
    result = build_status_payload({"portal": True})
    assert result["gateway_busy"] is False
    assert result["gateway_drainable"] is False
    assert result["gateway_exit_reason"] is None
    assert result["gateway_platforms"] == {}
    assert result["active_agents"] == 0
    assert result["updated_at"] is None
    assert result["profiles"] == ["default"]


# ---------------------------------------------------------------------------
# drain-request and drain-cancel verbs
# ---------------------------------------------------------------------------


def test_bare_control_server_keeps_supported_verbs_without_drain(home: Path):
    server = GatewayControlServer(home)
    reply = _send_line(server, {"protocol": 1, "id": 1, "verb": "drain-request", "params": {"principal": "portal"}})
    assert reply == {
        "ok": False,
        "error": "unknown verb: 'drain-request'",
        "protocol": 1,
        "supported_verbs": ["identify", "status"],
        "id": 1,
    }


def test_shared_drain_helpers_match_http_shape_and_idempotency(home: Path):
    from gateway.drain_control import cancel_drain, request_drain

    started = request_drain(principal="portal", suppress_notification=True, home=home)
    assert set(started) == {"ok", "action", "requested_at", "draining", "suppress_notification"}
    assert started["ok"] is True
    assert started["action"] == "drain"
    assert started["draining"] is True
    assert started["suppress_notification"] is True
    assert drain_requested(home=home) is True
    assert drain_notification_suppressed(home=home) is True

    first_cancel = cancel_drain(home=home)
    assert first_cancel == {"ok": True, "action": "cancel", "was_draining": True}
    second_cancel = cancel_drain(home=home)
    assert second_cancel == {"ok": True, "action": "cancel", "was_draining": False}
    assert drain_requested(home=home) is False


@pytest.mark.platforms("posix")
def test_bootstrap_drain_verbs_auth_validation_and_roundtrip(home: Path, monkeypatch):
    from gateway.run_bootstrap import _start_gateway_start_control_socket

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)
    _write_state(home, {"gateway_state": "running", "active_agents": 1, "platforms": {}})

    async def scenario():
        server = await _start_gateway_start_control_socket(_boot_runner(home))
        assert server is not None
        try:
            # Private verbs stay out of supported_verbs on unknown-verb replies.
            unknown = _send_line(server, {"protocol": 1, "id": 1, "verb": "no-such-verb"})
            assert "drain-request" not in unknown["supported_verbs"]
            assert "drain-cancel" not in unknown["supported_verbs"]

            # Reject unauthenticated peer, wrong protocol, extra top-level keys, missing/non-dict params.
            for bad_req, peer in (
                ({"protocol": 1, "id": 2, "verb": "drain-request", "params": {"principal": "portal"}}, None),
                ({"protocol": 2, "id": 3, "verb": "drain-request", "params": {"principal": "portal"}}, "uid:1"),
                ({"protocol": 1, "id": 4, "verb": "drain-request", "params": {}, "extra": 1}, "uid:1"),
                ({"protocol": 1, "id": 5, "verb": "drain-request"}, "uid:1"),
                ({"protocol": 1, "id": 6, "verb": "drain-cancel", "params": []}, "uid:1"),
            ):
                refused = _send_line(server, bad_req, peer)
                assert refused["ok"] is False
                assert refused["error"] == "PermissionError: authenticated private request required"

            # Reject invalid drain params.
            for verb, bad_params in (
                ("drain-request", {"principal": ""}),
                ("drain-request", {"principal": "   "}),
                ("drain-request", {"principal": 123}),
                ("drain-request", {"principal": None}),
                ("drain-request", {"principal": "portal\nforged"}),
                ("drain-request", {"principal": "x" * 129}),
                ("drain-request", {"suppress_notification": "true"}),
                ("drain-request", {"suppress_notification": 1}),
                ("drain-request", {"reason": "deploy"}),
                ("drain-request", {"timeout": -5}),
                ("drain-request", {"home": "/tmp/elsewhere"}),
                ("drain-cancel", {"principal": ""}),
                ("drain-cancel", {"suppress_notification": True}),
            ):
                refused = _send_line(server, {"protocol": 1, "id": 7, "verb": verb, "params": bad_params}, "uid:1")
                assert refused["ok"] is False
                assert refused["error"].startswith("ValueError:")
                assert not drain_request_path(home).exists()

            # Real POSIX socket round-trip: status, drain-request (default & explicit), idempotent cancel.
            loop = asyncio.get_running_loop()
            status_plain = await loop.run_in_executor(
                None, _unix_roundtrip, home, {"protocol": 1, "id": 10, "verb": "status", "params": {"portal": False}},
            )
            status_portal = await loop.run_in_executor(
                None, _unix_roundtrip, home, {"protocol": 1, "id": 11, "verb": "status", "params": {"portal": True}},
            )
            assert status_plain["ok"] is True and not (_PORTAL_KEYS & set(status_plain["result"]))
            assert status_portal["ok"] is True and status_portal["result"]["gateway_busy"] is True

            req_default = await loop.run_in_executor(
                None, _unix_roundtrip, home, {"protocol": 1, "id": 12, "verb": "drain-request", "params": {}},
            )
            assert req_default["ok"] is True
            assert req_default["result"]["draining"] is True
            assert req_default["result"]["suppress_notification"] is False
            assert (read_drain_request(home=home) or {})["principal"] == f"uid:{os.getuid()}"  # windows-footgun: ok -- posix-marked test

            req_portal = await loop.run_in_executor(
                None,
                _unix_roundtrip,
                home,
                {
                    "protocol": 1,
                    "id": 13,
                    "verb": "drain-request",
                    "params": {"principal": "portal", "suppress_notification": True},
                },
            )
            assert req_portal["ok"] is True
            assert req_portal["result"]["action"] == "drain"
            assert req_portal["result"]["suppress_notification"] is True
            body = read_drain_request(home=home)
            assert body is not None
            assert body["principal"] == "portal"
            assert body["suppress_notification"] is True

            cancel_one = await loop.run_in_executor(
                None,
                _unix_roundtrip,
                home,
                {"protocol": 1, "id": 14, "verb": "drain-cancel", "params": {"principal": "portal"}},
            )
            cancel_two = await loop.run_in_executor(
                None,
                _unix_roundtrip,
                home,
                {"protocol": 1, "id": 15, "verb": "drain-cancel", "params": {"principal": "portal"}},
            )
            assert cancel_one["ok"] is True
            assert cancel_one["result"] == {"ok": True, "action": "cancel", "was_draining": True}
            assert cancel_two["ok"] is True
            assert cancel_two["result"] == {"ok": True, "action": "cancel", "was_draining": False}
            assert not drain_request_path(home).exists()
        finally:
            await server.stop()

    asyncio.run(scenario())


@pytest.mark.platforms("posix")
def test_bundled_client_preserves_empty_params_and_omits_none(home: Path, monkeypatch):
    from gateway.run_bootstrap import _start_gateway_start_control_socket

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)
    _write_state(home, {"gateway_state": "running", "active_agents": 0, "platforms": {}})

    async def scenario():
        server = await _start_gateway_start_control_socket(_boot_runner(home))
        assert server is not None
        seen_wire: list[dict] = []
        orig_handle = server.handle_request_line

        def _capture(raw: bytes, peer_subject: str | None = None) -> bytes:
            seen_wire.append(json.loads(raw.decode("utf-8")))
            return orig_handle(raw, peer_subject)

        monkeypatch.setattr(server, "handle_request_line", _capture)
        loop = asyncio.get_running_loop()
        try:
            status_plain = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "status", params=None, timeout=5.0),
            )
            assert isinstance(status_plain, dict)
            assert "params" not in seen_wire[-1]

            status_checked, reached = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "status", timeout=5.0),
            )
            assert reached is True and isinstance(status_checked, dict)
            assert "params" not in seen_wire[-1]

            started = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "drain-request", params={}, timeout=5.0),
            )
            assert seen_wire[-1]["params"] == {}
            assert started is not None and started["ok"] is True and started["draining"] is True
            assert drain_request_path(home).exists()

            cancelled, reached = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "drain-cancel", params={}, timeout=5.0),
            )
            assert reached is True
            assert seen_wire[-1]["params"] == {}
            assert cancelled == {"ok": True, "action": "cancel", "was_draining": True}
            assert not drain_request_path(home).exists()

            started_checked, reached = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "drain-request", params={}, timeout=5.0),
            )
            assert reached is True and started_checked is not None and started_checked["draining"] is True
            assert drain_request_path(home).exists()

            cancelled_plain = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "drain-cancel", params={}, timeout=5.0),
            )
            assert cancelled_plain == {"ok": True, "action": "cancel", "was_draining": True}
            assert not drain_request_path(home).exists()
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_status_portal_projects_stopped_and_startup_failed_platforms(home: Path, monkeypatch):
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", lambda: {"telegram", "discord"})

    _write_state(home, {
        "gateway_state": "stopped",
        "platforms": {
            "telegram": {"state": "connected"},
            "discord": {"state": "fatal", "error_code": "auth_failed"},
        },
    })
    assert build_status_payload({"portal": True})["gateway_platforms"] == {}

    _write_state(home, {
        "gateway_state": "startup_failed",
        "platforms": {
            "telegram": {"state": "connected"},
            "discord": {"state": "fatal", "error_code": "auth_failed"},
        },
    })
    assert build_status_payload({"portal": True})["gateway_platforms"] == {
        "discord": {"state": "fatal", "error_code": "auth_failed"},
    }


def test_merge_profile_platforms_falls_back_to_default_on_oserror(home: Path, monkeypatch):
    from starlette.testclient import TestClient

    import hermes_cli.web_server as ws
    from hermes_cli import profiles as profiles_mod

    def _boom() -> str:
        raise OSError("broken symlink")

    monkeypatch.setattr(profiles_mod, "get_active_profile_name", _boom)
    profile_platforms = {
        "default": {"slack": {"state": "connected"}},
        "alpha": {"discord": {"state": "fatal", "error_code": "auth_failed"}},
    }

    merged = merge_profile_gateway_platforms({"telegram": {"state": "connected"}}, profile_platforms)
    assert merged == {
        "telegram": {"state": "connected"},
        "alpha:discord": {"state": "fatal", "error_code": "auth_failed"},
    }

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", lambda: {"telegram"})
    monkeypatch.setattr(
        web_server_gateway,
        "_collect_profile_gateway_topology",
        lambda: {
            "profiles": ["default", "alpha"],
            "gateway_mode": "multiple",
            "gateways": [],
            "profile_platforms": profile_platforms,
        },
    )
    _write_state(home, {"gateway_state": "running", "platforms": {"telegram": {"state": "connected"}}})

    portal = build_status_payload({"portal": True})
    assert portal["gateway_platforms"] == {
        "telegram": {"state": "connected"},
        "alpha:discord": {"state": "fatal", "error_code": "auth_failed"},
    }

    web_server_gateway._TOPOLOGY_CACHE.update(ts=0.0, data=None, fn=None)
    monkeypatch.setattr(ws, "_GATEWAY_HEALTH_URL", None)
    resp = TestClient(ws.app).get("/api/status")
    assert resp.status_code == 200
    http_platforms = resp.json()["gateway_platforms"]
    assert "default:slack" not in http_platforms
    assert http_platforms["alpha:discord"]["state"] == "fatal"


def test_status_portal_peer_access_degrades_to_zero_on_errors(home: Path, monkeypatch):
    from hermes_cli.dashboard_auth import peer_pass

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", set)
    _write_state(home, {"gateway_state": "running", "platforms": {}})

    monkeypatch.setattr(peer_pass, "peer_access_contract", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert _read_peer_access() == 0
    assert build_status_payload({"portal": True})["peer_access"] == 0

    monkeypatch.setitem(sys.modules, "hermes_cli.dashboard_auth.peer_pass", None)
    assert _read_peer_access() == 0
    assert build_status_payload({"portal": True})["peer_access"] == 0


@pytest.mark.parametrize("bad", ["portal\u0085forged", "portal\u202eforged"])
def test_parse_drain_principal_rejects_unicode_nonprintable(bad: str):
    with pytest.raises(ValueError, match="printable"):
        _parse_drain_principal({"principal": bad}, "fallback")


def test_parse_drain_principal_trims_printable_spaces():
    assert _parse_drain_principal({"principal": "  ops-bot  "}, "fallback") == "ops-bot"
    assert _parse_drain_principal({"principal": "ops bot"}, "fallback") == "ops bot"


def test_http_gateway_drain_route_delegates_drain_and_cancel(home: Path):
    from hermes_cli.web_routers.actions import gateway_drain

    async def _call(body: dict, principal: str | None = "token-ops") -> dict:
        async def _json() -> dict:
            return body

        tok = SimpleNamespace(principal=principal) if principal is not None else None
        req = SimpleNamespace(json=_json, state=SimpleNamespace(token_principal=tok))
        return await gateway_drain(req)  # type: ignore[arg-type]

    started = asyncio.run(_call({"action": "drain", "suppress_notification": True}))
    assert started["ok"] is True
    assert started["action"] == "drain"
    assert started["draining"] is True
    assert started["suppress_notification"] is True
    assert drain_request_path(home).exists()
    body = read_drain_request(home=home)
    assert body is not None
    assert body["principal"] == "token-ops"
    assert body["suppress_notification"] is True

    cancelled = asyncio.run(_call({"action": "cancel"}))
    assert cancelled == {"ok": True, "action": "cancel", "was_draining": True}
    assert not drain_request_path(home).exists()

    cancelled_again = asyncio.run(_call({"action": "cancel"}))
    assert cancelled_again == {"ok": True, "action": "cancel", "was_draining": False}
