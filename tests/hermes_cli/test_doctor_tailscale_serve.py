"""Tests for ``hermes doctor``'s Tailscale Serve / remote-access rows."""

from types import SimpleNamespace

from hermes_cli import doctor_remote_access as remote

NODE = "box.tail123.ts.net"


def _routes(**by_key: str):
    """``serve status --json`` with one root handler per ``host:port`` -> proxy target."""
    web = {
        key.replace("__", ":"): {"Handlers": {"/": {"Proxy": proxy}}}
        for key, proxy in by_key.items()
    }
    return remote.serve_routes({"TCP": {"443": {"HTTPS": True}}, "Web": web})


def _settings(enabled=True, port=9120, public_url=""):
    return SimpleNamespace(enabled=enabled, port=port, public_url=public_url)


def test_serve_routes_parses_tailscale_status_json():
    status = {
        "TCP": {"443": {"HTTPS": True}},
        "Web": {f"{NODE}:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:9120"}}}},
    }
    assert remote.serve_routes(status) == [remote.ServeRoute(NODE, 443, "127.0.0.1", 9120)]
    assert remote.serve_routes({"Web": {f"{NODE}:18642": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8642"}}}}}) == [
        remote.ServeRoute(NODE, 18642, "127.0.0.1", 8642)
    ]
    assert remote.serve_routes({}) == []
    assert remote.serve_routes(None) == []


def test_webapp_route_drift_warns_with_reset_fix():
    """The mobile-app failure we hit: 443 answers, but from another local service (on port 8091)."""
    routes = _routes(**{f"{NODE}__443": "http://127.0.0.1:8091"})
    rows = remote.evaluate_webapp_routes(_settings(), NODE, routes)

    assert [row.kind for row in rows] == ["warn", "info", "info"]
    assert f"Tailscale Serve sends https://{NODE} to 127.0.0.1:8091, not the Hermes Webapp (http://127.0.0.1:9120)" in rows[0].text
    assert "tailscale serve reset" in rows[0].issue and "http://127.0.0.1:9120" in rows[0].issue


def test_webapp_route_ok_when_port_443_reaches_webapp():
    routes = _routes(**{f"{NODE}__443": "http://127.0.0.1:9120"})
    rows = remote.evaluate_webapp_routes(_settings(), NODE, routes)

    assert len(rows) == 1 and rows[0].kind == "ok"
    assert f"routes https://{NODE} to the Hermes Webapp (http://127.0.0.1:9120)" in rows[0].text
    assert rows[0].issue == ""


def test_webapp_non_tailnet_public_url_is_silent():
    """A Cloudflare Tunnel / reverse-proxy public URL is not served by Tailscale Serve; an
    unrelated Serve 443 route on this node must never produce a warning or a reset suggestion."""
    routes = _routes(**{f"{NODE}__443": "http://127.0.0.1:8091"})
    settings = _settings(public_url="https://hermes.example.com")
    assert remote.evaluate_webapp_routes(settings, NODE, routes) == []
    assert remote.evaluate_webapp_routes(settings, NODE, []) == []


def test_webapp_public_url_without_serve_route_warns():
    rows = remote.evaluate_webapp_routes(_settings(public_url=f"https://{NODE}"), NODE, [])

    assert rows[0].kind == "warn" and "no route" in rows[0].text
    assert "tailscale serve --bg http://127.0.0.1:9120" in rows[0].issue


def test_webapp_public_url_on_custom_port_uses_https_flag():
    routes = _routes(**{f"{NODE}__8443": "http://127.0.0.1:9120"})
    rows = remote.evaluate_webapp_routes(_settings(public_url=f"https://{NODE}:8443"), NODE, routes)
    assert len(rows) == 1 and rows[0].kind == "ok"

    missing = remote.evaluate_webapp_routes(_settings(public_url=f"https://{NODE}:8443"), NODE, [])
    assert "tailscale serve --bg --yes --https=8443 http://127.0.0.1:9120" in missing[0].issue


def test_webapp_silent_when_webapp_is_off():
    routes = _routes(**{f"{NODE}__443": "http://127.0.0.1:8091"})
    assert remote.evaluate_webapp_routes(_settings(enabled=False), NODE, routes) == []


def test_webapp_silent_when_tailscale_serves_no_route_for_this_node():
    routes = _routes(**{"other.tail123.ts.net__443": "http://127.0.0.1:9120"})
    assert remote.evaluate_webapp_routes(_settings(), NODE, routes) == []
    assert remote.evaluate_webapp_routes(_settings(), None, routes) == []


def test_room_link_route_ok_reaches_api_server():
    rows = remote.evaluate_room_link_routes(f"https://{NODE}:18642", NODE, _routes(**{f"{NODE}__18642": "http://127.0.0.1:8642"}), 8642)
    assert len(rows) == 1 and rows[0].kind == "ok"
    assert "to the API server (http://127.0.0.1:8642)" in rows[0].text


def test_room_link_route_missing_or_mismatched_warns():
    url = f"https://{NODE}:18642"
    missing = remote.evaluate_room_link_routes(url, NODE, [], 8642)
    assert missing[0].kind == "warn" and "no Tailscale Serve route on port 18642" in missing[0].text
    assert "tailscale serve --bg --yes --https=18642 http://127.0.0.1:8642" in missing[0].issue

    wrong = remote.evaluate_room_link_routes(url, NODE, _routes(**{f"{NODE}__18642": "http://127.0.0.1:8091"}), 8642)
    assert wrong[0].kind == "warn" and "reaches 127.0.0.1:8091, not the API server" in wrong[0].text
    assert "tailscale serve reset" in wrong[0].issue


def test_room_link_ignores_non_tailnet_urls_and_other_hosts():
    routes = _routes(**{f"{NODE}__443": "http://127.0.0.1:8642"})
    assert remote.evaluate_room_link_routes(None, NODE, routes, 8642) == []
    assert remote.evaluate_room_link_routes("https://hermes.example.com", NODE, routes, 8642) == []
    assert remote.evaluate_room_link_routes("http://box.tail123.ts.net", NODE, routes, 8642) == []
    assert remote.evaluate_room_link_routes("https://other.tail123.ts.net", NODE, routes, 8642) == []


def test_api_server_port_env_then_config_then_default(monkeypatch):
    monkeypatch.delenv("API_SERVER_PORT", raising=False)
    assert remote._api_server_port({}) == 8642
    assert remote._api_server_port({"gateway": {"platforms": {"api_server": {"port": 9000}}}}) == 9000
    monkeypatch.setenv("API_SERVER_PORT", "9100")
    assert remote._api_server_port({"gateway": {"platforms": {"api_server": {"port": 9000}}}}) == 9100


def test_api_server_port_reads_every_documented_config_spelling(monkeypatch):
    monkeypatch.delenv("API_SERVER_PORT", raising=False)
    assert remote._api_server_port({"gateway": {"api_server": {"port": 9000}}}) == 9000
    assert remote._api_server_port({"platforms": {"api_server": {"extra": {"port": 9001}}}}) == 9001
    assert remote._api_server_port({"gateway": {"api_server": {"extra": {"port": 9002}}}}) == 9002
    assert remote._api_server_port({"api_server": {"port": 9003}}) == 9003


def test_run_json_blank_stdout_is_empty_status_and_failure_is_none(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(remote.subprocess, "run", fake_run)
    assert remote._run_json("tailscale", "serve", "status", "--json") == {}

    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout='{"Web": {}}', stderr=""))
    assert remote._run_json("tailscale", "serve", "status", "--json") is None

    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="not json", stderr=""))
    assert remote._run_json("tailscale", "serve", "status", "--json") is None


def test_check_prints_rows_and_records_manual_issue(monkeypatch, capsys):
    serve_status = {"Web": {f"{NODE}:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8091"}}}}}
    status = {"Self": {"DNSName": f"{NODE}."}}
    calls = []

    def fake_run(cli, *args):
        calls.append(args)
        return status if args[0] == "status" else serve_status

    monkeypatch.setattr(remote, "_config", lambda: {"gateway": {}})
    monkeypatch.setattr(remote, "_settings", lambda home: _settings())
    monkeypatch.setattr(remote, "_tailscale_cli", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(remote, "_run_json", fake_run)

    finding = remote._check_tailscale_serve(False)

    out = capsys.readouterr().out
    assert f"Tailscale Serve sends https://{NODE} to 127.0.0.1:8091, not the Hermes Webapp (http://127.0.0.1:9120)" in out
    assert len(finding.manual_issues) == 1 and "tailscale serve reset" in finding.manual_issues[0]
    assert calls == [("serve", "status", "--json"), ("status", "--json")]


def test_check_silent_when_serve_status_unavailable(monkeypatch, capsys):
    """Daemon stopped / permission refused / bad JSON must read as unknown, not as 'no route'."""
    monkeypatch.setattr(remote, "_config", lambda: {"gateway": {}})
    monkeypatch.setattr(remote, "_settings", lambda home: _settings(public_url=f"https://{NODE}"))
    monkeypatch.setattr(remote, "_tailscale_cli", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(remote, "_run_json", lambda cli, *args: None)

    finding = remote._check_tailscale_serve(False)

    assert capsys.readouterr().out == ""
    assert finding.manual_issues == []


def test_check_skips_cli_when_webapp_off_and_no_room_link(monkeypatch, capsys):
    monkeypatch.setattr(remote, "_config", lambda: {"gateway": {}})
    monkeypatch.setattr(remote, "_settings", lambda home: _settings(enabled=False))

    def fail(*args, **kwargs):
        raise AssertionError("tailscale CLI must not run when nothing uses remote access")

    monkeypatch.setattr(remote, "_tailscale_cli", fail)
    finding = remote._check_tailscale_serve(False)

    assert capsys.readouterr().out == ""
    assert finding.manual_issues == []


def test_check_reports_room_link_route(monkeypatch, capsys):
    serve_status = {"Web": {f"{NODE}:18642": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:8642"}}}}}
    monkeypatch.setattr(remote, "_config", lambda: {"gateway": {"room_link_url": f"https://{NODE}:18642"}})
    monkeypatch.setattr(remote, "_settings", lambda home: _settings(enabled=False))
    monkeypatch.setattr(remote, "_tailscale_cli", lambda: "/usr/bin/tailscale")
    monkeypatch.setattr(
        remote, "_run_json",
        lambda cli, *args: {"Self": {"DNSName": NODE}} if args[0] == "status" else serve_status,
    )

    finding = remote._check_tailscale_serve(False)

    out = capsys.readouterr().out
    assert f"Tailscale Serve routes the RoomLink endpoint https://{NODE}:18642 to the API server" in out
    assert finding.manual_issues == []
