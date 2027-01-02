"""``hermes doctor``'s remote-access rows: Tailscale Serve routes that front the Webapp and RoomLink.

Hermes Mobile and Hermes Desktop reach a self-hosted gateway at ``https://<machine>.<tailnet>.ts.net``,
which Tailscale Serve proxies to the gateway's loopback Webapp listener. When that route drifts to a
different local service (the failure behind "Hermes did not answer in time" on one machine while the
other tailnet machines connect), nothing inside Hermes notices: the listener is healthy, but the
tailnet address answers with someone else's app. This check reads Tailscale's own status
(``serve status --json`` and ``status --json``) and warns when the node's route does not reach the
Webapp or a configured RoomLink endpoint does not reach the API server. It never changes Serve
config; every fix is printed for the operator to run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from hermes_cli.doctor_report import Finding, check_info, check_ok, check_warn, doctor_check

_TIMEOUT_SECONDS = 5
_DEFAULT_HTTPS_PORT = 443
_API_SERVER_DEFAULT_PORT = 8642
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class ServeRoute:
    """One ``tailscale serve status --json`` Web handler: ``https://<host>:<port>`` -> proxy."""

    host: str
    port: int
    proxy_host: str
    proxy_port: int | None

    @property
    def proxy(self) -> str:
        return f"{self.proxy_host}:{self.proxy_port}" if self.proxy_port else self.proxy_host

    @property
    def url(self) -> str:
        suffix = "" if self.port == _DEFAULT_HTTPS_PORT else f":{self.port}"
        return f"https://{self.host}{suffix}"

    def reaches(self, port: int) -> bool:
        return self.proxy_host in _LOOPBACK and self.proxy_port == port


@dataclass(frozen=True)
class Row:
    """One doctor output row; a warning's ``issue`` joins the summary's remaining fixes."""

    kind: str  # "ok" | "warn" | "info"
    text: str
    detail: str = ""
    issue: str = ""


def _tailscale_cli() -> str | None:
    """The Tailscale CLI: on PATH, else the macOS app bundle's copy."""
    exe = shutil.which("tailscale")
    if exe:
        return exe
    if sys.platform == "darwin":
        app = Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")
        if app.is_file():
            return str(app)
    return None


def _run_json(cli: str, *args: str) -> dict | None:
    """Tailscale's JSON output, or None when the CLI, the daemon or the JSON is unavailable."""
    try:
        proc = subprocess.run(
            [cli, *args], capture_output=True, text=True, timeout=_TIMEOUT_SECONDS, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout.strip() or "{}")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _split_host_port(key: str) -> tuple[str, int]:
    raw = key.removeprefix("https://").removeprefix("http://").rstrip("/")
    host, sep, port_text = raw.rpartition(":")
    if sep and port_text.isdigit():
        return host.lower().rstrip("."), int(port_text)
    return raw.lower().rstrip("."), _DEFAULT_HTTPS_PORT


def _parse_proxy(raw: str) -> tuple[str, int | None] | None:
    target = raw.strip()
    if not target:
        return None
    parts = urlsplit(target if "://" in target else f"http://{target}")
    if not parts.hostname:
        return None
    return parts.hostname.lower(), parts.port


def serve_routes(status: dict | None) -> list[ServeRoute]:
    """Every Web handler in ``tailscale serve status --json`` that proxies a hostname somewhere."""
    web = (status or {}).get("Web")
    if not isinstance(web, dict):
        return []
    routes: list[ServeRoute] = []
    for key, entry in web.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            continue
        handlers = entry.get("Handlers")
        if not isinstance(handlers, dict):
            continue
        root = handlers.get("/")
        handler = root if isinstance(root, dict) else next(
            (value for value in handlers.values() if isinstance(value, dict) and value.get("Proxy")), None
        )
        raw_proxy = handler.get("Proxy") if isinstance(handler, dict) else None
        parsed = _parse_proxy(raw_proxy) if isinstance(raw_proxy, str) else None
        if parsed is None:
            continue
        host, port = _split_host_port(key)
        routes.append(ServeRoute(host, port, parsed[0], parsed[1]))
    return routes


def _node_hostname(cli: str) -> str | None:
    """This node's MagicDNS name from ``tailscale status --json``, lowercased and without its dot."""
    status = _run_json(cli, "status", "--json") or {}
    self_info = status.get("Self")
    dns_name = self_info.get("DNSName") if isinstance(self_info, dict) else None
    if not isinstance(dns_name, str) or not dns_name.strip():
        return None
    return dns_name.strip().lower().rstrip(".")


def _public_url_host(public_url: str) -> tuple[str, int] | None:
    """``(host, port)`` when *public_url* is a tailnet HTTPS URL, else None."""
    parts = urlsplit(public_url or "")
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https" or not host.endswith(".ts.net"):
        return None
    return host, parts.port or _DEFAULT_HTTPS_PORT


def _webapp_ok(route: ServeRoute, webapp_port: int) -> Row:
    return Row("ok", f"Tailscale Serve routes {route.url} to the Hermes Webapp (http://127.0.0.1:{webapp_port})")


def _webapp_drift(route: ServeRoute, webapp_port: int, url: str) -> list[Row]:
    fix = (
        f"Note every route from `tailscale serve status`, then run `tailscale serve reset` (it removes "
        f"all routes, including funnels) and `tailscale serve --bg http://127.0.0.1:{webapp_port}`."
    )
    issue = (
        f"Tailscale Serve sends {url} to {route.proxy}, not the Hermes Webapp "
        f"(http://127.0.0.1:{webapp_port}) — Hermes Mobile times out at that address. {fix}"
    )
    return [
        Row("warn", f"Tailscale Serve sends {url} to {route.proxy}, not the Hermes Webapp "
                    f"(http://127.0.0.1:{webapp_port})", issue=issue),
        Row("info", "Hermes Mobile and Desktop connected at that address will time out or reach another service."),
        Row("info", fix),
    ]


def _webapp_missing(route_host: str, port: int, url: str, webapp_port: int) -> list[Row]:
    if port == _DEFAULT_HTTPS_PORT:
        serve = f"tailscale serve --bg http://127.0.0.1:{webapp_port}"
    else:
        serve = f"tailscale serve --bg --yes --https={port} http://127.0.0.1:{webapp_port}"
    issue = (
        f"Tailscale Serve has no route for {url} (the Webapp's public URL) — Hermes Mobile times out there. "
        f"Run `{serve}` on this machine."
    )
    return [
        Row("warn", f"Tailscale Serve has no route for {url} (the Webapp's public URL)", issue=issue),
        Row("info", f"Hermes Mobile connected at {url} will time out. Run `{serve}` on this machine "
                    f"(the tailnet node is {route_host})."),
    ]


def evaluate_webapp_routes(settings: Any, node_host: str | None, routes: list[ServeRoute]) -> list[Row]:
    """Rows for whether Tailscale Serve brings the node's tailnet address to the Webapp listener."""
    if not (settings.enabled or settings.public_url):
        return []
    public_url = str(settings.public_url or "").strip()
    if public_url:
        tailnet = _public_url_host(public_url)
        if tailnet is None:
            # An explicit non-tailnet public URL (Cloudflare Tunnel, reverse proxy) is served
            # elsewhere; never warn about unrelated Serve routes on this node.
            return []
        host, port = tailnet
        url = public_url.rstrip("/")
        route = next((r for r in routes if r.host == host and r.port == port), None)
        if route is None:
            return _webapp_missing(host, port, url, settings.port)
        if route.reaches(settings.port):
            return [_webapp_ok(route, settings.port)]
        return _webapp_drift(route, settings.port, url)
    if not node_host:
        return []
    node_routes = [r for r in routes if r.host == node_host]
    if not node_routes:
        return []
    direct = next((r for r in node_routes if r.reaches(settings.port)), None)
    if direct is not None:
        return [_webapp_ok(direct, settings.port)]
    trap = next((r for r in node_routes if r.port == _DEFAULT_HTTPS_PORT), None)
    if trap is not None:
        return _webapp_drift(trap, settings.port, trap.url)
    return []


def evaluate_room_link_routes(
    room_link_url: str | None, node_host: str | None, routes: list[ServeRoute], api_port: int
) -> list[Row]:
    """Rows for whether a configured tailnet RoomLink endpoint reaches this gateway's API server."""
    if not isinstance(room_link_url, str) or not room_link_url.strip():
        return []
    parts = urlsplit(room_link_url.strip())
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https" or not host.endswith(".ts.net"):
        return []
    if node_host and host != node_host:
        return []
    port = parts.port or _DEFAULT_HTTPS_PORT
    url = room_link_url.strip()
    route = next((r for r in routes if r.host == host and r.port == port), None)
    serve = f"tailscale serve --bg --yes --https={port} http://127.0.0.1:{api_port}"
    if route is None:
        issue = (
            f"RoomLink endpoint {url} (gateway.room_link_url) has no Tailscale Serve route on port {port} — "
            f"cross-machine Group Chat members cannot reach this gateway. Run `{serve}`."
        )
        return [
            Row("warn", f"RoomLink endpoint {url} has no Tailscale Serve route on port {port}", issue=issue),
            Row("info", f"Run `{serve}` (adds the port; an existing 443 route is untouched)."),
        ]
    if route.reaches(api_port):
        return [Row("ok", f"Tailscale Serve routes the RoomLink endpoint {url} to the API server "
                          f"(http://127.0.0.1:{api_port})")]
    issue = (
        f"RoomLink endpoint {url} reaches {route.proxy}, not the API server (http://127.0.0.1:{api_port}) — "
        f"cross-machine Group Chat members cannot join. Note every route from `tailscale serve status`, run "
        f"`tailscale serve reset` and re-add 443 to the Webapp plus port {port} to http://127.0.0.1:{api_port} "
        f"with `{serve}`."
    )
    return [
        Row("warn", f"RoomLink endpoint {url} reaches {route.proxy}, not the API server "
                    f"(http://127.0.0.1:{api_port})", issue=issue),
        Row("info", f"Cross-machine Group Chat members cannot join this gateway until port {port} reaches "
                    f"http://127.0.0.1:{api_port}."),
    ]


def _api_server_port(config: dict) -> int:
    """The API server's local port: ``API_SERVER_PORT`` env, then every config spelling, then the default."""
    candidates: list[Any] = [os.environ.get("API_SERVER_PORT")]
    gateway = config.get("gateway") if isinstance(config, dict) else None
    sections: list[Any] = []
    for container in (gateway, config if isinstance(config, dict) else {}):
        if not isinstance(container, dict):
            continue
        sections.append(container.get("api_server"))
        platforms = container.get("platforms")
        if isinstance(platforms, dict):
            sections.append(platforms.get("api_server"))
    for section in sections:
        if not isinstance(section, dict):
            continue
        candidates.append(section.get("port"))
        extra = section.get("extra")
        if isinstance(extra, dict):
            candidates.append(extra.get("port"))
    for raw in candidates:
        if raw in (None, ""):
            continue
        try:
            port = int(raw)
        except (TypeError, ValueError):
            continue
        if 1 <= port <= 65535:
            return port
    return _API_SERVER_DEFAULT_PORT


def _config() -> dict:
    from hermes_cli.config import load_config_readonly
    return load_config_readonly() or {}


def _settings(home: Any) -> Any:
    from gateway.webapp_listener import webapp_settings
    return webapp_settings(home)


def _print_row(row: Row, finding: Finding) -> None:
    if row.kind == "ok":
        check_ok(row.text, row.detail)
    elif row.kind == "warn":
        check_warn(row.text, row.detail)
    else:
        check_info(row.text)
    if row.issue:
        finding.manual_issues.append(row.issue)


@doctor_check(on_error="Remote access", detail="(could not check: {e})")
def _check_tailscale_serve(should_fix: bool, f: Finding) -> None:
    """Read-only: Tailscale Serve must reach the Webapp (mobile/desktop) and a configured RoomLink endpoint."""
    del should_fix
    config = _config()
    from hermes_constants import get_hermes_home
    settings = _settings(get_hermes_home())
    gateway_cfg = config.get("gateway") if isinstance(config, dict) else None
    room_link_url = gateway_cfg.get("room_link_url") if isinstance(gateway_cfg, dict) else None
    if not (settings.enabled or settings.public_url or (isinstance(room_link_url, str) and room_link_url.strip())):
        return
    cli = _tailscale_cli()
    if not cli:
        return
    serve_status = _run_json(cli, "serve", "status", "--json")
    if serve_status is None:
        # Daemon down, permission refused or bad output: unknown, not "no route" — stay silent.
        return
    routes = serve_routes(serve_status)
    node_host = _node_hostname(cli)
    rows = evaluate_webapp_routes(settings, node_host, routes)
    rows += evaluate_room_link_routes(room_link_url, node_host, routes, _api_server_port(config))
    for row in rows:
        _print_row(row, f)
