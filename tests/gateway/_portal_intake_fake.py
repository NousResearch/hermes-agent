"""A loopback stand-in for Portal's secret intake (``POST/GET /api/v1/secrets/intake/<intentId>``),
following the contract of Portal's route handler: JSON-only write-only POST ``{token, value,
telegramInitData?}`` -> ``{status: "stored", storedVersion}``; token-header GET -> metadata; error
codes as ``{error}``; single use. Values are kept only so a test can prove which bytes arrived."""

from __future__ import annotations

import json
import secrets
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class Intent:
    intent_id: str
    token: str
    env_name: str = "OPENAI_API_KEY"
    purpose: str = "Model access for the research agent"
    hint: str = "Settings > API keys"
    surface: str = "browser"
    status: str = "pending"
    stored_version: int | None = None
    values: list = field(default_factory=list)


class FakePortal:
    def __init__(self) -> None:
        self.intents: dict[str, Intent] = {}
        self.requests: list[dict] = []  # method, path, headers, raw body (bytes)
        self.fail_with: tuple[int, str] | None = None
        self.redirect_to: str | None = None
        self._version = 6
        portal = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _reply(self, status: int, body: dict) -> None:
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _intent(self):
                prefix = "/api/v1/secrets/intake/"
                return portal.intents.get(self.path[len(prefix):]) if self.path.startswith(prefix) else None

            def do_GET(self) -> None:
                portal.requests.append({"method": "GET", "path": self.path, "headers": dict(self.headers), "body": b""})
                intent = self._intent()
                if intent is None or self.headers.get("X-Secret-Intake-Token") != intent.token:
                    return self._reply(404, {"error": "not_found"})
                self._reply(200, {"intentId": intent.intent_id, "status": intent.status, "envName": intent.env_name,
                                  "purpose": intent.purpose, "hint": intent.hint, "surface": intent.surface,
                                  "expiresAt": "2026-11-26T15:00:00.000Z", "storedVersion": intent.stored_version})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                portal.requests.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": raw})
                if portal.redirect_to:
                    self.send_response(307)
                    self.send_header("Location", portal.redirect_to + self.path)
                    self.end_headers()
                    return
                if portal.fail_with:
                    return self._reply(*portal.fail_with[:1], {"error": portal.fail_with[1]})
                if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                    return self._reply(415, {"error": "invalid_request"})
                intent = self._intent()
                try:
                    body = json.loads(raw)
                except ValueError:
                    return self._reply(400, {"error": "invalid_request"})
                if intent is None or set(body) - {"token", "value", "telegramInitData"} or body.get("token") != intent.token:
                    return self._reply(404, {"error": "not_found"})
                if intent.status != "pending":
                    return self._reply(409, {"error": "already_used"})
                intent.values.append(body["value"])
                portal._version += 1
                intent.status, intent.stored_version = "stored", portal._version
                self._reply(200, {"status": "stored", "storedVersion": intent.stored_version})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def mint(self, *, surface: str = "browser", env_name: str = "OPENAI_API_KEY") -> tuple[Intent, dict]:
        intent = Intent(intent_id=secrets.token_hex(8), token=secrets.token_urlsafe(32), env_name=env_name,
                        surface=surface)
        self.intents[intent.intent_id] = intent
        query = f"?surface={surface}" if surface != "browser" else ""
        url = f"{self.origin}/secrets/intake/{intent.intent_id}{query}#intake={intent.token}"
        return intent, {"intentId": intent.intent_id, "url": url, "expiresAt": "2026-11-26T15:00:00.000Z",
                        "instructions": "Send this link only to the person who should enter the secret."}

    def store_out_of_band(self, intent: Intent, value: str) -> None:
        """What Portal's own page (Telegram Mini App, Teams dialog) does: Hermes never sees the value."""
        intent.values.append(value)
        self._version += 1
        intent.status, intent.stored_version = "stored", self._version

    def all_bytes(self) -> bytes:
        return b"".join(r["body"] for r in self.requests)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def trust_portal(monkeypatch, portal: FakePortal) -> None:
    """Make ``portal`` this profile's configured Portal (the operator override) and pin the ``portal``
    MCP server to its origin, so its links and ``mcp__portal__secret_intake`` calls are trusted."""
    from tools.mcp import transport as mcp_transport

    monkeypatch.delenv("NOUS_PORTAL_BASE_URL", raising=False)
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal.origin)
    monkeypatch.setattr(mcp_transport, "_load_mcp_config", lambda: {"portal": {"url": f"{portal.origin}/mcp"}})


def mcp_result(payload: dict) -> str:
    """How Hermes' MCP layer hands a text-content tool result to the model."""
    return json.dumps({"result": json.dumps(payload)})
