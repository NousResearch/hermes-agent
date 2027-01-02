from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import prompt_builder as pb
from agent.skills_index_delta import stage_skills_index_note
from agent.system_prompt import _skills_prompt
from agent.turn_context import consume_skills_index_note
from tools.gateway_skills import CACHE_TTL_SECONDS, clear_gateway_skills_cache, resolve_gateway_skill_view
from tools.skills_tool import skill_view, skills_list

ROW = "gateway:hosted-artifacts: Use when publishing, reading or updating Hosted Artifacts."
GATE = ["hosted-artifacts"]


class _Gateway:
    """A loopback gateway that records every request and answers ``/v1/skills/<slug>[?file=]``."""

    def __init__(self) -> None:
        self.guides: dict[tuple[str, str], dict | int] = {}
        self.etags: dict[tuple[str, str], str] = {}
        self.require_auth: bool = False
        self.requests: list[str] = []
        self.seen_headers: list[dict[str, str]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                gateway.requests.append(self.path)
                gateway.seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                if gateway.require_auth and not self.headers.get("Authorization", "").startswith("Bearer "):
                    self.send_response(401)
                    self.end_headers()
                    return
                url = urlsplit(self.path)
                key = (url.path, parse_qs(url.query).get("file", [""])[0])
                answer = gateway.guides.get(key, 404)
                if isinstance(answer, int):
                    self.send_response(answer)
                    self.end_headers()
                    return
                etag = gateway.etags.get(key)
                if etag and self.headers.get("If-None-Match") == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if etag:
                    self.send_header("ETag", etag)
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self._server.server_port}"


def _sign_in(home, *, state: dict | None = None, **claims) -> None:
    def b64(data: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    payload = {"sub": "maker", "org_id": "org", "managed_tools": True, "exp": 4102444800, **claims}
    token = f"{b64({'alg': 'none'})}.{b64(payload)}.s"
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": {"access_token": token, **(state or {})}}}))


@pytest.fixture()
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    local = tmp_path / "skills" / "gateway" / "notes" / "SKILL.md"
    local.parent.mkdir(parents=True)
    local.write_text("---\nname: notes\ndescription: Keep notes.\n---\nLocal notes body.\n")
    server = _Gateway()
    monkeypatch.setenv("CONNECTOR_GATEWAY_URL", server.origin)
    clear_gateway_skills_cache()
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    yield SimpleNamespace(server=server, home=tmp_path)
    clear_gateway_skills_cache()
    server._server.shutdown()


def _session(platform: str = "cli"):
    return SimpleNamespace(valid_tool_names={"skills_list", "skill_view", "manage_connections"}, platform=platform,
                           provider="openrouter", api_mode="chat_completions", session_id="s1")


def _turn(agent, prompt: str, history: list) -> str:
    stage_skills_index_note(agent, prompt, history)
    note = consume_skills_index_note(agent)
    history.append({"role": "user", "content": "hi", **({"api_content": f"hi\n\n{note}"} if note else {})})
    return note


COHORTS = [
    ("guest state", "cli", {"state": {"auth_method": "anonymous"}, "flags": GATE}, False),
    ("guest client id", "cli", {"client_id": "nas-anonymous", "flags": GATE}, False),
    ("guest tier", "cli", {"account_tier": "anonymous", "flags": GATE}, False),
    ("expired token", "cli", {"exp": 1, "flags": GATE}, True),
    ("non-cohort", "cli", {"flags": ["other-gate"]}, False),
    ("flags not a list", "cli", {"flags": {"hosted-artifacts": True}}, False),
    ("not enabled", "cli", {"managed_tools": False, "flags": GATE}, False),
    ("cron", "cron", {"flags": GATE}, True),
    ("admitted", "cli", {"flags": GATE}, True),
]


@pytest.mark.parametrize(("platform", "claims", "listed"), [row[1:] for row in COHORTS], ids=[row[0] for row in COHORTS])
def test_turn_start_the_index_and_skills_list_make_no_request(gateway, platform, claims, listed):
    _sign_in(gateway.home, **claims)
    agent, history = _session(platform), []
    prompt = _skills_prompt(agent)
    turns = [(_turn(agent, prompt, history), json.loads(skills_list())["skills"]) for _ in range(10)]
    names = {row["name"] for _, rows in turns for row in rows}
    assert {note for note, _ in turns} == {""}
    assert (ROW in prompt, "gateway:hosted-artifacts" in names, "notes" in names) == (listed, listed, True)
    assert gateway.server.requests == []


@pytest.mark.parametrize("flags, listed", [(["connector-events"], True), (GATE, False)])
def test_the_triggers_guide_is_listed_only_for_a_login_with_its_flag(gateway, flags, listed):
    _sign_in(gateway.home, flags=flags)
    assert ("gateway:triggers" in {row["name"] for row in json.loads(skills_list())["skills"]}) is listed


def test_a_refreshed_token_with_the_gate_adds_the_row_as_a_turn_note(gateway):
    _sign_in(gateway.home, flags=[])
    agent, history = _session(), []
    prompt = _skills_prompt(agent)
    stored = prompt.encode()
    assert "- notes: Keep notes." in prompt and "gateway:" not in prompt
    assert _turn(agent, prompt, history) == ""

    _sign_in(gateway.home, flags=GATE)
    granted = _turn(agent, prompt, history)
    assert granted.count("gateway:hosted-artifacts") == 1 and f"    - {ROW}" in granted
    assert _turn(agent, prompt, history) == "" and _turn(agent, prompt, history) == ""

    _sign_in(gateway.home, flags=[])
    assert "accurate again" in _turn(agent, prompt, history)
    assert prompt.encode() == stored and gateway.server.requests == []


def test_skill_view_fetches_the_current_guide_and_its_files(gateway):
    server, guide_path = gateway.server, "/v1/skills/hosted-artifacts"
    linked = {"references": ["references/apps.md"], "examples": ["examples/notes-app.md"]}
    base = {"format": 1, "name": "gateway:hosted-artifacts", "version": "v7"}
    server.guides[(guide_path, "")] = {**base, "content": "# Guide", "linked_files": linked}
    server.guides[(guide_path, "references/apps.md")] = {**base, "file": "references/apps.md", "content": "Apps."}

    _sign_in(gateway.home, flags=[])
    assert "not found" in json.loads(skill_view("gateway:hosted-artifacts"))["error"]
    assert server.requests == []

    _sign_in(gateway.home, flags=GATE)
    guide = json.loads(skill_view("gateway:hosted-artifacts"))
    assert (guide["content"], guide["version"], guide["linked_files"]) == ("# Guide", "v7", linked)
    assert json.loads(skill_view("gateway:hosted-artifacts", file_path="references/apps.md"))["content"] == "Apps."
    missing = json.loads(skill_view("gateway:hosted-artifacts", file_path="examples/missing.md"))
    assert missing["success"] is False and "not found" in missing["error"]
    assert server.requests == [guide_path, f"{guide_path}?file=references%2Fapps.md", f"{guide_path}?file=examples%2Fmissing.md"]
    assert all("authorization" not in hdrs for hdrs in server.seen_headers)
    assert "Local notes body." in json.loads(skill_view("gateway:notes"))["content"]

    server.guides[(guide_path, "references/refused.md")] = 403
    assert "refused" in json.loads(skill_view("gateway:hosted-artifacts", file_path="references/refused.md"))["error"]
    assert "gateway:hosted-artifacts" in {row["name"] for row in json.loads(skills_list())["skills"]}
    assert "Invalid file path" in json.loads(skill_view("gateway:hosted-artifacts", file_path="../secret.md"))["error"]
    server.guides[(guide_path, "references/gone.md")] = 410
    gone = json.loads(skill_view("gateway:hosted-artifacts", file_path="references/gone.md"))
    assert gone["success"] is False and "no longer available" in gone["error"]
    (gateway.home / "config.yaml").write_text("skills:\n  disabled: [gateway:hosted-artifacts]\n")
    assert "gateway:hosted-artifacts" not in {row["name"] for row in json.loads(skills_list())["skills"]}
    (gateway.home / "config.yaml").write_text("tools:\n  connectors:\n    enabled: false\n")
    assert "gateway:hosted-artifacts" not in {row["name"] for row in json.loads(skills_list())["skills"]}
    assert "not found" in json.loads(skill_view("gateway:hosted-artifacts"))["error"]
    (gateway.home / "config.yaml").write_text("tools:\n  connectors:\n    disabled_connectors: [artifacts]\n")
    assert "disabled" in json.loads(skill_view("gateway:hosted-artifacts"))["error"]
    assert "gateway:hosted-artifacts" not in {row["name"] for row in json.loads(skills_list())["skills"]}
    assert len(server.requests) == 5


def test_skill_view_caches_with_etag_revalidation_stale_fallback_and_eviction(gateway):
    server, guide_path = gateway.server, "/v1/skills/hosted-artifacts"
    key = (guide_path, "")
    base = {"format": 1, "name": "gateway:hosted-artifacts", "version": "v8"}
    server.guides[key] = {**base, "content": "# Cached Guide"}
    server.etags[key] = '"etag-v8"'
    _sign_in(gateway.home, flags=GATE)

    t = [1_000_000.0]
    first = json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")
    assert first["content"] == "# Cached Guide" and len(server.requests) == 1
    assert "authorization" not in server.seen_headers[0]

    # Repeat inside TTL hits memory cache; clearing memory still hits disk cache with zero network calls.
    assert json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0] + 60) or "{}")["content"] == "# Cached Guide"
    clear_gateway_skills_cache()
    assert json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0] + 120) or "{}")["content"] == "# Cached Guide"
    assert len(server.requests) == 1

    # Past TTL: sends If-None-Match and refreshes TTL on 304 without re-sending body.
    t[0] += CACHE_TTL_SECONDS + 1
    assert json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")["content"] == "# Cached Guide"
    assert len(server.requests) == 2 and server.seen_headers[-1].get("if-none-match") == '"etag-v8"'

    # Past TTL during transient 503 outage: serves stale cached guide.
    t[0] += CACHE_TTL_SECONDS + 1
    server.guides[key] = 503
    assert json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")["content"] == "# Cached Guide"
    assert len(server.requests) == 3

    # Past TTL on 404: evicts both memory and disk cache.
    server.guides[key] = 404
    gone = json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")
    assert gone["success"] is False and "no longer available" in gone["error"]
    assert list((gateway.home / "cache" / "gateway-skills").rglob("*.json")) == []

    # Pre-cutover gateway requiring auth on /v1/skills/hosted-artifacts: retries once with bearer on 401.
    server.require_auth = True
    server.guides[key] = {**base, "content": "# Legacy Auth Guide"}
    legacy = json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")
    assert legacy["content"] == "# Legacy Auth Guide"
    assert server.seen_headers[-1].get("authorization", "").startswith("Bearer ")

    # Past TTL on 403 refusal: evicts disk cache so a later outage cannot serve stale.
    t[0] += CACHE_TTL_SECONDS + 1
    server.guides[key] = 403
    refused = json.loads(resolve_gateway_skill_view("gateway:hosted-artifacts", now=lambda: t[0]) or "{}")
    assert refused["success"] is False and "refused" in refused["error"]
    assert list((gateway.home / "cache" / "gateway-skills").rglob("*.json")) == []


def test_hermes_mail_gateway_skill_listed_and_fetched_when_gated(gateway):
    server = gateway.server
    server.guides[("/v1/skills/hermes-mail", "")] = {
        "format": 1,
        "name": "gateway:hermes-mail",
        "version": "2026-12-28.1",
        "content": "# Hermes Mail\nManaged email and calendar.",
        "linked_files": {"references": ["references/calendar-invites.md"]},
    }
    _sign_in(gateway.home, flags=["hermes-mail"])
    listed = json.loads(skills_list())
    names = {row["name"] for row in listed["skills"]}
    assert "gateway:hermes-mail" in names
    assert "gateway:hosted-artifacts" not in names

    viewed = json.loads(skill_view("gateway:hermes-mail"))
    assert viewed["success"] is True
    assert viewed["name"] == "gateway:hermes-mail"
    assert "Managed email and calendar." in viewed["content"]
    assert server.requests == ["/v1/skills/hermes-mail"]
