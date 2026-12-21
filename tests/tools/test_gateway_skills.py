from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import prompt_builder as pb
from agent.prompt_builder import HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS
from agent.skills_index_delta import stage_skills_index_note
from agent.system_prompt import _skills_prompt
from agent.turn_context import consume_skills_index_note
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import gateway_skills as gs
from tools.skills_tool import skill_view, skills_list

GUIDE = {"name": "gateway:hosted-artifacts", "description": "Use when publishing\n  hosted pages.", "version": "v1"}
OTHER = {"name": "gateway:status-pages", "description": "Use when publishing status pages.", "version": "v1"}


class _Gateway:
    def __init__(self) -> None:
        self.catalog: list[dict] | int | str = []
        self.guides: dict[tuple[str, str, str], dict | int] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.sent_etags: list[str] = []
        self.bearers: list[str | None] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_GET(self):
                url = urlsplit(self.path)
                gateway.requests.append((url.path, self.headers.get("If-None-Match")))
                gateway.bearers.append(self.headers.get("Authorization"))
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                answer = (gateway.catalog if url.path == "/v1/skills" else
                          gateway.guides.get((url.path.rsplit("/", 1)[-1], query.get("version", ""),
                                              query.get("file", "")), 404))
                if answer == "cut":
                    self.send_response(200)
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.write(b'{"format": 1')
                    self.close_connection = True
                    return
                if isinstance(answer, int):
                    self.send_response(answer)
                    self.end_headers()
                    return
                body = json.dumps({"format": 1, "skills": answer} if isinstance(answer, list) else answer).encode()
                etag = f'"{hash(body) & 0xffffffff:x}"'
                if url.path == "/v1/skills":
                    gateway.sent_etags.append(etag)
                self.send_response(304 if self.headers.get("If-None-Match") == etag else 200)
                self.send_header("ETag", etag)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if self.headers.get("If-None-Match") != etag:
                    self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self._server.server_port}"

    def catalog_requests(self) -> list[str | None]:
        return [etag for path, etag in self.requests if path == "/v1/skills"]


def _sign_in(home, sub: str, **extra_claims) -> str:
    def b64(data: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    token = f"{b64({'alg': 'none'})}.{b64({'sub': sub, 'org_id': 'org', 'managed_tools': True, 'exp': 4102444800, **extra_claims})}.s"
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": {"access_token": token}}}))
    return token


@pytest.fixture()
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _sign_in(tmp_path, "maker")
    local = tmp_path / "skills" / "gateway" / "notes" / "SKILL.md"
    local.parent.mkdir(parents=True)
    local.write_text("---\nname: notes\ndescription: Keep notes.\n---\nLocal notes body.\n")
    server = _Gateway()
    monkeypatch.setenv("CONNECTOR_GATEWAY_URL", server.origin)
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(gs, "time", SimpleNamespace(time=lambda: clock.now))
    gs.clear_gateway_skills_memory_cache()
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    yield SimpleNamespace(server=server, clock=clock, home=tmp_path)
    server._server.shutdown()
    gs.clear_gateway_skills_memory_cache()


def _session():
    return SimpleNamespace(valid_tool_names={"skills_list", "skill_view", "manage_connections"}, platform="cli",
                           provider="openrouter", api_mode="chat_completions", session_id="s1")


def _turn(agent, prompt: str, history: list, gateway, at: float) -> str:
    gateway.clock.now = at
    gs.refresh_gateway_skills_for_turn()
    stage_skills_index_note(agent, prompt, history)
    note = consume_skills_index_note(agent)
    history.append({"role": "user", "content": "hi", **({"api_content": f"hi\n\n{note}"} if note else {})})
    return note


def test_running_session_is_told_when_the_gateway_grants_changes_and_revokes_a_guide(gateway):
    agent, history, server = _session(), [], gateway.server
    gs.refresh_gateway_skills_for_turn()
    prompt = _skills_prompt(agent)
    assert "- notes: Keep notes." in prompt and "gateway:" not in prompt

    server.catalog = [GUIDE]
    assert _turn(agent, prompt, history, gateway, at=1029.0) == ""
    assert len(server.catalog_requests()) == 1
    granted = _turn(agent, prompt, history, gateway, at=1031.0)
    assert "- gateway:hosted-artifacts: Use when publishing hosted pages." in granted
    assert server.catalog_requests()[1] is None
    assert "gateway:hosted-artifacts" in _turn(_session(), HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS, [], gateway, at=1031.0)
    side_agent = SimpleNamespace(**{**vars(agent), "valid_tool_names": {"skills_list", "skill_view"}})
    assert "gateway:" not in _skills_prompt(side_agent)

    server.catalog = [GUIDE, OTHER]
    assert _turn(agent, prompt, history, gateway, at=1031.0 + 209) == ""
    assert "gateway:status-pages" in _turn(agent, prompt, history, gateway, at=1031.0 + 211)
    assert server.catalog_requests()[2] == server.sent_etags[1]

    server.catalog = 401
    revoked = _turn(agent, prompt, history, gateway, at=1242.0 + 211)
    assert "accurate again" in revoked and "gateway:" not in _skills_prompt(agent)
    assert _turn(agent, prompt, history, gateway, at=1453.0 + 29) == ""
    assert len(server.catalog_requests()) == 4


def test_an_account_the_portal_has_not_enabled_never_asks_the_gateway(gateway):
    """Same admission as the connectors surface: no ``managed_tools`` claim, no turn-start request (and no
    OAuth refresh to make one), however reachable the bridge is. Granting the claim lets the next turn ask."""
    gateway.server.catalog = [GUIDE]
    for claim in (False, None):
        _sign_in(gateway.home, "maker", managed_tools=claim, exp=1)
        gs.refresh_gateway_skills_for_turn()
        assert gs.list_gateway_skills() == [] and "gateway:" not in _skills_prompt(_session())
    assert gateway.server.catalog_requests() == []

    _sign_in(gateway.home, "maker")
    gs.refresh_gateway_skills_for_turn()
    assert len(gateway.server.catalog_requests()) == 1 and "gateway:hosted-artifacts" in _skills_prompt(_session())


def test_outage_keeps_guides_listed_for_five_minutes_after_the_last_answer(gateway):
    agent, server = _session(), gateway.server
    server.catalog = [GUIDE]

    def listed_at(at: float) -> bool:
        gateway.clock.now = at
        gs.refresh_gateway_skills_for_turn()
        return "gateway:hosted-artifacts" in _skills_prompt(agent)

    assert listed_at(1000.0)
    server.catalog = "cut"
    assert listed_at(1000.0 + 211)
    assert listed_at(1000.0 + 240) and len(server.catalog_requests()) == 2
    server.catalog = 503
    assert not listed_at(1000.0 + 301)
    server.catalog = [GUIDE]
    assert listed_at(1000.0 + 332)
    assert len(server.catalog_requests()) == 4 and server.catalog_requests()[-1] == server.sent_etags[0]

    for corrupt in ("[]", '{"format": 1, "skills": [], "fetched_at": NaN, "checked_at": NaN, "retry_seconds": 30}'):
        for path in gateway.home.glob("cache/gateway_skills/*/catalog.json"):
            path.write_text(corrupt)
        gs.clear_gateway_skills_memory_cache()
        assert listed_at(1000.0 + 333)
    assert len(server.catalog_requests()) == 6

    other = gateway.home / "profiles" / "other"
    other_token = _sign_in(other, "other-maker")
    scope = set_hermes_home_override(other)
    try:
        gs.refresh_gateway_skills_for_turn()
    finally:
        reset_hermes_home_override(scope)
    assert server.bearers[-1] == f"Bearer {other_token}"
    assert list(other.glob("cache/gateway_skills/*/catalog.json"))


def test_skill_view_serves_a_managed_guide_its_linked_files_and_a_moved_version(gateway):
    server = gateway.server
    server.catalog = [GUIDE]
    linked = {"references": ["references/apps.md"], "examples": ["examples/notes-app.md"]}
    server.guides[("hosted-artifacts", "v1", "")] = {**GUIDE, "format": 1, "content": "# Guide v1", "linked_files": linked}
    server.guides[("hosted-artifacts", "v1", "references/apps.md")] = {
        **GUIDE, "format": 1, "file": "references/apps.md", "content": "Apps reference."}

    listed = json.loads(skills_list())
    assert {"name": "gateway:hosted-artifacts", "description": "Use when publishing hosted pages.", "category": "gateway"} in listed["skills"]
    guide = json.loads(skill_view("gateway:hosted-artifacts"))
    assert (guide["content"], guide["linked_files"]) == ("# Guide v1", linked)
    assert json.loads(skill_view("gateway:hosted-artifacts", file_path="references/apps.md"))["content"] == "Apps reference."
    missing = json.loads(skill_view("gateway:hosted-artifacts", file_path="examples/missing.md"))
    assert missing["success"] is False and missing["available_files"] == linked

    moved = {**GUIDE, "version": "v2"}
    server.catalog = [moved]
    server.guides[("hosted-artifacts", "v1", "")] = 410
    server.guides[("hosted-artifacts", "v2", "")] = {**moved, "format": 1, "content": "# Guide v2", "linked_files": linked}
    assert json.loads(skill_view("gateway:hosted-artifacts"))["content"] == "# Guide v2"
    assert "Local notes body." in json.loads(skill_view("gateway:notes"))["content"]

    server.guides[("hosted-artifacts", "v2", "")] = 410
    server.catalog = [{**GUIDE, "version": "v3", "toolkit": "artifacts"}]
    server.guides[("hosted-artifacts", "v3", "")] = {**GUIDE, "version": "v3", "format": 1, "content": "# Guide v3"}
    (gateway.home / "config.yaml").write_text("tools:\n  connectors:\n    disabled_connectors: [artifacts]\n")
    assert "disabled" in json.loads(skill_view("gateway:hosted-artifacts"))["error"]
    listing = json.loads(skills_list())
    names = {row["name"] for row in listing["skills"]}
    assert listing["success"] and "notes" in names and "gateway:hosted-artifacts" not in names
