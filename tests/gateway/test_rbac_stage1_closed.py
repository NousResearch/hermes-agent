"""RBAC stage 1: closed surfaces (Req 6/11) — api_server HTTP, hosted rooms, the fire exception.

An active ``toolset_rbac`` block (present but empty or invalid counts, Req 3) closes the
api_server HTTP surface and hosted rooms fail-closed: deny + one WARN, no agent toolsets
built, no owner fallback, no ``default_role``. ``POST /api/cron/fire`` stays open under
gating because its NAS-minted fire token authenticates the scheduler itself (Req 10a); a
missing or invalid token is denied by that route's own verify, which is NOT an is_owner check.
Without a ``toolset_rbac`` block every one of these surfaces behaves exactly as today (Req 2).
"""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.hosted_room_execution_policy import (
    RoomExecutionPolicy, bind_room_execution_policy, current_room_execution_policy,
    reset_room_execution_policy, stage1_room_closed_refusal)
from gateway.platforms.api_server import APIServerAdapter, cors_middleware
from gateway.platforms.api_server_rbac_gate import closed_route, config_closes_surface
from tests.gateway.test_hosted_room_execution_policy import _policy


GATING_CONFIG = {
    "toolset_rbac": {
        "toolset_roles": {"owner": ["*"], "member": ["web", "todo"]},
        "subjects": {"telegram": {"123": "member"}},
    },
    "platform_toolsets": {"api_server": ["web", "terminal"]},
}
NO_GATING_CONFIG = {"platform_toolsets": {"api_server": ["web", "terminal"]}}
API_KEY = "***"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


def _gating(monkeypatch, config=GATING_CONFIG):
    from hermes_cli import config as hermes_config
    monkeypatch.setattr(hermes_config, "load_config", lambda: config)


def _adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={"key": API_KEY}))


def _app(adapter: APIServerAdapter) -> web.Application:
    """The REAL route table (including the stage-1 gate wraps) on a bare test app."""
    app = web.Application(middlewares=[cors_middleware])
    for method, path, handler in adapter._http_route_table():
        app.router.add_route(method, path, handler)
    return app


def _client(adapter: APIServerAdapter):
    return TestClient(TestServer(_app(adapter)))


class _SpyProvider:
    """Records durable admission and claimed dispatch calls."""

    def __init__(self):
        self.claimed = []
        self.fired = []

    def claim_fire(self, job_id):
        self.claimed.append(job_id)
        return {"id": job_id, "execution_id": f"exec-{job_id}"}

    def fire_claimed(self, job, *, adapters=None, loop=None):
        self.fired.append(job["id"])
        return True


def _rbac_warnings(caplog) -> list:
    return [record for record in caplog.records
            if record.levelno >= logging.WARNING and "toolset_rbac" in record.getMessage()]


# ── api_server HTTP: the closed routes answer 403 before any state is touched ─────────────


@pytest.mark.asyncio
async def test_post_runs_denied_under_gating_before_state(monkeypatch, caplog):
    _gating(monkeypatch)
    adapter = _adapter()
    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", headers=AUTH, json={"input": "hello"})
        body = await resp.json()
    assert resp.status == 403
    assert body["code"] == "toolset_rbac_stage1_closed"
    assert adapter._run_statuses == {}, "no run may be admitted behind a 403"
    assert adapter._run_owners == {}
    assert len(_rbac_warnings(caplog)) == 1, "one deny WARN per refused request"


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path", "payload"), [
    ("GET", "/v1/toolsets", None),
    ("GET", "/api/jobs", None),
    ("POST", "/api/jobs", {"name": "j", "schedule": "1h", "prompt": "p"}),
    ("GET", "/v1/runs/run_1", None),
    ("POST", "/v1/runs/run_1/approval", {"choice": "once"}),
    ("POST", "/v1/chat/completions", {"model": "m", "messages": []}),
    ("POST", "/v1/responses", {"model": "m", "input": "hi"}),
    ("POST", "/api/sessions/s1/chat", {"message": "hi"}),
    ("POST", "/api/sessions/s1/chat/stream", {"message": "hi"}),
    ("GET", "/v1/room-members/capabilities", None),
    ("POST", "/v1/room-members/runs/close", {"task_id": "t", "execution_generation": 1}),
])
async def test_closed_api_routes_denied_under_gating(monkeypatch, method, path, payload):
    _gating(monkeypatch)
    async with _client(_adapter()) as cli:
        resp = (await cli.post(path, headers=AUTH, json=payload) if method == "POST"
                else await cli.get(path, headers=AUTH))
        body = await resp.json()
    assert resp.status == 403
    assert body["code"] == "toolset_rbac_stage1_closed"


@pytest.mark.asyncio
async def test_gate_answers_before_credentials(monkeypatch):
    """The closed surface refuses unauthenticated callers too: the deny does not depend on
    credentials (fail-closed for the whole surface, no 401/403 split worth leaking)."""
    _gating(monkeypatch)
    async with _client(_adapter()) as cli:
        resp = await cli.post("/v1/runs", json={"input": "hi"})
        assert resp.status == 403
        assert (await resp.json())["code"] == "toolset_rbac_stage1_closed"


@pytest.mark.asyncio
async def test_open_api_routes_keep_today_answers_under_gating(monkeypatch):
    """Routes outside the stage-1 closed set are untouched: health and the adapter-verified
    platform ingress keep their own answers (deliberately not closed, design §11)."""
    _gating(monkeypatch)
    async with _client(_adapter()) as cli:
        assert (await cli.get("/health")).status == 200
        events = await cli.post("/api/platforms/telegram/events", json={})
    assert events.status != 403 or (await events.json()).get("code") != "toolset_rbac_stage1_closed"


@pytest.mark.asyncio
async def test_gating_off_requests_reach_the_handler(monkeypatch):
    """No ``toolset_rbac`` block: POST /v1/runs passes the gate and the handler's own body
    validation answers (not the RBAC 403) — behaviour exactly as today (Req 2)."""
    _gating(monkeypatch, NO_GATING_CONFIG)
    async with _client(_adapter()) as cli:
        resp = await cli.post("/v1/runs", headers=AUTH, data="not-json")
        assert resp.status == 400
        assert "Invalid JSON" in await resp.text()
        jobs = await cli.get("/api/jobs", headers=AUTH)
    assert jobs.status != 403 or (await jobs.json()).get("code") != "toolset_rbac_stage1_closed"


def test_closed_route_classification():
    assert closed_route("POST", "/v1/runs")
    assert closed_route("POST", "/v1/runs/run_1/stop")
    assert closed_route("GET", "/v1/toolsets")
    assert closed_route("GET", "/api/jobs")
    assert closed_route("GET", "/api/jobs/job_1")
    assert closed_route("GET", "/v1/room-members/capabilities")
    assert not closed_route("POST", "/api/cron/fire"), "Req 10a: the fire door stays open"
    assert not closed_route("GET", "/health")
    assert not closed_route("POST", "/api/platforms/telegram/events")
    assert not closed_route("GET", "/api/sessions")
    assert not closed_route("GET", "/api/sessions/s1/messages")
    assert not closed_route("POST", "/api/sessions")


def test_config_closes_surface_activation_variants():
    assert config_closes_surface(NO_GATING_CONFIG) is False
    assert config_closes_surface({}) is False
    assert config_closes_surface(GATING_CONFIG) is True
    # Req 3: a present-but-empty or invalid block is active, never "switched off".
    assert config_closes_surface({"toolset_rbac": {}}) is True
    assert config_closes_surface({"toolset_rbac": "bogus"}) is True


# -- F5: the exception branches of the api_server gate stay fail-closed -------------------

def _raise_config_backend_gone(*_args, **_kwargs):
    raise RuntimeError("config backend gone")


def test_request_denied_when_config_load_raises(monkeypatch, caplog):
    """F5: ``hermes_cli.config.load_config`` raising means deny, never an open surface; the
    ``policy unavailable`` line is the ONE ``toolset_rbac`` WARN (I1)."""
    from gateway.platforms.api_server_rbac_gate import request_denied
    from hermes_cli import config as hermes_config

    monkeypatch.setattr(hermes_config, "load_config", _raise_config_backend_gone)
    with caplog.at_level(logging.WARNING):
        assert request_denied() is True
    assert len(_rbac_warnings(caplog)) == 1, "one WARN per deny"


@pytest.mark.asyncio
async def test_closed_route_denies_when_config_load_raises(monkeypatch, caplog):
    """F5: a closed route over the real route table answers 403 when the config load raises;
    the handler never runs, no run state is admitted and exactly ONE ``toolset_rbac`` WARN is
    logged (the ``policy unavailable`` line, no second deny WARN)."""
    from hermes_cli import config as hermes_config

    monkeypatch.setattr(hermes_config, "load_config", _raise_config_backend_gone)
    adapter = _adapter()
    builds: list = []
    monkeypatch.setattr(adapter, "_create_agent", lambda *a, **k: builds.append((a, k)))
    async with _client(adapter) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", headers=AUTH, json={"input": "hello"})
        body = await resp.json()
    assert resp.status == 403
    assert body["code"] == "toolset_rbac_stage1_closed"
    assert adapter._run_statuses == {} and adapter._run_owners == {}
    assert builds == [], "no agent is built behind the 403"
    assert len(_rbac_warnings(caplog)) == 1, "one WARN per refused request"


@pytest.mark.asyncio
async def test_closed_route_with_invalid_block_warns_once(monkeypatch, caplog):
    """Req 3/I1: a present-but-invalid block closes the route (403) and the loader's rejection
    is the ONE ``toolset_rbac`` WARN for the refused request, not a second deny WARN."""
    from gateway.platforms.api_server_rbac_gate import config_closes_surface

    invalid = {"toolset_rbac": {"toolset_roles": {"owner": ["*"]}, "bogus_key": 1},
               "platform_toolsets": {"api_server": ["web", "terminal"]}}
    assert config_closes_surface(invalid) is True
    _gating(monkeypatch, invalid)
    caplog.clear()
    async with _client(_adapter()) as cli:
        with caplog.at_level(logging.WARNING):
            resp = await cli.post("/v1/runs", headers=AUTH, json={"input": "hello"})
        body = await resp.json()
    assert resp.status == 403
    assert body["code"] == "toolset_rbac_stage1_closed"
    assert len(_rbac_warnings(caplog)) == 1, "the rejected-block WARN is the one WARN"
    assert "rejected" in _rbac_warnings(caplog)[0].getMessage()


@pytest.mark.asyncio
async def test_gated_route_never_calls_handler_when_config_load_raises(monkeypatch, caplog):
    """F5: ``gated_route`` refuses before the wrapped handler when the config load raises, with
    exactly one ``toolset_rbac`` WARN."""
    from gateway.platforms.api_server_rbac_gate import gated_route
    from hermes_cli import config as hermes_config

    calls: list = []

    async def _spy_handler(request):
        calls.append(request)
        return web.json_response({"ok": True})

    monkeypatch.setattr(hermes_config, "load_config", _raise_config_backend_gone)
    method, path, wrapped = gated_route("POST", "/v1/runs", _spy_handler)
    assert (method, path) == ("POST", "/v1/runs")
    with caplog.at_level(logging.WARNING):
        resp = await wrapped(SimpleNamespace())
    assert resp.status == 403
    assert json.loads(resp.text)["code"] == "toolset_rbac_stage1_closed"
    assert calls == [], "the gate answers before the handler"
    assert len(_rbac_warnings(caplog)) == 1, "one WARN per refused request"


def test_config_closes_surface_denies_when_policy_loader_raises(monkeypatch, caplog):
    """F5: a policy loader that raises counts as an active block (fail-closed), one WARN."""
    from gateway import toolset_access

    def _raise_policy_gone(*_args, **_kwargs):
        raise RuntimeError("policy loader gone")

    monkeypatch.setattr(toolset_access, "load_policy_from_config", _raise_policy_gone)
    with caplog.at_level(logging.WARNING):
        assert config_closes_surface(NO_GATING_CONFIG) is True
    assert len(_rbac_warnings(caplog)) == 1


# ── Req 10a: the fire exception on the api_server listener ────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [GATING_CONFIG, NO_GATING_CONFIG])
async def test_cron_fire_with_valid_fire_token_passes(monkeypatch, config):
    _gating(monkeypatch, config)
    provider = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}))
    async with _client(_adapter()) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer good"}, json={"job_id": "abc123"})
        assert resp.status == 202
    for _ in range(200):
        if provider.fired:
            break
        await asyncio.sleep(0.01)
    assert provider.claimed == ["abc123"]
    assert provider.fired == ["abc123"]


@pytest.mark.asyncio
async def test_cron_fire_without_or_invalid_token_denied_under_gating(monkeypatch):
    """Under gating the fire route still denies missing/invalid tokens itself (401, WARN) —
    the fire token authenticates the scheduler, and no is_owner check applies (Req 10a)."""
    _gating(monkeypatch)
    provider = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: None))
    async with _client(_adapter()) as cli:
        missing = await cli.post("/api/cron/fire", json={"job_id": "abc123"})
        assert missing.status == 401
        invalid = await cli.post("/api/cron/fire",
                                 headers={"Authorization": "Bearer bad"}, json={"job_id": "abc123"})
        assert invalid.status == 401
    assert provider.fired == []


# ── Hosted rooms: the local member turn and groups.approve fail closed ───────────────────


def _bind_room():
    return bind_room_execution_policy(RoomExecutionPolicy.from_mapping(_policy()))


def test_hosted_room_turn_refused_under_gating(monkeypatch, caplog):
    from gateway.run_turn_runner import _hosted_room_stage1_result
    _gating(monkeypatch)
    token = _bind_room()
    try:
        with caplog.at_level(logging.WARNING):
            result = _hosted_room_stage1_result(current_room_execution_policy())
    finally:
        reset_room_execution_policy(token)
    assert result is not None
    assert result["failed"] is True and result["completed"] is False
    assert result["failure_reason"] == "hosted_room_closed"
    assert result["failure_retryable"] is False
    assert "toolset_rbac" in result["final_response"]
    assert len(_rbac_warnings(caplog)) == 1


def test_hosted_room_turn_runs_with_gating_off(monkeypatch):
    from gateway.run_turn_runner import _hosted_room_stage1_result
    _gating(monkeypatch, NO_GATING_CONFIG)
    token = _bind_room()
    try:
        assert _hosted_room_stage1_result(current_room_execution_policy()) is None
    finally:
        reset_room_execution_policy(token)


def test_ordinary_turn_without_bound_room_policy_unaffected(monkeypatch):
    from gateway.run_turn_runner import _hosted_room_stage1_result
    _gating(monkeypatch)
    assert current_room_execution_policy() is None
    assert _hosted_room_stage1_result(current_room_execution_policy()) is None


def test_room_refusal_fail_closed_on_policy_load_error(monkeypatch):
    _gating(monkeypatch, NO_GATING_CONFIG)
    import hermes_cli.config as hermes_config

    def _boom():
        raise RuntimeError("config store unavailable")

    monkeypatch.setattr(hermes_config, "load_config", _boom)
    assert stage1_room_closed_refusal() is not None


def test_groups_approve_denied_under_gating(monkeypatch):
    """Req 6/11: ``groups.approve`` refuses while gating is active — no room task approval,
    no owner fallback (the room surface has no subject)."""
    from types import SimpleNamespace
    from tui_gateway.hosted_room_service import HostedRoomService
    _gating(monkeypatch)
    with pytest.raises(RuntimeError, match="toolset_rbac"):
        HostedRoomService.approve_room_task(
            SimpleNamespace(), "room-1", member_id="member-1", task_id="task-1",
            execution_generation=1, choice="once", request_id="req-1")


def test_groups_approve_passes_the_rbac_check_with_gating_off(monkeypatch):
    from types import SimpleNamespace
    from tui_gateway.hosted_room_service import HostedRoomService
    _gating(monkeypatch, NO_GATING_CONFIG)
    from gateway import hosted_rooms

    def _sentinel(room_id):
        raise RuntimeError("past-the-rbac-gate")

    monkeypatch.setattr(hosted_rooms, "_room_id", _sentinel)
    with pytest.raises(RuntimeError, match="past-the-rbac-gate"):
        HostedRoomService.approve_room_task(
            SimpleNamespace(), "room-1", member_id="member-1", task_id="task-1",
            execution_generation=1, choice="once", request_id="req-1")


# ── The _create_agent backstop: no api_server agent behind the route gate ─────────────────


def _create_agent_scaffolding(monkeypatch, config=None):
    """Stub the agent build; *config* overrides the gateway loader, None keeps the real one."""
    built = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
    monkeypatch.setattr(
        "gateway.run._resolve_runtime_agent_kwargs",
        lambda: {"provider": "openai-codex", "base_url": "https://example.test/v1"})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "gpt-test")
    if config is not None:
        monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    monkeypatch.setattr(
        "gateway.run.GatewayRunner._load_reasoning_config",
        staticmethod(lambda model="": {"enabled": True, "effort": "high"}))
    monkeypatch.setattr(
        "gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 999)
    monkeypatch.setattr(
        "tools.toolsets._get_platform_tools", lambda *_: {"terminal", "file", "web"})
    return built


def test_create_agent_refused_under_gating(monkeypatch):
    built = _create_agent_scaffolding(monkeypatch, GATING_CONFIG)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    with pytest.raises(PermissionError, match="toolset_rbac"):
        adapter._create_agent(session_id="s1")
    assert built == {}, "no agent (not even an empty-toolset one) may be built"


def test_create_agent_room_dispatch_refused_under_gating(monkeypatch):
    built = _create_agent_scaffolding(monkeypatch, GATING_CONFIG)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    with pytest.raises(PermissionError, match="toolset_rbac"):
        adapter._create_agent(
            session_id="room-session", room_dispatch={"room_id": "room-1"},
            room_execution_policy=_policy())
    assert built == {}


def test_create_agent_builds_with_gating_off(monkeypatch):
    built = _create_agent_scaffolding(monkeypatch, NO_GATING_CONFIG)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    adapter._create_agent(session_id="s1")
    assert built.get("platform") == "api_server"
    # _create_agent sorts the platform toolsets alphabetically.
    assert built.get("enabled_toolsets") == ["file", "terminal", "web"]


def test_create_agent_refused_when_config_unreadable(monkeypatch, tmp_path, caplog):
    """F4: an unreadable/unparseable gateway config counts as ACTIVE gating - the backstop
    denies with exactly one WARN and builds no agent (fail-closed, like the route gate and
    the room policy), instead of reading the fail-open ``{}`` as "switched off"."""
    home = tmp_path / "broken-home"
    home.mkdir()
    (home / "config.yaml").write_text("toolset_rbac: [unclosed\n  broken: : :\n", encoding="utf-8")
    monkeypatch.setattr("gateway.run._gateway_config_home", lambda: home)
    # No loader override: the real gateway config load runs against the broken file.
    built = _create_agent_scaffolding(monkeypatch)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(PermissionError, match="toolset_rbac"):
            adapter._create_agent(session_id="s1")
    assert built == {}, "no agent (not even an empty-toolset one) may be built"
    assert len(_rbac_warnings(caplog)) == 1, "one deny WARN for the unreadable config"


def test_create_agent_refused_when_fail_open_loader_serves_last_good(monkeypatch, tmp_path, caplog):
    """F4: the fail-open loader hands back a config without a block while the file on disk is
    broken: the backstop still denies (the strict load decides, not the ``{}``/fallback dict)."""
    home = tmp_path / "broken-home"
    home.mkdir()
    (home / "config.yaml").write_text("toolset_rbac: [unclosed\n  broken: : :\n", encoding="utf-8")
    monkeypatch.setattr("gateway.run._gateway_config_home", lambda: home)
    built = _create_agent_scaffolding(monkeypatch, NO_GATING_CONFIG)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(PermissionError, match="toolset_rbac"):
            adapter._create_agent(session_id="s1")
    assert built == {}
    assert len(_rbac_warnings(caplog)) == 1
