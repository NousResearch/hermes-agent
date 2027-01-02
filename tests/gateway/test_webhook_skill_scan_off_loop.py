"""A webhook route's ``skills:`` lookup must not run on the gateway event loop.

The skill-command scan parses every SKILL.md frontmatter and rescans whenever a skill
directory changes. Run inline in ``_handle_webhook`` it held the loop for seconds during
a burst of deliveries, long enough for the liveness watchdog to kill and restart the
gateway (#164881).
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH


@pytest.mark.asyncio
async def test_route_skill_lookup_runs_off_the_event_loop(monkeypatch):
    import agent.skill_commands as sc_mod

    loop_thread = threading.current_thread()
    scanned_on = []

    def _scan():
        scanned_on.append(threading.current_thread())
        return {"/review-skill": {"name": "review-skill"}}

    monkeypatch.setattr(sc_mod, "get_skill_commands", _scan)
    monkeypatch.setattr(sc_mod, "build_skill_invocation_message",
                        lambda key, user_instruction="": f"SKILL BODY\n{user_instruction}")
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0,
        "routes": {"gh": {"secret": _INSECURE_NO_AUTH, "prompt": "PR: {action}", "skills": ["review-skill"]}},
    }))
    seen = []

    async def _capture(request, route_config, route_name, profile, payload, prompt, event_type, delivery_id, now,
                       pre_upgrade_id=None):
        seen.append(prompt)
        return web.Response(status=202)

    adapter._dispatch_agent_run = _capture
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/webhooks/gh", json={"action": "opened"})
        assert resp.status == 202
        await asyncio.sleep(0)

    assert seen == ["SKILL BODY\nPR: opened"]
    assert scanned_on and loop_thread not in scanned_on


@pytest.mark.asyncio
async def test_route_skill_credential_files_reach_the_dispatch_context(tmp_path, monkeypatch):
    from terminal_backends.credential_files import get_credential_file_mounts

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skill = tmp_path / "skills" / "token-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: token-skill\ndescription: d\nrequired_credential_files:\n  - tok.json\n---\nbody\n",
        encoding="utf-8")
    (tmp_path / "tok.json").write_text("{}", encoding="utf-8")
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0,
        "routes": {"gh": {"secret": _INSECURE_NO_AUTH, "prompt": "go", "skills": ["token-skill"]}},
    }))
    mounted = []

    async def _capture(*args, pre_upgrade_id=None):
        mounted.extend(m["container_path"] for m in get_credential_file_mounts())
        return web.Response(status=202)

    adapter._dispatch_agent_run = _capture
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as cli:
        assert (await cli.post("/webhooks/gh", json={})).status == 202

    assert mounted == ["/root/.hermes/tok.json"]


@pytest.mark.asyncio
async def test_slow_skill_lookup_does_not_let_an_older_event_win_coalescing(monkeypatch):
    import agent.skill_commands as sc_mod

    older_started, newer_answered = threading.Event(), threading.Event()

    def _build(key, user_instruction=""):
        if user_instruction == "v1":
            older_started.set()
            newer_answered.wait(timeout=0.5)  # times out when lookups are serialized
        return user_instruction

    monkeypatch.setattr(sc_mod, "get_skill_commands", lambda: {"/review-skill": {}})
    monkeypatch.setattr(sc_mod, "build_skill_invocation_message", _build)
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0,
        "routes": {"gh": {"secret": _INSECURE_NO_AUTH, "prompt": "{v}", "skills": ["review-skill"],
                          "coalesce": {"key": "n", "window_seconds": 30}}},
    }))
    adapter._coalescer._dispatch = lambda *args, **kwargs: None
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)

    async with TestClient(TestServer(app)) as cli:
        def _post(value):
            return cli.post("/webhooks/gh", json={"n": 1, "v": value}, headers={"X-GitHub-Delivery": value})

        older = asyncio.create_task(_post("v1"))
        assert await asyncio.to_thread(older_started.wait, 5)
        assert (await _post("v2")).status == 202
        newer_answered.set()
        assert (await older).status == 202
        pending = [event.delivery_id for event in adapter._coalescer.pending.values()]
        await adapter._coalescer.flush()

    assert pending == ["v2"]
