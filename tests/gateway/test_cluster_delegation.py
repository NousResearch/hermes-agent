"""An ordinary delegation crosses a real gateway and a loopback model endpoint."""

import argparse
import asyncio
import json
import secrets
import threading
from contextlib import AsyncExitStack, asynccontextmanager, closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestServer
import httpx
import pytest

from agent.completion_notices.rendering import async_delegation_display_text, format_process_notification
from agent.secret_scope import reset_multiplex_context, reset_secret_scope, set_multiplex_context, set_secret_scope
from agent.subagents import background
from agent.subagents.cluster import pairing
from agent.subagents.cluster.client import Link
from agent.subagents.cluster.policy import Peer, capabilities, membership, project_revision
from agent.subagents.spawn import delegate_task
from gateway.cluster import routes as cluster_routes, worker as cluster_worker
from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli.subcommands.peer import build_peer_parser
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from run_agent import AIAgent
from tests.agent.subagents.test_subagent_worktree import _git, _make_repo
from tests.gateway.fixtures.authority_controls_peer import ModelPeer as ToolPeer
from tests.gateway.fixtures.session_policy_peer import _names_cwd
from tests.gateway.test_multiplex_toolsets_profile_isolation import _make_app
from tests.tools.test_delegate_continue import _completion
from tui_gateway.tool_progress import _subagent_payload
from tests.waiting import async_wait_until


@contextmanager
def _profile(home, keys):
    token = set_hermes_home_override(home)
    scope = set_secret_scope(keys, profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(scope)
        reset_hermes_home_override(token)


def _config(home, repo, model_peer, name, peers, tools=None, *, balance=False):
    home.mkdir(exist_ok=True)
    endpoint = f"http://127.0.0.1:{model_peer.server_port}/v1"
    config = {
        "model": {"default": "local-wire-stub", "provider": "custom", "base_url": endpoint},
        "delegation": {"prefix_stagger_seconds": 0, "max_iterations": 3, "cluster": {
            "enabled": True, "name": name, "slots": 1, "projects": {"example": str(repo)},
            "peers": peers, "toolsets": tools or ["file"],
        }},
    }
    if peers and all(not p.get("url") for p in peers.values()):
        del config["model"]  # A tool-only worker has no inference endpoint.
    if peers is None:
        del config["delegation"]["cluster"]
    if balance:
        config["delegation"]["balance_linked_devices"] = True
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    return endpoint


@asynccontextmanager
async def _gateway(home, key, peer="east"):
    with _profile(home, {f"HERMES_CLUSTER_{peer.upper()}_KEY": key}):
        extra = {"host": "127.0.0.1", "port": 0, "key": secrets.token_hex(32)}
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra=extra))
        try:
            assert await adapter.connect() and adapter._runner is not None
            yield f"http://127.0.0.1:{adapter._runner.addresses[0][1]}", adapter
        finally:
            await adapter.disconnect()


def _requirements(repo):
    cluster, revision = membership(), project_revision(repo)
    assert cluster is not None and revision
    return capabilities(cluster, "example", revision)


def _live_parent(repo, endpoint, tools=("file",)):
    return closing(AIAgent(
        model="local-wire-stub", provider="custom", base_url=endpoint, api_key="test-local",
        api_mode="chat_completions", enabled_toolsets=[*tools, "delegation"], cwd=str(repo),
        skip_memory=True, skip_context_files=True, skip_background_review=True, platform="cli", quiet_mode=True,
    ))


@pytest.mark.asyncio
async def test_native_batch_uses_an_idle_peer_and_returns_in_order(tmp_path, model_peer, monkeypatch):
    requests = []
    original = Link.request

    def lose_acceptance(link, client, path, data=None):
        reply = original(link, client, path, data)
        if path.startswith("jobs/") and path.count("/") == 1:
            requests.append((path, data is None))
            if data is not None:
                raise httpx.ReadTimeout("reply lost after acceptance")
        return reply

    monkeypatch.setattr(Link, "request", lose_acceptance)
    repo, clone = _make_repo(tmp_path), tmp_path / "clone"
    _git(["clone", "-q", str(repo), str(clone)], tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    key = secrets.token_hex(32)
    _config(west, clone, model_peer, "west", {"east": {"accept": True}})
    async with _gateway(west, key) as (url, _):
        endpoint = _config(east, repo, model_peer, "east", {"west": {"url": url}}, balance=True)
        with _profile(east, {"HERMES_CLUSTER_WEST_KEY": key}), _live_parent(repo, endpoint) as parent:
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=[
                {"goal": "review the local project"}, {"goal": "WS_SHARED check the second copy"}])
    first, second = json.loads(raw)["results"]
    assert "route" not in first and second.get("route", {}).get("machine") == "west", raw
    assert first["summary"] == "LOCAL_ACK_MESSAGING_WARM"
    job = "jobs/" + second["route"]["job_id"]
    assert requests[0] == (job, False) and requests[1:] and all(r == (job, True) for r in requests[1:])
    assert second["summary"] == "LOCAL_ACK_WS_SHARED", second
    assert second["route"]["workspace"]["pruned"] is True
    assert len(model_peer.requests) == 2
    remote = next(r for r in model_peer.requests if "WS_SHARED" in json.dumps(r))
    assert str(west / "cluster-worktrees") in json.dumps(remote) and str(repo) not in json.dumps(remote)
    assert "delegate_task" not in {t["function"]["name"] for t in remote.get("tools", [])}
    assert not _git(["status", "--porcelain"], clone).stdout


@pytest.mark.asyncio
async def test_remote_admission_replay_stop_and_restart(tmp_path, model_peer):
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    _config(home, repo, model_peer, "west", {"east": {"accept": True}})
    job = f"jobs/{secrets.token_hex(16)}"
    other = f"jobs/{secrets.token_hex(16)}"
    with httpx.Client(timeout=5, trust_env=False) as client:
        async with _gateway(home, key) as (url, adapter):
            link = Link("east", Peer("west", url, False, "auto", key.encode()))
            data = _requirements(repo)

            async def request(path, payload=None):
                return await asyncio.to_thread(link.request, client, path, payload)

            wrong = Link("east", Peer("west", url, False, "auto", secrets.token_bytes(32)))
            with pytest.raises(ValueError, match="Unauthenticated"):
                await asyncio.to_thread(wrong.request, client, job, data)
            assert (await request(job, {**data, "revision": "0" * 40}))["status"] == "refused"
            assert (await request(job, {**data, "toolsets": ["terminal"]}))["status"] == "refused"
            replies = await asyncio.gather(request(job, data), request(job, data))
            assert all(r["status"] == "running" for r in replies), replies
            assert (await request(job, {**data, "message": "old protocol", "limit": 1}))["status"] == "refused"
            await async_wait_until(lambda: any(w.cwd for w in adapter._shutdown_interruptible_agents.values()), timeout=5)
            assert (await request(job, data))["status"] == "running"
            assert (await request(other, data))["error"] == "No free slot"
            assert (await request(other + "/stop", {}))["status"] == "cancelled"
            assert (await request(job + "/heartbeat", {"tick": 1}))["status"] == "running"
            assert (await request(job + "/heartbeat", {"tick": 1}))["status"] == "refused"
            call = {"seq": 1, "name": "write_file", "args": {"path": "test.txt", "content": "remote"}}
            for invalid in (dict(call, name="terminal", args={"command": "pwd"}),
                            dict(call, name="process_manage"), dict(call, name="delegate_task"),
                            dict(call, args=dict(call["args"], device="user")), dict(call, seq=2)):
                assert (await request(job + "/call", invalid))["status"] == "refused"
            output = await request(job + "/call", call)
            assert output["status"] == "ok" and not json.loads(output["output"]).get("error"), output
            assert await request(job + "/call", call) == output
            read = {"seq": 2, "name": "read_file", "args": {"path": "test.txt"}}
            assert (await request(job + "/call", dict(read, seq=1)))["status"] == "refused"
            assert "remote" in (await request(job + "/call", read))["output"]
            assert (await request(job + "/call", call))["status"] == "refused"
            assert (await request(job + "/finish", {}))["status"] == "closing"
            await async_wait_until(lambda: adapter.active_agent_work_count() == 0, timeout=15)
            assert (await request(other, data))["status"] == "refused"
            done = await request(job)
            assert done["status"] == "completed" and "result" not in done
            assert _git(["show", done["workspace"]["archive"] + ":test.txt"], repo).stdout == "remote"
        async with _gateway(home, key) as (url, _):
            link = Link("east", Peer("west", url, False, "auto", key.encode()))
            assert await request(job) == done
            assert await request(job, data) == done
        assert not model_peer.requests


@pytest.mark.asyncio
async def test_same_pair_can_delegate_both_ways_and_stays_local_when_disconnected(tmp_path, model_peer):
    repo, clone = _make_repo(tmp_path), tmp_path / "clone"
    _git(["clone", "-q", str(repo), str(clone)], tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    key = secrets.token_hex(32)
    endpoint = _config(east, repo, model_peer, "east", {"west": {"accept": True}})

    async def split(home, cwd, peer):
        events = {}

        def progress(event, name=None, preview=None, args=None, **kwargs):
            if event in ("subagent.spawn_requested", "subagent.start", "subagent.complete"):
                payload = _subagent_payload(event, name, preview, kwargs, show_reasoning=False)
                events[event, payload["task_index"]] = payload.get("machine"), payload.get("remote")

        with _profile(home, {f"HERMES_CLUSTER_{peer.upper()}_KEY": key}), _live_parent(cwd, endpoint) as parent:
            parent.tool_progress_callback = progress
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=[
                {"goal": "inspect project history"}, {"goal": "review the test strategy"}])
        results = json.loads(raw)["results"]
        assert all(r["status"] == "completed" for r in results), raw
        notice = async_delegation_display_text({"results": results, "goals": ["History", "Tests"]})
        for i, result in enumerate(results):
            machine = result.get("route", {}).get("machine")
            assert (result.get("machine"), result.get("remote")) == (machine or home.name, machine is not None)
            assert f"{machine or home.name} · {'remote' if machine else 'local'}" in notice
            for event in ("subagent.spawn_requested", "subagent.start", "subagent.complete"):
                assert events[event, i] == (machine or home.name, machine is not None)
        return [r.get("route", {}).get("machine") for r in results]

    async with _gateway(east, key, peer="west") as (east_url, _):
        _config(west, clone, model_peer, "west", {"east": {"accept": True, "url": east_url}}, balance=True)
        async with _gateway(west, key) as (west_url, _):
            _config(east, repo, model_peer, "east", {"west": {"accept": True, "url": west_url}}, balance=True)
            assert await split(east, repo, "west") == [None, "west"]
            assert await split(west, clone, "east") == [None, "east"]
        assert await split(east, repo, "west") == [None, None]
    assert len(model_peer.requests) == 6


def _pair(east, west, repo, url, *, clone=None, east_url="https://east.example"):
    with _profile(east, {}):
        a = pairing.offer("east", "west", "example", str(repo), False, url)["code"]
    with _profile(west, {}):
        b = pairing.offer("west", "east", "example", str(clone or repo), False, east_url)["code"]
        pairing.link(b, a)
    with _profile(east, {}):
        pairing.link(a, b)
    return a, b


def _task_properties(parent):
    delegate = next(t["function"] for t in parent.tools if t["function"]["name"] == "delegate_task")
    return delegate["parameters"]["properties"]["tasks"]["items"]["properties"]


def test_linked_device_choice_is_frozen_per_session(tmp_path, model_peer):
    repo = _make_repo(tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    endpoint = _config(east, repo, model_peer, "east", None)
    _config(west, repo, model_peer, "west", None)
    with _profile(east, {}), _live_parent(repo, endpoint) as before:
        assert "device" not in _task_properties(before)
        a, _ = _pair(east, west, repo, "https://west.example")
        pin = {"tasks": [{"goal": "review the implementation", "device": "west"}]}
        assert "device" in json.loads(before._dispatch_delegate_task(pin))["error"]
        with _live_parent(repo, endpoint) as linked:
            choice = _task_properties(linked)["device"]
            assert choice["enum"] == ["east", "west"]
            assert "https://" not in str(choice)
            assert "device" not in _task_properties(before)
            pairing.remove(a)
            assert _task_properties(linked)["device"]["enum"] == ["east", "west"]
            assert "device" in json.loads(linked._dispatch_delegate_task(pin))["error"]
            with _live_parent(repo, endpoint) as after:
                assert "device" not in _task_properties(after)


def test_device_grants_are_directional_and_invalid_pins_never_run_locally(tmp_path, model_peer):
    repo, east = _make_repo(tmp_path), tmp_path / "east"
    peers = {"incoming": {"accept": True}, "paused": {"url": "https://paused.example", "mode": "paused"},
             "west": {"url": "https://west.example"}}
    keys = {f"HERMES_CLUSTER_{name.upper()}_KEY": secrets.token_hex(32) for name in peers}
    endpoint = _config(east, repo, model_peer, "east", peers)
    with _profile(east, keys), _live_parent(repo, endpoint) as parent:
        tasks = [{"goal": "check the project"}]
        assert "device" in json.loads(parent._dispatch_delegate_task({"device": "west", "tasks": tasks}))["error"]
        assert _task_properties(parent)["device"]["enum"] == ["east", "west"]
        for unknown in (None, "", [], "typo", "paused", "incoming"):
            result = delegate_task(parent_agent=parent, tasks=[dict(tasks[0], device=unknown)])
            assert "device" in json.loads(result)["error"]
        for extra in ({"output_schema": {}}, {"images": ["screenshot.png"]}):
            result = parent._dispatch_delegate_task({"tasks": [dict(tasks[0], device="west", **extra)]})
            assert next(iter(extra)) in json.loads(result)["error"]
        assert not model_peer.requests
    with _profile(east, keys), _live_parent(repo, endpoint, tools=()) as restricted:
        assert "device" not in _task_properties(restricted)


@pytest.mark.asyncio
async def test_settings_links_take_effect_and_revoke_on_running_gateways(tmp_path, model_peer):
    repo, clone = _make_repo(tmp_path), tmp_path / "clone"
    _git(["clone", "-q", str(repo), str(clone)], tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    endpoint = _config(east, repo, model_peer, "east", None)
    _config(west, clone, model_peer, "west", None)
    tasks = [{"goal": "review the implementation"}, {"goal": "review the tests"}]

    async def run(parent, batch):
        raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=batch)
        return json.loads(raw)["results"]

    async with _gateway(east, "", peer="west") as (east_url, _), _gateway(west, "") as (west_url, _):
        a, b = _pair(east, west, repo, west_url, clone=clone, east_url=east_url)
        with _profile(east, {}), _live_parent(repo, endpoint) as parent:
            assert await asyncio.to_thread(pairing.check, a) == {"status": "ready"}
            assert [r["machine"] for r in await run(parent, tasks)] == ["east", "east"]
            pinned = [dict(tasks[0], device="west"), dict(tasks[1], device="east")]
            results = await run(parent, pinned)
            assert [r["machine"] for r in results] == ["west", "east"]
            assert all(r["status"] == "completed" for r in results)
            with _profile(west, {}):
                pairing.remove(b)
            assert await asyncio.to_thread(pairing.check, a) == {"status": "offline"}
            refused, local = await run(parent, pinned)
            assert refused["route"]["refused"] and refused["api_calls"] == 0
            assert "device" in refused["error"]
            assert local["status"] == "completed" and local["machine"] == "east"
    assert len(model_peer.requests) == 5


@pytest.mark.asyncio
async def test_unlink_during_checkout_check_fences_pending_submissions(tmp_path, model_peer, monkeypatch):
    repo = _make_repo(tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    _config(east, repo, model_peer, "east", None)
    _config(west, repo, model_peer, "west", None)
    async with _gateway(west, "") as (url, _):
        _, b = _pair(east, west, repo, url)

        def revoke_while_checking(root):
            revision = project_revision(root)
            pairing.remove(b)
            return revision

        with _profile(east, {}), httpx.Client(timeout=5, trust_env=False) as client:
            cluster = membership()
            assert cluster is not None
            link = Link("east", cluster.peers["west"])
            data = _requirements(repo)
            monkeypatch.setattr(cluster_routes, "project_revision", revoke_while_checking)
            with pytest.raises(ValueError, match="Unauthenticated"):
                await asyncio.to_thread(link.request, client, f"jobs/{secrets.token_hex(16)}", data)
    assert not model_peer.requests


@pytest.mark.asyncio
async def test_unlink_on_sender_after_placement_never_sends_task(tmp_path, model_peer, monkeypatch):
    repo, east, west = _make_repo(tmp_path), tmp_path / "east", tmp_path / "west"
    endpoint = _config(east, repo, model_peer, "east", None)
    _config(west, repo, model_peer, "west", None)
    async with _gateway(west, "") as (url, _):
        a, _ = _pair(east, west, repo, url)
        with _profile(east, {}), _live_parent(repo, endpoint) as parent:
            original = Link.request

            def unlink_after_probe(link, client, path, data=None):
                reply = original(link, client, path, data)
                if path == "capacity":
                    with _profile(east, {}):
                        pairing.remove(a)
                return reply

            monkeypatch.setattr(Link, "request", unlink_after_probe)
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=[
                {"goal": "review first"}, {"goal": "review second", "device": "west"}])
            assert not pairing.state()
            assert len(model_peer.requests) == 1, raw
            assert json.loads(raw)["results"][1]["status"] != "completed", raw


@pytest.mark.asyncio
async def test_third_device_and_local_fallback(tmp_path, model_peer, monkeypatch):
    contacted = set()
    request = Link.request

    def observe(link, client, path, data=None):
        contacted.add(link.peer.name)
        return request(link, client, path, data)

    monkeypatch.setattr(Link, "request", observe)
    repo = _make_repo(tmp_path)
    homes = {k: tmp_path / k for k in ("east", "west", "north")}
    keys = {k: secrets.token_hex(32) for k in ("west", "north")}
    async with AsyncExitStack() as stack:
        peers = {}
        for name, key in keys.items():
            _config(homes[name], repo, model_peer, name, {"east": {"accept": True}})
            url, _ = await stack.enter_async_context(_gateway(homes[name], key))
            peers[name] = {"url": url}
        endpoint = _config(homes["east"], repo, model_peer, "east", peers, balance=True)
        scope = {f"HERMES_CLUSTER_{k.upper()}_KEY": v for k, v in keys.items()}
        with _profile(homes["east"], scope), _live_parent(repo, endpoint) as parent:
            tasks = [{"goal": f"inspect copy {i}"} for i in range(3)]
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=tasks)
            results = json.loads(raw)["results"]
            assert [r.get("route", {}).get("machine") for r in results] == [None, "west", "north"], raw
            assert all(r["status"] == "completed" for r in results), raw
            mixed = [*tasks[:2], dict(tasks[2], device="west")]
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=mixed)
            assert [r["machine"] for r in json.loads(raw)["results"]] == ["east", "north", "west"], raw
            # West has just one slot. Don't even disclose the project revision to the idle third device.
            contacted.clear()
            pins = [dict(task, device="west") for task in tasks[:2]]
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=pins)
            first, second = json.loads(raw)["results"]
            assert first["machine"] == "west" and first["status"] == "completed"
            assert second["route"]["refused"] and second["api_calls"] == 0
            assert contacted == {"west"}
            (repo / "uncommitted").write_text("only here", encoding="utf-8")
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=tasks[:2])
            assert all("route" not in r for r in json.loads(raw)["results"])
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=mixed[-1:])
            assert "device" in json.loads(raw)["error"], raw


@pytest.mark.asyncio
async def test_remote_terminal_starts_in_pinned_checkout_and_cli_recovers(tmp_path, model_peer, capsys, monkeypatch):
    wire = []
    original = Link.request

    lost = False

    def observe(link, client, path, data=None):
        nonlocal lost
        wire.append((path, data))
        reply = original(link, client, path, data)
        if path.endswith("/call") and reply.get("status") == "ok" and not lost:
            lost = True
            raise httpx.ReadTimeout("lost the reply after the write")
        return reply

    monkeypatch.setattr(Link, "request", observe)
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    model_peer.RequestHandlerClass = ToolPeer
    model_peer.command = "pwd && printf x >> result.txt"
    tools = ["file", "terminal"]
    _config(home, repo, model_peer, "west", {"east": {"accept": True}}, tools=tools)
    async with _gateway(home, key) as (url, _):
        east = tmp_path / "east"
        endpoint = _config(east, repo, model_peer, "east", {"west": {"url": url, "mode": "preferred"}},
                           tools=tools, balance=True)
        config = json.loads((east / "config.yaml").read_text())
        config["delegation"].update(model="home-model", base_url=endpoint, api_key="home-only-canary")
        (east / "config.yaml").write_text(json.dumps(config))
        with _profile(east, {"HERMES_CLUSTER_WEST_KEY": key}), _live_parent(repo, endpoint, tools) as parent:
            parser = argparse.ArgumentParser()
            build_peer_parser(parser.add_subparsers())
            check = parser.parse_args(["peer", "cluster", "west", "--check", "example"])
            assert await asyncio.to_thread(check.func, check) == 0
            assert json.loads(capsys.readouterr().out)["slots"] == 1
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, goal="Check the working directory",
                                          context="private task context")
            result = json.loads(raw)["results"][0]
            assert result["status"] == "completed", raw
            route = result["route"]
            args = parser.parse_args(["peer", "cluster", "west", route["job_id"]])
            capsys.readouterr()
            assert await asyncio.to_thread(args.func, args) == 0
            receipt = json.loads(capsys.readouterr().out)
            assert receipt["status"] == "completed"
            for private in ("Check the working directory", "private task context", "home-only-canary", endpoint, "home-model"):
                assert private not in json.dumps(wire)
            assert not {"result", "model", "provider"}.intersection(receipt)
            sent = [data for path, data in wire if path.endswith("/call")]
            assert len(sent) >= 2 and all(d == sent[0] and d["name"] == "terminal" for d in sent)
            calls = [r for r in model_peer.requests if "messages" in r]
            assert len(calls) == 2 and all(r["model"] == "home-model" for r in calls)
            assert "private task context" in json.dumps(calls[0])
            assert "process_manage" not in {t["function"]["name"] for t in calls[0].get("tools", [])}
    outputs = [m["content"] for r in model_peer.requests for m in r.get("messages", []) if m["role"] == "tool"]
    assert len(outputs) == 1 and _names_cwd(outputs[0], Path(route["workspace"]["path"])), outputs
    workspace = route["workspace"]
    assert not (repo / "result.txt").exists() and workspace["dirty"]
    assert _git(["show", workspace["archive"] + ":result.txt"], repo).stdout == "x"


@pytest.mark.asyncio
async def test_lost_worker_never_runs_the_command_at_home(tmp_path, model_peer, monkeypatch):
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    model_peer.RequestHandlerClass = ToolPeer
    marker = tmp_path / "fallback-must-not-run"
    model_peer.command = f"touch '{marker}'"
    tools = ["file", "terminal"]
    _config(home, repo, model_peer, "west", {"east": {"accept": True}}, tools=tools)
    async with _gateway(home, key) as (url, adapter):
        east = tmp_path / "east"
        endpoint = _config(east, repo, model_peer, "east", {"west": {"url": url}}, tools=tools)
        original = Link.request
        calls = []

        def drop(link, client, path, data=None):
            if path.endswith("/call"):
                calls.append((path, data))
                raise httpx.ReadTimeout("worker disconnected")
            return original(link, client, path, data)

        monkeypatch.setattr(Link, "request", drop)
        with _profile(east, {"HERMES_CLUSTER_WEST_KEY": key}), _live_parent(repo, endpoint, tools) as parent:
            raw = await asyncio.to_thread(delegate_task, parent_agent=parent, tasks=[{"goal": "inspect", "device": "west"}])
            result, = json.loads(raw)["results"]
            assert result["status"] == "failed" and "hermes peer cluster west" in result["error"], raw
            assert len(calls) == 2 and calls[0] == calls[1]
            assert not marker.exists()
            await async_wait_until(lambda: not adapter.active_agent_work_count(), timeout=5)


@pytest.mark.asyncio
async def test_worker_reclaims_checkout_when_home_goes_away(tmp_path, model_peer, monkeypatch):
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    _config(home, repo, model_peer, "west", {"east": {"accept": True}}, tools=["terminal"])
    monkeypatch.setattr(cluster_worker, "LEASE_SECONDS", 1.5)
    async with _gateway(home, key) as (url, adapter):
        link = Link("east", Peer("west", url, False, "auto", key.encode()))
        job = f"jobs/{secrets.token_hex(16)}"
        with httpx.Client(timeout=5, trust_env=False) as client:
            async def request(path, payload=None):
                return await asyncio.to_thread(link.request, client, path, payload)

            assert (await request(job, _requirements(repo)))["status"] == "running"
            await async_wait_until(lambda: any(w.cwd for w in adapter._shutdown_interruptible_agents.values()), timeout=5)
            for args in ({"command": "pwd &"}, {"command": "pwd", "background": True},
                         {"command": "pwd", "timeout": cluster_worker.FOREGROUND_MAX_TIMEOUT + 1}):
                call = {"name": "terminal", "args": args, "seq": 1}
                assert (await request(job + "/call", call))["status"] == "refused"
            assert (await request(job + "/heartbeat", {"tick": 1}))["status"] == "running"
            # Disappear during a real foreground command. Expiry must interrupt the
            # terminal thread, not just remove the job from the active roster.
            call = {"name": "terminal", "args": {"command": "sleep 12"}, "seq": 1}
            assert (await request(job + "/call", call))["status"] == "pending"
            await async_wait_until(lambda: not adapter.active_agent_work_count(), timeout=5)
            receipt = await request(job)
            assert receipt["status"] == "cancelled" and receipt["workspace"]["pruned"]
            assert (await request(job + "/heartbeat", {"tick": 1}))["status"] == "refused"


@pytest.mark.asyncio
async def test_native_stop_reaches_the_linked_worker(tmp_path, model_peer, monkeypatch):
    requests = []
    original = Link.request

    def track(link, client, path, data=None):
        requests.append((path, data is None))
        return original(link, client, path, data)

    monkeypatch.setattr(Link, "request", track)
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    model_peer.blocked, model_peer.release = threading.Event(), threading.Event()
    _config(home, repo, model_peer, "west", {"east": {"accept": True}})
    async with _gateway(home, key) as (url, adapter):
        east = tmp_path / "east"
        endpoint = _config(east, repo, model_peer, "east", {"west": {"url": url, "mode": "preferred"}})
        with _profile(east, {"HERMES_CLUSTER_WEST_KEY": key}), _live_parent(repo, endpoint) as parent:
            task = asyncio.create_task(asyncio.to_thread(
                delegate_task, parent_agent=parent, tasks=[{"goal": "BLOCK_FIFO", "device": "west"}]))
            try:
                assert await asyncio.to_thread(model_peer.blocked.wait, 12)
                live, = json.loads(delegate_task(action="list", parent_agent=parent))["subagents"]
                assert live["machine"] == "west" and not live["accepting_steer"]
                raw = delegate_task(action="stop", parent_agent=parent, subagent_id=live["subagent_id"])
                assert json.loads(raw)["status"] == "interrupt_requested", raw
                job = "jobs/" + live["job_id"]
                await async_wait_until(lambda: (job + "/stop", False) in requests, timeout=5)
                await async_wait_until(lambda: adapter.active_agent_work_count() == 0, timeout=5)
                stop = requests.index((job + "/stop", False))
                await async_wait_until(lambda: len(requests) > stop + 1, timeout=5)
                assert requests[stop + 1] == (job, True)
            finally:
                model_peer.release.set()
                result = json.loads(await asyncio.wait_for(task, 15))["results"][0]
            assert result["route"]["job_id"] == live["job_id"], result
            assert result["status"] == "interrupted", result
            assert json.loads(delegate_task(action="list", parent_agent=parent))["count"] == 0


@pytest.mark.asyncio
async def test_background_handle_preserves_both_hosts_for_replay(tmp_path, model_peer):
    repo = _make_repo(tmp_path)
    east, west = tmp_path / "east", tmp_path / "west"
    endpoint = _config(east, repo, model_peer, "east", None)
    _config(west, repo, model_peer, "west", None)
    async with _gateway(west, "") as (url, _):
        _pair(east, west, repo, url)
        with _profile(east, {}), _live_parent(repo, endpoint) as parent:
            tasks = [{"goal": "review the implementation"}, {"goal": "review the tests", "device": "west"}]
            handle = json.loads(await asyncio.to_thread(parent._dispatch_delegate_task, {"tasks": tasks}))
            await asyncio.to_thread(_completion, handle["delegation_id"])
            assert handle["placements"] == {
                "0": {"machine": "east", "remote": False},
                "1": {"machine": "west", "remote": True},
            }
            assert list(handle["cluster_jobs"]) == ["1"]


@pytest.mark.asyncio
async def test_background_handle_and_recovery_notice_identify_the_same_remote_job(tmp_path, model_peer):
    repo, home, key = _make_repo(tmp_path), tmp_path / "west", secrets.token_hex(32)
    model_peer.blocked, model_peer.release = threading.Event(), threading.Event()
    _config(home, repo, model_peer, "west", {"east": {"accept": True}})
    async with _gateway(home, key) as (url, _):
        east = tmp_path / "east"
        endpoint = _config(east, repo, model_peer, "east", {"west": {"url": url, "mode": "preferred"}})
        with _profile(east, {"HERMES_CLUSTER_WEST_KEY": key}), _live_parent(repo, endpoint) as parent:
            handle = json.loads(await asyncio.to_thread(
                parent._dispatch_delegate_task, {"tasks": [{"goal": "BLOCK_FIFO WS_SHARED", "device": "west"}]}))
            try:
                assert handle["status"] == "dispatched", handle
                assert await asyncio.to_thread(model_peer.blocked.wait, 12)
                job = handle["cluster_jobs"]["0"]
                assert job["machine"] == "west"
                with background._ledger_reader() as reader:
                    recoveries, _ = background._recoveries(reader.coordination, lambda *_: False, {})
                recovered, = recoveries
                assert recovered.event["cluster_jobs"] == handle["cluster_jobs"]
                recovery = format_process_notification(recovered.event)
                assert recovery and f"hermes peer cluster west {job['job_id']}" in recovery
            finally:
                model_peer.release.set()
            event = await asyncio.to_thread(_completion, handle["delegation_id"])
            assert event["results"][0]["route"]["job_id"] == job["job_id"]
            notice = format_process_notification(event)
            assert notice and "LOCAL_ACK_WS_SHARED" in notice and job["job_id"] in notice and "west" in notice, notice
            assert "west · remote" in async_delegation_display_text(event)


@pytest.mark.asyncio
async def test_routed_receiver_keeps_its_receipt_when_it_moves_to_a_dedicated_gateway(tmp_path, model_peer, monkeypatch):
    repo, root, key = _make_repo(tmp_path), tmp_path / "home", secrets.token_hex(32)
    (root / "profiles").mkdir(parents=True)
    home = root / "profiles" / "west"
    _config(home, repo, model_peer, "west", {"east": {"accept": True}})
    (home / ".env").write_text(f"HERMES_CLUSTER_EAST_KEY={key}\nOPENAI_API_KEY=test-model\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    adapter.gateway_runner = SimpleNamespace(config=GatewayConfig(multiplex_profiles=True))
    job = f"jobs/{secrets.token_hex(16)}"
    token = set_multiplex_context(True)
    try:
        async with TestServer(_make_app(adapter)) as server:
            url = str(server.make_url("/p/west"))
            link = Link("east", Peer("west", url, False, "auto", key.encode()))
            with httpx.Client(timeout=5, trust_env=False) as client:
                assert (await asyncio.to_thread(link.request, client, job + "/stop", {}))["status"] == "cancelled"
    finally:
        reset_multiplex_context(token)
        await adapter.disconnect()
    async with _gateway(home, key) as (url, _):
        link = Link("east", Peer("west", url, False, "auto", key.encode()))
        data = _requirements(repo)
        with httpx.Client(timeout=5, trust_env=False) as client:
            response = await asyncio.to_thread(link.request, client, job, data)
            assert response["status"] == "refused", response
    assert not model_peer.requests
