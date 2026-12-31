"""Who is handed a gateway that is still logging in to its chat platforms: only a caller that asks, of the same code."""

import json

import pytest

from hermes_cli import gateway_runtime as runtime
from hermes_cli import gateway_runtime_cli as cli


def _payload(home, **over):
    return {"runtime_protocol": 1, "state": "starting", "capabilities": [], "early_attach": ["session-authority-v1"],
            "served_profiles": [{"home": str(home), "profile_id": str(home)}], "authority_epoch": 1,
            "instance_id": "i1", "api_origin": "http://127.0.0.1:4242", "supervisor": "none", "code_sha": "same", **over}


@pytest.fixture
def owner(tmp_path, monkeypatch):
    """A gateway that logs in for three looks, then is ready."""
    looks = []

    def look(home, *, timeout):
        looks.append(home)
        state = {"state": "ready", "capabilities": ["session-authority-v1"]} if len(looks) > 3 else {}
        return runtime._endpoint({**_payload(home), **owner_code, **state}, home)

    owner_code = {}
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", look)
    monkeypatch.setattr("hermes_cli.version_info.code_sha", lambda: "same")
    monkeypatch.setattr("hermes_cli.gateway_runtime_service.refresh_ready_owner_launcher", lambda *_a: None)
    return tmp_path, looks, owner_code


def test_only_a_caller_that_asks_gets_a_gateway_that_is_still_logging_in(owner):
    home, looks, _code = owner
    early = runtime.ensure_gateway_runtime(home, timeout=20, early=True)
    assert (early.state, early.reason_code, len(looks)) == ("starting", "early_attach", 1)
    assert runtime.attachable(early) and early.endpoint.api_origin == "http://127.0.0.1:4242"
    # Discovery itself never offers it, so service, update, cron and dashboard readers wait as before.
    seen = runtime._endpoint(_payload(home), home)
    assert seen.state == "starting" and seen.endpoint is None and not runtime.attachable(seen)
    looks.clear()
    assert runtime.ensure_gateway_runtime(home, timeout=20).state == "ready" and len(looks) == 4


def test_a_gateway_of_another_version_is_waited_for(owner):
    home, looks, code = owner
    code["code_sha"] = "other"
    assert runtime.ensure_gateway_runtime(home, timeout=20, early=True).state == "ready" and len(looks) == 4


@pytest.mark.parametrize("asks, no_replace, state", [("1", False, "starting"), (None, False, "ready"), ("1", True, "ready")])
def test_gateway_ensure_answers_early_only_when_desktop_asks(owner, monkeypatch, capsys, asks, no_replace, state):
    from types import SimpleNamespace
    if asks:
        monkeypatch.setenv("HERMES_GATEWAY_EARLY_ATTACH", asks)
    with pytest.raises(SystemExit):
        cli.cmd_gateway_ensure(SimpleNamespace(timeout="20", no_replace=no_replace))
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == state and payload["endpoint"]["instance_id"] == "i1" and "early" not in payload


def test_the_classic_cli_asks_for_it(monkeypatch):
    from contextlib import asynccontextmanager
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.gateway_connection import GatewayConnection
    asked = []

    @asynccontextmanager
    async def dial(**kwargs):
        asked.append(kwargs)
        raise GatewayClientError("no gateway in this test")
        yield

    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway", dial)
    with pytest.raises(GatewayClientError):
        GatewayConnection().call("runtime.describe")
    assert asked == [{"early": True}]


def test_a_worker_reaches_the_starting_gateway_that_started_it_but_waits_for_a_new_one(owner, monkeypatch):
    """A chat with --ignore-user-config runs in a worker process, which calls its gateway back."""
    from agent.runtime_session_store import WorkerOwnerStarting, WorkerRPC
    home, _looks, code = owner

    class Reached(Exception):
        pass

    def identify(*_a, **_k):
        raise Reached

    monkeypatch.setattr("hermes_cli.gateway_runtime_discovery.query_identify", identify)
    rpc = WorkerRPC(home)
    with pytest.raises(Reached):
        rpc._connection()
    code["instance_id"] = "successor"
    with pytest.raises(WorkerOwnerStarting):
        rpc._connection()


def test_a_sessions_only_gateway_is_never_offered(owner):
    """A full-gateway client replaces one once it is ready; attached early it would stay on it."""
    home, _looks, code = owner
    code["sessions_only"] = True
    assert runtime.ensure_gateway_runtime(home, timeout=20, idle_exit=True, early=True).state == "ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal, one_shot, marker, early", [
    (True, None, "", True), (True, True, "", False), (True, None, "1", False), (False, None, "", False)],
    ids=["person", "one-shot", "classic -q", "piped"])
async def test_only_a_person_at_a_terminal_attaches_early(monkeypatch, terminal, one_shot, marker, early):
    """A script has nobody to try again when its turn needs a bot that is still logging in."""
    from hermes_cli import gateway_client
    asked = []

    def ensure(_home, **kwargs):
        asked.append(bool(kwargs.get("early")))
        return runtime.GatewayDiscovery("absent")

    monkeypatch.setattr(runtime, "ensure_gateway_runtime", ensure)
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", marker)
    monkeypatch.setattr("sys.stdin.isatty", lambda: terminal, raising=False)
    with pytest.raises(gateway_client.GatewayClientError):
        async with gateway_client.connect_gateway(sessions_only=one_shot, early=True):
            pass
    assert asked == [early]


@pytest.mark.parametrize("state, reason, repaired", [
    ("ready", None, True), ("starting", "early_attach", True), ("starting", None, False), ("draining", "idle_exit", False)])
def test_an_early_owners_windows_launcher_is_repaired_too(monkeypatch, tmp_path, state, reason, repaired):
    from types import SimpleNamespace
    from hermes_cli import gateway_runtime_service as service
    calls = []
    monkeypatch.setattr(service, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr("hermes_cli.gateway_windows_store.refresh_dead_launcher", lambda *args: calls.append(args))
    endpoint = runtime._endpoint(_payload(tmp_path, state="ready", capabilities=["session-authority-v1"]), tmp_path).endpoint
    service.refresh_ready_owner_launcher(tmp_path, runtime.GatewayDiscovery(state, endpoint, reason_code=reason))
    assert bool(calls) is repaired
