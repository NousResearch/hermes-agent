"""A Desktop viewer answers the original scheduled turn's native vault prompt."""
from __future__ import annotations

import asyncio
import json
import time
from contextvars import copy_context
from types import SimpleNamespace

import pytest

from agent.vault_backends import unlock
from cron import executions, jobs, scheduler
from gateway import session_cron
from gateway.config import Platform
from gateway.session_authority import admission_row
from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from gateway.session_cron_vault import pending_vault_unlock, run_for_unlock, scheduled_vault_scope
from gateway.session_events import SessionEvents
from gateway.session_local_recovery import local_adapter_map
from gateway.session_server_requests import open_requests, waiting
from tests.gateway.test_onboarding_on_the_authority import _Transport, _request
from tests.waiting import async_wait_until
from tools import browser_vault_tool
from tools.approval_context import _no_user_can_answer

_PASSWORD = "fake-master-password"
_ORIGIN = "https://portal.example"


class _FakeManager:
    needs_unlock = True

    def __init__(self, backend):
        self.name, self.display_name = backend
        self.unlock_count = 0

    def is_unlocked(self):
        return unlock.is_unlocked(self.name)

    def unlock(self, password):
        assert password == _PASSWORD
        self.unlock_count += 1
        assert unlock.store_session_token(self.name, "fake-manager-session")


@pytest.mark.asyncio
@pytest.mark.usefixtures('authority_cwd_in_tmp')
@pytest.mark.parametrize("backend", [("bitwarden", "Bitwarden"), ("onepassword", "1Password")])
@pytest.mark.parametrize("moved", [False, True])
async def test_exact_running_cron_turn_resumes_from_native_desktop_prompt(owner, tmp_path, monkeypatch, backend, moved):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(owner, "_schedule", lambda ref: None)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {"model": {}, "platform_toolsets": {"cli": []}})
    owner.runner.adapters = {}
    owner.runner._adapter_for_source = lambda source: owner.runner.adapters.get(source.platform)
    owner.runner._cached_agent_for = lambda route: None
    owner.runner._peek_session_state = lambda route: None
    transport = _Transport()
    transport.desktop_local = True
    identity = {"user_id": "uid:1", "provider": "local", "profile_id": owner.profile_id,
                "instance_id": owner.instance_id, "native_bootstrap": True}
    connection = AuthorityConnection(owner, transport, identity, operator=True)
    desktop = SimpleNamespace(connection=connection, transport=transport, db=owner.persistence)
    monkeypatch.setattr("gateway.session_cron_vault.UNLOCK_TIMEOUT_S", 8)
    job = jobs.create_job(prompt="Check the portal", schedule="1h", model="test/model", desktop_vault_unlock=True)
    run_id = executions.create_execution(job["id"], source="tick")["id"]
    assert executions.mark_execution_running(run_id)
    fake = _FakeManager(backend)
    monkeypatch.setattr("agent.vault_backends.enabled_backends", lambda: [fake])
    page = browser_vault_tool._CheckedPage(_ORIGIN, session="portal-tab")
    current_page = [page]
    monkeypatch.setattr(browser_vault_tool, "_current_page_check", lambda task_id: current_page[0])
    trace = []

    def conversation(prompt, *, task_id):
        assert _no_user_can_answer(), "other unattended restrictions must stay in force"
        trace.append((task_id, "before"))
        result = json.loads(browser_vault_tool._handle_vault({"action": "unlock", "backend": fake.name}, task_id=task_id))
        trace.append((task_id, "after", result["success"]))
        assert fake.is_unlocked() is (not moved)
        return result

    def run_job(job, *, extra_prompt, execution_id, cancel_event):
        task_id = f"cron:{job['id']}:{execution_id}"
        scope = scheduler._CronRunScope(job, job["id"], execution_id)
        scope.enter()
        try:
            result = scheduler._run_agent_with_watchdog(
                SimpleNamespace(run_conversation=conversation), "Check the portal", job,
                job["id"], "portal audit", task_id, cancel_event,
            )
        finally:
            scope.exit()
        return True, "doc", json.dumps(result), None

    monkeypatch.setattr(scheduler, "run_job", run_job)
    try:
        admitted = await session_cron.operation(
            owner, "submit", {"job_id": job["id"], "request_id": run_id, "extra_prompt": None},
        )
        sid = admitted["session_id"]
        row = admission_row(desktop.db.admissions.claim(epoch=owner.epoch, session_id=sid))
        policy = local_adapter_map(owner)[Platform.LOCAL].policies[sid]
        task = asyncio.create_task(session_cron.execute(owner, SessionRef(owner.profile_id, sid), row, policy))
        stream = owner.sessions[sid].event_stream
        await async_wait_until(lambda: task.done() or waiting(stream, sid, "vault.unlock_prompt"), timeout=5)
        if task.done():
            pytest.fail(f"cron turn returned before requesting an unlock: {await task}")
        [request] = open_requests(stream, sid)
        projected = pending_vault_unlock(executions.get_execution(run_id), time.time())
        assert projected["session_id"] == sid
        assert (projected["backend"], projected["origin"]) == (fake.name, _ORIGIN)
        assert not stream.fanout.transports(), "the pending prompt must be discoverable before attach"

        # Even the owner's Desktop connection must attach to the exact scheduled session.
        reply = {"jsonrpc": "2.0", "id": request["id"], "result": {"value": _PASSWORD}}
        await desktop.connection.dispatch(reply)
        assert waiting(stream, sid, "vault.unlock_prompt")
        assert len(trace) == 1 and not fake.is_unlocked()

        resumed = await _request(desktop, 2, "session.resume", {"session_id": sid})
        assert "result" in resumed, resumed
        [renderer_request] = resumed["result"]["open_requests"]
        assert renderer_request == request
        assert request["params"] == {
            "session_id": sid, "backend": fake.name, "display_name": fake.display_name, "origin": _ORIGIN,
        }

        if moved:
            current_page[0] = browser_vault_tool._CheckedPage(_ORIGIN, session="another-tab")
        await desktop.connection.dispatch(reply)
        result = json.loads(await asyncio.wait_for(task, 5))
        assert result["success"] is (not moved)
        if moved:
            assert result["error_type"] == "unlock_page_changed"
        assert trace == [(trace[0][0], "before"), (trace[0][0], "after", not moved)]
        assert (fake.unlock_count, fake.is_unlocked()) == (0 if moved else 1, False)
        assert pending_vault_unlock(executions.get_execution(run_id), time.time()) is None
        assert not open_requests(stream, sid)
        await desktop.connection.dispatch(reply)
        assert fake.unlock_count == (0 if moved else 1)
        assert _PASSWORD not in repr(desktop.transport.frames)
    finally:
        await asyncio.wait_for(desktop.connection.close(), timeout=5)


def test_private_token_is_fenced_on_scope_exit_and_profile_lock():
    assert unlock.store_session_token("bitwarden", "interactive")
    try:
        with unlock.private_unlocks():
            assert not unlock.is_unlocked("bitwarden")
            captured = copy_context()
            generation = unlock.begin_unlock("bitwarden")
            assert unlock.store_session_token("bitwarden", "scheduled", generation)
            assert unlock.get_session_token("bitwarden") == "scheduled"
        assert unlock.get_session_token("bitwarden") == "interactive"
        assert not captured.run(unlock.store_session_token, "bitwarden", "too-late", generation)
        with unlock.private_unlocks():
            generation = unlock.begin_unlock("onepassword")
            unlock.lock("onepassword")
            assert not unlock.store_session_token("onepassword", "locked", generation)
    finally:
        unlock.lock()


def test_job_opt_in_is_explicit_and_only_for_agent_jobs():
    ordinary = jobs.create_job(prompt="audit", schedule="1h")
    assert not ordinary.get("desktop_vault_unlock")
    with pytest.raises(ValueError, match="boolean"):
        jobs.update_job(ordinary["id"], {"desktop_vault_unlock": "true"})
    with pytest.raises(ValueError, match="agent-backed"):
        jobs.create_job(prompt="", schedule="1h", script="echo hi", no_agent=True, desktop_vault_unlock=True)
    job = jobs.update_job(ordinary["id"], {"desktop_vault_unlock": True})
    assert job["desktop_vault_unlock"] is True
    assert jobs.update_job(job["id"], {"desktop_vault_unlock": False})["desktop_vault_unlock"] is False


def test_unanswered_cron_vault_request_expires_without_a_viewer(monkeypatch):
    monkeypatch.setattr("gateway.session_cron_vault.UNLOCK_TIMEOUT_S", 0.01)
    job = jobs.create_job(prompt="audit", schedule="1h", desktop_vault_unlock=True)
    run_id = executions.create_execution(job["id"], source="tick")["id"]
    assert executions.mark_execution_running(run_id)
    events = SessionEvents()
    authority = SimpleNamespace(sessions={"sid": SimpleNamespace(event_stream=events)})
    owner_execution = (authority, "sid", job["id"], run_id)
    with scheduled_vault_scope(owner_execution, job, "task", SimpleNamespace(), None):
        assert run_for_unlock("wrong-task", "bitwarden") is None
        run = run_for_unlock("task", "bitwarden")
        assert run.ask("bitwarden", "Bitwarden", _ORIGIN) == ""
        assert run.ask("bitwarden", "Bitwarden", _ORIGIN) == ""
    assert not open_requests(events, "sid")
    assert executions.get_execution(run_id)["vault_wait"] is None
