"""``process.list`` / ``process.kill`` / ``process.stop`` on a gateway reach only the session's own profile."""
import json
import shlex
import sys
import time
import weakref

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import close_stores_under
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

_WAITS = f"{shlex.quote(sys.executable)} -c 'import threading; threading.Event().wait()'"


class _Agent:
    session_id = _current_task_id = "main"


@pytest.mark.asyncio
async def test_handed_over_job_belongs_to_the_profile_of_the_conversation(tmp_path, monkeypatch):
    """A subagent's handoff keys the job by the parent's bare session id. An API client names its session, so
    ``main`` of another profile has the same id: it must not list, stop or kill that job."""
    from agent.subagents.spawn import _register_subagent, _unregister_subagent
    from gateway import systemd_scope
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_api import bind_api_session
    from gateway.session_controls import AuthorityConnection
    from terminal_backends.process_registry import process_registry
    from tools.process_manage_tool import _handle_process

    monkeypatch.setattr(systemd_scope, "_SYSTEMD_SCOPE_AVAILABLE", False)
    root, homes = _reserve_homes(tmp_path, monkeypatch)
    process_ownership.reserve([home for _, home in homes])
    runner, job = None, None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        mine, other = runner.session_authorities.for_home(homes[1][1]), runner.session_authorities.launch
        for authority in (mine, other):
            seed_session(authority.persistence, "main", "api_server")
            bind_api_session(authority, "main")

        parent, child = _Agent(), _Agent()
        child._delegate_parent_ref = weakref.ref(parent)
        token = set_hermes_home_override(str(homes[1][1]))
        try:
            _register_subagent({"subagent_id": "sa-0-job", "parent_id": None, "depth": 0, "goal": "g", "model": "m",
                                "started_at": time.time(), "status": "running", "tool_count": 0, "agent": child})
            job = process_registry.spawn_local(_WAITS, task_id="sa-0-job", session_key=mine.sessions["main"].route)
            handed = json.loads(_handle_process(
                {"action": "handoff", "session_id": job.id, "data": "dev server"}, task_id="sa-0-job"))
            assert handed["status"] == "handed_off", handed
        finally:
            reset_hermes_home_override(token)
            _unregister_subagent("sa-0-job")

        async def call(authority, method, **params):
            connection = AuthorityConnection(authority, object(), {"user_id": "owner"}, operator=True)
            return await connection.dispatch({"jsonrpc": "2.0", "id": 1, "method": method,
                                              "params": {"session_id": "main", **params}})
        assert (await call(other, "process.list"))["result"]["processes"] == []
        await call(other, "process.kill", process_id=job.id)
        await call(other, "process.stop")
        assert not job.exited
        assert [p["session_id"] for p in (await call(mine, "process.list"))["result"]["processes"]] == [job.id]
        await call(mine, "process.kill", process_id=job.id)
        assert job.exited
    finally:
        if job is not None:
            process_registry.kill_process(job.id)
        for authority in list(getattr(runner, "session_authorities", None) or []):
            close_stores_under(authority.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(home)
