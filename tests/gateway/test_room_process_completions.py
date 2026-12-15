"""A terminal job belongs to the room turn that requested its completion."""
import asyncio
from dataclasses import asdict
from functools import partial
import json
import shlex
from types import SimpleNamespace

import pytest

from gateway import room_delegations
from gateway.config import Platform
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_finite import execute_finite_admission
from persistence_assembly import open_persistence, profile_scope
from terminal_backends import process_registry as process_module
from tests.fixtures.storage_seed import seed_session
from tools.terminal_tool_background import spawn_background_process


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("peer", [False, True], ids=["local", "linked-peer"])
async def test_notify_process_returns_only_to_the_exact_room_admission(monkeypatch, tmp_path, peer):
    registry = process_module.ProcessRegistry()
    monkeypatch.setattr(process_module, "process_registry", registry)
    release = tmp_path / "release"
    sid, output = "room-member", "process result for the original room turn"
    secret = "ghp_" + "Ab3dE5gH7jK9mN1pQ3sT5vX7zB9dF1hJ3kL5"
    command = f"while [ ! -f {shlex.quote(str(release))} ]; do sleep 0.1; done; printf '%s\n' {shlex.quote(output + ' ' + secret)}"
    platform = Platform.API_SERVER if peer else Platform.LOCAL

    async def execute(_authority, _ref, _row):
        tokens = set_session_vars(platform=platform.value, source="bot_room", session_key=sid,
                                  session_id=sid, chat_id=sid, async_delivery=not peer)
        try:
            return json.loads(await asyncio.to_thread(
                spawn_background_process, command=command, env=None, env_type="local",
                effective_task_id=sid, task_id=sid, session_key=sid, workdir=None, cwd=str(tmp_path),
                effective_pty=False, notify_on_complete=True, watch_patterns=None,
                approval_note=None, pty_disabled_reason=None))
        finally:
            clear_session_vars(tokens)

    monkeypatch.setattr("gateway.session_ingress.execute_admission", execute)
    scope = profile_scope(home=tmp_path / "member-home")
    launch_scope = profile_scope()
    session = None
    try:
        with open_persistence(scope) as store:
            seed_session(store, sid, "bot_room")
            epoch = store.runtime.begin_epoch(instance_id="room-run-target")
            settings = {"room_dispatch": {"thread_id": "original-room-thread"}}
            payload = {"text": "Run the background process"}
            principal, request_id = "room-owner", 'hosted:[{"room_id":"room","task_id":"task","thread_id":"original-room-thread","turn_id":"turn"},1]'
            if peer:
                principal, request_id = "api", "room:task:1"
                payload["api_turn_v1"] = {"settings": settings}
            store.admissions.admit(epoch=epoch, principal_id=principal, session_id=sid, request_id=request_id,
                                   payload=payload)
            row = store.admissions.claim(epoch=epoch, session_id=sid)
            authority = SimpleNamespace(profile_id=scope.profile_dir, persistence=store, sessions={
                sid: SimpleNamespace(source=SimpleNamespace(platform=platform)),
            })
            result = await execute_finite_admission(authority, SimpleNamespace(session_id=sid), asdict(row))
            session = registry.get(result["session_id"])
            ids = [session.id]
            origin = {"session_id": sid, "admission_id": row.admission_id}
            assert room_delegations.describe(store, **origin) == {"ready": False, "delegation_ids": ids}
            assert result.get("notify_on_complete") is True, result
            store.admissions.settle(epoch=epoch, admission_id=row.admission_id, generation=row.generation,
                                    outcome="completed")
            newer, _ = store.admissions.admit(epoch=epoch, principal_id="api", session_id=sid, request_id="later",
                                               payload={"text": "A later request on the same member"})
            release.touch()
            assert await asyncio.to_thread(session._completion_event.wait, 5)
            assert not registry.pending_watchers
            assert registry.completion_queue.empty()

        with open_persistence(scope) as reopened:
            assert room_delegations.describe(reopened, **origin) == {"ready": True, "delegation_ids": ids}
            assert room_delegations.describe(reopened, session_id=sid, admission_id=newer.admission_id) is None
            context = room_delegations.completion_context(reopened, **origin, delegation_ids=ids)
            assert output in context
            assert str(release) not in context
            assert secret not in context
            assert room_delegations.child_activity(reopened, **origin) == []
            assert reopened.coordination.take_replayable_completions() == ()
        with open_persistence(launch_scope) as launch:
            assert room_delegations.describe(launch, **origin) is None
    finally:
        release.touch()
        if session is not None:
            assert await asyncio.to_thread(session._completion_event.wait, 5)


@pytest.mark.platforms("posix")
def test_unlaunched_process_is_withdrawn_and_instant_exit_reports_once(monkeypatch, tmp_path):
    registry = process_module.ProcessRegistry()
    monkeypatch.setattr(process_module, "process_registry", registry)
    sid = "room-member"
    ref = SimpleNamespace(session_id=sid)
    launch = partial(spawn_background_process, command="printf owned-success", env=None, env_type="local",
                     effective_task_id=sid, task_id=sid, session_key=sid, workdir=None, cwd=str(tmp_path),
                     effective_pty=False, notify_on_complete=True, watch_patterns=["owned-success"],
                     approval_note=None, pty_disabled_reason=None, heartbeat_seconds=30)

    def cannot_start(*args, **kwargs):
        raise OSError("fixture: command could not launch")

    actual_spawn = registry.spawn_local

    def finish_before_return(*args, **kwargs):
        session = actual_spawn(*args, **kwargs)
        assert session._completion_event.wait(5)
        return session

    with open_persistence(profile_scope()) as store:
        seed_session(store, sid, "bot_room")
        epoch = store.runtime.begin_epoch(instance_id="room-run-target")
        store.admissions.admit(epoch=epoch, principal_id="owner", session_id=sid,
                               request_id="hosted:test", payload={"text": "launch a command"})
        row = store.admissions.claim(epoch=epoch, session_id=sid)
        origin = {"session_id": sid, "admission_id": row.admission_id}
        authority = SimpleNamespace(persistence=store, sessions={
            sid: SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL)),
        })
        with room_delegations.admission_scope(authority, ref, asdict(row)):
            with monkeypatch.context() as patch:
                patch.setattr(registry, "_spawn_job", cannot_start)
                refused = json.loads(launch())
            assert refused["exit_code"] == -1 and "session_id" not in refused
            assert room_delegations.describe(store, **origin) is None
            assert store.coordination.list_inflight_delegations() == ()
            monkeypatch.setattr(registry, "spawn_local", finish_before_return)
            finished = json.loads(launch())
        ids = [finished["session_id"]]
        assert finished["notify_on_complete"] is True
        assert finished["watch_patterns_ignored"] and finished["heartbeat_ignored"]
        assert room_delegations.describe(store, **origin) == {"ready": True, "delegation_ids": ids}
        context = room_delegations.completion_context(store, **origin, delegation_ids=ids)
        assert context.count("owned-success") == 1
        assert registry.completion_queue.empty() and not registry.pending_watchers
