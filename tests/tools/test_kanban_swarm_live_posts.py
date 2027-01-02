"""A running swarm worker hears its teammates as agents, and the user as the user."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.kanban_tools as kt
from agent import peer_messages
from gateway.session_contract import AdmissionReceipt, SessionActor, SessionRef
from gateway.session_kanban import run_task
from hermes_cli import kanban as kanban_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm
from persistence_assembly import profile_scope


class Worker:
    _execution_thread_id: int | None = 1  # a turn is running

    def __init__(self):
        self.steers: list[str] = []
        self.peers: list[str] = []

    def steer(self, text: str) -> bool:
        self.steers.append(text)
        return True


@pytest.fixture
def swarm(tmp_path, monkeypatch):
    """A swarm whose workers all run as profile ``default``, seen from inside its first worker."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_SESSION_ID", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_PROFILE", "default")
    monkeypatch.setattr(kt, "_comment_poll_last_attempt", 0.0)
    monkeypatch.setattr(kt, "_COMMENT_POLL_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(peer_messages, "deliver_to_running",
                        lambda agent, message: agent.peers.append(peer_messages.render(message)) or True)
    kb.init_db()
    with kbc.connect_closing() as conn:
        created = create_swarm(conn, goal="g", workers=[SwarmWorkerSpec("default", t, t) for t in ("one", "two")],
                               verifier_assignee="default", synthesizer_assignee="default")
    return created


def _as_worker(monkeypatch, task_id):
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)


def _cli_comment(card, text):
    assert kanban_cli._cmd_comment(argparse.Namespace(text=[text], max_len=None, author=None, task_id=card)) == 0


def test_teammates_post_reaches_a_running_worker_as_an_agent_message(swarm, monkeypatch):
    me, teammate = swarm.worker_ids
    worker = Worker()
    _as_worker(monkeypatch, me)
    assert kt.inject_new_comments_from_env(worker) is False  # earlier posts are in its context already

    for writer, text in ((teammate, "the API moved to v2"), (me, "my own note")):
        _as_worker(monkeypatch, writer)
        assert '"ok": true' in kt._handle_comment({"task_id": swarm.root_id, "body": text})
    _as_worker(monkeypatch, me)
    assert kt.inject_new_comments_from_env(worker) is True
    assert kt.inject_new_comments_from_env(worker) is False  # once
    [message] = worker.peers
    assert message.startswith("[AGENT MESSAGE from ") and teammate in message and "the API moved to v2" in message
    assert worker.steers == []


def test_only_a_persons_note_uses_the_users_channel(swarm, monkeypatch):
    me = swarm.worker_ids[0]
    worker = Worker()
    _as_worker(monkeypatch, me)
    kt.inject_new_comments_from_env(worker)

    monkeypatch.delenv("HERMES_KANBAN_TASK")
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    _cli_comment(me, "use the staging key")  # typed by the person, who shares the worker's profile name
    monkeypatch.setenv("HERMES_SESSION_ID", "s1")
    _cli_comment(me, "run from an agent's shell")
    _as_worker(monkeypatch, me)
    assert kt.inject_new_comments_from_env(worker) is True
    [steer], [message] = worker.steers, worker.peers
    assert "use the staging key" in steer and "agent's shell" not in steer
    assert "run from an agent's shell" in message


def test_a_command_without_a_terminal_is_not_taken_for_the_person(swarm, monkeypatch):
    """An agent's Docker or SSH shell has none of the local markers; neither has a person's pipe."""
    me = swarm.worker_ids[0]
    worker = Worker()
    _as_worker(monkeypatch, me)
    kt.inject_new_comments_from_env(worker)

    monkeypatch.delenv("HERMES_KANBAN_TASK")
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    _cli_comment(me, "from a container")
    with kbc.connect_closing() as conn:
        assert kb.list_comments(conn, me)[-1].origin is None
        assert "from a container" in kb.build_worker_context(conn, me)
    _as_worker(monkeypatch, me)
    kt.inject_new_comments_from_env(worker)
    assert worker.steers == []


def _post(card, text, writer):
    with kbc.connect_closing() as conn:
        kb.add_comment(conn, card, "default", text, origin=writer)


def _heard(worker, text):
    return sum(text in note for note in worker.peers + worker.steers)


def test_a_note_waits_until_the_turn_takes_it_and_is_given_once(swarm, monkeypatch):
    me, teammate = swarm.worker_ids
    worker = Worker()
    _as_worker(monkeypatch, me)
    kt.inject_new_comments_from_env(worker)
    take = peer_messages.deliver_to_running
    refused = ["first"]  # a Codex turn that cannot take a message yet says so once

    def deliver(agent, message):
        if agent._execution_thread_id is None or (refused and refused[0] in message.body):
            refused.clear()
            return False
        return take(agent, message)

    monkeypatch.setattr(peer_messages, "deliver_to_running", deliver)
    for text in ("first", "second"):
        _post(swarm.root_id, text, f"agent:{teammate}")
    for _ in range(3):
        kt.inject_new_comments_from_env(worker)
    assert [_heard(worker, text) for text in ("first", "second")] == [1, 1]

    worker._execution_thread_id = None  # between two turns of the same card
    _post(me, "from a teammate", f"agent:{teammate}")
    _post(me, "from the user", "user")
    kt.inject_new_comments_from_env(worker)
    assert [_heard(worker, text) for text in ("from a teammate", "from the user")] == [0, 0]
    worker._execution_thread_id = 1
    for _ in range(2):
        kt.inject_new_comments_from_env(worker)
    assert [_heard(worker, text) for text in ("from a teammate", "from the user")] == [1, 1]


def _admit(claim, workspace, monkeypatch) -> str:
    """The gateway takes the claim through ``run_task``, stopping where a worker would spawn; the prompt it built."""
    policies = []
    ref = SessionRef(str(workspace), "card-session")
    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", lambda name: str(workspace))
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {"model": {"default": "m", "provider": "custom"}})
    monkeypatch.setattr("gateway.session_local.create_local_session",
                        lambda *a, trusted_policy, **k: policies.append(trusted_policy) or ref)

    async def submit(*a, **k):
        return AdmissionReceipt("admission", ref, 1, "queued", None, 1, None)

    async def resume(*a):
        pass

    authority = SimpleNamespace(profile_id=str(workspace), submit=submit, persistence=SimpleNamespace(
        scope=profile_scope(home=workspace), sessions=SimpleNamespace(get=lambda sid: None)))
    actor = SessionActor("owner", str(workspace), frozenset({"session:create"}), "transport")
    asyncio.run(run_task(SimpleNamespace(authority=authority, actor=actor, native_owner=True, resume=resume), claim))
    return json.loads(policies[0].kanban_json)["context"]


def test_posts_written_while_the_worker_starts_reach_it_once(swarm, monkeypatch, tmp_path):
    """Between the gateway building the prompt and the worker's first look at the board."""
    me, teammate = swarm.worker_ids
    _post(swarm.root_id, "already in the prompt", f"agent:{teammate}")
    with kbc.connect_closing() as conn:
        conn.execute("UPDATE tasks SET workspace_path = ? WHERE id = ?", (str(tmp_path), me))
        task = kb.claim_task(conn, me)
        board = {"board": "default", "task_id": me, "run_id": task.current_run_id, "claim_lock": task.claim_lock}
    prompt = _admit(board, tmp_path, monkeypatch)
    assert "already in the prompt" in prompt
    _post(swarm.root_id, "posted while it started", f"agent:{teammate}")
    _post(me, "typed while it started", "user")

    worker = Worker()
    _as_worker(monkeypatch, me)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(board["run_id"]))
    for _ in range(2):
        kt.inject_new_comments_from_env(worker)
    assert [_heard(worker, text) for text in (
        "already in the prompt", "posted while it started", "typed while it started")] == [0, 1, 1]
