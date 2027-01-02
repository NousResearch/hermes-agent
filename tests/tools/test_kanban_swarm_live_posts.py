"""A running swarm worker hears its teammates as agents, and the user as the user."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.kanban_tools as kt
from agent import peer_messages
from hermes_cli import kanban as kanban_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm


class Worker:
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
