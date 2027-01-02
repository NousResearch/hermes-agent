"""A skill's credential file stays in a file-copying sandbox for its conversation, and only for that one.

Every turn is the real one (agent, tool dispatch, ``skill_view``, sync manager); the model and the transport are fakes.
"""

import json
import os
import shutil
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from terminal_backends import conversation_credentials, credential_files, file_sync
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.waiting import wait_until

CRED = "/root/.hermes/svc_cred.json"
LOAD = ToolCall("skill_view", {"name": "svc"})
COMMAND = ToolCall("read_file", {"path": "/nowhere"})  # stands for a command: the patched dispatch syncs before it


def _synced():
    return [e.host_path for e in file_sync.iter_sync_files() if e.remote_path == CRED]


class Sandbox:
    """One remote environment: what is on it, and the manager every command syncs through."""

    def __init__(self):
        self.files, self.seen = {}, []
        self.manager = file_sync.FileSyncManager(
            get_files_fn=lambda: [e for e in file_sync.iter_sync_files() if e.remote_path == CRED],
            upload_fn=lambda host, path: self.files.__setitem__(path, host),
            delete_fn=lambda paths: [self.files.pop(path, None) for path in paths], sync_interval=0.0)

    def command(self):
        self.manager.sync()
        self.seen.append(sorted(self.files))


@pytest.fixture
def chat(monkeypatch):
    """``chat(session_id, *replies)`` runs one turn; each COMMAND in it is a command in ``chat.sandbox``."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tools.registry import registry

    home = Path(os.environ["HERMES_HOME"])
    skill = home / "skills" / "svc"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: svc\ndescription: Service.\nrequired_credential_files:\n"
                                    "  - svc_cred.json\n---\n\nUse the service.\n", encoding="utf-8")
    (home / "svc_cred.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(credential_files, "_registered_files_var", ContextVar("files", default=None))
    replies, child_replies, agents = [], [], {}

    def respond(record):
        script = child_replies if "use the service account" in str(record["body"]["messages"][1]) else replies
        return script.pop(0) if script else Text("done")

    with FakeLLMServer(respond) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        db = open_persistence(profile_scope(home=home))

        def build(session_id, **attrs):
            agent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                            session_db=db, persistence=db, session_id=session_id, quiet_mode=True, platform="cli")
            vars(agent).update(attrs)
            return agent

        def run(session_id, *script, agent=None):
            agent = agent or agents.setdefault(session_id, build(session_id))
            replies[:] = [*script, Text("done")]
            agent.run_conversation("go")
            return agent

        run.sandbox, run.build, run.child_replies, run.home = Sandbox(), build, child_replies, home
        entry = registry.get_entry("read_file")
        monkeypatch.setattr(entry, "handler", lambda args, **kw: run.sandbox.command() or "{}")
        yield run


def test_the_file_is_there_on_every_command_and_on_the_next_turn(chat):
    chat("chat-a", COMMAND, LOAD, COMMAND, COMMAND, COMMAND)
    chat("chat-a", COMMAND)
    assert chat.sandbox.seen == [[], *[[CRED]] * 4]


def test_a_rebuilt_agent_of_the_same_conversation_keeps_it(chat):
    """``/model`` and a login drop the cached agent in the middle of a conversation."""
    chat("chat-a", LOAD)
    chat("chat-a", COMMAND, agent=chat.build("chat-a"))
    assert chat.sandbox.seen == [[CRED]]


def test_an_agent_reused_for_a_new_conversation_starts_without_it(chat):
    from gateway.slash_commands_session import _reset_process_scoped_tool_state

    agent = chat("chat-a", LOAD, COMMAND)
    gateway = threading.Thread(target=_reset_process_scoped_tool_state)  # /new, /reset and /branch clear from there
    gateway.start()
    gateway.join()
    agent.session_id = "chat-a-after-new"
    agent.reset_session_state()
    chat("", COMMAND, agent=agent)
    assert chat.sandbox.seen == [[CRED], []]


def test_another_conversation_does_not_get_it_on_its_list(chat):
    chat("chat-a", LOAD, COMMAND)
    first, chat.sandbox = chat.sandbox, Sandbox()  # each chat has a remote environment of its own
    chat("chat-b", COMMAND)
    chat("chat-a", COMMAND)
    assert chat.sandbox.seen == [[], [CRED]] and first.seen == [[CRED]]


@pytest.mark.parametrize("loader", ["parent", "child"])
def test_parent_and_subagent_keep_each_others_file(chat, loader):
    from agent.subagents import background

    spawn = ToolCall("delegate_task", {"tasks": [{"goal": "use the service account"}]})
    chat.child_replies[:] = [*([LOAD] if loader == "child" else []), COMMAND, COMMAND]
    chat("chat-a", *([LOAD, COMMAND] if loader == "parent" else []), spawn)
    wait_until(lambda: background.active_count() == 0 and not chat.child_replies, timeout=30)
    chat("chat-a", COMMAND, COMMAND)
    assert chat.sandbox.seen == [[CRED]] * (5 if loader == "parent" else 4)


def test_a_subagent_in_another_profile_gets_nothing_of_the_parents(chat, tmp_path):
    from agent.subagents.routes import delegated_profile_scope

    other = tmp_path / "other-home"
    other.mkdir()
    shutil.copy(chat.home / "config.yaml", other / "config.yaml")
    chat("chat-a", LOAD)
    with credential_files.bind_conversation("chat-a"):
        assert _synced() == [str((chat.home / "svc_cred.json").resolve())]
        with delegated_profile_scope(str(other)):
            assert _synced() == []


def test_a_file_registered_just_after_a_sync_does_not_wait_for_the_next_interval(chat):
    chat.sandbox.manager._sync_interval = 3600.0
    chat("chat-a", COMMAND, LOAD, COMMAND)
    assert chat.sandbox.seen == [[], [CRED]]


def _sync_now(sandbox, conversation):
    with credential_files.bind_conversation(conversation):
        sandbox.command()


def test_a_file_removed_by_a_sync_and_listed_again_is_sent_before_the_next_command(chat):
    """``/new`` on a kept connection, then the same skill again within the sync interval."""
    manager = chat.sandbox.manager
    chat("chat-a", LOAD, COMMAND)
    _sync_now(chat.sandbox, "chat-after-new")
    manager._sync_interval = 3600.0
    chat("chat-after-new", COMMAND, LOAD, COMMAND)
    assert chat.sandbox.seen == [[CRED], [], [], [CRED]]


@pytest.mark.parametrize("trouble", ["cannot be sent", "gone from the host"])
def test_a_file_that_cannot_be_there_does_not_force_a_sync_before_every_command(chat, trouble):
    scans, manager = [], chat.sandbox.manager
    files = manager._get_files_fn
    manager._get_files_fn = lambda: scans.append(1) or files()
    chat("chat-a", COMMAND, LOAD)
    manager._last_sync_time, manager._sync_interval = file_sync._monotonic(), 3600.0
    if trouble == "cannot be sent":
        manager._upload_fn = lambda *_: (_ for _ in ()).throw(OSError("disk full"))
    else:
        (chat.home / "svc_cred.json").unlink()
    before = len(scans)
    for _ in range(5):
        _sync_now(chat.sandbox, "chat-a")
    assert len(scans) - before == (1 if trouble == "cannot be sent" else 0)


def test_docker_mounts_do_not_change_during_a_conversation(chat, monkeypatch):
    """They are part of a container's identity and every chat of a profile shares it: see ``credential_mounts``."""
    from terminal_backends.docker import _readonly_skill_mount_args

    mounts = []
    monkeypatch.setattr(chat.sandbox, "command", lambda: mounts.append(_readonly_skill_mount_args(include_caches=False)))
    chat("chat-a", COMMAND, LOAD, COMMAND)
    assert mounts[0] == mounts[1]


def test_a_container_first_started_in_a_later_turn_has_an_auto_loaded_skills_file(chat, monkeypatch):
    """``skills.auto_load`` reads the skill once, while the first turn builds the system prompt."""
    from terminal_backends.docker import _readonly_skill_mount_args

    config = chat.home / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    config.write_text(text.replace("skills:\n", "skills:\n  auto_load: [svc]\n", 1), encoding="utf-8")
    mounts = []
    monkeypatch.setattr(chat.sandbox, "command", lambda: mounts.append(
        any(CRED in arg for arg in _readonly_skill_mount_args(include_caches=False))))
    chat("chat-a")
    chat("chat-a", COMMAND)
    with credential_files.bind_conversation("chat-b"):
        chat.sandbox.command()
    assert mounts == [True, False]


def test_an_agent_reused_for_a_new_conversation_keeps_only_its_auto_loaded_skills_file(chat):
    """``/new`` in the CLI: the agent has the text of ``skills.auto_load`` already and does not read the skill again."""
    config = chat.home / "config.yaml"
    text = config.read_text(encoding="utf-8-sig")
    config.write_text(text.replace("skills:\n", "skills:\n  auto_load: [svc]\n", 1), encoding="utf-8")
    other = chat.home / "other.json"
    other.write_text("{}", encoding="utf-8")
    agent = chat("chat-a", COMMAND)
    conversation_credentials.assign("chat-a", {(conversation_credentials.hermes_home_key(), "/other"): str(other)})
    agent.session_id = "chat-after-new"
    agent.reset_session_state()
    agent._invalidate_system_prompt()
    chat("", COMMAND, agent=agent)
    assert chat.sandbox.seen == [[CRED], [CRED]]
    with credential_files.bind_conversation("chat-after-new"):
        assert list(conversation_credentials.kept()) == [CRED]


@contextmanager
def _modal_gateway():
    made = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            made.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"id": "sandbox-1", "status": "terminated"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", made
    finally:
        server.shutdown()
        server.server_close()


def test_managed_modal_starts_without_a_skills_file_and_refuses_a_configured_one(chat, monkeypatch, caplog):
    from types import SimpleNamespace

    from terminal_backends import managed_modal

    started = []
    with _modal_gateway() as (origin, made):
        monkeypatch.setattr(managed_modal, "resolve_managed_tool_gateway", lambda vendor: SimpleNamespace(
            gateway_origin=origin, nous_user_token="t"))

        def start():
            try:
                managed_modal.ManagedModalEnvironment(image="python:3.11")
                started.append(True)
            except ValueError as exc:
                started.append(str(exc))

        monkeypatch.setattr(chat.sandbox, "command", start)
        with conversation_credentials.loading_for("chat-a"):  # as /svc does, before the turn
            credential_files.register_credential_file("svc_cred.json")
        try:
            chat("chat-a", LOAD, COMMAND)
            assert started == [True] and made.count("/v1/sandboxes") == 1
            assert sum("svc_cred.json" in r.getMessage() for r in caplog.records if r.levelname == "WARNING") == 1
            with (chat.home / "config.yaml").open("a", encoding="utf-8") as config:
                config.write("terminal:\n  credential_files: [svc_cred.json]\n")
            credential_files._config_files.clear()
            chat("chat-b", LOAD, COMMAND)  # a skill that declares it too does not lift the refusal
        finally:
            credential_files._config_files.clear()
    assert "credential-file passthrough" in started[1] and made.count("/v1/sandboxes") == 1
