"""A gateway chat's ``cd`` moves its scripts and relative file paths, through real tool dispatch.

A gateway turn binds the chat's session key (``agent:main:<platform>:dm:<chat>``) and dispatches
its tools with the session id as ``task_id``. The terminal recorded the chat's directory under the
session key while ``execute_code`` and the file tools looked it up under the task id, so after
``cd project`` they kept acting in the folder the chat started in. TUI and Desktop sessions use one
string for both, which is why this only showed in gateway chats.
"""

import contextvars
import json
import os

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from model_tools import handle_function_call
from terminal_backends.lifecycle import cleanup_vm
from terminal_backends.workspace_paths import _ssh_remote_anchor
from tools.terminal_tool import _resolve_container_task_id
from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below

_PRINT_CWD = {"code": "import os; print(os.getcwd())"}


class _GatewayChat:
    """One chat as a gateway turn runs it: its session key bound, its session id as the task id."""

    def __init__(self, chat_id, session_id):
        self.session_key, self.session_id = f"agent:main:telegram:dm:{chat_id}", session_id

    def bound(self, fn, *args):
        """Run *fn* as code inside this chat's turn does: its session key bound, nothing leaking out."""
        def run():
            set_current_session_key(self.session_key)
            return fn(*args)
        return contextvars.copy_context().run(run)

    def call(self, tool, args):
        token = set_current_session_key(self.session_key)
        try:
            return json.loads(handle_function_call(tool, args, task_id=self.session_id, session_id=self.session_id))
        finally:
            reset_current_session_key(token)

    def cd(self, directory):
        moved = self.call("terminal", {"command": f"mkdir -p {directory} && cd {directory}"})
        assert moved["exit_code"] == 0, moved

    def script_directory(self):
        ran = self.call("execute_code", _PRINT_CWD)
        assert ran.get("status") == "success", ran
        return ran["output"].strip()

    def terminal_directory(self):
        return self.call("terminal", {"command": "pwd"})["output"].strip()


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_a_gateway_chats_cd_moves_its_scripts_and_relative_file_paths(tmp_path):
    chat = _GatewayChat("101", "20261205_101010_aaaaaa")
    chat.cd("project")

    assert os.path.samefile(chat.script_directory(), tmp_path / "project")
    written = chat.call("write_file", {"path": "notes.txt", "content": "x"})
    assert (tmp_path / "project" / "notes.txt").read_text() == "x", written
    assert not (tmp_path / "notes.txt").exists()
    for expire in (False, True):  # also after the idle cleanup dropped the terminal environment
        if expire:
            cleanup_vm(_resolve_container_task_id(chat.session_id))
        found = json.dumps(chat.call("search_files", {"pattern": "*.txt", "target": "files"}))
        assert "notes.txt" in found and "project/notes.txt" not in found, (expire, found)  # from where the chat is
    assert os.path.samefile(chat.bound(_ssh_remote_anchor, chat.session_id), tmp_path / "project")
    # Compression gives the chat a new session id: the directory is the chat's, not that id's.
    assert os.path.samefile(_GatewayChat("101", "20261205_111111_bbbbbb").script_directory(), tmp_path / "project")


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_each_gateway_chat_follows_its_own_cd_and_a_chat_that_never_moved_stays(tmp_path):
    first, second = _GatewayChat("201", "20261205_202020_aaaaaa"), _GatewayChat("202", "20261205_202020_bbbbbb")
    bystander = _GatewayChat("203", "20261205_202020_cccccc")
    first.cd("first")
    second.cd("second")  # the later cd must not move the chat that moved first, or the one that never did

    for chat, directory in ((first, tmp_path / "first"), (second, tmp_path / "second"), (bystander, tmp_path)):
        assert os.path.samefile(chat.script_directory(), directory)
        chat.call("write_file", {"path": "whose.txt", "content": chat.session_key})
        assert (directory / "whose.txt").read_text() == chat.session_key
        assert os.path.samefile(chat.terminal_directory(), directory)


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_code_inside_a_chats_turn_that_names_another_record_never_touches_the_chats_own(tmp_path):
    """Session moves, workspace unbinds, a parent seeding its child and a cron run the chat started
    all run with the chat's key bound and name some other record. Whatever key they name, and
    whatever they do to it, the chat's scripts and terminal stay where its ``cd`` left them."""
    from cron.scheduler import _CronRunScope
    from gateway.session_policy import unbind_turn_workspace
    from tools.terminal_tool import (
        clear_session_cwd, clear_task_env_overrides, get_session_cwd, record_session_cwd, register_task_env_overrides)

    chat, other = _GatewayChat("301", "20261205_303030_aaaaaa"), _GatewayChat("302", "20261205_303030_bbbbbb")
    chat.cd("mine")
    other.cd("theirs")
    mine, elsewhere = str(tmp_path / "mine"), str(tmp_path / "job")
    os.mkdir(elsewhere)

    def bound_workspace_of(key):  # a session bound to a workspace that IS the chat's directory, then unbound
        register_task_env_overrides(key, {"cwd": mine, "cwd_source": "session", "workspace_key": "w"})
        unbind_turn_workspace(key)

    def cron_run(key):  # a cron run the chat started: its own directory, its terminal moving in it
        scope = _CronRunScope({"workdir": elsewhere}, "job-1", key)
        try:
            scope.enter()
            ran = json.loads(handle_function_call("terminal", {"command": "pwd && cd /"}, task_id=scope.task_id))
            assert os.path.samefile(ran["output"].strip(), elsewhere), ran
        finally:
            scope.exit()

    names = (other.session_key, other.session_id, "child-1", "cron:job-1:run-1", "20261205_999999_ffffff")
    acts = (lambda key: record_session_cwd(key, elsewhere), lambda key: record_session_cwd(key, mine),
            get_session_cwd, clear_session_cwd, clear_task_env_overrides, bound_workspace_of, cron_run)
    for position, act in enumerate(acts):
        for name in names:
            chat.bound(act, name)
        assert os.path.samefile(chat.script_directory(), mine), position
        assert os.path.samefile(chat.terminal_directory(), mine), position
    # The record a caller names is the one it gets, also from inside the chat's turn.
    chat.bound(record_session_cwd, "child-1", elsewhere)
    assert chat.bound(get_session_cwd, "child-1") == elsewhere
