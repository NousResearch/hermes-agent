"""A gateway chat's ``cd`` moves its scripts and relative file paths, through real tool dispatch.

A gateway turn binds the chat's session key (``agent:main:<platform>:dm:<chat>``) and dispatches
its tools with the session id as ``task_id``. The terminal recorded the chat's directory under the
session key while ``execute_code`` and the file tools looked it up under the task id, so after
``cd project`` they kept acting in the folder the chat started in. TUI and Desktop sessions use one
string for both, which is why this only showed in gateway chats.
"""

import json
import os
import types

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from model_tools import handle_function_call
from tests.tools._child_env_fixtures import child_env  # the fixture, taken by name below

_PRINT_CWD = {"code": "import os; print(os.getcwd())"}


class _GatewayChat:
    """One chat as a gateway turn runs it: its session key bound, its session id as the task id."""

    def __init__(self, chat_id, session_id):
        self.session_key, self.session_id = f"agent:main:telegram:dm:{chat_id}", session_id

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


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_a_gateway_chats_cd_moves_its_scripts_and_relative_file_paths(tmp_path):
    chat = _GatewayChat("101", "20261205_101010_aaaaaa")
    chat.cd("project")

    assert os.path.samefile(chat.script_directory(), tmp_path / "project")
    written = chat.call("write_file", {"path": "notes.txt", "content": "x"})
    assert (tmp_path / "project" / "notes.txt").read_text() == "x", written
    assert not (tmp_path / "notes.txt").exists()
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
        assert os.path.samefile(chat.call("terminal", {"command": "pwd"})["output"].strip(), directory)


@pytest.mark.platforms("posix")
@pytest.mark.usefixtures("child_env")
def test_code_that_names_a_record_from_outside_its_session_acts_on_that_record(tmp_path):
    """A session move, a parent reading its child's directory, and a cron run the chat started all
    run with the chat's key bound; none of them may read, move or drop the chat's own record."""
    from agent.subagents.resumable import _child_cwd
    from cron.scheduler import _CronRunScope
    from tools.terminal_tool import clear_session_cwd, get_session_cwd, record_session_cwd

    chat, other = _GatewayChat("301", "20261205_303030_aaaaaa"), _GatewayChat("302", "20261205_303030_bbbbbb")
    chat.cd("mine")
    other.cd("theirs")
    (tmp_path / "job").mkdir()
    token = set_current_session_key(chat.session_key)
    try:
        record_session_cwd("child-1", str(tmp_path / "theirs"), exact=True)  # a parent seeding its child
        child = _child_cwd(types.SimpleNamespace(child=types.SimpleNamespace(), child_task_id="child-1"))
        clear_session_cwd(other.session_key, exact=True)  # a session move drops the record it names
        cron = _CronRunScope({"workdir": str(tmp_path / "job")}, "job-1", "run-1")
        try:
            cron.enter()
            ran = json.loads(handle_function_call("terminal", {"command": "pwd"}, task_id=cron.task_id))
        finally:
            cron.exit()
    finally:
        reset_current_session_key(token)

    assert os.path.samefile(child, tmp_path / "theirs")
    assert get_session_cwd(other.session_key, exact=True) is None
    assert os.path.samefile(ran["output"].strip(), tmp_path / "job")  # the run's own directory, not the chat's
    assert os.path.samefile(chat.script_directory(), tmp_path / "mine")
    assert os.path.samefile(chat.call("terminal", {"command": "pwd"})["output"].strip(), tmp_path / "mine")
