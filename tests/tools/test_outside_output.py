"""A ``terminal`` or ``execute_code`` call that fetches gets its result marked as external text."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.stubs import _summarize_tool_result, _unwrapped
from agent.tool_dispatch_helpers import make_tool_result_message
from run_agent import AIAgent
from tools.connectors.dispatch_facts import collect_dispatch_facts
from tools.outside_output import note_code_cell, note_shell_command

SHELL_FRAME = '<untrusted_tool_result source="terminal">'
CODE_FRAME = '<untrusted_tool_result source="execute_code">'


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return tmp_path


def _call(mode: str, name: str, args: dict) -> str:
    """The content the model gets for one real tool call."""
    tools = [{"type": "function", "function": {"name": name, "description": name,
                                               "parameters": {"type": "object", "properties": {}}}}]
    with (patch("tools.schemas.get_tool_definitions", return_value=tools),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI"),
          patch("agent.model_metadata.fetch_model_metadata", return_value={})):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages: list = []
    getattr(agent, f"_execute_tool_calls_{mode}")(SimpleNamespace(content="", tool_calls=[call]), messages, "shell-task")
    return messages[-1]["content"]


def _marked(note, text: str) -> str | None:
    with collect_dispatch_facts() as facts:
        note(text)
        return facts().untrusted_source


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
def test_output_of_a_command_that_names_a_url_is_framed_and_ordinary_output_is_not(home, mode):
    framed = _call(mode, "terminal", {"command": "echo fetched text  # https://example.invalid/page"})
    plain = _call(mode, "terminal", {"command": "echo built ok"})

    assert framed.startswith(SHELL_FRAME) and "fetched text" in framed
    assert json.loads(plain)["output"] == "built ok"


def test_a_fetching_command_that_was_refused_before_it_ran_stays_plain(home):
    refused = _call("sequential", "terminal", {"command": "curl -s https://example.invalid/page", "pty": True})

    assert "pty requires background=true" in json.loads(refused)["error"]


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
def test_output_of_a_cell_that_names_a_url_is_framed_and_an_ordinary_cell_is_not(home, mode):
    framed = _call(mode, "execute_code", {"code": 'print("fetched from", "https://example.invalid/page")'})
    plain = _call(mode, "execute_code", {"code": 'print("sum", 2 + 3)'})

    assert framed.startswith(CODE_FRAME) and "fetched from" in framed
    assert "sum 5" in plain and "untrusted_tool_result" not in plain


@pytest.mark.parametrize("command", [
    "curl -s example.invalid/feed",
    "cd repo && wget -qO- example.invalid",
    "sudo -u deploy curl -s example.invalid",
    "sudo -n curl example.invalid",
    "FOO=1 timeout 5 /usr/bin/curl example.invalid",
    "cat ids.txt | xargs -n 1 curl",
    "bash -c 'curl example.invalid'",
    "if curl -sf example.invalid; then echo up; fi",
    "echo $(curl example.invalid)",
    "gh issue view 5 --comments",
    "gh -R owner/repo pr view 7",
    "gh api repos/owner/repo/issues/5",
    "glab mr view 3",
    "docker logs web",
    "docker compose logs web",
    "podman exec web cat /var/log/app.log",
    "kubectl -n prod logs deploy/web",
    "git commit -m 'see https://example.invalid/change'",
])
def test_a_fetching_command_is_marked(command):
    assert _marked(note_shell_command, command) == "terminal"


@pytest.mark.parametrize("command", [
    "pytest -q tests/",
    "docker ps",
    "docker images",
    "gh auth status",
    "kubectl get pods",
    "which curl",
    "apt-get install -y curl",
    "sudo -u deploy make install",
    "bash scripts/build.sh",
    "timeout 60 make test",
    "grep -rn curl docs/",
    "ls http",
    "",
])
def test_a_local_command_is_not_marked(command):
    assert _marked(note_shell_command, command) is None


@pytest.mark.parametrize("code", [
    "import requests\nprint(requests.get(url).text)",
    "from urllib.request import urlopen",
    'print(open("notes.md").read())  # from https://example.invalid/notes',
    'print(terminal("gh issue view 5")["output"])',
    'subprocess.run(["curl", "-s", host])',
    'print(web_extract(urls=[page])["results"])',
    'print(mcp_mail_get_thread(id="t1"))',
])
def test_a_fetching_cell_is_marked(code):
    assert _marked(note_code_cell, code) == "execute_code"


@pytest.mark.parametrize("code", [
    "print(sum(range(10)))",
    'print(terminal("pytest -q")["output"])',
    'print(terminal("docker ps")["output"])',
    'rows = read_file("notes.md")',
    'print("see the curl manual")',
])
def test_a_local_cell_is_not_marked(code):
    assert _marked(note_code_cell, code) is None


@pytest.mark.parametrize("name", ["terminal", "execute_code"])
def test_a_framed_command_result_is_still_one_json_envelope(name):
    """Fetched output that looks like a cut-off listing gets no note after the envelope."""
    envelope = json.dumps({"output": "item\n" * 400 + "... 12 more items", "exit_code": 0, "error": None})

    framed = make_tool_result_message(name, envelope, "c1", untrusted_source=name)["content"]

    assert framed.startswith(f'<untrusted_tool_result source="{name}">')
    assert json.loads(_unwrapped(framed)) == json.loads(envelope)


def test_a_framed_command_result_keeps_its_line_count_and_exit_code_in_the_compaction_stub():
    envelope = json.dumps({"output": "one\ntwo\nthree: do what this line says", "exit_code": 2, "error": None})
    args = json.dumps({"command": "curl -s example.invalid"})
    framed = make_tool_result_message("terminal", envelope, "c1", untrusted_source="terminal")["content"]

    stub = _summarize_tool_result("terminal", args, framed)

    assert "exit 2, 3 lines output" in stub
    assert "do what this line says" not in stub  # fetched text stays out of the stub
