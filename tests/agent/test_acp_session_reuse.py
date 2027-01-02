"""The built-in ACP client keeps one agent session per conversation when the agent can reopen it."""

import json
import sys
import textwrap

import pytest

from agent.acp_client import ACPClient

_AGENT = textwrap.dedent('''
    import json, os, sys
    log_path, caps = sys.argv[1], json.loads(sys.argv[2])
    for line in sys.stdin:
        message = json.loads(line)
        with open(log_path, "a") as log:
            log.write(line)
        method, result = message.get("method"), {}
        reply = {"jsonrpc": "2.0", "id": message.get("id")}
        if method == "initialize":
            result = {"protocolVersion": 1, "agentCapabilities": caps}
        elif method == "session/new":
            with open(log_path) as log:
                result = {"sessionId": "s%d" % sum('"session/new"' in entry for entry in log)}
        elif method in ("session/resume", "session/load") and os.path.exists(log_path + ".lost"):
            print(json.dumps({**reply, "error": {"code": -32002, "message": "unknown session"}}), flush=True)
            continue
        elif method == "session/prompt":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}}}}), flush=True)
        print(json.dumps({**reply, "result": result}), flush=True)
''')

RESUME = {"sessionCapabilities": {"resume": {}}}
SYSTEM = {"role": "system", "content": "be brief"}
FIRST = {"role": "user", "content": "first question"}
REPLY = {"role": "assistant", "content": "OK"}
SECOND = {"role": "user", "content": "second question"}


class _Agent:
    def __init__(self, tmp_path, capabilities):
        self.script = tmp_path / "agent.py"
        self.script.write_text(_AGENT)
        self.log = tmp_path / "wire.log"
        self.log.write_text("")
        self.cwd = str(tmp_path)
        self.capabilities = capabilities

    def ask(self, *messages):
        # A new client per call, as Hermes may build one per request.
        client = ACPClient(command=sys.executable, acp_cwd=self.cwd,
                           args=[str(self.script), str(self.log), json.dumps(self.capabilities)])
        return client.chat.completions.create(model="", messages=list(messages), timeout=30)

    def sent(self):
        frames = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [f for f in frames if f.get("method", "").startswith("session/")]

    def methods(self):
        return [f["method"] for f in self.sent()]

    def prompts(self):
        return [f["params"]["prompt"][0]["text"] for f in self.sent() if f["method"] == "session/prompt"]


@pytest.mark.parametrize("capabilities, method", [
    (RESUME, "session/resume"),
    ({"loadSession": True}, "session/load"),
])
def test_follow_up_reopens_the_session_and_sends_only_new_messages(tmp_path, capabilities, method):
    agent = _Agent(tmp_path, capabilities)
    agent.ask(SYSTEM, FIRST)
    agent.ask(SYSTEM, FIRST, REPLY, SECOND)
    assert agent.methods() == ["session/new", "session/prompt", method, "session/prompt"]
    assert agent.sent()[2]["params"]["sessionId"] == "s1"
    assert "second question" in agent.prompts()[1]
    assert "first question" not in agent.prompts()[1]


@pytest.mark.parametrize("follow_up", [
    (SYSTEM, {"role": "user", "content": "rewritten"}, REPLY, SECOND),
    (SYSTEM, FIRST),
    (SYSTEM, FIRST, {"role": "assistant", "content": "a different answer"}, SECOND),
    ({"role": "system", "content": "be verbose"}, FIRST, REPLY, SECOND),
], ids=["edited", "retried", "other-reply", "other-system-prompt"])
def test_history_that_does_not_extend_the_session_starts_a_new_one(tmp_path, follow_up):
    agent = _Agent(tmp_path, RESUME)
    agent.ask(SYSTEM, FIRST)
    agent.ask(*follow_up)
    assert agent.methods() == ["session/new", "session/prompt"] * 2
    assert follow_up[1]["content"] in agent.prompts()[1]


def test_agent_without_the_capability_keeps_one_session_per_call(tmp_path):
    agent = _Agent(tmp_path, {})
    agent.ask(SYSTEM, FIRST)
    agent.ask(SYSTEM, FIRST, REPLY, SECOND)
    assert agent.methods() == ["session/new", "session/prompt"] * 2
    assert "first question" in agent.prompts()[1]


def test_session_the_agent_lost_falls_back_to_the_full_history(tmp_path):
    agent = _Agent(tmp_path, RESUME)
    agent.ask(SYSTEM, FIRST)
    agent.log.with_name(agent.log.name + ".lost").touch()  # the agent forgets its sessions
    agent.ask(SYSTEM, FIRST, REPLY, SECOND)
    assert agent.methods()[2:] == ["session/resume", "session/new", "session/prompt"]
    assert "first question" in agent.prompts()[1]


def test_another_hermes_session_never_reuses_it(tmp_path):
    from gateway.session_context import set_current_session_id

    agent = _Agent(tmp_path, RESUME)
    set_current_session_id("conversation-one")
    agent.ask(SYSTEM, FIRST)
    set_current_session_id("conversation-two")
    agent.ask(SYSTEM, FIRST, REPLY, SECOND)
    assert agent.methods() == ["session/new", "session/prompt"] * 2


def test_saved_state_holds_no_message_text(tmp_path):
    from hermes_constants import get_hermes_home

    _Agent(tmp_path, RESUME).ask(SYSTEM, FIRST)
    saved = (get_hermes_home() / "acp_sessions.json").read_text(encoding="utf-8")
    assert "s1" in saved
    assert "first question" not in saved and "be brief" not in saved
