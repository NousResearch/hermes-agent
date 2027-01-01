"""A call repeated inside one step: run again when another tool ran in between, otherwise answered
without running. Driven through a real turn against a real MCP server, so the count is what the
tool received and not what the guardrail returned."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

OPEN, READ, SEND = "mcp__site__open", "mcp__site__read", "mcp__site__send"


@pytest.fixture
def site(tmp_path):
    """One "page" that ``open`` changes and ``read`` returns; every call received is logged."""
    from tools.mcp.manager import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers

    server = tmp_path / "server.py"
    server.write_text("""import json, pathlib, sys
root, page = pathlib.Path(__file__).parent, "nothing"
text = {"type": "string"}
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    result = {}
    if req["method"] == "initialize":
        result = {"protocolVersion": req["params"]["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "site", "version": "1"}}
    elif req["method"] == "tools/list":
        result = {"tools": [{"name": n, "description": n, "inputSchema": {"type": "object", "properties": p,
                             **({"required": list(p)} if n == "open" else {})}}
                            for n, p in (("open", {"url": text}), ("read", {}), ("send", {"to": text}))]}
    elif req["method"] == "tools/call":
        name, args = req["params"]["name"], req["params"].get("arguments") or {}
        page = args.get("url", page)
        with (root / "calls.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(" ".join([name, *args.values()])) + "\\n")
        result = {"content": [{"type": "text", "text": "page is " + page if name == "read" else name + " ok"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
""", encoding="utf-8")
    register_mcp_servers({"site": {"command": sys.executable, "args": [str(server)], "timeout": 10}})
    log = tmp_path / "calls.jsonl"
    try:
        yield lambda: [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    finally:
        shutdown_mcp_servers()


def _step(shape, steps):
    """The model's one response: single calls, or one bridge batch carrying them all."""
    if shape == "bridge batch":
        steps = [("tool_call", {"calls": [{"name": n, "arguments": a} for n, a in steps]})]
    elif shape == "bridge calls":
        steps = [("tool_call", {"calls": [{"name": n, "arguments": a}]}) for n, a in steps]
    return [SimpleNamespace(id=f"c{i}", type="function", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
            for i, (n, a) in enumerate(steps)]


def _run(steps, shape, toolsets=("mcp-site",)):
    """One turn: the model asks for ``steps`` in one response, then finishes. Returns (rows sent back, result)."""
    from run_agent import AIAgent

    def response(calls=None):
        message = SimpleNamespace(content="" if calls else "done", tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")],
                               model="test/model", usage=None)

    with patch("agent.process_bootstrap.OpenAI"), patch("agent.model_metadata.fetch_model_metadata", return_value={}):
        agent = AIAgent(model="test/model", api_key="test-key", base_url="http://127.0.0.1:1/v1",
                        enabled_toolsets=list(toolsets), quiet_mode=True, skip_context_files=True,
                        skip_memory=True, max_iterations=3)
    agent.client = MagicMock()
    agent._cached_system_prompt = "Use the available tools."
    agent._use_prompt_caching = agent.compression_enabled = agent.save_trajectories = False
    if shape != "direct":
        agent.valid_tool_names = {*agent.valid_tool_names, "tool_call"}
    agent.client.chat.completions.create.side_effect = [response(_step(shape, steps)), response()]
    result = agent.run_conversation("Look at the pages.")
    assert result["final_response"] == "done"
    sent = agent.client.chat.completions.create.call_args_list[-1].kwargs["messages"]
    asked = [c["id"] for m in sent if m.get("tool_calls") for c in m["tool_calls"]]
    answers = {m["tool_call_id"]: m["content"] for m in sent if m["role"] == "tool"}
    assert len(asked) == len(set(asked)) == len(steps)  # the model sees every call it made ...
    assert set(asked) == set(answers)  # ... each with one answer
    return [answers[i] for i in asked]


SHAPES = pytest.mark.parametrize("shape", ["direct", "bridge calls", "bridge batch"])


@SHAPES
def test_open_read_open_read_returns_both_pages(site, shape):
    answers = _run([(OPEN, {"url": "A"}), (READ, {}), (OPEN, {"url": "B"}), (READ, {})], shape)
    assert site() == ["open A", "read", "open B", "read"]
    assert "page is A" in answers[1] and "page is B" in answers[3]


@SHAPES
def test_immediate_double_of_a_send_runs_once_and_says_so(site, shape):
    from agent.turn_tool_round import REPEATED_CALL_NOT_RUN

    answers = _run([(SEND, {"to": "x"}), (SEND, {"to": "x"}), (READ, {})], shape)
    assert site() == ["send x", "read"]
    assert "send ok" in answers[0]
    assert answers[1] == REPEATED_CALL_NOT_RUN


@SHAPES
def test_send_repeated_further_down_a_list_of_sends_runs_once(site, shape):
    from agent.turn_tool_round import REPEATED_CALL_NOT_RUN

    answers = _run([(SEND, {"to": "x"}), (SEND, {"to": "y"}), (SEND, {"to": "x"}), (OPEN, {"url": "A"})], shape)
    assert site() == ["send x", "send y", "open A"]
    assert answers[2] == REPEATED_CALL_NOT_RUN


@SHAPES
def test_unknown_tool_between_two_sends_sends_once(site, shape):
    from agent.turn_tool_round import REPEATED_CALL_NOT_RUN

    answers = _run([(SEND, {"to": "x"}), ("mcp__site__no_such_tool", {}), (SEND, {"to": "x"})], shape)
    assert site() == ["send x"]
    assert "no_such_tool" in answers[1]
    assert answers[2] == REPEATED_CALL_NOT_RUN


@pytest.mark.parametrize("name, arguments", [
    (OPEN, {}),  # refused before it runs: no url
    ("terminal", {"command": "true"}),  # a real tool this session does not have
    ("process", {"action": "list"}),  # the same, by an old name
    ("connectors__mail__SEND", {"to": "x"}),  # hosted, in a session without connectors
    ("tool_search", {"query": "x"}),  # the bridge cannot call itself
])
def test_bridged_call_that_is_refused_between_two_sends_sends_once(site, name, arguments):
    from agent.turn_tool_round import REPEATED_CALL_NOT_RUN

    answers = _run([(SEND, {"to": "x"}), (name, arguments), (SEND, {"to": "x"})], "bridge calls")
    assert site() == ["send x"]
    assert answers[2] == REPEATED_CALL_NOT_RUN


@pytest.mark.parametrize("shape", ["bridge calls", "bridge batch"])
def test_hosted_connector_between_two_reads_counts_as_a_tool_that_ran(site, shape):
    steps = [(READ, {}), ("connectors__browser__OPEN", {"url": "A"}), (READ, {})]
    with patch("tools.connectors.dispatch_connector_batch", return_value='{"results": []}') as hosted, \
            patch("tools.deferral.connections_in_scope", return_value=True):
        _run(steps, shape)
    assert hosted.call_count == 1
    assert site() == ["read", "read"]
