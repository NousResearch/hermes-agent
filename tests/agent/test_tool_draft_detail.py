"""``tool.generating`` names what the call is about as soon as that argument is complete, on every wire."""
import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from agent.tool_draft_detail import ToolDraftDetails

FRAGMENTS = ['{"path": "/srv/app/rep', 'ort.md', '", "content": "# Re', 'port"}']

LINK = "https://usr:pwd@files.test/report?token=Demo0123456789&by=(O'Neil)#part"


def _chat(agent):
    def chunk(arguments=None, name=None, finish=None):
        calls = [NS(index=0, id="c1" if name else None, function=NS(name=name, arguments=arguments))] if not finish else None
        delta = NS(content=None, tool_calls=calls, reasoning_content=None, reasoning=None)
        return NS(choices=[NS(index=0, delta=delta, finish_reason=finish)], model="m", usage=None)

    client = MagicMock()
    client.chat.completions.create.return_value = iter(
        [chunk("", "write_file"), *map(chunk, FRAGMENTS), chunk(finish="tool_calls")])
    agent.api_mode, agent._interrupt_requested = "chat_completions", False
    agent._create_request_openai_client = lambda *a, **k: client
    agent._interruptible_streaming_api_call({"model": "m", "messages": []})


def _anthropic(agent):
    stream = MagicMock()
    stream.__iter__.side_effect = lambda *_: iter([
        NS(type="content_block_start", index=0, content_block=NS(type="tool_use", id="c1", name="write_file", input={})),
        *(NS(type="content_block_delta", index=0, delta=NS(type="input_json_delta", partial_json=f)) for f in FRAGMENTS),
        NS(type="message_stop")])
    stream.get_final_message.return_value = NS(
        content=[NS(type="tool_use", id="c1", name="write_file", input={})], stop_reason="tool_use",
        usage=NS(input_tokens=1, output_tokens=1))
    client = MagicMock()
    client.messages.stream.return_value.__enter__.return_value = stream
    client.messages.stream.return_value.__exit__.return_value = False
    agent.api_mode, agent._anthropic_client, agent._anthropic_api_key = "anthropic_messages", client, "k"
    agent._create_request_anthropic_client = lambda *a, **k: client
    agent._interruptible_streaming_api_call({"model": "m"})


def _responses(agent):
    from agent.codex_runtime import run_codex_stream
    item = NS(type="function_call", id="f1", call_id="c1", name="write_file", arguments="")
    client = MagicMock()
    client.responses.create.return_value = iter([
        NS(type="response.output_item.added", output_index=0, item=item),
        *(NS(type="response.function_call_arguments.delta", item_id="f1", output_index=0, delta=f) for f in FRAGMENTS),
        NS(type="response.completed", response=NS(id="r", status="completed", usage=None, output=None))])
    agent.api_mode = "codex_responses"
    run_codex_stream(agent, {"model": "m", "input": []}, client=client)


def _bedrock(agent):
    from agent.bedrock_adapter import stream_converse_with_callbacks
    stream_converse_with_callbacks({"stream": [
        {"contentBlockStart": {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "c1", "name": "write_file"}}}},
        *({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": {"input": f}}}} for f in FRAGMENTS),
        {"contentBlockStop": {"contentBlockIndex": 0}}, {"messageStop": {"stopReason": "tool_use"}},
    ]}, on_tool_start=agent._fire_tool_gen_started, on_tool_input=ToolDraftDetails(agent).feed)


@pytest.mark.parametrize("wire", [_chat, _anthropic, _responses, _bedrock])
def test_each_wire_announces_the_call_then_its_file(wire):
    from run_agent import AIAgent
    agent = AIAgent(api_key="k", base_url="https://example.com/v1", model="m", quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    seen = []
    agent.tool_gen_callback = lambda name: seen.append(name)
    agent.tool_gen_detail_callback = lambda name, detail: seen.append((name, detail))
    wire(agent)
    assert seen == ["write_file", ("write_file", "report.md")]


@pytest.mark.parametrize("tool, arguments, after, detail", [
    ("terminal", {"command": 'echo "\\" é'}, None, 'echo "\\" é'),
    ("delegate_task", {"tasks": [{"context": "goal", "goal": "Fix the login"}, {"goal": "Other"}]}, '"Fix the login"', "Fix the login"),
    ("mcp__skill_view", {"name": "plan"}, '"plan"', "plan"),
    ("write_file", {"content": '"path": "no.md"', "path": "a\\b.md"}, '"a\\\\b.md"', "b.md"),
    ("write_file", {"content": "x" * 5000, "path": "late.md"}, None, None),
    ("patch", {"edit": {"path": "nested.md"}}, None, None),
    ("web_extract", {"urls": [LINK, "https://b.test/2"], "char_limit": 9}, f'"{LINK}"', "files.test/report"),
    ("web_extract", {"urls": ["files.test/report?token=Demo0123456789"]}, None, None),
    ("browser_navigate", {"url": LINK}, None, "files.test/report"),
    ("browser_navigate", {"url": "https://usr:p wd@files.test/my report?q=a b&state=Demo0123456789"}, None, "files.test/my report"),
    ("web_extract", {"urls": ["https://files.test/cb?next=https://b.test&state=Demo0123456789"]}, 'Demo0123456789"', "files.test/cb"),
    ("web_search", {"query": f"compare {LINK} and a,{LINK}"}, None, "compare files.test/report and a,files.test/report"),
    ("web_search", {"query": f"open https://files.test/cb?next={LINK} or https://b.test/x,{LINK}"}, None,
     "open files.test/cb or b.test/x,"),
    ("web_search", {"query": "open https://files.test/s?q=two words&state=Demo0123456789"}, None, None),
    ("browser_exec", {"code": f"# Open {LINK}"}, None, "Open files.test/report"),
    ("browser_exec", {"code": "v='hunter2'\nnew_tab('https://files.test/?x=1')\nfill_input('#p', v)"}, None,
     "v='***' new_tab('files.test fill_input('***', v)"),
    ("web_search", {"query": f"post to https://discord.com/api/webhooks/{'1' * 18}/{'aB3' * 22}"}, None,
     f"post to discord.com/api/webhooks/{'1' * 18}/aB3aB3...3aB3"),
    ("write_file", {"path": LINK}, None, "report"),
    ("terminal", {"command": f"curl -H 'X-Api-Key: sk-{'z' * 40}' https://files.test/report?token=Demo0123456789"}, None,
     "curl -H 'X-Api-Key: ***' https://files.test/report?token=***"),
    ("mcp__files__fetch", {"url": LINK}, None, None),
])
def test_only_the_closed_argument_itself_is_shown(tool, arguments, after, detail):
    text, seen = json.dumps(arguments), []
    details = ToolDraftDetails(NS(_fire_tool_gen_detail=lambda _name, shown: seen.append((shown, sent))))
    for sent, char in enumerate(text, 1):  # one character per fragment: an open string is never reported
        details.feed("call", tool, char)
    closes = text.index(after) + len(after) if after else len(text) - 1
    assert seen == ([(detail, closes)] if detail else [])
