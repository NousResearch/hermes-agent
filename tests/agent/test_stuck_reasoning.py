"""A tool-call turn that got stuck in its reasoning is replayed without it; history and other turns are left alone."""

import json
import random
from copy import deepcopy

import pytest

from agent.message_sanitization import apply_reasoning_content_policy, reapply_reasoning_echo, reasoning_replay_route
from agent.stuck_reasoning import is_stuck_reasoning
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall

_PLAN = "The note should list two names. I will read it first, then report how many lines it has."
_COMMAND = 'python count_lines.py "data/note.txt" && echo DONE'
_ENGLISH = ["Go.", "Executing.", "Let me run it.", "OK, making the call.", "I'll run this now.", _COMMAND]
_NINE = [*_ENGLISH, "Here we go.", "Making the call.", "Let me execute it."]
_CHINESE = ["开始。", "执行。", "让我运行它。", "好的，现在调用工具。"]
_FENCED = ["Go.", "Let me run it.", "Executing.", f"```bash\n{_COMMAND}\n```"]


def _stuck(phrases, count=120, seed=3, sep="\n\n"):
    """Announcements in shuffled order: no exact period, the way a stuck reply reads."""
    rng = random.Random(seed)
    return sep.join([_PLAN, *phrases, *(rng.choice(phrases) for _ in range(count)), "The file is small, so one read is enough."])


@pytest.mark.parametrize("text", [
    _stuck(_ENGLISH), _stuck(_CHINESE), _stuck(_FENCED), _stuck(_ENGLISH[:5], sep="\n"), _stuck(["Let me go."]),
    _stuck(_NINE * 12, count=0),
    _stuck(_ENGLISH) + "\n\n" + "\n\n".join(f"Module {name} still needs a look." for name in ("alpha", "beta", "gamma")),
], ids=["english-with-command", "chinese", "fenced-command", "single-newlines", "one-line", "nine-lines-in-turn",
        "then-real-thoughts"])
def test_a_reply_that_keeps_announcing_is_stuck(text):
    assert is_stuck_reasoning(text)


_FUNCTION = "def area(w, h):\n    total = w * h\n    if total < 0:\n        raise ValueError('bad')\n    return total\n"
_DRAFT = "".join(f"The {part} of the letter stays the same.\n" for part in (
    "date", "greeting", "opening", "first point", "second point", "offer", "deadline", "thanks", "closing", "name"))


@pytest.mark.parametrize("text", [
    ("Let me revise it.\n" + _FUNCTION) * 60,
    ("Let me try again.\n```python\n" + _FUNCTION + "```\n") * 60,
    "| n/a | pending review. | none |\n" * 200,
    "- Check the logs.\n- Restart it.\n" * 100,
    "".join(f"- name: svc{i}\n  image: base\n  restart: always\n" for i in range(100)),
    "PASS\n" * 200,
    "Go.\n" * 9 + "PASS\n" * 60,
    "Then [3,1,2] is valid.\nThen [2,3,1] is valid.\n" * 100,
    "".join(f"第{i}步：检查模块的输入。\n" for i in range(200)),
    "".join(f"Verse {i} goes on.\nAnd the river runs home.\n" for i in range(100)),
    "\n".join(f"Let me write it.\n{'Weigh the next case. ' * i}" for i in range(1, 80)),
    _DRAFT * 12,
    "Next letter is s.\nMatch.\nNext letter is i.\nNot a match.\n" * 12,
], ids=["code", "fenced-code", "table", "bullets", "yaml", "log", "short-burst-then-log",
        "worked-data", "chinese-steps", "refrain", "scattered-phrase", "redrafted-passage", "short-trace"])
def test_healthy_repetition_is_not_stuck(text):
    assert not is_stuck_reasoning(text)


_LOOP = _stuck(_ENGLISH)
_SIGNED = [{"type": "reasoning.text", "text": _LOOP, "signature": "sig"}]


def _wire(source, provider, base_url, api_mode="chat_completions", model="m"):
    route = reasoning_replay_route(api_mode, provider, model, base_url)
    api_msg = deepcopy(source)
    apply_reasoning_content_policy(source, api_msg, route.pad, route.carriers)
    return api_msg


@pytest.mark.parametrize("provider, base_url, api_mode, model, details, expected", [
    ("custom", "http://127.0.0.1:8080/v1", "chat_completions", "m", None, {}),
    ("deepseek", "https://api.deepseek.com/v1", "chat_completions", "deepseek-v4-flash", None, {"reasoning_content": " "}),
    ("custom", "http://127.0.0.1:8080/v1", "chat_completions", "m", _SIGNED, {}),
    # A signature covers the exact text, so the whole turn stays verbatim.
    ("openrouter", "https://openrouter.ai/api/v1", "chat_completions", "m", _SIGNED,
     {"reasoning_content": _LOOP, "reasoning": _LOOP, "reasoning_details": _SIGNED}),
    ("kimi-coding", "https://api.kimi.com/coding", "anthropic_messages", "kimi-k3", None, {"reasoning_content": _LOOP}),
], ids=["local", "must-echo", "details-not-sent", "details-sent", "native-wire"])
def test_only_plain_text_sent_on_chat_completions_is_left_out(provider, base_url, api_mode, model, details, expected):
    source = {"role": "assistant", "content": _LOOP, "reasoning": _LOOP, "reasoning_content": _LOOP,
              "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": json.dumps(_LOOP)}}]}
    if details:
        source["reasoning_details"] = details
    stored = deepcopy(source)

    sent = _wire(source, provider, base_url, api_mode, model)

    assert {k: v for k, v in sent.items() if k.startswith("reasoning")} == expected
    assert (sent["content"], sent["tool_calls"]) == (stored["content"], stored["tool_calls"])
    assert source == stored
    route = reasoning_replay_route(api_mode, provider, model, base_url)
    assert reapply_reasoning_echo([sent], route.pad, route.carriers) == 0  # a retry sends the same bytes


@pytest.mark.parametrize("turn", [
    {"reasoning": _PLAN, "tool_calls": [{"id": "c1"}]},
    # Without a call the turn may hold nothing else, and later passes recognise it by its reasoning.
    {"reasoning": _LOOP},
], ids=["healthy", "no-tool-call"])
def test_other_turns_keep_their_reasoning(turn):
    sent = _wire({"role": "assistant", "content": "", **turn}, "custom", "http://127.0.0.1:8080/v1")

    assert sent["reasoning_content"] == turn["reasoning"]


@pytest.mark.parametrize("max_iterations", [8, 2], ids=["next-request", "iteration-limit-summary"])
def test_a_tool_loop_replays_no_stuck_reasoning_and_keeps_the_full_transcript(max_iterations):
    from run_agent import AIAgent

    script = [ToolCall("read_file", {"path": "missing-1.txt"}, reasoning=_LOOP),
              ToolCall("read_file", {"path": "missing-2.txt"}, reasoning=_PLAN), Text("Two lines.")]
    with FakeLLMServer(script) as llm:
        agent = AIAgent(model=MODEL_ID, provider="custom", base_url=llm.base_url, api_key="fixture",
                        api_mode="chat_completions", quiet_mode=True, skip_memory=True, skip_context_files=True,
                        enabled_toolsets=["file"], max_iterations=max_iterations)
        result = agent.run_conversation("How many lines does the note have?")

    def replayed(messages, key):
        return [m.get(key) for m in messages if m["role"] == "assistant" and m.get("tool_calls")]

    # The same in every request, so the cached prefix holds.
    sent = [replayed(request["body"]["messages"], "reasoning_content") for request in llm.requests]
    assert sent == [[], [None], [None, _PLAN]]
    assert replayed(result["messages"], "reasoning") == [_LOOP, _PLAN]
