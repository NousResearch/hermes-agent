"""Deterministic, public long-session request fixture (no user data).

Shapes mirror a serialized OpenAI-chat request Hermes sends on a long agent session:
system prompt, user turns, assistant turns with ``tool_calls`` + ``reasoning_content``,
``tool`` results of varying size (ASCII code/log text, some non-ASCII), persistence fields
(``message_uid``/``timestamp``) the session store stamps, and a tool schema list.
"""
from __future__ import annotations

import json
import random

_WORDS = ("def class return import self value result error path file line test agent model "
          "token cache context message tool call output status None True False").split()
_NONASCII = ("привет мир", "héllo wörld", "こんにちは世界", "مرحبا", "γειά σου")


def _text(rng: random.Random, n_words: int, non_ascii: bool = False) -> str:
    words = [rng.choice(_WORDS) for _ in range(n_words)]
    if non_ascii:
        words[rng.randrange(len(words))] = rng.choice(_NONASCII)
    lines, out = [], []
    for i, w in enumerate(words):
        out.append(w)
        if i % 12 == 11:
            lines.append(" ".join(out)); out = []
    lines.append(" ".join(out))
    return "\n".join(lines)


def build_messages(n_turns: int = 200, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    msgs: list[dict] = []
    for t in range(n_turns):
        msgs.append({"role": "user", "content": _text(rng, rng.randint(5, 60), t % 7 == 0),
                     "message_uid": f"u{t}", "timestamp": 1.7e9 + t})
        calls = rng.randint(1, 3)
        tcs: list[dict] = [{"id": f"call_{t}_{c}", "type": "function",
                "function": {"name": rng.choice(["terminal", "read_file", "search_files", "patch"]),
                             "arguments": json.dumps({"path": f"src/m{c}.py", "q": _text(rng, 8)})}}
               for c in range(calls)]
        msgs.append({"role": "assistant", "content": _text(rng, rng.randint(0, 40)),
                     "reasoning_content": _text(rng, rng.randint(20, 120)), "tool_calls": tcs,
                     "message_uid": f"a{t}", "timestamp": 1.7e9 + t + 0.5})
        for c, tc in enumerate(tcs):
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                         "content": _text(rng, rng.randint(50, 1500), t % 11 == 0),
                         "message_uid": f"t{t}_{c}"})
    return msgs


def build_tools(n: int = 40, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    return [{"type": "function", "function": {
        "name": f"tool_{i}", "description": _text(rng, rng.randint(20, 200)),
        "parameters": {"type": "object", "properties": {
            f"p{j}": {"type": "string", "description": _text(rng, 15)} for j in range(rng.randint(1, 6))}}}}
        for i in range(n)]


def build_ordinary(n: int = 50) -> list[dict]:
    """An ordinary chat: ``n`` short user/assistant rows with five read_file calls and their results."""
    msgs: list[dict] = [{"role": "user" if i % 2 == 0 else "assistant",
                         "content": f"{i} " + ("Can you check the date on that file?" if i % 2 == 0
                                               else "The file was updated earlier this week. " * 5)}
                        for i in range(n)]
    for i in range(1, n - 1, 10):
        msgs[i:i + 2] = [{"role": "assistant", "content": None, "tool_calls": [{
            "id": str(i), "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": f"file{i}.py"})}}]},
            {"role": "tool", "tool_call_id": str(i), "content": "def helper(): return 1\n" * 36 + str(i)}]
    return msgs


def api_copy(messages: list[dict]) -> list[dict]:
    """What the conversation loop does each iteration: shallow-copy every history dict and pop
    persistence fields, sharing the content strings."""
    out = []
    for m in messages:
        c = dict(m)
        c.pop("message_uid", None); c.pop("timestamp", None)
        out.append(c)
    return out
