---
sidebar_position: 5
title: "Using Hermes as a Python Library"
description: "Embed AIAgent in your own Python scripts, web apps, or automation pipelines — no CLI required"
---

# Using Hermes as a Python Library

Hermes isn't just a CLI tool. You can import `AIAgent` directly and use it programmatically in your own Python scripts, web applications, or automation pipelines. This guide shows you how.

---

## Installation

Clone Hermes and prepare its source environment through PM. The Bash recipe is:

```bash
git clone https://github.com/NousResearch/hermes-agent.git
cd hermes-agent
source ./activate
```

Run your application with `python your_app.py` from that activated checkout.
For PowerShell preparation or an independent interpreter, see the
[PM developer workflow](../reference/package-management.md#developer-workflow).
Hermes does not publish a supported wheel or source distribution for `requirements.txt` installs.

:::tip
The same environment variables used by the CLI are required when using Hermes as a library. At minimum, set `OPENROUTER_API_KEY` (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` if using direct provider access).
:::

---

## Basic Usage

The simplest way to use Hermes is the `chat()` method — pass a message, get a string back:

```python
from run_agent import AIAgent

agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    quiet_mode=True,
)
response = agent.chat("What is the capital of France?")
print(response)
```

`chat()` handles the full conversation loop internally — tool calls, retries, everything — and returns just the final text response.

:::warning
Always set `quiet_mode=True` when embedding Hermes in your own code. Without it, the agent prints CLI spinners, progress indicators, and other terminal output that will clutter your application's output.
:::

---

## Full Conversation Control

For more control over the conversation, use `run_conversation()` directly. It returns a dictionary with the full response, message history, and metadata:

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    quiet_mode=True,
)

result = agent.run_conversation(
    user_message="Search for recent Python 3.13 features",
    task_id="my-task-1",
)

print(result["final_response"])
print(f"Messages exchanged: {len(result['messages'])}")
```

The returned dictionary contains:
- **`final_response`** — The agent's final text reply
- **`messages`** — The complete message history (system, user, assistant, tool calls)

(The `task_id` you pass in is stored on the agent instance for VM isolation but isn't echoed back in the return dict.)

You can also pass a custom system message that overrides the ephemeral system prompt for that call:

```python
result = agent.run_conversation(
    user_message="Explain quicksort",
    system_message="You are a computer science tutor. Use simple analogies.",
)
```

---

## Configuring Tools

Control which toolsets the agent has access to using `enabled_toolsets` or `disabled_toolsets`:

```python
# Only enable web tools (browsing, search)
agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    enabled_toolsets=["web"],
    quiet_mode=True,
)

# Enable everything except terminal access
agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    disabled_toolsets=["terminal"],
    quiet_mode=True,
)
```

:::tip
Use `enabled_toolsets` when you want a minimal, locked-down agent (e.g., only web search for a research bot). Use `disabled_toolsets` when you want most capabilities but need to restrict specific ones (e.g., no terminal access in a shared environment).
:::

---

## Multi-turn Conversations

Maintain conversation state across multiple turns by passing the message history back in:

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    quiet_mode=True,
)

# First turn
result1 = agent.run_conversation("My name is Alice")
history = result1["messages"]

# Second turn — agent remembers the context
result2 = agent.run_conversation(
    "What's my name?",
    conversation_history=history,
)
print(result2["final_response"])  # "Your name is Alice."
```

The `conversation_history` parameter accepts the `messages` list from a previous result. The agent copies it internally, so your original list is never mutated.

---

## Durable Coding Sessions

`conversation_history` lives only in your process: when it exits, the task is gone. For a coding task that must survive an interruption, let the local gateway own the session instead. The gateway is the one writer of the session store, so a later Python process (or `hermes --resume <id>` in a terminal) continues the same task, in the same working directory, with every turn intact. Your code never replays history or writes the store itself.

The example below is a complete, typed script. `start` creates a session in an explicit directory, `resume` reattaches by exact id, `send` streams one turn, and `cancel` interrupts the running turn without ending the session:

```bash
python durable_session.py start --cwd ~/src/myapp "Read the README and summarise it"
# session local-4f1c… cwd=/home/you/src/myapp prior_messages=0
python durable_session.py resume local-4f1c… "Now add a test for the parser"
python durable_session.py resume local-4f1c… "Refactor the CLI" --cancel-after 5   # ends with [interrupted]
```

```python title="durable_session.py"
"""A durable coding session driven through the local Hermes gateway.

    python durable_session.py start --cwd ~/src/myapp "Read the README and summarise it"
    python durable_session.py resume <session_id> "Now add a test for the parser" --ask
    python durable_session.py resume <session_id> "Refactor the CLI" --cancel-after 5

The gateway owns the session: it stores every turn, so a later process (or another
surface, such as `hermes --resume <id>`) continues the same task. Nothing here replays
history, resends a prompt, or writes the session store itself.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from hermes_cli.gateway_client import GatewayClient, GatewayClientError, connect_gateway

# Refusals that mean "this profile has no session with that id": never start a fresh one instead.
SESSION_REFUSALS = frozenset({"not_found", "permission_denied", "profile_mismatch"})
# A question the running turn asks: ("approval" | "clarify", event payload) -> your answer.
Ask = Callable[[str, dict], Awaitable[str]]


class SessionNotFoundError(LookupError):
    """The id is unknown to this profile's gateway (missing, or owned by another profile)."""


class TurnUnsettledError(RuntimeError):
    """The reply stream ended before the turn did. The prompt was NOT resent: resume the session to
    read the result instead of sending it again."""


@dataclass
class TurnResult:
    text: str
    status: str  # "complete", "interrupted", ...


async def refuse(kind: str, payload: dict) -> str:
    """Headless default: deny every approval and skip every question, so the turn never waits."""
    print(f"\n[{kind} refused: run with --ask to answer] {payload.get('command') or payload.get('question')}",
          file=sys.stderr)
    return "deny" if kind == "approval" else ""


class CodingSession:
    """One gateway session: ``start`` creates it in an explicit directory, ``resume`` reattaches by exact id."""

    def __init__(self, client: GatewayClient, snapshot: dict):
        self.client = client
        self.session_id: str = snapshot["session_id"]
        self.stored_session_id: str = snapshot["stored_session_id"]
        self.cwd: str | None = (snapshot.get("info") or {}).get("cwd")
        self.history: list[dict] = snapshot.get("messages", [])
        self.generation = snapshot.get("execution_generation")

    @classmethod
    async def start(cls, client: GatewayClient, *, cwd: str | Path) -> CodingSession:
        directory = Path(cwd).expanduser().resolve(strict=True)
        snapshot = await client.rpc("session.create", request_id=uuid.uuid4().hex, source="cli", cwd=str(directory))
        return cls(client, snapshot)

    @classmethod
    async def resume(cls, client: GatewayClient, session_id: str) -> CodingSession:
        try:
            snapshot = await client.rpc("session.resume", session_id=session_id)
        except GatewayClientError as exc:
            if str(exc) in SESSION_REFUSALS:
                raise SessionNotFoundError(f"{session_id}: {exc}") from None
            raise
        return cls(client, snapshot)

    async def send(self, text: str, on_delta: Callable[[str], None] | None = None, *,
                   ask: Ask = refuse, idle_timeout: float = 300.0) -> TurnResult:
        """Submit one prompt and stream its reply until the turn settles (completed or cancelled).

        ``ask`` answers the turn's approval and clarify questions (default: refuse them). Raises
        ``TurnUnsettledError`` when the stream is lost or silent for ``idle_timeout`` seconds."""
        receipt = await self.client.rpc("prompt.submit", session_id=self.session_id,
                                        input_id=uuid.uuid4().hex, text=text)
        admission = receipt.get("admission_id")
        while True:
            try:
                event = await asyncio.wait_for(self.client.events.get(), idle_timeout)
            except TimeoutError:
                raise TurnUnsettledError(f"no event for {idle_timeout:g}s; the turn may still be running") from None
            if isinstance(event, Exception):  # the connection dropped; the turn runs on in the gateway
                raise TurnUnsettledError(f"connection lost: {event}") from event
            if "id" in event:  # a request this client cannot answer (sudo, secret): refuse it at once
                await self.client.websocket.send(json.dumps({"jsonrpc": "2.0", "id": event["id"], "error": {
                    "code": -32000, "message": "prompt not answered"}}))
                continue
            params = event.get("params", {})
            if params.get("session_id") != self.session_id:
                continue
            self.generation = params.get("execution_generation", self.generation)
            kind, payload = params.get("type"), params.get("payload", {})
            if kind == "session.replay_gap":  # this reader fell behind: the gateway dropped its subscription
                return await self._settled(admission)
            if kind in ("approval.request", "clarify.request"):
                await self._answer(kind.split(".")[0], payload, ask)
                continue
            if (params.get("admission_id") or payload.get("admission_id")) != admission:
                continue
            if kind == "message.delta" and on_delta:
                on_delta(payload.get("text") or "")
            elif kind == "message.complete":
                return TurnResult(payload.get("text") or "", payload.get("status") or "complete")

    async def _answer(self, kind: str, payload: dict, ask: Ask) -> None:
        answer = await ask(kind, payload)
        fence = {"session_id": self.session_id, "prompt_id": payload["prompt_id"],
                 "execution_generation": payload.get("execution_generation", self.generation)}
        if kind == "approval":  # anything but an offered choice is a denial
            await self.client.rpc("approval.respond", **fence,
                                  choice=answer if answer in payload.get("choices", ()) else "deny")
        else:
            await self.client.rpc("clarify.respond", **fence, answer=answer)

    async def _settled(self, admission: str) -> TurnResult:
        """After a replay gap: read the turn's saved receipt once. Never resubmit."""
        receipt = await self.client.rpc("prompt.receipt", session_id=self.session_id,
                                        admission_id=admission, include_result=True)
        result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
        if receipt.get("status") == "terminal" and result.get("text") is not None:
            return TurnResult(result["text"], receipt.get("outcome") or "complete")
        raise TurnUnsettledError(f"event stream fell behind (turn {receipt.get('status')})")

    async def cancel(self) -> None:
        """Interrupt the running turn; the session and its stored turns stay resumable."""
        await self.client.rpc("session.interrupt", session_id=self.session_id,
                              execution_generation=self.generation)


async def ask_terminal(kind: str, payload: dict) -> str:
    """--ask: show the question and read the answer from stdin (EOF is a refusal)."""
    if kind == "approval":
        prompt = f"\napprove `{payload.get('command')}`? {'/'.join(payload.get('choices', []))}: "
    else:
        prompt = f"\n{payload.get('question')} {payload.get('choices') or ''}: "
    print(prompt, end="", file=sys.stderr, flush=True)
    line = await asyncio.to_thread(sys.stdin.readline)
    return line.strip() or ("deny" if kind == "approval" else "")


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--cwd", required=True)
    start.add_argument("prompt")
    resume = sub.add_parser("resume")
    resume.add_argument("session_id")
    resume.add_argument("prompt")
    resume.add_argument("--cancel-after", type=float, default=None)
    for command in (start, resume):
        command.add_argument("--ask", action="store_true", help="answer approvals and questions on stdin")
        command.add_argument("--idle-timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    async with connect_gateway() as client:
        try:
            if args.command == "start":
                session = await CodingSession.start(client, cwd=args.cwd)
            else:
                session = await CodingSession.resume(client, args.session_id)
        except SessionNotFoundError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        print(f"session {session.stored_session_id} cwd={session.cwd} prior_messages={len(session.history)}")
        if getattr(args, "cancel_after", None):
            asyncio.get_running_loop().call_later(args.cancel_after, lambda: asyncio.ensure_future(session.cancel()))
        try:
            result = await session.send(args.prompt, on_delta=lambda text: print(text, end="", flush=True),
                                        ask=ask_terminal if args.ask else refuse, idle_timeout=args.idle_timeout)
        except TurnUnsettledError as exc:
            print(f"\nunsettled: {exc}. Not resent; run `resume {session.stored_session_id}` to continue.",
                  file=sys.stderr)
            return 3
        print(f"\n[{result.status}]")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
```

Run it with `python durable_session.py ...` from the activated checkout described in [Installation](#installation). The first connection starts the gateway for the active profile if it is not already running; set `HERMES_HOME` to target another profile.

- **Exact id only.** `resume` never falls back to a title match or to a new session. An id this profile does not have (missing, or owned by another profile) raises `SessionNotFoundError`, and nothing is created.
- **Working directory.** `cwd` is fixed when the session is created; every resume runs tools there. Resume takes no route or directory overrides.
- **Cancel.** `session.interrupt` stops the running turn. The prompt stays in the session history and the next `send` continues from it.
- **Questions.** Approval and clarify requests go to `ask`. The default refuses them at once (denies the command, skips the question), so an unattended run never waits on a prompt and never approves anything; `--ask` reads each answer from stdin.
- **Bounded waits.** If the connection drops, the event stream falls behind (`session.replay_gap`), or nothing arrives for `idle_timeout` seconds, `send` raises `TurnUnsettledError`. The prompt is never resent: resume the session to see how the turn ended.
- **Same session everywhere.** The id is the one `hermes sessions list` shows, so you can open the task in the CLI, TUI or desktop app as well.

---

## Saving Trajectories

Enable trajectory saving to capture conversations in ShareGPT format — useful for generating training data or debugging:

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4.6",
    save_trajectories=True,
    quiet_mode=True,
)

agent.chat("Write a Python function to sort a list")
# Saves to trajectory_samples.jsonl in ShareGPT format
```

Each conversation is appended as a single JSONL line, making it easy to collect datasets from automated runs.

---

## Custom System Prompts

Use `ephemeral_system_prompt` to set a custom system prompt that guides the agent's behavior but is **not** saved to trajectory files (keeping your training data clean):

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    ephemeral_system_prompt="You are a SQL expert. Only answer database questions.",
    quiet_mode=True,
)

response = agent.chat("How do I write a JOIN query?")
print(response)
```

This is ideal for building specialized agents — a code reviewer, a documentation writer, a SQL assistant — all using the same underlying tooling.

---

## Batch Processing

For running many prompts in parallel, Hermes includes `batch_runner.py`. It manages concurrent `AIAgent` instances with proper resource isolation:

```bash
python batch_runner.py --input prompts.jsonl --output results.jsonl
```

Each prompt gets its own `task_id` and isolated environment. If you need custom batch logic, you can build your own using `AIAgent` directly:

```python
import concurrent.futures
from run_agent import AIAgent

prompts = [
    "Explain recursion",
    "What is a hash table?",
    "How does garbage collection work?",
]

def process_prompt(prompt):
    # Create a fresh agent per task for thread safety
    agent = AIAgent(
        model="anthropic/claude-sonnet-4",
        quiet_mode=True,
        skip_memory=True,
    )
    return agent.chat(prompt)

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    results = list(executor.map(process_prompt, prompts))

for prompt, result in zip(prompts, results):
    print(f"Q: {prompt}\nA: {result}\n")
```

:::warning
Always create a **new `AIAgent` instance per thread or task**. The agent maintains internal state (conversation history, tool sessions, iteration counters) that is not thread-safe to share.
:::

---

## Integration Examples

### FastAPI Endpoint

```python
from fastapi import FastAPI
from pydantic import BaseModel
from run_agent import AIAgent

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    model: str = "anthropic/claude-sonnet-4"

@app.post("/chat")
async def chat(request: ChatRequest):
    agent = AIAgent(
        model=request.model,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    response = agent.chat(request.message)
    return {"response": response}
```

### Discord Bot

```python
import discord
from run_agent import AIAgent

client = discord.Client(intents=discord.Intents.default())

@client.event
async def on_message(message):
    if message.author == client.user:
        return
    if message.content.startswith("!hermes "):
        query = message.content[8:]
        agent = AIAgent(
            model="anthropic/claude-sonnet-4",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            platform="discord",
        )
        response = agent.chat(query)
        await message.channel.send(response[:2000])

client.run("YOUR_DISCORD_TOKEN")
```

### CI/CD Pipeline Step

```python
#!/usr/bin/env python3
"""CI step: auto-review a PR diff."""
import subprocess
from run_agent import AIAgent

diff = subprocess.check_output(["git", "diff", "main...HEAD"]).decode()

agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    quiet_mode=True,
    skip_context_files=True,
    skip_memory=True,
    disabled_toolsets=["terminal", "browser"],
)

review = agent.chat(
    f"Review this PR diff for bugs, security issues, and style problems:\n\n{diff}"
)
print(review)
```

---

## Key Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `str` | `""` | Model in OpenRouter format (defaults to empty; resolved from your hermes config at runtime) |
| `quiet_mode` | `bool` | `False` | Suppress CLI output |
| `enabled_toolsets` | `List[str]` | `None` | Whitelist specific toolsets |
| `disabled_toolsets` | `List[str]` | `None` | Blacklist specific toolsets |
| `save_trajectories` | `bool` | `False` | Save conversations to JSONL |
| `ephemeral_system_prompt` | `str` | `None` | Custom system prompt (not saved to trajectories) |
| `max_iterations` | `int` | `500` | Max tool-calling iterations per conversation |
| `skip_context_files` | `bool` | `False` | Skip loading AGENTS.md files |
| `skip_memory` | `bool` | `False` | Disable persistent memory read/write |
| `api_key` | `str` | `None` | API key (falls back to env vars) |
| `base_url` | `str` | `None` | Custom API endpoint URL |
| `platform` | `str` | `None` | Platform hint (`"discord"`, `"telegram"`, etc.) |

---

## Important Notes

:::tip
- Set **`skip_context_files=True`** if you don't want `AGENTS.md` files from the working directory loaded into the system prompt.
- Set **`skip_memory=True`** to prevent the agent from reading or writing persistent memory — recommended for stateless API endpoints.
- The `platform` parameter (e.g., `"discord"`, `"telegram"`) injects platform-specific formatting hints so the agent adapts its output style.
:::

:::warning
- **Thread safety**: Create one `AIAgent` per thread or task. Never share an instance across concurrent calls.
- **Resource cleanup**: The agent automatically cleans up resources (terminal sessions, browser instances) when a conversation ends. If you're running in a long-lived process, ensure each conversation completes normally.
- **Iteration limits**: The default `max_iterations=500` is generous. For simple Q&A use cases, consider lowering it (e.g., `max_iterations=10`) to prevent runaway tool-calling loops and control costs.
:::
