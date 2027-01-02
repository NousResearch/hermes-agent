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
python durable_session.py show local-4f1c…   # read-only: prints the last saved reply, sends nothing
```

```python title="durable_session.py"
"""A durable coding session driven through the local Hermes gateway.

    python durable_session.py start --cwd ~/src/myapp "Read the README and summarise it"
    python durable_session.py resume <session_id> "Now add a test for the parser" --ask
    python durable_session.py resume <session_id> "Refactor the CLI" --cancel-after 5
    python durable_session.py show <session_id>      # read-only: sends nothing

The gateway owns the session: it stores every turn, so a later process (or another
surface, such as `hermes --resume <id>`) continues the same task. Nothing here replays
history, resends a prompt, or writes the session store itself.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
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
    """The reply stream ended before the turn did. The prompt was NOT resent: read the result
    with ``show`` instead of sending it again."""


@dataclass
class TurnResult:
    text: str
    status: str  # "complete", "interrupted", ...
    recovered: bool = False  # True: the live stream fell behind; ``text`` is the saved reply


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
        self.running: bool = bool(snapshot.get("running"))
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

    def last_reply(self) -> str | None:
        """The newest saved assistant reply in the snapshot (read-only)."""
        for message in reversed(self.history):
            if message.get("role") == "assistant" and isinstance(message.get("content"), str) and message["content"]:
                return message["content"]
        return None

    async def send(self, text: str, on_delta: Callable[[str], None] | None = None, *,
                   ask: Ask = refuse, idle_timeout: float = 300.0) -> TurnResult:
        """Submit one prompt and stream its reply until the turn settles (completed or cancelled).

        ``ask`` answers the turn's approval and clarify questions (default: refuse them). It runs beside
        the event loop, so a cancel, a dropped connection or the question expiring still ends the wait.
        Raises ``TurnUnsettledError`` when the stream is lost or silent for ``idle_timeout`` seconds."""
        receipt = await self.client.rpc("prompt.submit", session_id=self.session_id,
                                        input_id=uuid.uuid4().hex, text=text)
        admission = receipt.get("admission_id")
        questions: dict[str, asyncio.Task[None]] = {}  # prompt_id -> answer being collected
        asked: set[str] = set()  # every question this turn already handed to ``ask``: never asked twice
        gap = False  # live text stops at a replay gap; the full reply comes with the completion
        reader: asyncio.Task | None = None

        def open_question(question: dict) -> None:
            if question["prompt_id"] not in asked:
                asked.add(question["prompt_id"])
                questions[question["prompt_id"]] = asyncio.create_task(self._answer(question["kind"], question, ask))

        try:
            while True:
                reader = reader or asyncio.ensure_future(self.client.events.get())
                # Wake on the next event OR on a question finishing; while one is open, its ``timeout_s`` (the
                # gateway's own question window) bounds the wait, and the idle deadline is back once none is.
                done, _ = await asyncio.wait({reader, *questions.values()}, return_when=asyncio.FIRST_COMPLETED,
                                             timeout=None if questions else idle_timeout)
                for prompt_id in [key for key, task in questions.items() if task.done()]:
                    del questions[prompt_id]
                if not done:
                    raise TurnUnsettledError(f"no event for {idle_timeout:g}s; the turn may still be running")
                if reader not in done:
                    continue
                event, reader = reader.result(), None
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
                    saved, still_open = await self._reattach(admission)
                    if saved is not None:
                        return saved
                    for question in still_open:  # opened while this reader was detached: no event will repeat it
                        open_question(question)
                    gap = True  # still running: its completion arrives on the new subscription
                    continue
                if kind in ("approval.request", "clarify.request"):
                    open_question({**payload, "kind": kind.split(".")[0]})
                    continue
                if kind in ("approval.settled", "clarify.settled"):  # answered elsewhere, or an expired clarify
                    if (task := questions.pop(payload.get("prompt_id"), None)) is not None:
                        task.cancel()
                    continue
                if (params.get("admission_id") or payload.get("admission_id")) != admission:
                    continue
                if kind == "message.delta" and on_delta and not gap:
                    on_delta(payload.get("text") or "")
                elif kind == "message.complete":
                    return TurnResult(payload.get("text") or "", payload.get("status") or "complete", recovered=gap)
        finally:  # the turn ended (or this wait did): stop reading and stop asking questions nobody will read
            for task in [reader, *questions.values()]:
                if task is not None:
                    task.cancel()

    async def _answer(self, kind: str, payload: dict, ask: Ask) -> None:
        try:  # an expired approval sends no settle event: stop waiting when the gateway's own window ends
            answer = await asyncio.wait_for(ask(kind, payload), payload.get("timeout_s"))
        except TimeoutError:
            print(f"\n[{kind} expired unanswered]", file=sys.stderr)
            return
        fence = {"session_id": self.session_id, "prompt_id": payload["prompt_id"],
                 "execution_generation": payload.get("execution_generation", self.generation)}
        try:
            if kind == "approval":  # anything but an offered choice is a denial
                await self.client.rpc("approval.respond", **fence,
                                      choice=answer if answer in payload.get("choices", ()) else "deny")
            else:
                await self.client.rpc("clarify.respond", **fence, answer=answer)
        except GatewayClientError as exc:  # the question expired or was answered elsewhere first
            print(f"\n[{kind} answer not taken: {exc}]", file=sys.stderr)

    async def _reattach(self, admission: str) -> tuple[TurnResult | None, list[dict]]:
        """After a replay gap: subscribe again, then read the turn's saved receipt once. Returns the saved
        result of a turn that ended in the gap (or None while it still runs) and the questions still open,
        which ``session.resume`` lists because their request events will not be sent again. Never resubmits."""
        snapshot = await self.client.rpc("session.resume", session_id=self.stored_session_id)
        receipt = await self.client.rpc("prompt.receipt", session_id=self.session_id,
                                        admission_id=admission, include_result=True)
        if receipt.get("status") in ("queued", "started"):
            return None, [q for q in snapshot.get("prompts") or () if q.get("kind") in ("approval", "clarify")]
        result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
        outcome = receipt.get("outcome") or "complete"
        if receipt.get("status") == "terminal" and (
                isinstance(result.get("final_response"), str) or outcome in ("cancelled", "interrupted", "failed")):
            return TurnResult(result.get("final_response") or "", outcome, recovered=True), []
        raise TurnUnsettledError(f"event stream fell behind (turn {receipt.get('status')})")

    async def cancel(self) -> None:
        """Interrupt the running turn; the session and its stored turns stay resumable."""
        await self.client.rpc("session.interrupt", session_id=self.session_id,
                              execution_generation=self.generation)


_stdin_lines: asyncio.Queue[str | None] | None = None


def _stdin_queue() -> asyncio.Queue[str | None]:
    """Lines typed on stdin. One daemon thread reads the raw descriptor, so an unanswered question is
    cancelled without a stuck read: nothing joins the thread and it never holds ``sys.stdin``'s lock."""
    global _stdin_lines
    if _stdin_lines is None:
        loop, lines = asyncio.get_running_loop(), asyncio.Queue()

        def pump() -> None:
            pending = b""
            try:
                while chunk := os.read(sys.stdin.fileno(), 4096):
                    *complete, pending = (pending + chunk).split(b"\n")
                    for line in complete:
                        loop.call_soon_threadsafe(lines.put_nowait, line.decode(errors="replace"))
                for item in (pending.decode(errors="replace"), None):  # EOF: last partial line, then None
                    loop.call_soon_threadsafe(lines.put_nowait, item)
            except RuntimeError:  # the event loop already closed: nobody is waiting for an answer
                pass

        threading.Thread(target=pump, name="stdin-answers", daemon=True).start()
        _stdin_lines = lines
    return _stdin_lines


async def ask_terminal(kind: str, payload: dict) -> str:
    """--ask: show the question and wait for one line on stdin (EOF is a refusal). Cancellable."""
    if kind == "approval":
        prompt = f"\napprove `{payload.get('command')}`? {'/'.join(payload.get('choices', []))}: "
    else:
        prompt = f"\n{payload.get('question')} {payload.get('choices') or ''}: "
    print(prompt, end="", file=sys.stderr, flush=True)
    lines = _stdin_queue()
    line = await lines.get()
    if line is None:
        lines.put_nowait(None)  # stdin stays closed for later questions too
    return (line or "").strip() or ("deny" if kind == "approval" else "")


def owed(shown: str, final: str) -> str:
    """What is still owed of a recovered reply after ``shown`` of it streamed live, so it prints once."""
    head = shown.removeprefix("\n\n")
    for prefix in (head, head.rstrip()):
        if final.startswith(prefix):
            return final[len(prefix):]
    return f"\n[saved reply]\n{final}"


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
    show = sub.add_parser("show", help="read-only: print the last saved reply; submits nothing")
    show.add_argument("session_id")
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
        if args.command == "show":
            print(f"running={session.running}")
            print(session.last_reply() or "(no saved reply yet)")
            return 0
        if getattr(args, "cancel_after", None):
            asyncio.get_running_loop().call_later(args.cancel_after, lambda: asyncio.ensure_future(session.cancel()))
        shown: list[str] = []

        def on_delta(text: str) -> None:
            shown.append(text)
            print(text, end="", flush=True)

        try:
            result = await session.send(args.prompt, on_delta=on_delta,
                                        ask=ask_terminal if args.ask else refuse, idle_timeout=args.idle_timeout)
        except TurnUnsettledError as exc:
            print(f"\nunsettled: {exc}. Not resent; `show {session.stored_session_id}` reads the saved reply "
                  f"once the turn ends (read-only).", file=sys.stderr)
            return 3
        if result.recovered:  # the stream fell behind: print what it missed, never the reply twice
            print(owed("".join(shown), result.text), end="")
        print(f"\n[{result.status}{', recovered from the saved receipt' if result.recovered else ''}]")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
```

Run it with `python durable_session.py ...` from the activated checkout described in [Installation](#installation). The first connection starts the gateway for the active profile if it is not already running; set `HERMES_HOME` to target another profile.

- **Exact id only.** `resume` never falls back to a title match or to a new session. An id this profile does not have (missing, or owned by another profile) raises `SessionNotFoundError`, and nothing is created.
- **Working directory.** `cwd` is fixed when the session is created; every resume runs tools there. Resume takes no route or directory overrides.
- **Cancel.** `session.interrupt` stops the running turn. The prompt stays in the session history and the next `send` continues from it.
- **Questions.** Approval and clarify requests go to `ask`. The default refuses them at once (denies the command, skips the question), so an unattended run never waits on a prompt and never approves anything; `--ask` reads each answer from stdin. `ask` runs beside the event loop: a cancel, a dropped connection, the turn ending, the question being settled elsewhere (`approval.settled` / `clarify.settled`) or its `timeout_s` window running out (the gateway's own approval/clarify timeout: an expired approval sends no settle event, so the example does not wait for one) ends the pending answer, and stdin is read by a daemon thread, so an unanswered question never keeps the process alive.
- **Bounded waits.** If the connection drops or nothing arrives for `idle_timeout` seconds (not counted while a question is open, since the gateway times questions out itself; the deadline restarts the moment the last open question is answered, refused, settled or past its `timeout_s`), `send` raises `TurnUnsettledError`. The prompt is never resent: `show <id>` prints the last saved reply without submitting anything (or open it with `hermes --resume <id>`).
- **Falling behind.** If this reader falls behind, the gateway drops its subscription and sends `session.replay_gap`. `send` then subscribes again (`session.resume`) and reads the turn's receipt once (`prompt.receipt`, reply in `result.final_response`): a turn that ended in the gap returns its saved reply, and one still running returns the full reply from its `message.complete`. A question that opened while the reader was detached sends no new request event, so the questions `session.resume` lists as still open go to the same `ask` (refused by default, never approved); one already handed to `ask` is not asked again. Live text stops at the gap and only the part it missed is printed, so the reply appears exactly once and nothing is resubmitted.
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
| `max_iterations` | `int` | `sys.maxsize` | Effectively unlimited tool-calling iterations unless you set a cap |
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
- **Iteration limits**: Pass a positive `max_iterations` (for example, `max_iterations=10` for a short Q&A task) to bound tool-calling iterations. This is not a dollar limit: the cost of one iteration varies.
:::
