---
sidebar_position: 5
title: "将 Hermes 作为 Python 库使用"
description: "将 AIAgent 嵌入你自己的 Python 脚本、Web 应用或自动化流水线——无需 CLI"
---

# 将 Hermes 作为 Python 库使用

Hermes 不仅仅是一个 CLI 工具。你可以直接导入 `AIAgent`，在自己的 Python 脚本、Web 应用或自动化流水线中以编程方式使用它。本指南将介绍具体方法。

---

## 安装

克隆 Hermes 并创建受支持的可编辑开发环境：

```bash
git clone https://github.com/NousResearch/hermes-agent.git
cd hermes-agent
source ./activate
```

在该检出目录中使用 `python your_app.py` 运行应用。Hermes 不发布用于 `requirements.txt` 安装的受支持 wheel 或源代码发行版。

:::tip
将 Hermes 作为库使用时，CLI 所需的环境变量同样必须设置。至少需要设置 `OPENROUTER_API_KEY`（若直接访问提供商，则设置 `OPENAI_API_KEY` 或 `ANTHROPIC_API_KEY`）。
:::

---

## 基本用法

使用 Hermes 最简单的方式是 `chat()` 方法——传入一条消息，返回一个字符串：

```python
from run_agent import AIAgent

agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    quiet_mode=True,
)
response = agent.chat("What is the capital of France?")
print(response)
```

`chat()` 在内部处理完整的对话循环——工具调用、重试等一切事务——并仅返回最终的文本响应。

:::warning
将 Hermes 嵌入自己的代码时，务必设置 `quiet_mode=True`。否则，agent 会打印 CLI 的加载动画、进度指示器及其他终端输出，从而干扰你的应用输出。
:::

---

## 完整对话控制

如需对对话进行更精细的控制，可直接使用 `run_conversation()`。它返回一个包含完整响应、消息历史和元数据的字典：

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    quiet_mode=True,
)

result = agent.run_conversation(
    user_message="Search for recent Python 3.13 features",
    task_id="my-task-1",
)

print(result["final_response"])
print(f"Messages exchanged: {len(result['messages'])}")
```

返回的字典包含：
- **`final_response`** — agent 的最终文本回复
- **`messages`** — 完整的消息历史（系统消息、用户消息、助手消息、工具调用）

（传入的 `task_id` 存储在 agent 实例上用于 VM 隔离，不会在返回字典中回显。）

你也可以传入自定义系统消息，覆盖该次调用的临时系统 prompt（提示词）：

```python
result = agent.run_conversation(
    user_message="Explain quicksort",
    system_message="You are a computer science tutor. Use simple analogies.",
)
```

---

## 配置工具集

使用 `enabled_toolsets` 或 `disabled_toolsets` 控制 agent 可访问的工具集：

```python
# 仅启用 Web 工具（浏览、搜索）
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    enabled_toolsets=["web"],
    quiet_mode=True,
)

# 启用除终端访问外的所有功能
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    disabled_toolsets=["terminal"],
    quiet_mode=True,
)
```

:::tip
当你需要一个功能最小化、受限的 agent 时（例如，仅用于研究机器人的 Web 搜索），使用 `enabled_toolsets`。当你需要大部分功能但需限制特定能力时（例如，在共享环境中禁用终端访问），使用 `disabled_toolsets`。
:::

---

## 多轮对话

通过将消息历史传回来维护多轮对话的状态：

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    quiet_mode=True,
)

# 第一轮
result1 = agent.run_conversation("My name is Alice")
history = result1["messages"]

# 第二轮——agent 记住了上下文
result2 = agent.run_conversation(
    "What's my name?",
    conversation_history=history,
)
print(result2["final_response"])  # "Your name is Alice."
```

`conversation_history` 参数接受上一次结果的 `messages` 列表。agent 会在内部复制该列表，因此你的原始列表不会被修改。

---

## 持久化编码会话

`conversation_history` 只存在于你的进程中：进程退出后，任务也就丢失了。对于需要在中断后继续的编码任务，应让本地 gateway 持有会话。gateway 是会话存储的唯一写入者，因此之后的 Python 进程（或终端中的 `hermes --resume <id>`）可以在同一个工作目录中继续同一个任务，所有轮次都完整保留。你的代码不会重放历史，也不会自己写入存储。

下面是一个完整的、带类型注解的脚本。`start` 在显式指定的目录中创建会话，`resume` 按精确 ID 重新连接，`send` 流式输出一轮回复，`cancel` 中断正在运行的轮次而不结束会话：

```bash
python durable_session.py start --cwd ~/src/myapp "Read the README and summarise it"
# session local-4f1c… cwd=/home/you/src/myapp prior_messages=0
python durable_session.py resume local-4f1c… "Now add a test for the parser"
python durable_session.py resume local-4f1c… "Refactor the CLI" --cancel-after 5   # 以 [interrupted] 结束
python durable_session.py show local-4f1c…   # 只读：打印最后保存的回复，不发送任何内容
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

在上文“安装”一节所述已激活的检出目录中运行 `python durable_session.py ...`。如果当前配置文件的 gateway 尚未运行，第一次连接会启动它；设置 `HERMES_HOME` 可指向其他配置文件。

- **提问。** 审批（approval）和澄清（clarify）请求交给 `ask` 处理。默认会立即拒绝（拒绝命令、跳过问题），因此无人值守运行既不会卡在提示上，也不会批准任何操作；加上 `--ask` 则从标准输入读取每个回答。`ask` 与事件循环并行运行：取消、连接断开、本轮结束、问题已在别处结算（`approval.settled` / `clarify.settled`）或其 `timeout_s` 时限用完（即 gateway 自身的审批/澄清超时：审批过期时不会发送结算事件，所以示例不会等它）都会结束待回答的问题；标准输入由守护线程读取，因此未回答的问题不会让进程无法退出。
- **有界等待。** 连接断开或 `idle_timeout` 秒内没有任何事件时（有问题待回答期间不计时，问题由 gateway 自行超时；最后一个待回答问题被回答、拒绝、结算或超过其 `timeout_s` 后，计时立即重新开始），`send` 会抛出 `TurnUnsettledError`。提示绝不会被重发：`show <id>` 只读地打印最后保存的回复，不提交任何内容（也可以用 `hermes --resume <id>` 打开）。
- **事件流落后。** 如果读取端落后，gateway 会撤销其订阅并发送 `session.replay_gap`。此时 `send` 会重新订阅（`session.resume`），并只读取一次该轮的回执（`prompt.receipt`，回复位于 `result.final_response`）：在中断期间已结束的一轮返回其保存的回复，仍在运行的一轮则从其 `message.complete` 取得完整回复。读取端脱离期间打开的问题不会再发送请求事件，因此 `session.resume` 列出的仍待回答的问题会交给同一个 `ask`（默认拒绝，绝不自动批准）；已交给 `ask` 的问题不会再问第二次。实时文本在中断处停止，只打印漏掉的部分，因此回复只出现一次，且不会重新提交任何内容。
- **仅限精确 ID。** `resume` 不会回退到标题匹配，也不会新建会话。当前配置文件没有的 ID（不存在，或属于其他配置文件）会抛出 `SessionNotFoundError`，且不会创建任何会话。
- **工作目录。** `cwd` 在创建会话时固定；每次恢复都在该目录中运行工具。恢复时不接受路由或目录覆盖。
- **取消。** `session.interrupt` 会停止正在运行的轮次。该提示仍保留在会话历史中，下一次 `send` 会在其基础上继续。
- **处处是同一个会话。** 该 ID 与 `hermes sessions list` 显示的一致，因此你也可以在 CLI、TUI 或桌面应用中打开该任务。

---

## 保存轨迹数据

启用轨迹保存，以 ShareGPT 格式捕获对话——适用于生成训练数据或调试：

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    save_trajectories=True,
    quiet_mode=True,
)

agent.chat("Write a Python function to sort a list")
# 以 ShareGPT 格式保存到 trajectory_samples.jsonl
```

每次对话以单行 JSONL 的形式追加写入，便于从自动化运行中收集数据集。

---

## 自定义系统 Prompt

使用 `ephemeral_system_prompt` 设置自定义系统 prompt，用于引导 agent 的行为，但**不会**保存到轨迹文件中（保持训练数据的整洁）：

```python
agent = AIAgent(
    model="anthropic/claude-sonnet-4",
    ephemeral_system_prompt="You are a SQL expert. Only answer database questions.",
    quiet_mode=True,
)

response = agent.chat("How do I write a JOIN query?")
print(response)
```

这非常适合构建专用 agent——代码审查员、文档撰写员、SQL 助手——全部使用相同的底层工具。

---

## 批量处理

如需并行运行大量 prompt，Hermes 提供了 `batch_runner.py`，它可管理并发的 `AIAgent` 实例并进行适当的资源隔离：

```bash
python batch_runner.py --input prompts.jsonl --output results.jsonl
```

每个 prompt 都有自己的 `task_id` 和隔离环境。如果需要自定义批处理逻辑，可以直接使用 `AIAgent` 构建：

```python
import concurrent.futures
from run_agent import AIAgent

prompts = [
    "Explain recursion",
    "What is a hash table?",
    "How does garbage collection work?",
]

def process_prompt(prompt):
    # 每个任务创建一个新的 agent 实例以保证线程安全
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
务必为**每个线程或任务创建一个新的 `AIAgent` 实例**。agent 维护着内部状态（对话历史、工具会话、迭代计数器），这些状态不是线程安全的，不能共享。
:::

---

## 集成示例

### FastAPI 端点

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

### Discord 机器人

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

### CI/CD 流水线步骤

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

## 关键构造函数参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `model` | `str` | `"anthropic/claude-opus-4.6"` | OpenRouter 格式的模型名称 |
| `quiet_mode` | `bool` | `False` | 抑制 CLI 输出 |
| `enabled_toolsets` | `List[str]` | `None` | 白名单指定工具集 |
| `disabled_toolsets` | `List[str]` | `None` | 黑名单指定工具集 |
| `save_trajectories` | `bool` | `False` | 将对话保存为 JSONL |
| `ephemeral_system_prompt` | `str` | `None` | 自定义系统 prompt（不保存到轨迹文件） |
| `max_iterations` | `int` | `500` | 每次对话的最大工具调用迭代次数 |
| `skip_context_files` | `bool` | `False` | 跳过加载 AGENTS.md 文件 |
| `skip_memory` | `bool` | `False` | 禁用持久化内存的读写 |
| `api_key` | `str` | `None` | API 密钥（回退到环境变量） |
| `base_url` | `str` | `None` | 自定义 API 端点 URL |
| `platform` | `str` | `None` | 平台提示（`"discord"`、`"telegram"` 等） |

---

## 重要说明

:::tip
- 如果不希望将工作目录中的 `AGENTS.md` 文件加载到系统 prompt 中，请设置 **`skip_context_files=True`**。
- 设置 **`skip_memory=True`** 可阻止 agent 读写持久化内存——推荐用于无状态 API 端点。
- `platform` 参数（如 `"discord"`、`"telegram"`）会注入平台特定的格式化提示，使 agent 适配其输出风格。
:::

:::warning
- **线程安全**：每个线程或任务创建一个 `AIAgent` 实例。切勿在并发调用中共享同一实例。
- **资源清理**：agent 在对话结束时会自动清理资源（终端会话、浏览器实例）。若在长期运行的进程中使用，请确保每次对话正常结束。
- **迭代限制**：默认的 `max_iterations=500` 较为宽松。对于简单的问答场景，建议适当降低该值（如 `max_iterations=10`），以防止工具调用循环失控并控制成本。
:::