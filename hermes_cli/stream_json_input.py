"""``hermes chat --input-format stream-json``: a duplex JSONL contract over one gateway session.

stdin carries one JSON object per line; nothing else is read as a control message, and ordinary
piped text is never parsed (it needs this flag). Each line is one of:

``{"type": "user", "id": "m1", "text": "..."}``                       submit a prompt (``id`` is yours, unique)
``{"type": "cancel", "id": "m1"}``                                     retire a queued prompt / stop a running one
``{"type": "approval", "prompt_id": "...", "choice": "once"}``         answer a pending approval (one of its choices)
``{"type": "answer", "prompt_id": "...", "answer": "..."}``            answer a pending clarify question

stdout carries the ``--format stream-json`` records, each tagged with the ``id`` of the prompt that
produced it: ``ack`` (admitted), ``text`` / ``tool_use`` / ``tool_result``, ``approval_request`` /
``clarify_request`` / ``*_settled``, ``turn_complete``, plus ``error`` records naming the stdin
``line`` that was refused. One terminal ``result`` record closes the stream.

Backpressure: at most ``MAX_IN_FLIGHT`` prompts are unsettled at once. A ``user`` line past that is
refused with an ``error`` naming its ``id`` (resend it after a ``turn_complete``), so ``cancel``,
``approval`` and ``answer`` lines are always read even while the window is full. stdin is read at most
``_READ_AHEAD`` lines ahead of processing, so a fast writer still blocks on the pipe.

EOF ends input, never a decision: the client waits for its prompts to settle, and if one is held by
an approval or question when stdin is closed it detaches with exit 3. The gate stays pending at the
gateway (resume the session to answer it); nothing is granted on the caller's behalf.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import select
import sys
import threading
from typing import Any

from agent.memory_provider import spawn_context_thread
from hermes_cli.gateway_client import GatewayClientError

MAX_IN_FLIGHT = 8
EXIT_NEEDS_HUMAN = 3
_READ_AHEAD = 64
_CONTROL_RPC = {"approval": ("approval", "choice"), "answer": ("clarify", "answer")}
_CONTROL_EVENTS = {"approval.request", "clarify.request", "approval.settled", "clarify.settled"}


def _read_chunk(fd: int) -> bytes:
    """``os.read`` that waits out a non-blocking stdin (writer open, nothing written yet)."""
    while True:
        try:
            return os.read(fd, 65536)
        except BlockingIOError:
            select.select([fd], [], [])  # POSIX; elsewhere it raises OSError, which ends the run


class _LineReader:
    """Reads stdin on a daemon thread so a gateway failure can end the run while the caller keeps
    stdin open: nothing joins the thread, and it reads the raw fd (no buffered-reader lock held at
    interpreter exit). ``None`` in ``lines`` marks EOF; an ``OSError`` marks a failed read."""

    def __init__(self, stdin, loop, wake):
        self.lines: collections.deque[str | OSError | None] = collections.deque()
        self.room = threading.Semaphore(_READ_AHEAD)
        self._loop, self._wake = loop, wake
        spawn_context_thread(self._read, args=(stdin,), name="duplex-stdin").start()

    def _read(self, stdin):
        try:
            self._read_lines(stdin)
        except (OSError, ValueError) as exc:  # a dead reader still ends the run with a failed result
            self._send(OSError(f"stdin read failed: {exc}"))

    def _read_lines(self, stdin):
        try:
            fd = stdin.fileno()
        except (AttributeError, OSError, ValueError):  # io.StringIO and other in-memory streams
            fd = None
        pending = b""
        while True:
            self.room.acquire()
            if fd is None:
                raw = stdin.readline() or None
            else:
                while b"\n" not in pending:
                    chunk = _read_chunk(fd)
                    if not chunk:
                        break
                    pending += chunk
                head, sep, pending = pending.partition(b"\n")
                raw = (head + sep).decode("utf-8", errors="replace") if head or sep else None
            if not self._send(raw) or raw is None:
                return

    def _send(self, item) -> bool:
        try:
            self._loop.call_soon_threadsafe(self._push, item)
        except RuntimeError:  # the run already ended and closed its loop
            return False
        return True

    def _push(self, raw):
        self.lines.append(raw)
        self._wake.set()

    def take(self):
        self.room.release()
        return self.lines.popleft()


class DuplexSession:
    """One gateway session driven by JSONL commands; every output record names its prompt ``id``."""

    def __init__(self, client, snapshot, emitter, stdin=None):
        self.client, self.emitter = client, emitter
        self.stdin = stdin if stdin is not None else sys.stdin
        self.session_id = snapshot["stored_session_id"]
        self.generation = snapshot.get("execution_generation", 0)
        self.ids: dict[str, str] = {}  # client id -> admission id
        self.owners: dict[str, str] = {}  # admission id -> client id
        self.early: dict[str, list] = {}  # admission id -> events that beat prompt.submit's receipt
        self.open: set[str] = set()  # client ids admitted and not yet settled
        self.prompts: dict[str, dict] = {p["prompt_id"]: p for p in snapshot.get("prompts", [])}
        self.submitting = 0  # prompt.submit calls awaiting their receipt
        self.changed = asyncio.Event()
        self.failure: Exception | None = None
        self.line = 0

    def emit(self, record: dict[str, Any]) -> None:
        self.emitter.emit(record)

    def error(self, message: str, **extra) -> None:
        self.emit({"type": "error", "line": self.line, "error": message, **extra})

    # -- gateway events -------------------------------------------------------------------------

    async def pump(self) -> None:
        while True:
            event = await self.client.events.get()
            if isinstance(event, Exception):
                self.failure = event
                self.changed.set()
                return
            params = event.get("params", {})
            if params.get("session_id") != self.session_id:
                continue
            kind, payload = params.get("type"), params.get("payload", {}) or {}
            self.generation = params.get("execution_generation", self.generation)
            if kind == "session.replay_gap":
                self.failure = GatewayClientError("session_replay_gap")
                self.changed.set()
                return
            admission = params.get("admission_id") or payload.get("admission_id")
            if kind in _CONTROL_EVENTS and payload.get("prompt_id"):
                self._track(kind, payload)  # answerable (and counted at EOF) before its owner is known
            if admission and admission not in self.owners and self.submitting:
                # It may be the prompt whose submit receipt is still in flight: hold it until then.
                self.early.setdefault(admission, []).append((kind, payload))
            else:
                self._render(kind, self.owners.get(admission) if admission else None, payload)
            self.changed.set()

    def _track(self, kind, payload):
        if kind.endswith(".request"):
            self.prompts[payload["prompt_id"]] = payload
        else:
            self.prompts.pop(payload["prompt_id"], None)

    def _render(self, kind, owner, payload):
        if kind in _CONTROL_EVENTS:
            self._control(kind, owner, payload)
        elif owner is not None:
            self._turn_event(kind, owner, payload)

    def _control(self, kind, owner, payload):
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            return
        noun = kind.split(".")[0]
        if kind.endswith(".request"):
            self.emit({"type": noun + "_request", "id": owner, "prompt_id": prompt_id,
                       "description": payload.get("description") or payload.get("question") or "",
                       **({"command": payload["command"]} if payload.get("command") else {}),
                       "choices": list(payload.get("choices") or [])})
        else:
            self.emit({"type": noun + "_settled", "id": owner, "prompt_id": prompt_id,
                       **({"choice": payload["choice"]} if payload.get("choice") else {})})

    def _turn_event(self, kind, owner, payload):
        if kind == "message.delta":
            text = payload.get("text") or payload.get("delta") or payload.get("content") or ""
            if isinstance(text, str):
                self.emitter.on_text_delta(text, record_id=owner)
        elif kind in {"tool.start", "tool.complete"}:
            # The one-shot ``--format stream-json`` view builds these records the same way.
            self.emitter.on_tool_progress(
                "tool.started" if kind == "tool.start" else "tool.completed",
                payload.get("tool_name") or payload.get("name"), None, payload.get("args"), record_id=owner,
                tool_call_id=payload.get("tool_call_id") or None,
                **({"result": payload.get("result"), "is_error": payload.get("is_error", False)}
                   if kind == "tool.complete" else {}))
        elif kind == "message.complete":
            outcome = payload.get("outcome") or payload.get("status") or "complete"
            self._settle(owner, outcome, payload.get("text") or payload.get("content") or "")

    def _settle(self, owner, outcome, text=""):
        if owner not in self.open:
            return  # a cancel receipt and the turn's own completion can both report it
        self.open.discard(owner)
        self.emit({"type": "turn_complete", "id": owner, "outcome": outcome, "text": text})

    # -- stdin commands -------------------------------------------------------------------------

    async def handle(self, raw: str) -> None:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            self.error(f"invalid JSON: {exc.msg} (column {exc.colno})")
            return
        if not isinstance(message, dict):
            self.error("each line must be a JSON object")
            return
        kind = message.get("type")
        if not isinstance(kind, str):
            self.error(f"type must be a string, got {type(kind).__name__}")
            return
        handler = {"user": self._user, "cancel": self._cancel,
                   "approval": self._respond, "answer": self._respond}.get(kind)
        if handler is None:
            self.error(f"unknown type {kind!r}; expected user, cancel, approval or answer")
            return
        try:
            await handler(message)
        except GatewayClientError as exc:
            self.error(str(exc), **({"id": message["id"]} if isinstance(message.get("id"), str) else {}))

    async def _user(self, message):
        client_id, text = message.get("id"), message.get("text")
        if not isinstance(client_id, str) or not client_id:
            self.error("user message needs a non-empty string id")
            return
        if client_id in self.ids or client_id in self.open:
            self.error(f"duplicate id {client_id!r}", id=client_id)
            return
        if not isinstance(text, str) or not text.strip():
            self.error("user message needs non-empty text", id=client_id)
            return
        if len(self.open) >= MAX_IN_FLIGHT:  # refused, never queued: the reader keeps serving control lines
            self.error(f"window full: {MAX_IN_FLIGHT} prompts are unsettled; resend after a turn_complete",
                       id=client_id)
            return
        self.submitting += 1
        try:
            receipt = await self.client.rpc("prompt.submit", session_id=self.session_id,
                                            input_id=client_id, text=text)  # not finite: gates are asked
        finally:
            self.submitting -= 1
        admission = (receipt or {}).get("admission_id")
        if not admission:
            self.error("the gateway admitted nothing for this prompt", id=client_id)
            return
        self.ids[client_id], self.owners[admission] = admission, client_id
        self.open.add(client_id)
        status = receipt.get("status")
        self.emit({"type": "ack", "id": client_id, "admission_id": admission, "status": status,
                   **({"outcome": receipt["outcome"]} if receipt.get("outcome") else {})})
        for kind, payload in self.early.pop(admission, []):
            self._render(kind, client_id, payload)
        if status == "terminal":
            # A --resume retry of an id that already finished: the gateway replays nothing for it.
            await self._settle_from_receipt(client_id, admission, receipt)
        if not self.submitting:
            for admission_id in list(self.early):  # not ours after all (another viewer's prompt)
                for kind, payload in self.early.pop(admission_id):
                    self._render(kind, None, payload)

    async def _settle_from_receipt(self, client_id, admission, receipt):
        saved = await self.client.rpc("prompt.receipt", session_id=self.session_id, admission_id=admission,
                                      include_result=True)
        result = (saved or {}).get("result")
        text = result.get("final_response") if isinstance(result, dict) else ""
        self._settle(client_id, (saved or {}).get("outcome") or receipt.get("outcome") or "completed",
                     text if isinstance(text, str) else "")

    async def _cancel(self, message):
        client_id = message.get("id")
        admission = self.ids.get(client_id) if isinstance(client_id, str) else None
        if admission is None:
            self.error(f"cancel names no prompt sent on this connection: {client_id!r}")
            return
        if client_id not in self.open:
            self.emit({"type": "cancel_ack", "id": client_id, "status": "already_settled"})
            return
        receipt = await self.client.rpc("prompt.cancel", session_id=self.session_id, admission_id=admission)
        status = (receipt or {}).get("status")
        self.emit({"type": "cancel_ack", "id": client_id, "status": status, "outcome": (receipt or {}).get("outcome")})
        if status == "terminal":
            # A retired queued admission never starts, so no message.complete follows for it.
            self._settle(client_id, (receipt or {}).get("outcome") or "cancelled")
        self.changed.set()

    async def _respond(self, message):
        verb, field = _CONTROL_RPC[message["type"]]
        prompt_id, value = message.get("prompt_id"), message.get(field)
        prompt = self.prompts.get(prompt_id) if isinstance(prompt_id, str) else None
        if prompt is None or prompt.get("kind", verb) != verb:
            self.error(f"no pending {verb} with prompt_id {prompt_id!r}")
            return
        if not isinstance(value, str) or not value:
            self.error(f"{message['type']} needs a string {field}")
            return
        choices = prompt.get("choices") or []
        if verb == "approval" and choices and value not in choices:
            self.error(f"choice {value!r} is not one of {choices}")
            return
        await self.client.rpc(verb + ".respond", session_id=self.session_id,
                              execution_generation=prompt.get("execution_generation", self.generation),
                              prompt_id=prompt_id, **{field: value})
        self.prompts.pop(prompt_id, None)  # answered: an EOF right after this no longer counts it as pending

    async def _drain(self, reader) -> bool:
        """Handle every line read so far; True once stdin hit EOF."""
        while reader.lines and not self.failure:
            raw = reader.take()
            if isinstance(raw, OSError):
                self.failure = raw
                return False
            if raw is None:
                return True
            self.line += 1
            if raw.strip():
                await self.handle(raw)
        return False

    # -- lifecycle ------------------------------------------------------------------------------

    async def run(self) -> int:
        pump = asyncio.ensure_future(self.pump())
        reader = _LineReader(self.stdin, asyncio.get_running_loop(), self.changed)
        eof = False
        try:
            while not self.failure:
                eof = eof or await self._drain(reader)
                if self.failure or (eof and not self.open):
                    break
                if eof and self.prompts:
                    self.emit({"type": "error", "error": "stdin closed while a decision is pending; "
                               "nothing was granted and the session keeps waiting for an answer",
                               "pending": sorted(self.prompts)})
                    return self.emitter.emit_result({"failed": True, "error": "stdin closed with pending approval"},
                                                    session_id=self.session_id, exit_code=EXIT_NEEDS_HUMAN)
                self.changed.clear()
                if not reader.lines and not self.failure:
                    await self.changed.wait()  # a stdin line, a gateway event, or the gateway's failure
            if self.failure:
                return self.emitter.emit_result({"failed": True, "error": str(self.failure)},
                                                session_id=self.session_id, exit_code=1)
            return self.emitter.emit_result({}, session_id=self.session_id)
        finally:
            pump.cancel()


async def run_duplex(client, snapshot, emitter) -> int:
    return await DuplexSession(client, snapshot, emitter).run()
