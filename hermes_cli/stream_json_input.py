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

Backpressure: at most ``MAX_IN_FLIGHT`` prompts are unsettled at once; past that the reader stops
consuming stdin until one settles, so a fast writer blocks on the pipe instead of growing a queue.

EOF ends input, never a decision: the client waits for its prompts to settle, and if one is held by
an approval or question when stdin is closed it detaches with exit 3. The gate stays pending at the
gateway (resume the session to answer it); nothing is granted on the caller's behalf.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from hermes_cli.gateway_client import GatewayClientError

MAX_IN_FLIGHT = 8
EXIT_NEEDS_HUMAN = 3
_CONTROL_RPC = {"approval": ("approval", "choice"), "answer": ("clarify", "answer")}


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
        self.slots = asyncio.Semaphore(MAX_IN_FLIGHT)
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
            if kind in {"approval.request", "clarify.request", "approval.settled", "clarify.settled"}:
                self._control(kind, admission, payload)
            elif admission and admission not in self.owners:
                self.early.setdefault(admission, []).append((kind, payload))
            elif admission:
                self._turn_event(kind, self.owners[admission], payload)
            self.changed.set()

    def _control(self, kind, admission, payload):
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            return
        owner = self.owners.get(admission) if admission else None
        noun = kind.split(".")[0]
        if kind.endswith(".request"):
            self.prompts[prompt_id] = payload
            self.emit({"type": noun + "_request", "id": owner, "prompt_id": prompt_id,
                       "description": payload.get("description") or payload.get("question") or "",
                       **({"command": payload["command"]} if payload.get("command") else {}),
                       "choices": list(payload.get("choices") or [])})
        else:
            self.prompts.pop(prompt_id, None)
            self.emit({"type": noun + "_settled", "id": owner, "prompt_id": prompt_id,
                       **({"choice": payload["choice"]} if payload.get("choice") else {})})

    def _turn_event(self, kind, owner, payload):
        if kind == "message.delta":
            text = payload.get("text") or payload.get("delta") or payload.get("content") or ""
            if isinstance(text, str) and text:
                self.emit({"type": "text", "id": owner, "text": text})
        elif kind in {"tool.start", "tool.complete"}:
            record = {"type": "tool_use" if kind == "tool.start" else "tool_result", "id": owner,
                      "name": payload.get("tool_name") or payload.get("name") or "unknown"}
            if payload.get("tool_call_id"):
                record["tool_call_id"] = payload["tool_call_id"]
            if kind == "tool.start" and isinstance(payload.get("args"), dict):
                record["input"] = payload["args"]
            if kind == "tool.complete":
                record.update(output=str(payload.get("result") or "")[:5000], is_error=bool(payload.get("is_error")))
            self.emit(record)
        elif kind == "message.complete":
            outcome = payload.get("outcome") or payload.get("status") or "complete"
            self._settle(owner, outcome, payload.get("text") or payload.get("content") or "")

    def _settle(self, owner, outcome, text=""):
        if owner not in self.open:
            return  # a cancel receipt and the turn's own completion can both report it
        self.open.discard(owner)
        self.slots.release()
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
        await self.slots.acquire()  # backpressure: no further stdin is read while the window is full
        try:
            receipt = await self.client.rpc("prompt.submit", session_id=self.session_id,
                                            input_id=client_id, text=text)  # not finite: gates are asked
        except BaseException:
            self.slots.release()
            raise
        admission = (receipt or {}).get("admission_id")
        if not admission:
            self.slots.release()
            self.error("the gateway admitted nothing for this prompt", id=client_id)
            return
        self.ids[client_id], self.owners[admission] = admission, client_id
        self.open.add(client_id)
        self.emit({"type": "ack", "id": client_id, "admission_id": admission, "status": receipt.get("status")})
        for kind, payload in self.early.pop(admission, []):
            self._turn_event(kind, client_id, payload)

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

    async def read_stdin(self) -> None:
        while True:
            raw = await asyncio.to_thread(self.stdin.readline)
            if not raw:
                return
            self.line += 1
            if raw.strip():
                await self.handle(raw)
            if self.failure:
                return

    # -- lifecycle ------------------------------------------------------------------------------

    async def run(self) -> int:
        pump = asyncio.ensure_future(self.pump())
        try:
            await self.read_stdin()
            while self.open and not self.failure:
                if self.prompts:
                    held = sorted(self.prompts)
                    self.emit({"type": "error", "error": "stdin closed while a decision is pending; "
                               "nothing was granted and the session keeps waiting for an answer",
                               "pending": held})
                    return self.emitter.emit_result({"failed": True, "error": "stdin closed with pending approval"},
                                                    session_id=self.session_id, exit_code=EXIT_NEEDS_HUMAN)
                self.changed.clear()
                await self.changed.wait()
            if self.failure:
                return self.emitter.emit_result({"failed": True, "error": str(self.failure)},
                                                session_id=self.session_id, exit_code=1)
            return self.emitter.emit_result({}, session_id=self.session_id)
        finally:
            pump.cancel()


async def run_duplex(client, snapshot, emitter) -> int:
    return await DuplexSession(client, snapshot, emitter).run()
