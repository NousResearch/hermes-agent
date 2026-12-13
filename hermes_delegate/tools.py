"""MCP tool surface of the ``hermes-delegate`` server.

One method per tool, written for an LLM caller: every description says what the tool does, when to
reach for it, and what the model has to do next. Tools return compact JSON strings and raise
``DelegateError`` (FastMCP reports those as tool errors) instead of returning prose blobs, so a
calling model can branch on ``state``.

The tool bodies are blocking (urllib is blocking, and so is the poll loop), so every handler is
async and hands its body to a worker thread: MCP clients issue overlapping requests, and a 20s
delegate that ran on the event loop would stall every other call — including a trivial
``list_tools`` or ``ping``.

Session model, which is the only thing a caller must internalise:

* ``hermes_delegate`` without a ``session`` starts an **ephemeral** session; it auto-closes when
  the task reaches a terminal state. ``keep=true`` or passing a ``session`` makes it **continual**.
* The session handle is the A2A ``contextId``. It is returned on every call. Hermes keeps the
  conversation server-side, so the MCP connection is not the session: pass the handle back to
  continue, and the model can drop the connection without losing the work.
* Every ``hermes_delegate`` also returns a ``request_id``. Retrying with the same ``request_id``
  returns the same task instead of running the work twice.
* ``mode``/``expires_at`` are whatever the gateway reports on the Task (``metadata.hermes``), not
  what this client asked for: the server owns the session policy.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import uuid
from typing import Any, Callable, Optional

from .client import (
    DEFAULT_MAX_RESULT_CHARS,
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    STATE_INPUT_REQUIRED,
    A2AClient,
    DelegateError,
    short_state,
    task_context_id,
    task_reply,
    task_session_meta,
    task_state,
)

logger = logging.getLogger("hermes_delegate")


def _uuid() -> str:
    return uuid.uuid4().hex


def _wait_arg(wait_seconds: Optional[int], default: int) -> int:
    """Clamp a caller-supplied wait into ``[0, MAX_WAIT_SECONDS]`` (keeps calls under client timeouts)."""
    try:
        value = default if wait_seconds is None else int(wait_seconds)
    except (TypeError, ValueError):
        value = default
    return max(0, min(value, MAX_WAIT_SECONDS))


def _as_count(raw: Any) -> int:
    """``count`` from the gateway as an int; a malformed value never breaks the tool payload."""
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def _memory_hit(hit: dict) -> dict:
    """One hit in the frozen ``hermes_memory_search`` shape.

    ``agent``/``source``/``document``/``title``/``snippet`` and nothing else: the RPC's ``score`` is
    left out on purpose, because ClawMem's hybrid score and the files backend's substring count are
    not comparable, and the merged order is round-robin over agents rather than a global ranking.
    """
    return {"agent": str(hit.get("agent") or ""), "source": str(hit.get("source") or ""),
            "document": str(hit.get("document") or ""), "title": str(hit.get("title") or ""),
            "snippet": str(hit.get("snippet") or "")}


def _tool(method: Callable[..., str]) -> Callable[..., Any]:
    """Run one blocking tool body in a worker thread so the MCP event loop keeps serving.

    ``functools.wraps`` keeps the real signature (the SDK derives the JSON schema from it) and
    marks the handler as a coroutine function, which is how the SDK knows to await it.
    """

    @functools.wraps(method)
    async def wrapper(self: DelegateTools, *args: Any, **kwargs: Any) -> str:
        return await asyncio.to_thread(method, self, *args, **kwargs)

    return wrapper


class DelegateTools:
    """The tools, bound to one :class:`A2AClient`."""

    def __init__(self, client: A2AClient) -> None:
        self.client = client

    # ------------------------------------------------------------------ rendering

    def _dump(self, payload: dict) -> str:
        """Compact JSON, with oversized ``result`` text truncated to the configured budget."""
        limit = int(self.client.max_result_chars or DEFAULT_MAX_RESULT_CHARS)
        result = payload.get("result")
        if isinstance(result, str) and len(result) > limit:
            payload = dict(payload)
            payload["result"] = result[:limit] + (
                f"\n… [truncated: {len(result) - limit} more characters — raise "
                "--max-result-chars to see them, or ask the agent for a shorter answer]"
            )
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > limit + 2000:  # safety net: some other field is enormous
            text = text[:limit] + f"\n… [truncated: {len(text) - limit} characters omitted]"
        return text

    @staticmethod
    def _task_payload(task: dict) -> dict:
        """``{task_id, session, state, mode?, expires_at?, result?, needs_input?}`` from a Task."""
        state = task_state(task)
        session_meta = task_session_meta(task)
        payload: dict[str, Any] = {
            "task_id": str(task.get("id") or ""),
            "session": task_context_id(task),
            "state": short_state(state),
        }
        if mode := str(session_meta.get("mode") or ""):
            payload["mode"] = mode
        if expires_at := session_meta.get("expiresAt"):
            payload["expires_at"] = expires_at
        reply = task_reply(task)
        if state == STATE_INPUT_REQUIRED:
            payload["needs_input"] = reply
        elif reply:
            payload["result"] = reply
        return payload

    def _settle(self, task: dict, agent: str, wait_seconds: int) -> tuple[dict, str]:
        """Poll until the task settles (bounded) and return ``(task, poll_error)``.

        Returns the *first* task when polling raises, so the caller keeps its handles: the send has
        already been accepted, and losing the task id is what turns a retry into a duplicate run.
        """
        try:
            return self.client.wait_for_terminal(agent, task, wait_seconds)
        except DelegateError as exc:
            return task, str(exc)

    def _with_hint(self, payload: dict) -> dict:
        """Add the one-line "what now" hint the model needs after a non-terminal answer."""
        state = payload.get("state", "")
        if state == "input-required":
            payload["next"] = ("The agent asked a question. Answer it with hermes_reply(task_id, agent, "
                               "session, text): the task stays open until you answer it, or until the "
                               "session expires.")
        elif state not in ("completed", "failed", "canceled", "rejected"):
            payload["next"] = ("Still running. Poll with hermes_task(task_id, agent) — the work continues "
                               "in the gateway even after this tool call returns.")
        return payload

    # ------------------------------------------------------------------ tools

    @_tool
    def hermes_agents(self) -> str:
        with self.client.budget():
            agents = self.client.list_agents(refresh=True)
            return self._dump({"agents": [
                {"slug": a.get("slug"), "name": a.get("name"), "description": a.get("description"),
                 "capabilities": a.get("capabilities") or []}
                for a in agents
            ]})

    @_tool
    def hermes_delegate(self, agent: str, task: str, session: Optional[str] = None,
                        request_id: Optional[str] = None, keep: bool = False,
                        wait_seconds: int = DEFAULT_WAIT_SECONDS) -> str:
        text = (task or "").strip()
        if not text:
            raise DelegateError("`task` must be a non-empty instruction for the agent.")
        rid = (request_id or "").strip() or _uuid()
        handle = (session or "").strip()
        with self.client.budget():
            task_obj = self.client.send(agent, text, session=handle,
                                        request_id=rid, keep=bool(keep))
            # The send is accepted from here on: the caller must get its handles back even if
            # polling fails, or it would re-send the same work as a duplicate run.
            payload = self._task_payload(task_obj)
            settled, poll_error = self._settle(
                task_obj, agent, _wait_arg(wait_seconds, DEFAULT_WAIT_SECONDS))
            if settled is not task_obj:
                payload = self._task_payload(settled)
        payload["agent"] = agent
        payload["request_id"] = rid
        if not payload.get("session"):
            payload["session"] = handle
        if not payload.get("task_id"):
            payload["task_id"] = str(task_obj.get("id") or "")
        payload.setdefault("mode", "continual" if (keep or handle) else "ephemeral")
        if poll_error:
            payload["poll_error"] = poll_error
        return self._dump(self._with_hint(payload))

    @_tool
    def hermes_task(self, task_id: str, agent: str, wait_seconds: int = 0) -> str:
        tid = (task_id or "").strip()
        if not tid:
            raise DelegateError("`task_id` is required (it comes from hermes_delegate).")
        with self.client.budget():
            task_obj = self.client.get_task(agent, tid)
            settled, poll_error = self._settle(task_obj, agent, _wait_arg(wait_seconds, 0))
            payload = self._task_payload(settled)
        if not payload.get("task_id"):
            payload["task_id"] = tid
        payload["agent"] = agent
        if poll_error:
            payload["poll_error"] = poll_error
        return self._dump(self._with_hint(payload))

    @_tool
    def hermes_reply(self, task_id: str, agent: str, session: str, text: str) -> str:
        tid, handle = (task_id or "").strip(), (session or "").strip()
        answer = (text or "").strip()
        if not tid or not handle:
            raise DelegateError("Both `task_id` and `session` are required (they come from the "
                                "input-required answer you are replying to).")
        if not answer:
            raise DelegateError("`text` must be a non-empty answer to the agent's question.")
        with self.client.budget():
            # A reply is addressed by contextId; the gateway mints a NEW task id for it, which is
            # why the payload carries both ids. A reply continues the session: continual by design.
            task_obj = self.client.send(agent, answer, session=handle, request_id=_uuid(), keep=True)
            payload = self._task_payload(task_obj)
            settled, poll_error = self._settle(task_obj, agent, DEFAULT_WAIT_SECONDS)
            if settled is not task_obj:
                payload = self._task_payload(settled)
        payload["agent"] = agent
        payload["session"] = payload.get("session") or handle
        payload["answered_task_id"] = tid
        if not payload.get("task_id"):
            payload["task_id"] = tid
        if poll_error:
            payload["poll_error"] = poll_error
        return self._dump(self._with_hint(payload))

    @_tool
    def hermes_cancel(self, task_id: str, agent: str) -> str:
        tid = (task_id or "").strip()
        if not tid:
            raise DelegateError("`task_id` is required (it comes from hermes_delegate).")
        with self.client.budget():
            task_obj = self.client.cancel(agent, tid)
            payload = self._task_payload(task_obj)
        if not payload.get("task_id"):
            payload["task_id"] = tid
        payload["agent"] = agent
        payload["canceled"] = payload.get("state") == "canceled"
        return self._dump(payload)

    @_tool
    def hermes_session_open(self, agent: str, ttl_seconds: Optional[int] = None) -> str:
        with self.client.budget():
            result = self.client.session_open(agent, ttl_seconds=ttl_seconds)
        payload = {
            "session": str(result.get("contextId") or result.get("session") or ""),
            "mode": str(result.get("mode") or "continual"),
            "expires_at": result.get("expiresAt") or result.get("expires_at"),
            "agent": agent,
        }
        return self._dump(payload)

    @_tool
    def hermes_session_close(self, agent: str, session: str) -> str:
        handle = (session or "").strip()
        if not handle:
            raise DelegateError("`session` is required (the handle from hermes_delegate or "
                                "hermes_session_open).")
        with self.client.budget():
            result = self.client.session_close(agent, handle)
        return self._dump({"session": handle, "closed": bool(result.get("closed", True)), "agent": agent})

    @_tool
    def hermes_session_list(self, agent: Optional[str] = None) -> str:
        with self.client.budget():
            sessions = self.client.session_list(agent or "")
        return self._dump({"sessions": sessions})

    @_tool
    def hermes_memory_search(self, query: str, agents: Optional[str] = None,
                             limit: int = 5) -> str:
        text = (query or "").strip()
        if not text:
            raise DelegateError("`query` must be a non-empty search string.")
        with self.client.budget():
            result = self.client.memory_search("", text, agents=agents, limit=limit)
        return self._dump({
            "results": [_memory_hit(hit) for hit in result.get("results") or []
                        if isinstance(hit, dict)],
            "count": _as_count(result.get("count")),
            "agents": [str(slug) for slug in result.get("agents_searched") or [] if str(slug)],
            "truncated": bool(result.get("truncated")),
        })


#: Registration table: name -> (method, description, read-only?).
#: ``read_only`` becomes MCP ``ToolAnnotations.readOnlyHint`` so clients can auto-approve lookups.
TOOL_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("hermes_agents", "hermes_agents",
     "List the Hermes agents you can delegate to, with their slug, name, description and "
     "capabilities. Call this first: `agent` arguments everywhere else take one of these slugs "
     "(use 'default' for the gateway's own agent). Read-only.", True),
    ("hermes_delegate", "hermes_delegate",
     "Delegate a task to a Hermes agent and return its answer. Sends the task, then waits up to "
     "`wait_seconds` (default 20, max 50) for it to finish. Returns task_id, session, state, "
     "request_id and, when finished, result. If the state is 'working' the work is still running "
     "inside Hermes: poll with hermes_task instead of re-sending. If it is 'input-required' the "
     "agent asked a question: answer with hermes_reply. Pass `session` (or keep=true) to make the "
     "exchange continual so later tasks share context; otherwise the session is ephemeral and "
     "closes when the task completes. Keep the returned request_id — retrying with it is safe and "
     "never runs the task twice.", False),
    ("hermes_task", "hermes_task",
     "Check on a task that hermes_delegate started but did not finish, and return its state, "
     "result, or the question it is waiting on (needs_input). Pass wait_seconds to block up to "
     "that long for it to finish (max 50). Read-only.", True),
    ("hermes_reply", "hermes_reply",
     "Answer a task whose state was 'input-required'. Pass the task_id and session from that "
     "answer plus your reply text; Hermes continues the same conversation with the full prior "
     "context and returns the next state (often the finished result). The reply is a new task in "
     "the same session, so the returned task_id differs from the one you answered.", False),
    ("hermes_cancel", "hermes_cancel",
     "Cancel a running task. Returns the resulting state ('canceled' when it worked). Use it when "
     "the answer is no longer needed; it cannot undo work the agent already did.", False),
    ("hermes_session_open", "hermes_session_open",
     "Open a continual session with an agent up front, before sending anything. Returns the "
     "session handle (a contextId) to pass to hermes_delegate so several later tasks share one "
     "conversation. Optional ttl_seconds bounds how long the gateway keeps it.", False),
    ("hermes_session_close", "hermes_session_close",
     "Close a session and free it on the gateway. Tasks already accepted still finish; the handle "
     "stops being usable afterwards.", False),
    ("hermes_session_list", "hermes_session_list",
     "List this credential's open sessions on the gateway (contextId, mode, state, agent, "
     "timestamps, expiry). Useful to recover a handle after a restart. Read-only.", True),
    ("hermes_memory_search", "hermes_memory_search",
     "Search the memories of the Hermes agents you can reach and return ranked, redacted "
     "snippets. Read-only: it starts no task and no session. Use it before delegating when the "
     "answer may already be known (or to see what an agent remembers about a topic). `agents` is a "
     "comma-separated list of slugs from hermes_agents (default: every agent this credential is "
     "granted); `limit` is hits per agent (1-20, default 5). Each result carries agent, source "
     "('clawmem', 'memory_md', 'user_md' or 'memories_file'), document, title and snippet. If "
     "`truncated` is true there is more: narrow the query, drop an agent, or raise the limit.",
     True),
)
