"""One budgeted turn's progress. The owner can stop waiting without joining the worker."""

from __future__ import annotations

import json
from threading import Lock
from typing import Any

from agent.turn_usage import job_capture
from agent.usage_pricing import CanonicalUsage


class JobProgress:
    """Keep completed tool pairs and only the current attempt's visible text."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._closed = False
        self._calls = 0
        self._text: list[str] = []
        self._fragments: list[tuple[str, bool]] = []
        self._reported_current = False
        self._messages: list[dict] = []
        self._seen_rows: dict[int, int] = {}
        self._row_refs: list[dict] = []
        self._reported = CanonicalUsage(request_count=0)
        self._current: CanonicalUsage | None = None
        self._final_reports = 0
        # Requests nobody announces with start_call (Codex app-server runs several per turn).
        self._request_reported = False
        self._tool_landed = False

    def run(self, agent, message, **kwargs):
        token = job_capture.set((agent, self))
        try:
            return agent.run_conversation(message, **kwargs)
        finally:
            job_capture.reset(token)

    def start_call(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._calls += 1
            self._text = []
            self._reported_current = False
            self._request_reported = self._tool_landed = False
            if self._current is not None:
                self._reported += self._current
                self._current = None

    def continue_answer(self, loose_seam: bool) -> None:
        """Seal only text the stream actually released. A retry replaces just its own fragment."""
        with self._lock:
            if not self._closed and self._text:
                self._fragments.append(("".join(self._text), loose_seam))
                self._text = []

    def start_auxiliary(self) -> None:
        """An independent summary has its own usage, never the main request's answer."""
        with self._lock:
            if not self._closed:
                self._calls += 1

    def usage(self, value: CanonicalUsage, *, final: bool = True) -> None:
        # Streaming counters are cumulative. The normalized final report supersedes them.
        with self._lock:
            if not self._closed and value.total_tokens:
                self._current = value
                if final and not self._reported_current:
                    self._reported_current = True
                    self._final_reports += 1

    def record_reported(self, value: CanonicalUsage) -> None:
        """Add completed usage from an independent request (e.g. a MoA advisor)."""
        with self._lock:
            if not self._closed and value.total_tokens:
                self._reported += value
                self._final_reports += max(1, int(value.request_count or 1))

    def _next_request(self) -> None:
        self._calls += 1
        self._request_reported = self._tool_landed = False

    def request_output(self) -> None:
        """Answer text arrived: after a tool result or a usage report it belongs to a new request."""
        with self._lock:
            if not self._closed and (self._request_reported or self._tool_landed):
                self._next_request()

    def request_usage(self, value: CanonicalUsage) -> None:
        """One request's own usage. Never clears text: the answer may already be streaming."""
        with self._lock:
            if self._closed or not value.total_tokens:
                return
            if self._request_reported:
                self._next_request()
            self._request_reported = True
            self._reported += value
            self._final_reports += 1

    def delta(self, text: str) -> None:
        with self._lock:
            if not self._closed:
                self._text.append(text)

    def tool(self, messages: list, row: dict | None = None) -> None:
        if row is None:
            if not messages or not isinstance(messages[-1], dict):
                return
            row = messages[-1]
        if not isinstance(row, dict) or row.get("role") != "tool" or not row.get("tool_call_id"):
            return
        row_key = id(row)
        with self._lock:
            if self._closed or row_key in self._seen_rows:
                return
        # Copy just the completed pair. A parallel sibling may never finish.
        call_id = row.get("tool_call_id")
        call = None
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "assistant":
                call = next(
                    (c for c in m.get("tool_calls") or [] if isinstance(c, dict) and c.get("id") == call_id),
                    None,
                )
                if call is not None:
                    break
        if call is None:
            return
        from gateway.session_results import _redacted

        pair = _redacted(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {k: row[k] for k in ("role", "tool_call_id", "name", "content") if k in row},
            ]
        )
        with self._lock:
            if not self._closed and row_key not in self._seen_rows:
                self._messages.extend(pair)
                self._seen_rows[row_key] = len(self._messages) - 1
                self._row_refs.append(row)
                self._fragments.clear()
                self._text = []

    def update_tool(self, row: dict) -> None:
        """Refresh a held row's captured copy after ``_join`` rewrites it with a guardrail note."""
        if not isinstance(row, dict):
            return
        row_key = id(row)
        with self._lock:
            if self._closed or row_key not in self._seen_rows:
                return
        from gateway.session_results import _redacted

        updated = _redacted([{k: row[k] for k in ("role", "tool_call_id", "name", "content") if k in row}])[0]
        with self._lock:
            if not self._closed and (idx := self._seen_rows.get(row_key)) is not None:
                self._messages[idx] = updated

    def tool_item(self, call_id: str, name: str, args: Any, result: Any) -> None:
        """Record a completed Codex app-server tool item outside the main tool loop."""
        from gateway.session_results import _redacted

        arg_text = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False, default=str)
        res_text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        pair = _redacted(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arg_text}}],
                },
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": res_text},
            ]
        )
        with self._lock:
            if not self._closed:
                self._messages.extend(pair)
                self._fragments.clear()
                self._text = []
                self._tool_landed = True

    def freeze(self) -> None:
        # Never wait on cleanup, storage or redaction under this lock.
        with self._lock:
            self._closed = True

    def finish(self) -> dict[str, Any]:
        self.freeze()
        from agent.redact import redact_sensitive_text

        answer = "".join(self._text)
        if self._fragments:
            from agent.conversation_loop import _join_truncated_parts

            answer = _join_truncated_parts([*self._fragments, (answer, False)])
        text = redact_sensitive_text(answer.strip(), force=True)
        messages = self._messages.copy()
        if text:
            messages.append({"role": "assistant", "content": text})
        result: dict[str, Any] = {
            "messages": messages,
            "_messages_are_turn_suffix": True,
            "partial": bool(messages),
            "api_calls": self._calls,
        }
        if text:
            result["final_response"] = text
        usage = self._reported
        if self._current is not None:
            usage += self._current
        if usage.request_count:
            result.update(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens,
            )
        result["usage_incomplete"] = self._final_reports < self._calls
        return result
