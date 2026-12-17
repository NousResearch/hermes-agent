"""One budgeted turn's progress. The owner can stop waiting without joining the worker."""

from __future__ import annotations

from threading import Lock
from typing import Any

from agent.usage_pricing import CanonicalUsage


class JobProgress:
    """Keep completed tool pairs and only the current attempt's visible text."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._closed = False
        self._calls = 0
        self._text: list[str] = []
        self._messages: list[dict] = []
        self._reported = CanonicalUsage(request_count=0)
        self._current: CanonicalUsage | None = None
        self._final_reports = 0

    def run(self, agent, message, **kwargs):
        # A cached agent can serve another turn. Never leave its collector installed.
        previous = getattr(agent, "_job_progress", None)
        agent._job_progress = self
        try:
            return agent.run_conversation(message, **kwargs)
        finally:
            agent._job_progress = previous

    def start_call(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._calls += 1
            self._text = []
            if self._current is not None:
                self._reported += self._current
                self._current = None

    def usage(self, value: CanonicalUsage, *, final: bool = True) -> None:
        # Streaming counters are cumulative. The normalized final report supersedes them.
        with self._lock:
            if not self._closed:
                self._current = value
                if final:
                    self._final_reports += 1

    def delta(self, text: str) -> None:
        with self._lock:
            if not self._closed:
                self._text.append(text)

    def tool(self, messages: list) -> None:
        if not messages or not isinstance(messages[-1], dict):
            return
        row = messages[-1]
        if row.get("role") != "tool" or not row.get("tool_call_id"):
            return
        # Copy just the completed pair. A parallel sibling may never finish.
        call_id = row.get("tool_call_id")
        parent = next(
            (
                m
                for m in reversed(messages)
                if isinstance(m, dict) and m.get("role") == "assistant"
            ),
            {},
        )
        call = next(
            (
                c
                for c in parent.get("tool_calls") or []
                if isinstance(c, dict) and c.get("id") == call_id
            ),
            None,
        )
        if call is None:
            return
        from gateway.session_results import _redacted

        pair = _redacted(
            [
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {
                    k: row[k]
                    for k in ("role", "tool_call_id", "name", "content")
                    if k in row
                },
            ]
        )
        with self._lock:
            if not self._closed:
                self._messages.extend(pair)
                self._text = []

    def freeze(self) -> None:
        # Never wait on cleanup, storage or redaction under this lock.
        with self._lock:
            self._closed = True

    def finish(self) -> dict[str, Any]:
        self.freeze()
        from agent.redact import redact_sensitive_text

        text = redact_sensitive_text("".join(self._text).strip(), force=True)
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
