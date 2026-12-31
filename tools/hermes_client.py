#!/usr/bin/env python3
"""
Hermes REST Client — Python SDK for the Hermes Agent REST API.

Provides a typed client for the OpenAI-compatible Hermes REST API, including
separate JSON and Server-Sent Events (SSE) streaming paths.
"""

import codecs
import json
import os
from typing import Any, Iterator, Optional


def _parse_json_or_text(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _error_message(data: Any) -> str:
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or json.dumps(err, ensure_ascii=False))
        return str(err)
    return str(data)


def _iter_sse_lines(resp) -> Iterator[str]:
    """Decode SSE bytes into complete lines with an incremental UTF-8 decoder.

    Multibyte characters split across arbitrary transport reads are preserved;
    the decoder only flushes a replacement character for genuinely invalid bytes.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    while True:
        chunk = resp.read(8192)
        if not chunk:
            break
        buffer += decoder.decode(chunk)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            yield line.removesuffix("\r")
    buffer += decoder.decode(b"", final=True)
    if buffer:
        yield buffer.removesuffix("\r")


class HermesClient:
    """Python client for the Hermes Agent REST API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8642",
        api_key: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("HERMES_API_KEY", "")
        self.timeout = timeout
        self._session = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        import urllib.error
        import urllib.request

        url = f"{self.base_url}{path}"
        data = None
        headers = self._headers()
        json_data = kwargs.pop("_json", None)
        if json_data is not None:
            data = json.dumps(json_data).encode("utf-8")
        if extra_headers := kwargs.pop("_headers", None):
            headers.update(extra_headers)

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {"error": {"message": body, "type": "http_error", "code": str(e.code)}}
        except urllib.error.URLError as e:
            return {"error": {"message": str(e.reason), "type": "connection_error"}}

    def _stream_sse(
        self, path: str, body: dict[str, Any], extra_headers: Optional[dict[str, str]] = None,
    ) -> Iterator[dict[str, Any]]:
        """POST *body* and yield parsed SSE events as ``{event, data, id}`` dicts.

        Transport failures yield one typed ``error`` event with a ``status`` field
        for HTTP errors. Non-JSON ``data:`` payloads (such as ``[DONE]``) are
        returned as raw strings.
        """
        import urllib.error
        import urllib.request

        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        if extra_headers:
            headers.update(extra_headers)
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            payload = _parse_json_or_text(raw)
            if not isinstance(payload, dict) or "error" not in payload:
                payload = {"error": {"message": raw or str(e.reason), "type": "http_error", "code": str(e.code)}}
            yield {"event": "error", "data": payload, "id": None, "status": e.code}
            return
        except urllib.error.URLError as e:
            yield {
                "event": "error",
                "data": {"error": {"message": str(e.reason), "type": "connection_error"}},
                "id": None,
                "status": None,
            }
            return

        event_name: Optional[str] = None
        event_id: Optional[str] = None
        data_lines: list[str] = []

        def dispatch() -> Optional[dict[str, Any]]:
            nonlocal event_name, event_id, data_lines
            if not data_lines:
                event_name, event_id, data_lines = None, None, []
                return None
            parsed = _parse_json_or_text("\n".join(data_lines))
            result = {"event": event_name, "data": parsed, "id": event_id}
            event_name, event_id, data_lines = None, None, []
            return result

        with resp:
            for line in _iter_sse_lines(resp):
                if line == "":
                    event = dispatch()
                    if event is not None:
                        yield event
                    continue
                if line.startswith(":"):
                    continue
                field, sep, value = line.partition(":")
                if sep and value.startswith(" "):
                    value = value[1:]
                if field == "event":
                    event_name = value
                elif field == "data":
                    data_lines.append(value)
                elif field == "id":
                    event_id = value
            event = dispatch()
            if event is not None:
                yield event

    # -- Health ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Basic health check."""
        return self._request("GET", "/health")

    # -- Models ------------------------------------------------------------------

    def list_models(self) -> dict[str, Any]:
        """List available models."""
        return self._request("GET", "/v1/models")

    # -- Chat Completions --------------------------------------------------------

    def chat_completions(
        self,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a chat completion (JSON only; use chat_completions_stream for SSE)."""
        if stream:
            raise ValueError(
                "chat_completions() is JSON-only; use chat_completions_stream() or "
                "chat_completions_events() for stream=True"
            )
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        headers = self._headers()
        if session_id:
            headers["X-Hermes-Session-Id"] = session_id
        return self._request("POST", "/v1/chat/completions", _json=body, _headers=headers if session_id else None)

    def chat_completions_events(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream chat completion SSE events as typed ``{event, data, id}`` dicts."""
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        extra = {"X-Hermes-Session-Id": session_id} if session_id else None
        yield from self._stream_sse("/v1/chat/completions", body, extra_headers=extra)

    def chat_completions_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream chat completion content deltas from the SSE endpoint."""
        for event in self.chat_completions_events(
            model, messages, temperature=temperature, max_tokens=max_tokens, session_id=session_id,
        ):
            if event.get("status") is not None or event.get("event") == "error":
                yield f"Error: {_error_message(event.get('data'))}"
                return
            data = event.get("data")
            if data == "[DONE]":
                return
            if not isinstance(data, dict):
                continue
            if data.get("error"):
                yield f"Error: {_error_message(data['error'])}"
                return
            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = delta.get("content")
            if text:
                yield text

    # -- Responses ---------------------------------------------------------------

    def create_response(
        self,
        model: str,
        input_data: Any,
        instructions: Optional[str] = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Create a response (JSON only; use responses_stream for SSE)."""
        if stream:
            raise ValueError(
                "create_response() is JSON-only; use responses_stream() for stream=True"
            )
        body: dict[str, Any] = {"model": model, "input": input_data, "stream": False}
        if instructions:
            body["instructions"] = instructions
        return self._request("POST", "/v1/responses", _json=body)

    def responses_stream(
        self,
        model: str,
        input_data: Any,
        instructions: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream OpenAI Responses SSE events as typed ``{event, data, id}`` dicts."""
        body: dict[str, Any] = {"model": model, "input": input_data, "stream": True}
        if instructions:
            body["instructions"] = instructions
        extra = {"X-Hermes-Session-Id": session_id} if session_id else None
        yield from self._stream_sse("/v1/responses", body, extra_headers=extra)

    def get_response(self, response_id: str) -> dict[str, Any]:
        """Get a response by ID."""
        return self._request("GET", f"/v1/responses/{response_id}")

    def delete_response(self, response_id: str) -> dict[str, Any]:
        """Delete a response by ID."""
        return self._request("DELETE", f"/v1/responses/{response_id}")

    # -- Runs --------------------------------------------------------------------

    def create_run(self, **kwargs: Any) -> dict[str, Any]:
        """Create a run; returns the HTTP 202 admission envelope (run_id, status, replayed)."""
        return self._request("POST", "/v1/runs", _json=kwargs)

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Get a run by ID."""
        return self._request("GET", f"/v1/runs/{run_id}")

    def stop_run(self, run_id: str) -> dict[str, Any]:
        """Stop a run."""
        return self._request("POST", f"/v1/runs/{run_id}/stop")
