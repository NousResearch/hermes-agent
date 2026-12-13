"""Lightweight ``httpx``-backed OpenAI Chat Completions wire client.

The ``openai`` Python SDK eagerly imports 1,700+ modules across ``openai.types`` and
``openai.resources`` (``fine_tuning``, ``admin``, ``beta``, ``evals``, ``graders``,
``assistants``, …) — ~600 ms of import + resource-access latency and ~250 ms of
``Py_FinalizeEx`` teardown on every cold agent process.

Hermes already constructs its own ``httpx.Client`` (keepalives, shared transport pool,
SSL verify, proxy routing, Happy Eyeballs, Bedrock SigV4, served-model response hooks),
manages its own retry loop (``max_retries=0``), and bypasses the SDK request transform.
For ``api_mode == "chat_completions"``, :class:`FastOpenAIClient` speaks the exact same
JSON + SSE wire directly over that ``httpx.Client`` without importing ``openai`` on the
happy path. HTTP/transport errors lazily import ``openai._exceptions`` and raise the
genuine ``openai.*Error`` subclasses; any non-chat attribute (``responses``, ``models``,
``with_options``, …) lazily materializes the real ``openai.OpenAI`` client.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Iterator, Mapping, Optional

import httpx

from agent.secret_scope import get_secret

logger = logging.getLogger(__name__)


_OMIT_TYPE_NAMES = frozenset({"Omit", "NotGiven"})


def _is_omitted(value: Any) -> bool:
    return type(value).__name__ in _OMIT_TYPE_NAMES


def _merge_headers(
    base: Mapping[str, str],
    *layers: Optional[Mapping[str, Any]],
) -> dict[str, str]:
    """Merge header layers, preserving the SDK's exact-key routing overrides."""
    groups: dict[str, dict[str, str]] = {}
    for layer in (base, *layers):
        for name, value in (layer or {}).items():
            key = name.lower()
            if value is None or _is_omitted(value):
                groups.pop(key, None)
            elif key in {"openai-organization", "openai-project"}:
                # The SDK merges routing settings as dict keys before httpx
                # sees them. A different spelling contributes a second value.
                groups.setdefault(key, {})[name] = str(value)
            else:
                groups[key] = {name: str(value)}
    return {name: value for group in groups.values() for name, value in group.items()}


def _build_body(kwargs: dict[str, Any], extra_body: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Assemble the JSON request body matching ``openai._base_client._build_request``."""
    body = {k: v for k, v in kwargs.items() if not _is_omitted(v)}
    if isinstance(extra_body, Mapping):
        for k, v in extra_body.items():
            if _is_omitted(v):
                body.pop(k, None)
            else:
                body[k] = v
    return body


# ── Lightweight Pydantic-compatible wire models ──────────────────────────────


def _dump_value(value: Any, *, exclude_none: bool) -> Any:
    if isinstance(value, _WireModel):
        return value.model_dump(exclude_none=exclude_none)
    if isinstance(value, dict):
        return {
            k: _dump_value(v, exclude_none=exclude_none)
            for k, v in value.items()
            if not (exclude_none and v is None)
        }
    if isinstance(value, list):
        return [_dump_value(item, exclude_none=exclude_none) for item in value]
    return value


class _WireModel:
    """Attribute-accessible wrapper over a JSON object matching OpenAI's Pydantic models.

    Known schema fields default to ``None`` when absent; unknown provider fields are exposed
    both as attributes and in ``model_extra`` (matching ``extra="allow"``) without recursively
    wrapping opaque dicts such as ``extra_content`` or ``reasoning_details``.
    """

    __slots__ = ("_data", "model_extra")
    _KNOWN_FIELDS: frozenset[str] = frozenset()
    _CHILD_WRAP: dict[str, Any] = {}

    def __init__(self, data: Mapping[str, Any], *, _share: bool = False) -> None:
        raw = data if (_share and isinstance(data, dict)) else dict(data)
        object.__setattr__(self, "_data", raw)
        extra = {k: v for k, v in raw.items() if k not in self._KNOWN_FIELDS}
        object.__setattr__(self, "model_extra", extra)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name in data:
            val = data[name]
            wrapper = self._CHILD_WRAP.get(name)
            if wrapper is not None and val is not None:
                return wrapper(val)
            return val
        if name in self._KNOWN_FIELDS:
            return None
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__slots__:
            object.__setattr__(self, name, value)
            return
        data = object.__getattribute__(self, "_data")
        stored = object.__getattribute__(value, "_data") if isinstance(value, _WireModel) else value
        data[name] = stored
        if name not in self._KNOWN_FIELDS:
            object.__getattribute__(self, "model_extra")[name] = stored

    def model_dump(self, *, exclude_none: bool = False, **_: Any) -> dict[str, Any]:
        return _dump_value(object.__getattribute__(self, "_data"), exclude_none=exclude_none)

    to_dict = model_dump

    def __repr__(self) -> str:
        return f"{type(self).__name__}({object.__getattribute__(self, '_data')!r})"


def _wrap_list(cls: type[_WireModel]):
    def _conv(items: Any) -> Any:
        if isinstance(items, list):
            return [cls(item, _share=True) if isinstance(item, Mapping) else item for item in items]
        return items
    return _conv


def _wrap_one(cls: type[_WireModel]):
    def _conv(item: Any) -> Any:
        return cls(item, _share=True) if isinstance(item, Mapping) else item
    return _conv


class _Function(_WireModel):
    _KNOWN_FIELDS = frozenset({"name", "arguments"})


class _ToolCall(_WireModel):
    _KNOWN_FIELDS = frozenset({"index", "id", "type", "function"})
    _CHILD_WRAP = {"function": _wrap_one(_Function)}


class _TokenDetails(_WireModel):
    _KNOWN_FIELDS = frozenset({
        "cached_tokens", "audio_tokens", "reasoning_tokens",
        "accepted_prediction_tokens", "rejected_prediction_tokens",
    })


class _Usage(_WireModel):
    _KNOWN_FIELDS = frozenset({
        "prompt_tokens", "completion_tokens", "total_tokens",
        "prompt_tokens_details", "completion_tokens_details",
    })
    _CHILD_WRAP = {
        "prompt_tokens_details": _wrap_one(_TokenDetails),
        "completion_tokens_details": _wrap_one(_TokenDetails),
    }


class _Delta(_WireModel):
    _KNOWN_FIELDS = frozenset({"role", "content", "refusal", "tool_calls", "function_call"})
    _CHILD_WRAP = {"tool_calls": _wrap_list(_ToolCall), "function_call": _wrap_one(_Function)}


class _Message(_WireModel):
    _KNOWN_FIELDS = frozenset({"role", "content", "refusal", "tool_calls", "function_call", "audio", "annotations"})
    _CHILD_WRAP = {"tool_calls": _wrap_list(_ToolCall), "function_call": _wrap_one(_Function)}


class _ChunkChoice(_WireModel):
    _KNOWN_FIELDS = frozenset({"index", "delta", "finish_reason", "logprobs"})
    _CHILD_WRAP = {"delta": _wrap_one(_Delta)}


class _Choice(_WireModel):
    _KNOWN_FIELDS = frozenset({"index", "message", "finish_reason", "logprobs"})
    _CHILD_WRAP = {"message": _wrap_one(_Message)}


class _ChatCompletionChunk(_WireModel):
    _KNOWN_FIELDS = frozenset({
        "id", "choices", "created", "model", "object", "service_tier", "system_fingerprint", "usage",
    })
    _CHILD_WRAP = {"choices": _wrap_list(_ChunkChoice), "usage": _wrap_one(_Usage)}


class _ChatCompletion(_WireModel):
    _KNOWN_FIELDS = frozenset({
        "id", "choices", "created", "model", "object", "service_tier", "system_fingerprint", "usage",
    })
    _CHILD_WRAP = {"choices": _wrap_list(_Choice), "usage": _wrap_one(_Usage)}


# ── Lazy OpenAI error mapping (only imports openai._exceptions on actual failure) ──


def _raise_status_error(response: httpx.Response) -> None:
    try:
        response.read()
    finally:
        response.close()
    err_text = response.text.strip()
    try:
        body: Any = json.loads(err_text) if err_text else response.json()
        err_msg = f"Error code: {response.status_code} - {body}"
    except (ValueError, UnicodeDecodeError):
        body = err_text
        err_msg = err_text or f"Error code: {response.status_code}"

    # Match OpenAI._make_status_error: unwrap {"error": {...}} so APIError sets .code/.param/.type.
    data = body.get("error", body) if isinstance(body, Mapping) else body

    from openai import _exceptions as _oe  # health: allow PLC0415 -- import SDK errors only on HTTP error

    status = response.status_code
    err_map = {
        400: _oe.BadRequestError,
        401: _oe.AuthenticationError,
        403: _oe.PermissionDeniedError,
        404: _oe.NotFoundError,
        409: _oe.ConflictError,
        422: _oe.UnprocessableEntityError,
        429: _oe.RateLimitError,
    }
    exc_cls = err_map.get(status) or (_oe.InternalServerError if status >= 500 else _oe.APIStatusError)
    raise exc_cls(err_msg, response=response, body=data)


def _decode_sse_payload(payload_str: str, request: httpx.Request) -> Any:
    """Decode one SSE ``data:`` payload matching ``openai._streaming.Stream.__stream__``."""
    data = json.loads(payload_str)
    if isinstance(data, Mapping) and data.get("error"):
        error = data["error"]
        message = error.get("message") if isinstance(error, Mapping) else None
        if not message or not isinstance(message, str):
            message = "An error occurred during streaming"
        from openai import _exceptions as _oe  # health: allow PLC0415 -- import SDK errors only on mid-stream SSE error
        raise _oe.APIError(message=message, request=request, body=error)
    return _ChatCompletionChunk(data) if isinstance(data, Mapping) else data


def _raise_transport_error(request: httpx.Request, exc: Exception) -> None:
    from openai import _exceptions as _oe  # health: allow PLC0415 -- import SDK errors only on transport error

    if isinstance(exc, httpx.TimeoutException):
        raise _oe.APITimeoutError(request=request) from exc
    raise _oe.APIConnectionError(message=str(exc) or "Connection error.", request=request) from exc


# ── SSE Stream & Raw Response wrappers ───────────────────────────────────────


class _SSEDecoder:
    """Minimal SSE frame decoder matching ``openai._streaming.SSEDecoder.decode``."""

    __slots__ = ("_data", "_event", "_last_event_id", "_retry")

    def __init__(self) -> None:
        self._event: Optional[str] = None
        self._data: list[str] = []
        self._last_event_id: Optional[str] = None
        self._retry: Optional[int] = None

    def _on_data(self, value: str) -> None:
        self._data.append(value)

    def _on_event(self, value: str) -> None:
        self._event = value

    def _on_id(self, value: str) -> None:
        if "\0" not in value:
            self._last_event_id = value

    def _on_retry(self, value: str) -> None:
        try:
            self._retry = int(value)
        except (TypeError, ValueError):
            pass

    _FIELD_HANDLERS: dict[str, Any] = {
        "data": _on_data,
        "event": _on_event,
        "id": _on_id,
        "retry": _on_retry,
    }

    def decode(self, line: str) -> Optional[str]:
        if not line:
            if not self._event and not self._data and not self._last_event_id and self._retry is None:
                return None
            payload = "\n".join(self._data)
            self._event = None
            self._data.clear()
            self._retry = None
            return payload
        if line.startswith(":"):
            return None
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        handler = self._FIELD_HANDLERS.get(field)
        if handler is not None:
            handler(self, value)
        return None

    def flush_data(self) -> Optional[str]:
        if not self._data:
            return None
        payload = "\n".join(self._data)
        self._data.clear()
        return payload


class _FastChatStream:
    """SSE stream over ``httpx.Response`` matching ``openai.Stream[ChatCompletionChunk]``."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self._iterator = self._iter_chunks()
        self._closed = False

    def _iter_lines(self) -> Iterator[str]:
        # SSE only splits on CR, LF and CRLF. httpx.iter_lines() also splits on
        # Unicode separators inside JSON strings. Frame bytes before decoding.
        pending = bytearray()
        previous_cr = False
        for chunk in self.response.iter_bytes():
            if previous_cr:
                chunk = chunk.removeprefix(b"\n")
            previous_cr = chunk.endswith(b"\r")
            for part in chunk.splitlines(keepends=True):
                pending.extend(part)
                if part.endswith((b"\r", b"\n")):
                    yield pending.rstrip(b"\r\n").decode("utf-8")
                    pending.clear()
        if pending:
            yield pending.decode("utf-8")

    def _iter_chunks(self) -> Iterator[Any]:
        decoder = _SSEDecoder()
        try:
            for raw_line in self._iter_lines():
                payload_str = decoder.decode(raw_line)
                if payload_str is None:
                    continue
                if payload_str.strip().startswith("[DONE]"):
                    return
                yield _decode_sse_payload(payload_str, self.response.request)
            trailing = decoder.flush_data()
            if trailing is not None and not trailing.strip().startswith("[DONE]"):
                yield _decode_sse_payload(trailing, self.response.request)
        finally:
            self.close()

    def __iter__(self) -> _FastChatStream:
        return self

    def __next__(self) -> _ChatCompletionChunk:
        return next(self._iterator)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.response.close()

    def __enter__(self) -> _FastChatStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _FastRawResponse:
    """Minimal ``with_raw_response`` container exposing ``.headers`` and ``.parse()``."""

    def __init__(self, response: httpx.Response, parsed: Any) -> None:
        self.http_response = response
        self.headers = response.headers
        self.status_code = response.status_code
        self._parsed = parsed

    def parse(self) -> Any:
        return self._parsed


# ── Resource facades & client ────────────────────────────────────────────────


class _RawCompletions:
    __slots__ = ("_completions",)

    def __init__(self, completions: _Completions) -> None:
        self._completions = completions

    def create(self, **kwargs: Any) -> _FastRawResponse:
        response, parsed = self._completions._send_create(**kwargs)
        return _FastRawResponse(response, parsed)


def _merge_query_params(
    default_query: Optional[Mapping[str, Any]],
    extra_query: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if default_query:
        for k, v in default_query.items():
            if v is not None and not _is_omitted(v):
                params[k] = v
    if isinstance(extra_query, Mapping):
        for k, v in extra_query.items():
            if v is None or _is_omitted(v):
                params.pop(k, None)
            else:
                params[k] = v
    return params


class _Completions:
    __slots__ = ("_owner", "with_raw_response")

    _SDK_COMPLETIONS_ATTRS = frozenset({
        "delete", "list", "messages", "parse", "retrieve",
        "stream", "update", "with_streaming_response",
    })

    def __init__(self, owner: FastOpenAIClient) -> None:
        self._owner = owner
        self.with_raw_response = _RawCompletions(self)

    def __getattr__(self, name: str) -> Any:
        if name not in self._SDK_COMPLETIONS_ATTRS:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return getattr(self._owner._materialize_sdk().chat.completions, name)

    def _send_create(self, **kwargs: Any) -> tuple[httpx.Response, Any]:
        extra_headers = kwargs.pop("extra_headers", None)
        extra_query = kwargs.pop("extra_query", None)
        extra_body = kwargs.pop("extra_body", None)
        timeout = kwargs.pop("timeout", None)

        body = _build_body(kwargs, extra_body)
        is_stream = bool(body.get("stream"))
        content = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        base_headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "OpenAI/Python",
        }
        api_key = self._owner._resolve_api_key()
        if api_key:
            base_headers["Authorization"] = f"Bearer {api_key}"
        if self._owner.organization is not None:
            base_headers["OpenAI-Organization"] = self._owner.organization
        if self._owner.project is not None:
            base_headers["OpenAI-Project"] = self._owner.project
        headers = _merge_headers(base_headers, self._owner.default_headers, extra_headers)
        params = _merge_query_params(self._owner.default_query, extra_query)

        url = f"{str(self._owner.base_url).rstrip('/')}/chat/completions"
        req_timeout = timeout if timeout is not None and not _is_omitted(timeout) else (
            self._owner.timeout if self._owner.timeout is not None else httpx.USE_CLIENT_DEFAULT
        )
        req = self._owner._client.build_request(
            "POST", url, headers=headers, params=params or None, content=content, timeout=req_timeout,
        )
        try:
            response = self._owner._client.send(req, stream=is_stream)
        except httpx.HTTPError as exc:
            _raise_transport_error(req, exc)
            raise  # unreachable

        if not response.is_success:
            _raise_status_error(response)

        if is_stream:
            return response, _FastChatStream(response)
        # Match openai._response.BaseAPIResponse._parse: JSON content-types must raise
        # JSONDecodeError on malformed/empty bodies; non-JSON tries JSON then returns text.
        content_type = response.headers.get("content-type", "*").split(";", 1)[0].strip().lower()
        try:
            if content_type.endswith("json"):
                payload = response.json()
            else:
                try:
                    payload = response.json()
                except (ValueError, UnicodeDecodeError):
                    return response, response.text
        finally:
            response.close()
        if not isinstance(payload, Mapping):
            return response, payload
        return response, _ChatCompletion(payload)

    def create(self, **kwargs: Any) -> Any:
        _, parsed = self._send_create(**kwargs)
        return parsed


class _ChatNamespace:
    __slots__ = ("completions",)

    def __init__(self, owner: FastOpenAIClient) -> None:
        self.completions = _Completions(owner)


class FastOpenAIClient:
    """Drop-in fast client for OpenAI Chat Completions with lazy SDK fallback."""

    def __init__(
        self,
        *,
        api_key: Any = None,
        organization: Optional[str] = None,
        project: Optional[str] = None,
        base_url: Any = None,
        timeout: Any = None,
        max_retries: int = 0,
        default_headers: Optional[Mapping[str, Any]] = None,
        default_query: Optional[Mapping[str, Any]] = None,
        http_client: Optional[httpx.Client] = None,
        **extra_kwargs: Any,
    ) -> None:
        self._sdk_client: Any = None
        self._sdk_lock = threading.Lock()
        self._api_key = api_key
        self.organization = get_secret("OPENAI_ORG_ID") if organization is None else organization
        self.project = get_secret("OPENAI_PROJECT_ID") if project is None else project
        raw_base = str(base_url or "https://api.openai.com/v1").rstrip("/") + "/"
        self.base_url = httpx.URL(raw_base)
        self.timeout = timeout
        self.max_retries = max_retries
        self.default_headers = dict(default_headers) if default_headers else {}
        self.default_query = dict(default_query) if default_query else {}
        self._owns_client = http_client is None
        self._client = http_client if http_client is not None else httpx.Client()
        self._init_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "organization": self.organization,
            "project": self.project,
            "base_url": raw_base,
            "max_retries": max_retries,
            "http_client": self._client,
            **({"timeout": timeout} if timeout is not None else {}),
            **({"default_headers": self.default_headers} if self.default_headers else {}),
            **({"default_query": self.default_query} if self.default_query else {}),
            **extra_kwargs,
        }
        self.chat = _ChatNamespace(self)

    @property
    def api_key(self) -> Any:
        return self._api_key

    @api_key.setter
    def api_key(self, value: Any) -> None:
        self._api_key = value
        sdk = self._sdk_client
        if sdk is not None:
            sdk.api_key = value

    def _resolve_api_key(self) -> str:
        key = self._api_key
        if key is None:
            key = os.environ.get("OPENAI_API_KEY")
        elif callable(key):
            key = key()
        return str(key) if key else ""

    def _materialize_sdk(self) -> Any:
        with self._sdk_lock:
            if self._sdk_client is None:
                from agent.process_bootstrap import _load_openai_cls
                kwargs = dict(self._init_kwargs)
                kwargs["api_key"] = self.api_key
                sdk = _load_openai_cls()(**kwargs)
                # The SDK re-reads the process environment for None. Preserve
                # the owning profile's snapshot even when a setting is absent.
                sdk.organization = self.organization
                sdk.project = self.project
                self._sdk_client = sdk
            return self._sdk_client

    # Known ``openai.OpenAI`` resource/helper names that trigger lazy SDK materialization.
    # Probing non-SDK duck-typed attrs (e.g. MoA's ``consume_reference_usage``) raises
    # AttributeError immediately instead of importing 1,700+ SDK modules only to fail.
    _SDK_ATTRS = frozenset({
        "admin", "audio", "auth_headers", "batches", "beta", "completions", "containers",
        "conversations", "copy", "custom_auth", "delete", "embeddings", "evals", "files",
        "fine_tuning", "get", "graders", "images", "models", "moderations", "patch",
        "platform_headers", "post", "put", "realtime", "request", "responses", "skills",
        "uploads", "vector_stores", "videos", "webhooks", "with_options",
        "with_raw_response", "with_streaming_response", "_make_status_error_from_response",
    })

    def is_closed(self) -> bool:
        if self._sdk_client is not None:
            return bool(self._sdk_client.is_closed())
        return bool(self._client.is_closed)

    def __getattr__(self, name: str) -> Any:
        if name not in self._SDK_ATTRS:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return getattr(self._materialize_sdk(), name)

    def close(self) -> None:
        if self._sdk_client is not None:
            try:
                self._sdk_client.close()
                return
            except Exception:
                logger.debug("FastOpenAIClient SDK client close failed", exc_info=True)
        self._client.close()

    def __enter__(self) -> FastOpenAIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
