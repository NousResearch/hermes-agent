"""Invocation-scoped capabilities. No host objects cross the public service API."""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Protocol, Sequence

from .types import (
    ContractViolationError,
    Json,
    ProfileInfo,
    ServiceUnavailableError,
    SessionInfo,
)


class SettingsService(Protocol):
    def get(self, key: str, default: Json = None) -> Json: ...
    def set(self, key: str, value: Json) -> None: ...


class StateService(Protocol):
    def get(self, key: str, default: Json = None) -> Json: ...
    def set(self, key: str, value: Json) -> None: ...


class SessionService(Protocol):
    def info(self) -> SessionInfo: ...
    def profile(self) -> ProfileInfo: ...


class EventService(Protocol):
    def emit(self, event: str, payload: dict[str, Json] | None = None) -> int: ...


class MessagingService(Protocol):
    def post(self, text: str) -> bool: ...
    def inject(self, content: str, role: str = "user") -> bool: ...


class LlmService(Protocol):
    def complete(
        self, messages: Sequence[Mapping[str, Json]], *, max_tokens: int | None = None
    ) -> str: ...


class RedactionService(Protocol):
    def redact(self, text: str, *, force: bool = False) -> str: ...


class RpcService(Protocol):
    def request_client(
        self, session_id: str, name: str, payload: Json = None, *, timeout: float = 60.0
    ) -> Json: ...
    def emit_to_session(
        self, session_id: str, event: str, payload: dict[str, Json] | None = None
    ) -> bool: ...


def _copy(value: Any) -> Any:
    # Enforce the same value boundary locally and over the worker transport.
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (ValueError, TypeError, RecursionError) as exc:
        raise ContractViolationError("expected a JSON service value") from exc


class _Adapter:
    def __init__(self, check: Callable[[], None], **accessors: Callable[[], Any]):
        # Resolve only this facade's explicitly granted operations, lazily. In
        # particular, constructing a tool scope must not instantiate host LLMs.
        self.__check = check
        self.__accessors = accessors

    def __resolve(self, operation: str) -> Any:
        self.__check()
        try:
            value = self.__accessors[operation]()
        except (KeyError, AttributeError) as exc:
            raise ServiceUnavailableError(operation) from exc
        self.__check()
        return value

    def _field(self, operation: str) -> str:
        return str(self.__resolve(operation) or "")

    def _call(self, operation: str, *args: Any, **kwargs: Any) -> Any:
        method = self.__resolve(operation)
        if not callable(method):
            raise ServiceUnavailableError(operation)
        result = method(*args, **kwargs)
        self.__check()
        return result


class _Settings(_Adapter):
    def get(self, key: str, default: Json = None) -> Json:
        return _copy(self._call("get_config", key, _copy(default)))

    def set(self, key: str, value: Json) -> None:
        self._call("set_config", key, _copy(value))


class _State(_Adapter):
    def get(self, key: str, default: Json = None) -> Json:
        return _copy(self._call("read_state", key, _copy(default)))

    def set(self, key: str, value: Json) -> None:
        self._call("write_state", key, _copy(value))


class _Session(_Adapter):
    def info(self) -> SessionInfo:
        return SessionInfo(
            self._field("session_id"),
            str(self._call("session_surface")),
            str(self._call("session_source")),
            str(self._call("session_cwd")),
        )

    def profile(self) -> ProfileInfo:
        return ProfileInfo(self._field("profile_name"))


class _Events(_Adapter):
    def emit(self, event: str, payload: dict[str, Json] | None = None) -> int:
        return int(self._call("emit", event, _copy(payload)))


class _Messaging(_Adapter):
    def post(self, text: str) -> bool:
        result = self._call("post_message", text)
        return bool(getattr(result, "ok", result))

    def inject(self, content: str, role: str = "user") -> bool:
        return bool(self._call("inject_message", content, role))


class _Llm(_Adapter):
    def complete(
        self, messages: Sequence[Mapping[str, Json]], *, max_tokens: int | None = None
    ) -> str:
        result = self._call(
            "complete",
            _copy([dict(message) for message in messages]),
            max_tokens=max_tokens,
        )
        text = getattr(result, "text", result)
        if not isinstance(text, str):
            raise ContractViolationError("expected completion text")
        return text


class _Redaction(_Adapter):
    def redact(self, text: str, *, force: bool = False) -> str:
        return str(self._call("redact_text", text, force=force))


class _Rpc(_Adapter):
    def request_client(
        self, session_id: str, name: str, payload: Json = None, *, timeout: float = 60.0
    ) -> Json:
        return _copy(
            self._call(
                "request_client", session_id, name, _copy(payload), timeout=timeout
            )
        )

    def emit_to_session(
        self, session_id: str, event: str, payload: dict[str, Json] | None = None
    ) -> bool:
        return bool(self._call("emit_to_session", session_id, event, _copy(payload)))


class Services:
    """A fresh view for a single call. Saving a subservice does not extend its lifetime."""

    def __init__(self, ctx: Any, check: Callable[[], None]):
        self.settings: SettingsService = _Settings(
            check,
            get_config=lambda: ctx.get_config,
            set_config=lambda: ctx.set_config,
        )
        self.state: StateService = _State(
            check,
            read_state=lambda: ctx.state.get,
            write_state=lambda: ctx.state.set,
        )
        self.session: SessionService = _Session(
            check,
            session_id=lambda: getattr(ctx, "session_id", ""),
            profile_name=lambda: ctx.profile_name,
            session_surface=lambda: ctx.session_surface,
            session_source=lambda: ctx.session_source,
            session_cwd=lambda: ctx.session_cwd,
        )
        self.events: EventService = _Events(check, emit=lambda: ctx.emit)
        self.messaging: MessagingService = _Messaging(
            check,
            post_message=lambda: ctx.post_message,
            inject_message=lambda: ctx.inject_message,
        )
        self.llm: LlmService = _Llm(check, complete=lambda: ctx.llm.complete)
        self.redaction: RedactionService = _Redaction(
            check, redact_text=lambda: ctx.redact_text
        )
        self.rpc: RpcService = _Rpc(
            check,
            request_client=lambda: ctx.request_client,
            emit_to_session=lambda: ctx.emit_to_session,
        )

    def setting(self, key: str, default: Json = None) -> Json:
        return self.settings.get(key, default)

    def set_setting(self, key: str, value: Json) -> None:
        self.settings.set(key, value)

    def read_state(self, key: str, default: Json = None) -> Json:
        return self.state.get(key, default)

    def write_state(self, key: str, value: Json) -> None:
        self.state.set(key, value)

    read = read_state
    write = write_state
