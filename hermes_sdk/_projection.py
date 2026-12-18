"""Allowlisted, detached native projections. Not a transport or redaction service."""

from collections.abc import Mapping
from dataclasses import MISSING, fields
from enum import Enum
from functools import cache
from inspect import get_annotations
from math import isfinite
from types import MappingProxyType, UnionType
from typing import Literal, NewType, TypeAlias, Union, get_args, get_origin
from urllib.parse import urlsplit

Json: TypeAlias = (
    bool | int | float | str | None | tuple["Json", ...] | Mapping[str, "Json"]
)
Arguments: TypeAlias = Mapping[str, Json]


def _copy(value, frozen, depth=0):
    if depth > 64:
        raise ValueError("hook payload exceeds nesting bound")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, Mapping):
        data = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("expected a JSON string key")
            data[key] = _copy(item, frozen, depth + 1)
        return MappingProxyType(data) if frozen else data
    if type(value) in (list, tuple):
        seq = (_copy(item, frozen, depth + 1) for item in value)
        return tuple(seq) if frozen else list(seq)
    raise TypeError("not finite JSON data")


def thaw(value):
    return _copy(value, False)


def _matches(t, value):
    if isinstance(t, NewType):
        return type(value) is t.__supertype__
    if t is Json:
        return True  # Already validated by the recursive copy.
    if get_origin(t) is Mapping:
        return isinstance(value, Mapping)
    origin, args = get_origin(t), get_args(t)
    if origin in (Union, UnionType):
        return any(_matches(item, value) for item in args)
    if origin is tuple:
        return type(value) is tuple and all(_matches(args[0], item) for item in value)
    if origin is Literal:
        return type(value) is str and value in args
    return type(value) is t


def _get(obj, name, default=MISSING):
    return (
        obj.get(name, default)
        if isinstance(obj, Mapping)
        else getattr(obj, name, default)
    )


def _select(obj, names):
    result = {}
    for key in names.split():
        value = _get(obj, key)
        if value is not MISSING:
            result[key] = value.value if isinstance(value, Enum) else value
    return result


def _source(obj):
    if obj is MISSING or obj is None:
        raise TypeError("missing source")
    source = _select(
        obj, "platform chat_id thread_id user_id message_id source_kind chat_type"
    )
    if not source:
        raise TypeError("unrecognized source")
    return source


def _inbound(data):
    event = data.get("event")
    if event is None:
        raise TypeError("missing inbound event")
    view = _select(event, "text message_id")
    view["source_view"] = _source(_get(event, "source"))
    view["ingress_variant"] = data.get("ingress_variant", "unknown")
    for key, attr in (
        ("message_type", "kind"),
        ("media_types", "media_descriptors"),
        ("reply_to_message_id", "reply_ref"),
    ):
        if key in (piece := _select(event, key)):
            view[attr] = piece[key]
    return view


def _assistant(value):
    message = _select(value, "role content name id")
    if not message:
        raise TypeError("unrecognized assistant message")
    calls = _get(value, "tool_calls")
    if calls is not MISSING:
        message["tool_calls"] = (
            None if calls is None else [_tool_call(c) for c in calls]
        )
    return message


def _tool_call(call):
    result = _select(call, "id type name arguments")
    function = _get(call, "function")
    if function is not MISSING:
        result["function"] = _select(function, "name arguments")
    if not result:
        raise TypeError("unrecognized tool call")
    return result


def _tick(obj):
    result = _select(
        obj,
        "reclaimed promoted reconciled_orphans reaped_terminal_workers "
        "skipped_unassigned auto_assigned_default skipped_nonspawnable "
        "skipped_per_profile_capped crashed auto_blocked timed_out stale "
        "respawn_guarded rate_limited skipped_locked memory_pressure",
    )
    if "skipped_locked" not in result:
        raise TypeError("missing dispatch state")
    spawned = _get(obj, "spawned")
    if spawned is not MISSING:
        result["spawned"] = [(task, assignee) for task, assignee, _path in spawned]
    return result


_ALIASES = {
    "message": "error_message",
    "body_preview": "error_body",
    "request_preview": "request",
    "response_preview": "response",
    "source_view": "source",
    "redacted_params": "params",
    "payload_view": "payload",
}


@cache
def _schema(event):
    # Resolve deferred annotations once per class, without expanding recursive
    # JSON aliases. get_annotations (unlike dataclasses.fields) is not inherited.
    hints = {}
    for base in reversed(event.__mro__):
        hints.update(get_annotations(base, eval_str=True))
    return tuple(
        (f, hints[f.name])
        for f in fields(event)
        if f.name not in ("present", "empty_ids")
    )


def freeze_event(event):
    """Also detach containers when constructing an event outside the adapter."""
    for key in ("present", "empty_ids"):
        keys = frozenset(getattr(event, key))
        if not all(type(k) is str for k in keys):
            raise TypeError("expected field names")
        object.__setattr__(event, key, keys)
    for field, annotation in _schema(type(event)):
        value = _copy(getattr(event, field.name), True)
        if not _matches(annotation, value):
            raise TypeError(f"{type(event).__name__}: invalid {field.name}")
        object.__setattr__(event, field.name, value)


def local_model_url(value: object) -> str | None:
    """Limit route recognition to local HTTP endpoints, never remote provider URLs."""
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
        if url.scheme not in ("http", "https") or url.username is not None:
            return None
        if url.hostname not in {
            "127.0.0.1",
            "::1",
            "localhost",
            "host.openshell.internal",
        }:
            return None
        host = "[::1]" if url.hostname == "::1" else url.hostname
        port = f":{url.port}" if url.port is not None else ""
    except ValueError:
        return None
    return f"{url.scheme}://{host}{port}{url.path}"


def _project_field(kind, key, raw):
    if key == "base_url":
        return local_model_url(raw)
    if key == "assistant_message":
        return _assistant(raw)
    if key == "result" and kind == "DispatchTick":
        return _tick(raw)
    if key == "source_view" and kind == "Admitted":
        return _source(raw)
    if key == "middleware_trace" and raw is not None:
        if type(raw) not in (list, tuple) or not all(
            isinstance(t, Mapping) for t in raw
        ):
            raise TypeError("invalid trace")
        return [_select(t, "source reason name") for t in raw]
    if key == "platform" and isinstance(raw, Enum):
        return raw.value
    return raw


def project(event, data):
    """Map only known legacy kwargs; unknown fields can include live objects."""
    kind = event.__name__
    if kind == "Inbound":
        data = _inbound(data)
    values = {}
    empty_ids = set()
    for field, _ in _schema(event):
        key = field.name
        src = key if kind == "Inbound" else _ALIASES.get(key, key)
        if src not in data:
            if field.default is MISSING:
                raise TypeError(f"{kind}: missing {key}")
            continue
        raw = _project_field(kind, key, data[src])
        if (
            (key.endswith("_id") or key == "session_key")
            and type(raw) is str
            and not raw
        ):
            if field.default is MISSING:
                raise TypeError(f"{kind}: missing {key}")
            empty_ids.add(key)
            raw = None
        values[key] = raw
    if kind == "TurnEnded" and not values:
        raise TypeError("missing turn facts")
    return event(present=frozenset(values), empty_ids=frozenset(empty_ids), **values)
