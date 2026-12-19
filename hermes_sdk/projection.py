"""Allowlisted, detached native projections. Not a transport or redaction service."""

from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from functools import cache
from inspect import get_annotations
from math import isfinite
from types import MappingProxyType, UnionType
from typing import Literal, NewType, TypeAlias, TypeGuard, Union, get_args, get_origin
from urllib.parse import urlsplit

Json: TypeAlias = (
    bool | int | float | str | None | tuple["Json", ...] | Mapping[str, "Json"]
)
Arguments: TypeAlias = Mapping[str, Json]


InputJson: TypeAlias = (
    bool
    | int
    | float
    | str
    | None
    | list["InputJson"]
    | tuple["InputJson", ...]
    | Mapping[str, "InputJson"]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    # Distinguish an omitted field from an explicitly null/empty field.
    present: frozenset[str] = frozenset()
    empty_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        freeze_event(self)


def _scalar(value: object) -> TypeGuard[bool | int | float | str | None]:
    return value is None or type(value) in (str, bool, int) or (type(value) is float and isfinite(value))


def _sequence(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return type(value) in (list, tuple)


class UnrepresentableValue(ValueError):
    """An optional edit cannot represent this native value on the hook wire."""


_MAX_DEPTH = 64
_MAX_NODES = 65_536


def _freeze(
    value: object,
    depth: int,
    active: set[int],
    memo: dict[int, tuple[Json, int, int]],
    keepalive: list[object],
    budget: list[int],
) -> tuple[Json, int, int]:
    if depth > _MAX_DEPTH:
        raise UnrepresentableValue("hook payload exceeds nesting bound")
    if type(value) is float and not isfinite(value):
        raise UnrepresentableValue("not finite JSON data")
    if _scalar(value):
        if budget[0] <= 0:
            raise UnrepresentableValue("hook payload exceeds size bound")
        budget[0] -= 1
        return value, 0, 1
    if not isinstance(value, Mapping) and not _sequence(value):
        raise TypeError("not finite JSON data")
    obj_id = id(value)
    if obj_id in active:
        raise UnrepresentableValue("hook payload contains a cycle")
    cached = memo.get(obj_id)
    if cached is not None:
        frozen, height, weight = cached
        if depth + height > _MAX_DEPTH:
            raise UnrepresentableValue("hook payload exceeds nesting bound")
        if weight > budget[0]:
            raise UnrepresentableValue("hook payload exceeds size bound")
        budget[0] -= weight
        return frozen, height, weight
    if budget[0] <= 0:
        raise UnrepresentableValue("hook payload exceeds size bound")
    budget[0] -= 1
    active.add(obj_id)
    try:
        height = 0
        weight = 1
        if isinstance(value, Mapping):
            data: dict[str, Json] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError("expected a JSON string key")
                child, child_height, child_weight = _freeze(
                    item, depth + 1, active, memo, keepalive, budget
                )
                data[key] = child
                height = max(height, child_height + 1)
                weight += child_weight
            result: Json = MappingProxyType(data)
        else:
            items: list[Json] = []
            for item in value:
                child, child_height, child_weight = _freeze(
                    item, depth + 1, active, memo, keepalive, budget
                )
                items.append(child)
                height = max(height, child_height + 1)
                weight += child_weight
            result = tuple(items)
    finally:
        active.remove(obj_id)
    keepalive.append(value)
    memo[obj_id] = (result, height, weight)
    return result, height, weight


def freeze(value: object, depth: int = 0) -> Json:
    """Validate and detach values before a hook observes them."""
    result, _, _ = _freeze(value, depth, set(), {}, [], [_MAX_NODES])
    return result


def _thaw(
    value: object,
    depth: int,
    active: set[int],
    sizes: dict[int, tuple[int, int]],
    keepalive: list[object],
    budget: list[int],
) -> tuple[InputJson, int, int]:
    if depth > _MAX_DEPTH:
        raise ValueError("hook payload exceeds nesting bound")
    if not isinstance(value, Mapping) and not _sequence(value):
        if _scalar(value):
            if budget[0] <= 0:
                raise ValueError("hook payload exceeds size bound")
            budget[0] -= 1
            return value, 0, 1
        raise TypeError("not finite JSON data")
    obj_id = id(value)
    if obj_id in active:
        raise ValueError("hook payload contains a cycle")
    measured = sizes.get(obj_id)
    if measured is not None:
        height, weight = measured
        if depth + height > _MAX_DEPTH:
            raise ValueError("hook payload exceeds nesting bound")
        if weight > budget[0]:
            raise ValueError("hook payload exceeds size bound")
    if budget[0] <= 0:
        raise ValueError("hook payload exceeds size bound")
    budget[0] -= 1
    active.add(obj_id)
    try:
        height = 0
        weight = 1
        if isinstance(value, Mapping):
            data: dict[str, InputJson] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError("expected a JSON string key")
                child, child_height, child_weight = _thaw(
                    item, depth + 1, active, sizes, keepalive, budget
                )
                data[key] = child
                height = max(height, child_height + 1)
                weight += child_weight
            result: InputJson = data
        else:
            items: list[InputJson] = []
            for item in value:
                child, child_height, child_weight = _thaw(
                    item, depth + 1, active, sizes, keepalive, budget
                )
                items.append(child)
                height = max(height, child_height + 1)
                weight += child_weight
            result = items
    finally:
        active.remove(obj_id)
    if measured is None:
        keepalive.append(value)
        sizes[obj_id] = (height, weight)
    return result, height, weight


def thaw(value: object, depth: int = 0) -> InputJson:
    """Return writable native containers without retaining a plugin-owned reference."""
    result, _, _ = _thaw(value, depth, set(), {}, [], [_MAX_NODES])
    return result


def _matches(t: object, value: Json) -> bool:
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


def _mapping(value: object) -> TypeGuard[Mapping[str, object]]:
    return isinstance(value, Mapping)


def _get(obj: object, name: str, default: object = MISSING) -> object:
    return (
        obj.get(name, default)
        if _mapping(obj)
        else getattr(obj, name, default)
    )


def _select(obj: object, names: str) -> dict[str, object]:
    result = {}
    for key in names.split():
        value = _get(obj, key)
        if value is not MISSING:
            result[key] = value.value if isinstance(value, Enum) else value
    return result


def _source(obj: object) -> dict[str, object]:
    if obj is MISSING or obj is None:
        raise TypeError("missing source")
    source = _select(
        obj, "platform chat_id thread_id user_id message_id source_kind chat_type"
    )
    if not source:
        raise TypeError("unrecognized source")
    return source


def _inbound(data: Mapping[str, object]) -> dict[str, object]:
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


def _assistant(value: object) -> dict[str, object]:
    message = _select(value, "role content name id")
    if not message:
        raise TypeError("unrecognized assistant message")
    calls = _get(value, "tool_calls")
    if calls is not MISSING:
        if calls is not None and not isinstance(calls, Iterable):
            raise TypeError("invalid tool calls")
        message["tool_calls"] = (
            None if calls is None else [_tool_call(c) for c in calls]
        )
    return message


def _tool_call(call: object) -> dict[str, object]:
    result = _select(call, "id type name arguments")
    function = _get(call, "function")
    if function is not MISSING:
        result["function"] = _select(function, "name arguments")
    if not result:
        raise TypeError("unrecognized tool call")
    return result


def _tick(obj: object) -> dict[str, object]:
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
        if not isinstance(spawned, Iterable):
            raise TypeError("invalid dispatch rows")
        rows = []
        for row in spawned:
            if not isinstance(row, Iterable):
                raise TypeError("invalid dispatch row")
            task, assignee, _path = row
            rows.append((task, assignee))
        result["spawned"] = rows
    return result


_ALIASES = MappingProxyType({
    "message": "error_message",
    "body_preview": "error_body",
    "request_preview": "request",
    "response_preview": "response",
    "source_view": "source",
    "redacted_params": "params",
    "payload_view": "payload",
})


@cache
def _schema(event: type[Event]) -> tuple[tuple[str, bool, object], ...]:
    # Resolve deferred annotations once per class, without expanding recursive
    # JSON aliases. get_annotations (unlike dataclasses.fields) is not inherited.
    hints = {}
    for base in reversed(event.__mro__):
        hints.update(get_annotations(base, eval_str=True))
    return tuple(
        (f.name, f.default is MISSING, hints[f.name])
        for f in fields(event)
        if f.name not in ("present", "empty_ids")
    )


def freeze_event(event: Event) -> None:
    """Also detach containers when constructing an event outside the adapter."""
    for key in ("present", "empty_ids"):
        keys = frozenset(getattr(event, key))
        if not all(type(k) is str for k in keys):
            raise TypeError("expected field names")
        object.__setattr__(event, key, keys)
    for name, _, annotation in _schema(type(event)):
        value = freeze(getattr(event, name))
        if not _matches(annotation, value):
            raise TypeError(f"{type(event).__name__}: invalid {name}")
        object.__setattr__(event, name, value)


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


def _project_field(kind: str, key: str, raw: object) -> object:
    if key == "base_url":
        return local_model_url(raw)
    if key == "assistant_message":
        return _assistant(raw)
    if key == "result" and kind == "DispatchTick":
        return _tick(raw)
    if key == "source_view" and kind == "Admitted":
        return _source(raw)
    if key == "middleware_trace" and raw is not None:
        if not _sequence(raw) or not all(
            isinstance(t, Mapping) for t in raw
        ):
            raise TypeError("invalid trace")
        return [_select(t, "source reason name") for t in raw]
    if key == "platform" and isinstance(raw, Enum):
        return raw.value
    return raw


def project(event: type[Event], data: Mapping[str, object]) -> Event:
    """Map only known legacy kwargs; unknown fields can include live objects."""
    kind = event.__name__
    if kind == "Inbound":
        data = _inbound(data)
    values = {}
    empty_ids = set()
    for key, required, _ in _schema(event):
        src = key if kind == "Inbound" else _ALIASES.get(key, key)
        if src not in data:
            if required:
                raise TypeError(f"{kind}: missing {key}")
            continue
        raw = _project_field(kind, key, data[src])
        if (
            (key.endswith("_id") or key == "session_key")
            and type(raw) is str
            and not raw
        ):
            if required:
                raise TypeError(f"{kind}: missing {key}")
            empty_ids.add(key)
            raw = None
        values[key] = raw
    if kind == "TurnEnded" and not values:
        raise TypeError("missing turn facts")
    return event(present=frozenset(values), empty_ids=frozenset(empty_ids), **values)
