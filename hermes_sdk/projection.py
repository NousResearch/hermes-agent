"""Allowlisted, detached native projections. Not a transport or redaction service."""

from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, field, fields
from decimal import Decimal
from enum import Enum
from functools import cache
from inspect import get_annotations
from ipaddress import IPv4Address, IPv6Address, ip_address
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType, UnionType
from typing import ClassVar, Final, Literal, NewType, TypeAlias, TypeGuard, Union, get_args, get_origin, is_typeddict
from urllib.parse import urlsplit

Json: TypeAlias = (
    bool | int | float | str | None | list["Json"] | dict[str, "Json"]
)
"""A JSON value in plain Python containers."""
Arguments: TypeAlias = dict[str, Json]
"""A JSON object, such as a tool's arguments."""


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
"""A JSON value a plugin may return. Also accepts tuples and read-only mappings."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """Base of hook events other than `ModelOutput`.

    `present` names the fields the host supplied, so an omitted field differs from a null one.
    `empty_ids` names the ID fields that arrived as empty strings and read as `None`.
    """

    # Distinguish an omitted field from an explicitly null/empty field.
    present: frozenset[str] = frozenset()
    empty_ids: frozenset[str] = frozenset()

    # Set only where nothing is written back: a value that is not JSON is replaced, not refused.
    _replaces_values: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _detach_event(self)


def _scalar(value: object) -> TypeGuard[bool | int | float | None]:
    return value is None or type(value) in (bool, int) or (type(value) is float and isfinite(value))


def _sequence(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return type(value) in (list, tuple)


class UnrepresentableValue(ValueError):
    """This value is too deeply nested or too large for a hook event or a plugin's answer."""


MAX_VALUES: Final = 1_000_000
"""Values one event or answer may hold. Bounds a small value whose shared children expand without end."""
MAX_DEPTH: Final = 64
"""Levels of nesting one field may hold. Also stops a value that contains itself."""


def _stand_in(value: object) -> Json:
    """What an observer sees in place of a value JSON has no form for. Never the value's own text: it may be a
    live object."""
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if isinstance(value, memoryview):
        return f"<{value.nbytes} bytes>"
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, (Real, Decimal)):
        try:
            number = float(value)
        except (OverflowError, ValueError):  # a huge fraction, a signaling NaN
            return None
        return number if isfinite(number) else None
    return f"<{type(value).__name__}>"


@dataclass(slots=True)
class _Copy:
    remaining: int = field(default_factory=lambda: MAX_VALUES)
    replace: bool = False

    def detach(self, value: object, depth: int = 0) -> Json:
        self.remaining -= 1
        if depth > MAX_DEPTH or self.remaining < 0:
            raise UnrepresentableValue("hook payload exceeds nesting or size limit")
        if isinstance(value, str):
            return str.__str__(value)
        if _scalar(value):
            return value
        if isinstance(value, Mapping):
            data: dict[str, Json] = {}
            for key, item in value.items():
                if isinstance(key, str):
                    plain = str.__str__(key)
                elif self.replace:
                    plain = str(_stand_in(key))
                else:
                    raise TypeError("expected a JSON string key")
                if plain in data and not self.replace:
                    raise ValueError("duplicate JSON string key")
                data[plain] = self.detach(item, depth + 1)
            return data
        if _sequence(value):
            return [self.detach(item, depth + 1) for item in value]
        if not self.replace:
            raise TypeError("not finite JSON data")
        if isinstance(value, Enum):
            return self.detach(value.value, depth + 1)
        if isinstance(value, (list, tuple, set, frozenset)):
            return [self.detach(item, depth + 1) for item in value]
        return _stand_in(value)


def thaw(value: object) -> Json:
    """Copy a JSON value into plain containers without retaining the sender's objects."""
    return _Copy().detach(value)


def _matches(t: object, value: Json) -> bool:
    if isinstance(t, NewType):
        return type(value) is t.__supertype__
    if t is Json:
        return True  # Already validated by the recursive copy.
    if is_typeddict(t):
        return type(value) is dict and t.__dict__["__required_keys__"] <= set(value) <= set(t.__annotations__)
    if get_origin(t) is dict:
        return isinstance(value, dict)
    origin, args = get_origin(t), get_args(t)
    if origin in (Union, UnionType):
        return any(_matches(item, value) for item in args)
    if origin is list:
        return type(value) is list and all(_matches(args[0], item) for item in value)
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
    # Text only: signatures and sealed reasoning items stay with Hermes.
    reasoning = _get(value, "reasoning", None)
    message["reasoning"] = reasoning if isinstance(reasoning, str) else None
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


def _detach_event(event: Event) -> None:
    """Also detach containers when constructing an event outside the adapter."""
    for key in ("present", "empty_ids"):
        keys = frozenset(getattr(event, key))
        if not all(type(k) is str for k in keys):
            raise TypeError("expected field names")
        object.__setattr__(event, key, keys)
    copier = _Copy(replace=event._replaces_values)
    for name, _, annotation in _schema(type(event)):
        value = copier.detach(getattr(event, name))
        if not _matches(annotation, value):
            raise TypeError(f"{type(event).__name__}: invalid {name}")
        object.__setattr__(event, name, value)


def _ip_locality(address: IPv4Address | IPv6Address) -> Literal["loopback", "private", "remote"] | None:
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_unspecified:
        return None
    if address.is_loopback:
        return "loopback"
    if address.is_link_local:
        return "private"
    if isinstance(address, IPv4Address):
        a, b, *_ = address.packed
        if (
            a == 10
            or (a == 172 and 16 <= b <= 31)
            or (a == 192 and b == 168)
            or (a == 100 and 64 <= b <= 127)
        ):
            return "private"
    elif address.packed[0] in (252, 253):
        return "private"
    return "remote"


def route_locality(value: object) -> Literal["loopback", "private", "remote"] | None:
    """Classify HTTP endpoints without resolving names or exposing their addresses."""
    if not isinstance(value, str):
        return None
    try:
        url = urlsplit(value)
        host = url.hostname
        if url.scheme not in ("http", "https") or not host or url.port == 0:
            return None
    except ValueError:
        return None
    host = host.removesuffix(".")
    if not host:
        return None
    if host == "localhost":
        return "loopback"
    if host.endswith((".local", ".lan")) or host == "host.openshell.internal":
        return "private"
    try:
        address = ip_address(host)
    except ValueError:
        return "remote"
    return _ip_locality(address)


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
    if key == "reason" and kind in ("SessionClosing", "SessionReset"):
        return _close_reason(raw)
    return raw


def _close_reason(raw: object) -> str | None:
    """Classify the host's close reasons; any other named reason is an ordinary close."""
    if not isinstance(raw, str) or not raw:
        return None
    if raw in ("shutdown", "tui_shutdown") or raw.startswith("compute_host_"):
        return "shutdown"
    if raw in ("new_session", "session_boundary"):
        return "new_session"
    if raw in ("idle_timeout", "lru_evict"):
        return "expired"
    return "closed"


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
        if key == "assistant_message" and isinstance(raw, dict) and "assistant_reasoning" in data:
            raw = {**raw, "reasoning": data["assistant_reasoning"]}
        if (
            (key.endswith("_id") or key == "session_key")
            and isinstance(raw, str)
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
