"""Per-connection lookup reuse and isolation for independently scoped MCP calls."""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass

from agent.phase_timing import Phase, PhaseTiming
from agent.stream_diag import current_phase_timing


def tool_policy(config: Mapping, key: str) -> Mapping:
    tools = config.get("tools")
    value = tools.get(key) if isinstance(tools, Mapping) else None
    return value if isinstance(value, Mapping) else {}


def resource_key(fields: object, args: dict) -> tuple[str, ...] | None:
    if not isinstance(fields, (list, tuple)) or not 1 <= len(fields) <= 4:
        return None
    values = []
    for field in fields:
        value = args.get(field) if isinstance(field, str) else None
        if not isinstance(value, str) or not value.strip() or len(value) > 1024:
            return None
        values.append(value)
    return tuple(values)


def resource_keys_overlap(left: tuple[object, ...], right: tuple[object, ...]) -> bool:
    """Reserve a resource and its descendants, including a list's individual items."""
    length = min(len(left), len(right))
    return length > 0 and left[:length] == right[:length]


@dataclass(frozen=True, slots=True)
class LookupCachePolicy:
    ttl: int
    invalidators: frozenset[str]

    @classmethod
    def parse(cls, raw: object) -> LookupCachePolicy | None:
        if not isinstance(raw, Mapping):
            return None
        ttl, invalidators = raw.get("ttl_seconds"), raw.get("invalidate_on", ())
        if (
            type(ttl) is not int
            or ttl < 1
            or not isinstance(invalidators, (list, tuple))
        ):
            return None
        return cls(
            min(ttl, 900),
            frozenset(name for name in invalidators if isinstance(name, str)),
        )


def lookup_key(
    tool: str,
    args: dict,
    scope: str | None,
    policy: LookupCachePolicy,
    *,
    for_model: bool,
) -> tuple | None:
    # This is an exact lookup cache. Unrecognized queries, pagination and changed
    # policy get independent keys; nothing is persisted to disk.
    try:
        encoded = json.dumps(
            args, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError):
        return None
    return (scope, tool, encoded, policy, for_model) if len(encoded) < 2048 else None


class FastPathState:
    """Lives on one MCPServerTask; all methods run on its MCP event loop."""

    def __init__(self) -> None:
        self._session: object | None = None
        self._lookups: OrderedDict[tuple, tuple[float, str]] = OrderedDict()
        self._active: dict[tuple[str, ...], asyncio.Event] = {}
        self.revision = 0

    def bind(self, session: object) -> None:
        if session is not self._session:
            self._session = session
            self.invalidate()

    def invalidate(self, tool: str | None = None) -> None:
        self.revision += 1
        if tool is None:
            self._lookups.clear()
            return
        for key in list(self._lookups):
            if tool in key[3].invalidators:
                self._lookups.pop(key)

    def read(self, key: tuple) -> str | None:
        entry = self._lookups.get(key)
        if entry is None:
            return None
        expires, result = entry
        if time.monotonic() >= expires:
            self._lookups.pop(key)
            return None
        self._lookups.move_to_end(key)
        return result

    def write(self, key: tuple, result: str, *, revision: int) -> None:
        if revision != self.revision or len(result) > 64 * 1024:
            return
        self._lookups[key] = (time.monotonic() + key[3].ttl, result)
        self._lookups.move_to_end(key)
        if len(self._lookups) > 32:
            self._lookups.popitem(last=False)

    async def reserve(self, key: tuple[str, ...]) -> None:
        while True:
            prior = next(
                (
                    done
                    for held, done in self._active.items()
                    if resource_keys_overlap(key, held)
                ),
                None,
            )
            if prior is None:
                self._active[key] = asyncio.Event()
                return
            await prior.wait()

    def release(self, key: tuple[str, ...]) -> None:
        self._active.pop(key).set()

    async def drain(self) -> None:
        # Caller holds the RPC lock, so the active set cannot gain any new calls.
        for done in tuple(self._active.values()):
            await done.wait()


def _document(text: str) -> dict:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    structured = value.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    payload = value.get("result", value)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return {}
    return payload if isinstance(payload, dict) else {}


def _matches(expected: object, observed: object) -> bool:
    if isinstance(expected, dict) and isinstance(observed, dict):
        return all(
            key in observed and _matches(value, observed[key])
            for key, value in expected.items()
        )
    return type(expected) is type(observed) and expected == observed


@dataclass(frozen=True, slots=True)
class Verification:
    timing: PhaseTiming
    target: tuple
    values: dict
    started: float
    is_write: bool

    @classmethod
    def for_call(
        cls,
        config: Mapping,
        connection: FastPathState,
        scope: str | None,
        tool: str,
        resource: tuple[str, ...] | None,
        args: dict,
        read_only: bool,
    ) -> Verification | None:
        timing = current_phase_timing()
        if timing is None or resource is None:
            return None
        rules = tool_policy(config, "verify_updates")
        read_tool = rules.get(tool)
        patch = args.get("body")
        if (
            not read_only
            and isinstance(read_tool, str)
            and isinstance(patch, dict)
            and patch
        ):
            return cls(
                timing,
                (connection, scope, read_tool, *resource),
                patch,
                time.monotonic(),
                True,
            )
        if not read_only or tool not in rules.values():
            return None
        target = (connection, scope, tool, *resource)
        expected = timing.expected(target)
        return (
            cls(timing, target, expected, time.monotonic(), False)
            if expected is not None
            else None
        )

    def finish(self, text: str, *, error: bool) -> None:
        if self.is_write:
            if error:
                self.timing.failed_verification()
            else:
                self.timing.expect(self.target, self.values)
            return
        self.timing.record(Phase.VERIFY, self.started)
        if not error:
            actual = _document(text)
            if actual.get("id") == self.target[-1] and _matches(self.values, actual):
                self.timing.confirmed(self.target, self.values)
