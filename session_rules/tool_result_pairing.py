"""Which assistant call each tool result answers: the one pairing rule compaction and archiving share.

``tool_call_id`` is not unique across a transcript: llama.cpp reuses one constant id, other providers
restart ``call_0`` each turn, and a resumed history can repeat an id. A whole-transcript ``id -> call``
map labels an older result with whichever call reused the id last, so the summarizer reads the wrong
command and an archive read-back skips the result's own original. Each result therefore pairs with the
NEAREST PRECEDING assistant call carrying any alias of its id (``call_id`` / ``id`` /
``response_item_id`` / a ``call_id|item_id`` bridge composite).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

UNPAIRED: tuple[str, str] = ("unknown", "")
AMBIGUOUS: tuple[str, str] = ("ambiguous", "")


@dataclass(eq=False)
class _Outstanding:
    aliases: frozenset[str]
    remaining: int
    guarded: bool
    overlapped: bool


class _OverlapGuard:
    """Track only outstanding result counts, leaving call attribution to the pairing pass."""

    def __init__(self, guard: Callable[[str], bool]):
        self._by_alias: dict[str, _Outstanding] = {}
        self._guard = guard

    def call(self, aliases: frozenset[str], name: str) -> None:
        groups = self._groups(aliases)
        all_aliases = aliases.union(*(group.aliases for group in groups))
        pending = _Outstanding(
            all_aliases, 1 + sum(group.remaining for group in groups),
            self._guard(name) or any(group.guarded for group in groups),
            bool(groups),
        )
        for alias in all_aliases:
            self._by_alias[alias] = pending

    def _groups(self, aliases: frozenset[str]) -> set[_Outstanding]:
        return {self._by_alias[alias] for alias in aliases if alias in self._by_alias}

    def result(self, aliases: frozenset[str]) -> bool:
        groups = self._groups(aliases)
        if len(groups) != 1:
            return any(group.guarded for group in groups)
        (group,) = groups
        ambiguous = group.guarded and group.overlapped
        group.remaining -= 1
        if group.remaining == 0:
            for alias in group.aliases:
                del self._by_alias[alias]
        return ambiguous



def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def calls_for_rows(
    messages: list[Any], *, reject_overlaps_for: Callable[[str], bool] | None = None,
) -> list[tuple[str, str]]:
    """``(tool_name, raw_arguments)`` of the call each row answers, index-aligned with *messages*:
    the nearest preceding assistant call carrying an alias of the row's ``tool_call_id``. Rows that are
    not tool results, or answer no preceding call, get ``UNPAIRED``. Arguments are the raw string (a
    dict-shaped argument payload is JSON-encoded). With a guard, overlapping calls sharing an
    alias produce AMBIGUOUS if any of those calls matches the guard. Their result rows retire
    the overlap without assigning an outcome to any of its calls."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    latest: dict[str, tuple[str, str]] = {}
    guard = _OverlapGuard(reject_overlaps_for) if reject_overlaps_for is not None else None
    out: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "tool":
            aliases = tool_result_id_variants(msg.get("tool_call_id"))
            if guard is not None and guard.result(aliases):
                out.append(AMBIGUOUS)
            else:
                out.append(next((latest[v] for v in aliases if v in latest), UNPAIRED))
            continue
        out.append(UNPAIRED)
        if role != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            fn = _field(tc, "function")
            name = _field(fn, "name") or "unknown"
            args = _field(fn, "arguments") or ""
            call = (str(name), args if isinstance(args, str) else json.dumps(args, default=str))
            aliases = tool_call_id_variants(tc)
            if guard is not None:
                guard.call(aliases, call[0])
            for variant in aliases:
                latest[variant] = call
    return out
