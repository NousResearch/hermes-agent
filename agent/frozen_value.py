"""An immutable stand-in for a JSON-shaped value, to tell whether it still is what an earlier digest covered.

Two values freeze equal only when they serialize and ``repr`` the same: numbers carry their type and floats
their ``repr`` (``True == 1 == 1.0`` and ``0.0 == -0.0`` in Python), dicts keep their key order, and anything
that is not exactly a JSON type refuses to freeze. The frozen form shares nothing mutable with the value, so
an edit made in place anywhere inside it shows. Comparing two frozen forms costs one pointer check for each
string both share, however long the string is.
"""

from __future__ import annotations

import copy
from typing import Any

from agent.compaction.scale_notes import ScaledUrl


class Unfreezable(TypeError):
    """The value holds something other than plain JSON types."""


def freeze(value: Any) -> Any:
    kind = type(value)
    if kind is str or kind is ScaledUrl or value is None:
        return value
    if kind is dict:
        flat: list[Any] = [dict]
        for key, item in value.items():
            flat.append(key if type(key) is str else freeze(key))
            flat.append(item if type(item) is str else freeze(item))
        return tuple(flat)
    if kind is list:
        return (list, *[item if type(item) is str else freeze(item) for item in value])
    if kind is int or kind is bool:
        return (kind, value)
    if kind is float:
        return (float, repr(value))
    raise Unfreezable(kind.__name__)


def freeze_or_unique(value: Any) -> Any:
    """:func:`freeze`, or a fresh object equal to nothing else when *value* cannot be frozen (its digest is
    then taken again every time)."""
    try:
        return freeze(value)
    except (Unfreezable, RecursionError):
        return object()


_SCALARS = frozenset({str, int, float, bool, type(None)})


def copy_value(value: Any) -> Any:
    """``copy.deepcopy`` at a third of its cost for a JSON-shaped value: no memo of what was already copied, so
    a container reached twice is copied twice. Anything that is not exactly a JSON type goes to ``deepcopy``."""
    kind = type(value)
    if kind is dict:
        return {key: item if type(item) is str else copy_value(item) for key, item in value.items()}
    if kind is list:
        return [item if type(item) is str else copy_value(item) for item in value]
    return value if kind in _SCALARS else copy.deepcopy(value)
