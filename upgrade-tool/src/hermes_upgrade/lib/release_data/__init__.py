"""Ordered DEFAULT_CONFIG deltas and literal change points; see sources.txt for tag/line ranges.

Extracted from tagged ASTs: literal dictionaries (including **), lists, numbers, strings,
integer products, image-name constants/interpolation, VOICE_DEFAULTS and the fixed _aux
block (optional reasoning_effort, then keyword arguments). No application imports.
"""

import json
from copy import deepcopy
from functools import cache
from pathlib import Path

from hermes_upgrade import RELEASES


@cache
def _data(name: str) -> dict:
    return json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))


def literal(target: str, name: str):
    variants = _data("literals")[name]
    for release in reversed(RELEASES[: RELEASES.index(target) + 1]):
        if release in variants:
            return deepcopy(variants[release])
    raise ValueError(f"{name} not defined in {target}")


@cache
def _defaults(target: str) -> dict:
    i = RELEASES.index(target)
    result = defaults(RELEASES[i - 1]) if i else {}
    for path, operation, *values in _data("defaults")[target]:
        node = result
        for key in path if operation == "order" else path[:-1]:
            node = node[key]
        if operation == "order":
            for key in values[0]:
                node[key] = node.pop(key)
        elif operation == "delete":
            del node[path[-1]]
        else:
            node[path[-1]] = deepcopy(values[0])
    return result


def defaults(target: str) -> dict:
    """Return a caller-owned mapping in declaration order."""
    return deepcopy(_defaults(target))
