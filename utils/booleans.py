"""Parse boolean tokens and values while preserving caller defaults."""

import math
from typing import Any

from utils.env import TRUTHY_STRINGS

FALSY_STRINGS = frozenset({"0", "false", "no", "off"})


def parse_bool_token(value: str) -> bool | None:
    """Return True/False for a recognized boolean token, or None when unrecognized."""
    token = value.strip().lower()
    if token in TRUTHY_STRINGS:
        return True
    if token in FALSY_STRINGS:
        return False
    return None


def parse_bool(value: Any, default: bool = False) -> bool:
    """Coerce bool-ish config/env values while preserving *default* for None and unknown values.

    Unlike ``utils.env.is_truthy_value`` (which maps any unknown string to False), unrecognized
    strings, NaN floats, and non-scalar containers return *default* so opt-out (``default=True``)
    callers stay safe.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, float):
        return default if math.isnan(value) else value != 0
    if isinstance(value, str):
        parsed = parse_bool_token(value)
        return default if parsed is None else parsed
    return default
