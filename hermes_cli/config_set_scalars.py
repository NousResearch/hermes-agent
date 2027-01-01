"""Text -> typed value for ``hermes config set`` arguments and whole-value ``${VAR}`` references."""

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional


def _coerce_int(value: str):
    """int(value) for a clean integer literal (signs/whitespace/underscores OK), else None."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: str):
    """``float(value)`` only when the conversion preserves its decimal value; NaN/inf rejected.
    Decimal-looking identifiers more precise than a binary float must stay strings."""
    try:
        f = float(value)
        if f != f or f in (float("inf"), float("-inf")) or Decimal(value) != Decimal(str(f)):
            return None
    except (TypeError, ValueError, InvalidOperation):
        return None
    return f


_SCALAR_WORDS = {
    'true': True, 'yes': True, 'on': True,
    'false': False, 'no': False, 'off': False,
    # YAML null. Many DEFAULT_CONFIG leaves are "null/absent = off"; without this,
    # ``config set X null`` stored the truthy string "null" and the feature could never be cleared.
    'null': None, 'none': None, '~': None}


# String-valued settings whose documented values still include the legacy YAML booleans
# (``updates.pre_update_backup``: true -> full, false -> off). ``config set`` writes ``true``/``false``
# there as booleans, not as the quoted strings the YAML writer would otherwise emit (#137183).
_LEGACY_BOOLEAN_CONFIG_KEYS = frozenset({"updates.pre_update_backup", "compression.codex_responses_native"})


def _legacy_boolean_word(key: str, value: str) -> Optional[bool]:
    """``True``/``False`` for a literal ``true``/``false`` on a :data:`_LEGACY_BOOLEAN_CONFIG_KEYS`
    key, else None. Only those two words: mode names (``off``, ``quick``), the other YAML 1.1
    boolean spellings (``on``, ``yes``, ``no``) and ``null`` stay the strings they were."""
    word = value.strip().lower() if key in _LEGACY_BOOLEAN_CONFIG_KEYS else None
    return {"true": True, "false": False}.get(word) if word else None


def _quoted_bool(stripped: str) -> Optional[bool]:
    """The bool a quoted boolean word spells (``'"true"'`` -> True), else None. Shell-quoted
    YAML scalars (``hermes config set gateway.strict '"true"'``) arrive with the quotes as literal
    characters; stored verbatim on a bool-schema key, readers saw an unknown string and fell back
    to the knob's default (#143009: strict media delivery silently stayed off)."""
    if len(stripped) < 2 or stripped[0] != stripped[-1] or stripped[0] not in ("'", '"'):
        return None
    word = _SCALAR_WORDS.get(stripped[1:-1].strip().lower())
    return word if isinstance(word, bool) else None


def _looks_structured_value(value: str) -> bool:
    """True when *value* plausibly encodes a YAML/JSON list or mapping. Deliberately conservative:
    a bare leading ``-`` is not a trigger (``-5``, ``--flag`` must stay strings)."""
    stripped = value.lstrip()
    if stripped[:1] in ('[', '{'):
        return True
    if '\n' not in value:
        return False
    for line in value.splitlines():
        item = line.strip()
        if item == '-' or item.startswith('- '):
            return True
        # ``key: value`` / ``key:`` mapping-entry shape (no whitespace in the key).
        head, sep, _rest = item.partition(': ')
        if sep and head and ' ' not in head and not head.startswith('#'):
            return True
        if item.endswith(':') and ' ' not in item[:-1] and item[:-1]:
            return True
    return False


def is_plugin_text(segments: list[str]) -> bool:
    """Whether a dotted config path is a plugin setting its manifest declares as text, so ``off`` or
    ``5`` is stored as typed instead of as a boolean or a number."""
    if segments[:2] != ["plugins", "entries"] or "settings" not in segments[3:]:
        return False
    from hermes_cli.plugins_cmd import _find_plugin_entry
    from hermes_cli.plugins_settings.fields import _manifest_config_schema

    at = segments.index("settings", 3)
    found = _find_plugin_entry(".".join(segments[2:at]))
    spec = _manifest_config_schema(Path(str(found[4]))).get(".".join(segments[at + 1:])) if found and found[4] else None
    if not spec or spec.get("type"):
        return bool(spec) and str(spec["type"]).lower() in ("str", "string")
    # Without a type, its choices or its default say what it holds.
    samples = spec.get("choices", spec.get("enum")) or [spec.get("default")]
    return isinstance(samples, list) and all(isinstance(sample, str) for sample in samples)


def parse_setting_text(value: str, default: Any) -> Any:
    """*value* as the bool/None/int/float/list/dict it spells, else *value* itself. *default* is the
    setting's shipped value (a string-typed setting never comes here: its text is kept as is).
    Raises ``yaml.YAMLError`` for a list/mapping literal that does not parse."""
    stripped = value.strip()
    lower = stripped.lower()
    if lower in _SCALAR_WORDS:
        return _SCALAR_WORDS[lower]
    quoted = _quoted_bool(stripped) if isinstance(default, bool) else None
    if quoted is not None:
        return quoted
    for coerce in (_coerce_int, _coerce_float):
        coerced = coerce(stripped)
        if coerced is not None:
            return coerced
    if not _looks_structured_value(value):
        return value
    import hermes_yaml as yaml

    parsed = yaml.safe_load(value)
    # A quoted literal ("'[text'") parses to a scalar: that is the deliberate way to store one.
    return parsed if isinstance(parsed, (list, dict)) else value
