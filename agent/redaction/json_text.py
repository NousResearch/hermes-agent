"""Redaction of a string that holds a JSON document, such as a tool result.

In JSON text a line break is the two characters ``\\n``. The assignment patterns then read past the end of a line: they
take the next line's name for part of the value, stop at its value, and can swallow the string's closing quote. The YAML
patterns see no line starts at all. So each string of the document is redacted as the text it stands for.
"""

import functools
import json
import re
from collections.abc import Callable

from agent.redaction.argv import redact_argv_secrets
from agent.redaction.gates import COOKIE_LITERALS, FIELD_KEY_LITERALS, FoldedText

_STRING = r'"(?:[^"\\]++|\\.)*+"'
# A string with, when it is a key, the string or number it names. Used on valid JSON only.
_FIELD_RE = re.compile(rf'(?P<text>{_STRING})(?:(?P<sep>\s*+:\s*+)(?:(?P<value>{_STRING})|(?P<number>-?\d[\d.eE+\-]*+))?)?')

# Stands for any value: masked only because of the key it is under.
_OPAQUE = "Zq7LmXw4Rt9Kd2VbNh8"


def redact_json_text(text: str, redact: Callable[[str], str]) -> str | None:
    """*text* with *redact* applied to every string of the JSON object or array it holds, or None when it holds
    neither. Everything *redact* leaves alone keeps its bytes: spacing, number spelling, duplicate keys."""
    from agent.redact import (
        _is_numeric_secret_key, _redact_exact_values, _redact_private_key_blocks, redact_sensitive_text,
    )

    if not text.lstrip()[:1] in ("{", "["):
        return None
    # Before the document is taken apart: a registered value (vault, secret source) can be a number or a JSON document
    # of its own, and a key block can have one string per line.
    text = _redact_private_key_blocks(_redact_exact_values(text))
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return None
    ascii_only, folded = text.isascii(), FoldedText()

    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=ascii_only)

    def string(token: str) -> str:
        value = json.loads(token)
        masked = redact(value)
        return token if masked in (value, value.strip()) else quote(masked)  # the form pass strips what it reads

    def field(m: re.Match[str]) -> str:
        if m["sep"] is None:
            return string(m["text"])
        name, key, value = string(m["text"]), json.loads(m["text"]), m["value"]
        if m["number"] is not None:
            return name + m["sep"] + ('"***"' if _is_numeric_secret_key(key) else m["number"])
        if value is None:
            return name + m["sep"]
        masked = string(value)
        # The key decides too (``"api_key"``, ``"Cookie"``), also when only a part of the value was masked above.
        if key_is_secret(key):
            whole = by_key(quote(key), json.loads(masked))
            masked = masked if whole == json.loads(masked) else quote(whole)
        return name + m["sep"] + masked

    def by_key(key: str, value: str) -> str:
        """*value* after the field patterns saw it in a one-field document."""
        try:
            return next(iter(json.loads(redact_sensitive_text(f"{{{key}: {quote(value)}}}")).values()))
        except ValueError:
            return "***"

    @functools.cache
    def key_is_secret(key: str) -> bool:
        return folded.contains(key, FIELD_KEY_LITERALS + COOKIE_LITERALS) and by_key(quote(key), _OPAQUE) != _OPAQUE

    # One string cannot show an option and its value as two items of a list (``["--token", "…"]``).
    return redact_argv_secrets(_FIELD_RE.sub(field, text), folded, in_json=True)
