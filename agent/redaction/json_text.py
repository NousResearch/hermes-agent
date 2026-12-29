"""Redaction of a string that holds a JSON document, such as a tool result.

In JSON text a line break is the two characters ``\\n``. The assignment patterns then read past the end of a line: they
take the next line's name for part of the value, stop at its value, and can swallow the string's closing quote. The YAML
patterns see no line starts at all. So each string of the document is redacted as the text it stands for.
"""

import json
import re
from collections.abc import Callable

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
        _CLI_SECRET_ARGV_RE, _is_numeric_secret_key, _mask_flag_value, _mask_token, _redact_private_key_blocks,
        redact_sensitive_text,
    )

    if not text.lstrip()[:1] in ("{", "["):
        return None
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
        return token if masked == value else quote(masked)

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
        if folded.contains(key, FIELD_KEY_LITERALS + COOKIE_LITERALS) and by_key(quote(key), _OPAQUE) != _OPAQUE:
            whole = by_key(quote(key), json.loads(masked))
            masked = masked if whole == json.loads(masked) else quote(whole)
        return name + m["sep"] + masked

    def by_key(key: str, value: str) -> str:
        """*value* after the field patterns saw it in a one-field document."""
        try:
            return next(iter(json.loads(redact_sensitive_text(f"{{{key}: {quote(value)}}}")).values()))
        except ValueError:
            return "***"

    def argv_item(value: str) -> str:
        return quote(_mask_token(value.replace("\\", "").replace('"', "")))

    # What one string cannot show: an option and its value as two items of a list (``["--token", "…"]``), and a key
    # block with one item per line. The block can end outside its list; the caller then redacts the text as a whole.
    masked = _CLI_SECRET_ARGV_RE.sub(lambda m: _mask_flag_value(m, argv_item), _FIELD_RE.sub(field, text))
    if (joined := _redact_private_key_blocks(masked)) != masked:
        try:
            json.loads(joined)
        except ValueError:
            return None
    return joined
