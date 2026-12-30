"""The value of a quoted JSON field, for the field patterns of ``agent.redact``.

A value holds quotes as escape pairs (``"pre\\"tail"``). A pattern that ends at the first quote masks ``pre`` and
leaves ``tail`` visible, in text that no longer parses.

The field patterns look ahead at the closing quote instead of matching it. In text that was cut in the middle, that
quote can be the opening one of the next key, which the pattern still has to find.
"""

import re
from collections.abc import Callable

# After the opening quote, up to the closing one, on one line: JSON has no raw line break in a string. The second branch
# is for text that is no JSON or breaks off inside an escape pair (``"C:\dir\"``): it ends at the first quote, whatever
# stands before it. Possessive: ``re`` otherwise keeps a frame per character.
JSON_VALUE = r'((?:[^"\\\r\n]++|\\[^\r\n])++(?=")|[^"]++(?="))'
# The same for a field under any key. Its second branch ends at a line feed as well.
JSON_VALUE_ONE_LINE = r'((?:[^"\\\r\n]++|\\[^\r\n])++(?=")|[^"\n]++(?="))'

_ESCAPES_RE = re.compile(r'[\\"]+')


def escaped_json_value(*, one_line: bool = False) -> str:
    """The same value inside a JSON-encoded string (``{\\"password\\": \\"pre\\\\\\"tail\\"}``).

    Group 2 of the pattern it goes into is the backslash run of the field's own quotes. One backslash of the inner text
    is that run plus one more, so an escaped quote is ``\\2\\\\\\2"``. Any other run that ends at a quote closes the value
    or belongs to an outer string. An odd run before ``n`` or ``r`` is a raw line break of the inner text: a text that
    was encoded more than once has even runs only.

    The second branch is the one of ``JSON_VALUE``. It leaves the backslashes before the quote in the text: they can be
    an escape pair of the inner text or of an outer string, and the outer JSON parses only with all of them.
    """
    char = r'[^"\\\r\n]'
    broken = r'[^"\\\n]' if one_line else r'[^"\\]'
    return (rf'((?:{char}++|\2\\(?:\2\\|\2"|{char})|(?!(?:\\\\)*+\\[nr])\\++(?!["\r\n]))++(?=\2")'
            rf'|(?:{broken}++|\\++(?!"|\Z))++(?=\\++(?:"|\Z)))')


def without_escapes(value: str) -> str:
    """*value* as a mask may quote it: a head or tail cut inside an escape pair would end the string early."""
    return _ESCAPES_RE.sub("", value)


def mask_escaped_fields(text: str, pattern: "re.Pattern[str]", mask: Callable[[str], str],
                        is_secret: Callable[[str, str], bool]) -> str:
    """Mask the values of the JSON-encoded fields that *pattern* finds and ``is_secret(key, value)`` accepts.

    *pattern* captures the key with its quotes, their backslash run and, last, the value.
    """
    def sub(m: "re.Match[str]") -> str:
        value = m[m.re.groups]
        if is_secret(m[1].strip('\\"'), value):
            return f'{m[1]}: {m[2]}"{mask(without_escapes(value))}'
        # The match covers the whole value, which can be JSON with secret fields of its own.
        start, end = (i - m.start() for i in m.span(m.re.groups))
        return m[0][:start] + mask_escaped_fields(value, pattern, mask, is_secret) + m[0][end:]

    return pattern.sub(sub, text)
