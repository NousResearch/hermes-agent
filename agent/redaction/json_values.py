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
# stands before it. So does a value whose closing quote has a word behind it (``"C:\", "token"``): that quote opens the
# next string. Possessive: ``re`` otherwise keeps a frame per character.
JSON_VALUE = r'((?:[^"\\\r\n]++|\\[^\r\n])++(?="(?!\w))|[^"]++(?="))'
# For a field under any key: the second branch ends at a line feed as well. The first takes any closing quote, because the
# second would leave the end of a value with an escaped quote visible.
JSON_VALUE_ONE_LINE = r'((?:[^"\\\r\n]++|\\[^\r\n])++(?=")|[^"\n]++(?="))'

_ESCAPES_RE = re.compile(r'[\\"]+')
_LINE_BREAK_RE = re.compile(r'[\r\n]|\\[nr]')


def escaped_json_value(*, one_line: bool = False) -> str:
    """The same value inside a JSON-encoded string (``{\\"password\\": \\"pre\\\\\\"tail\\"}``).

    Group 2 of the pattern it goes into is the backslash run of the field's own quotes. One backslash of the inner text
    is that run plus one more, so an escaped quote is ``\\2\\\\\\2"``. Any other run that ends at a quote closes the value
    or belongs to an outer string. An odd run before ``n`` or ``r`` is a raw line break of the inner text: a text that
    was encoded more than once has even runs only.

    The second branch reads over an encoded line break when a JSON delimiter follows the closing quote: the text is JSON
    in shell quotes. The third is a value without a backslash, which may hold raw line breaks. The last is a value that
    was cut off: it ends at the line break, raw or encoded once, or inside an escape pair, and leaves the backslashes
    there in the text. They can belong to an outer string, and the outer JSON parses only with all of them.
    """
    char = r'[^"\\\r\n]'
    plain = r'[^"\\\n]' if one_line else r'[^"\\]'
    run = r'(?!(?:\\\\)*+\\[nr])\\++'
    pair = rf'\2\\(?:\2\\|\2"|{char})'
    return (rf'((?:{char}++|{pair}|{run}(?!["\r\n]))++(?=\2")'
            rf'|(?:{char}++|{pair}|\\++(?!["\r\n]))++(?=\2"\s*[,}}\]])|{plain}++(?=\2")'
            rf'|(?:{char}++|{run}(?!["\r\n]|\Z))++(?=[\r\n]|\\++(?:["nr\r\n]|\Z)))')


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
            # Behind a line break there may be other text, which a head and tail would show with a short value.
            return f'{m[1]}: {m[2]}"{mask("" if _LINE_BREAK_RE.search(value) else without_escapes(value))}'
        # The match covers the whole value, which can be JSON with secret fields of its own.
        start, end = (i - m.start() for i in m.span(m.re.groups))
        return m[0][:start] + mask_escaped_fields(value, pattern, mask, is_secret) + m[0][end:]

    return pattern.sub(sub, text)
