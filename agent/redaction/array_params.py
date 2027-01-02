"""Query parameters the scalar URL pattern leaves alone: array-style ones (``token[]=v``) and, for logs, ``ticket``.

``agent.redact``'s scalar pattern stops at a literal bracket, so these keys get a pass of their own.
Only empty brackets after ``?``, ``#`` or ``&`` (also HTML-escaped, ``&amp;``) count: ``;token[]=0``
and ``token[0]===42`` are statements in program text.
"""

import re
from collections.abc import Callable

_KEY_RE = re.compile(r"(?:&(?:[Aa][Mm][Pp]|#0*38|#[Xx]0*26);|[?#&])([A-Za-z0-9_.~+%\-]+(?:\[\])+)=")
# The scalar pattern's value rule: an apostrophe followed by a token character belongs to the value,
# any other one closes a quoted URL.
_VALUE_RE = re.compile(r"[^#&;\s\"'<>]*(?:'[A-Za-z0-9_~+%\-][^#&;\s\"'<>]*)*+")
_TICKET_RE = re.compile(rf"([?&]ticket=){_VALUE_RE.pattern}", re.IGNORECASE)


def mask_array_params(text: str, is_sensitive: Callable[[str], bool]) -> str:
    """Replace the value of each array parameter whose key ``is_sensitive`` with ``***``.

    A public parameter's value is not consumed: it can be a URL with a credential of its own. The
    key policy is agent.redact's, passed in so this module never imports the facade back.
    """
    parts, pos = [], 0
    while key := _KEY_RE.search(text, pos):
        end = key.end()
        parts.append(text[pos:end])
        if is_sensitive(key.group(1)) and (value := _VALUE_RE.match(text, end)):
            parts.append("***")
            end = value.end()
        pos = end
    return "".join(parts) + text[pos:]


def mask_ticket_param(text: str) -> str:
    """Mask ``?ticket=v``, for log text only.

    The Lark SDK logs the WebSocket URL it connected to, with the connection ticket in it. Elsewhere the same
    name is mostly a help-desk number (``/view?ticket=4711``) that a summary has to keep.
    """
    return _TICKET_RE.sub(r"\1***", text)
