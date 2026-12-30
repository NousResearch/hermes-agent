"""The text of an exception, without the credentials it quotes.

An HTTP client's exception can quote the request it sent. No tool chose what that text shows, so
``security.redact_secrets: false`` does not apply to it.
"""

import re

from agent.redact import redact_for_egress
from agent.redact_headers import _SECRET_HEADER_NAMES, is_reference_value

# A credential header the way Python prints a header collection: a mapping entry (``'x-api-key': '…'``, also with
# bytes or as JSON) or a pair (``(b'x-api-key', b'…')``, as in ``httpx.Headers.raw``). A value cut off by the end
# of the line counts too.
_PRINTED_HEADER_RE = re.compile(
    rf"""((?P<pair>\()?b?(?P<kq>['"])"""
    rf"""(?:{_SECRET_HEADER_NAMES}|(?:proxy-)?authorization|(?:set-)?cookie)(?P=kq)\s*+(?(pair),|:)\s*+b?)"""
    r"""(?P<q>['"])(?P<value>(?:\\.|(?!(?P=q))[^\\\r\n])++)(?P<end>(?P=q)|\\?(?=[\r\n]|\Z))""",
    re.IGNORECASE)
# Plain words that say something about the header: ``{'Cookie': 'Field required'}``, ``('apikey', 'oauth2')``. What
# follows an authentication scheme is never one of them.
_WORDS_RE = re.compile(
    r"(?!(?i:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)\s)"
    r"(?:(?:[A-Z]?[a-z]{1,15}|[A-Z]{1,15})\d?[.,:;!?]?(?:[ ]|\Z))+")


def _mask_printed_header(m: "re.Match[str]") -> str:
    if is_reference_value(m["value"]) or _WORDS_RE.fullmatch(m["value"]):
        return m[0]
    return f"{m[1]}{m['q']}***{m['end']}"


def mask_exception_text(text: str) -> str:
    """*text* of an exception, or a message that quotes one, without credentials. URL credentials are masked as
    well: nobody follows a link out of an error's request. Never raises."""
    return redact_for_egress(_PRINTED_HEADER_RE.sub(_mask_printed_header, text), urls=True)
