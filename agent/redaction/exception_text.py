"""The text of an exception, without the credentials it quotes.

An HTTP client's exception can quote the request it sent. No tool chose what that text shows, so
``security.redact_secrets: false`` does not apply to it.
"""

import re

from agent.redact import redact_for_egress
from agent.redact_headers import _SECRET_HEADER_NAMES, is_reference_value

# Also names the general redactor does not know: ``xi-api-key``, ``X-Subscription-Token``, ``x-anonymous-api-secret``.
_CREDENTIAL_HEADER = (
    rf"(?:{_SECRET_HEADER_NAMES}|(?:proxy-)?authorization|(?:set-)?cookie"
    r"|[a-z0-9][a-z0-9-]{0,60}-(?:(?:api|auth|access|subscription)-?key|token|secret|password))")
# A string as Python or JSON prints it. One cut off by the end of the line counts too.
_STRING = (r"""b?(?:'(?:\\.|[^'\\\r\n])*+(?:'|\\?(?=[\r\n]|\Z))"""
           r"""|"(?:\\.|[^"\\\r\n])*+(?:"|\\?(?=[\r\n]|\Z)))""")
# A credential header the way Python prints a header collection: a mapping entry (``'x-api-key': '…'``, also with
# bytes or as JSON) or a pair (``(b'x-api-key', b'…')``, as in ``httpx.Headers.raw``). The value is a string or a
# list, tuple or set of them. A mapping (``{'x-api-key': {'type': 'string'}}``) describes the header.
_PRINTED_HEADER_RE = re.compile(
    rf"""((?P<pair>\()?b?(?P<q>['"]){_CREDENTIAL_HEADER}(?P=q)\s*+(?(pair),|:)\s*+)"""
    rf"""(?P<values>{_STRING}|[\[({{](?:{_STRING}|[\s,])*+(?!:))""",
    re.IGNORECASE)
_VALUE_RE = re.compile(r"""(?P<open>b?(?P<q>['"]))(?P<value>(?:\\.|(?!(?P=q))[^\\\r\n])*+)(?P<end>(?P=q)?)""", re.IGNORECASE)
# What an error says about a header instead of quoting it: a type or scheme (``('cookie', 'string')``) or a sentence
# (``{'Cookie': 'Field required'}``): three words or more, or two with a word errors use. Any other word can be the
# key itself, and so can what follows a scheme.
_KIND_RE = re.compile(
    r"(?:str|string|bytes|int|integer|bool|boolean|none|null|missing|required|invalid|empty|header|query|cookie"
    r"|basic|bearer|digest|oauth2?)[.!]?", re.IGNORECASE)
_SENTENCE_RE = re.compile(
    r"(?!(?i:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)\s)"
    r"(?=\S+ \S+ \S|(?:\S+ )?(?i:field|value|header|required|missing|invalid|must|is|not|should|expected|valid|cannot|empty"
    r"|no|too|unknown|expired)\b)"
    r"(?:(?:[A-Z]?[a-z]{1,15}|[A-Z]{1,15})\d?[.,:;!?]?(?:[ ]|\Z)){2,}+")


def _mask_value(m: "re.Match[str]") -> str:
    value = m["value"]
    if not value or is_reference_value(value) or _KIND_RE.fullmatch(value) or _SENTENCE_RE.fullmatch(value):
        return m[0]
    return f"{m['open']}***{m['end']}"


def mask_exception_text(text: str) -> str:
    """*text* of an exception, or a message that quotes one, without credentials. URL credentials are masked as
    well: nobody follows a link out of an error's request. Never raises."""
    text = _PRINTED_HEADER_RE.sub(lambda m: m[1] + _VALUE_RE.sub(_mask_value, m["values"]), text)
    return redact_for_egress(text, urls=True)
