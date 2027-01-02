"""The shared redactor as MCP error text uses it: a header complaint that names no value stays readable.

A module of its own: a process that outlives ``hermes update`` keeps ``errors`` and ``models`` in memory
and loads newer modules beside them, so a name added to those would fail there.
"""

import re

from agent.redact import redact_sensitive_text
from agent.redact_headers import SECRET_HEADER_NAME_LIST

_STATE = r"(?:missing|required|invalid|expired|revoked|empty|malformed|not (?:set|provided|found|valid))"
_HEADER = rf"(?<![\w-])((?:Proxy-)?Authorization|{'|'.join(SECRET_HEADER_NAME_LIST)})"
# Only a line that ends right after the complaint: anything behind it may be the rejected value.
_HEADER_COMPLAINT_RE = re.compile(
    rf"{_HEADER}:"
    rf"([ \t]+(?:(?:header|key|token|value) )?(?:(?:is|was|has) )?{_STATE}(?: or {_STATE})?[.!\"'\])}}]*[ \t\r]*)$",
    re.IGNORECASE | re.MULTILINE)
_COLON = "\ue000"  # private use: without its colon the complaint is no header line to the redactor
_HELD_COLON_RE = re.compile(_HEADER + _COLON, re.IGNORECASE)  # the same character elsewhere is the server's own


def redact_error_text(text: str, *, redact_url_credentials: bool = False) -> str:
    """Mask every key shape ``agent.redact`` knows. ``code_file`` leaves ``password: must be ...`` readable and
    phone numbers stay, because the model needs both to correct a call."""
    text = _HEADER_COMPLAINT_RE.sub(rf"\1{_COLON}\2", text)
    text = redact_sensitive_text(text, code_file=True, keep_phone_numbers=True,
                                 redact_url_credentials=redact_url_credentials)
    return _HELD_COLON_RE.sub(r"\1:", text)
