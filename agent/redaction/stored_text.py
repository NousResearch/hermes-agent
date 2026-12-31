"""Masks text that Hermes keeps on disk as a record, such as the verification ledger.

Nobody copies a value or follows a link out of such a record, so two things that ``agent.redact`` leaves readable for
live output are masked here: a quoted value behind its first space, and a setting that has a URL near it.
"""

import re

from agent.redact import _redact_private_key_blocks, _should_redact_assignment, redact_for_egress
from agent.redaction.as_read import as_read

# ``API_KEY="Bearer <key>"``. A quote that does not close on its line, or has a word or flag right behind it (then it
# may open the next string instead), masks to the end of the line.
_QUOTED_ASSIGN_RE = re.compile(
    r"(?<![\w.\-])(?P<name>[\w.\-]{1,128}+)(?P<sep>[^\S\n]*+=[^\S\n]*+)"
    r"(?:(?P<quote>[\"'])(?P=quote)(?![\w\"'\-])"
    r"|\"(?P<double>(?:\\[^\n]|[^\"\\\n])++)\"(?![\w\"'\-])"
    r"|'(?P<single>(?:'\\''|[^'\n])++)'(?![\w\"'\-])"
    r"|(?P<open>[\"'][^\n]++))")
_URL_RE = re.compile(r"((?<![A-Za-z0-9+.\-])[A-Za-z][A-Za-z0-9+.\-]*+://[^\s\"'<>]*+)")


@as_read
def _mask_quoted_assignments(text: str) -> str:
    def sub(m: "re.Match[str]") -> str:
        value = m["double"] or m["single"] or (m["open"] or "")[1:]
        if not value or not _should_redact_assignment(m["name"], value, check_keyword=True):
            return m[0]
        quote = m[0][m.end("sep") - m.start()]
        return f"{m['name']}{m['sep']}{quote}***{'' if m['open'] else quote}"

    # Key blocks first: without the ``BEGIN`` line behind an open quote the rest of the block is not recognised.
    return _QUOTED_ASSIGN_RE.sub(sub, _redact_private_key_blocks(text)) if "=" in text else text


def hide_for_record(text: str) -> str:
    """*text* without its credentials, for a row that stays on disk."""
    text = redact_for_egress(_mask_quoted_assignments(text or ""), urls=True)
    if "://" not in text:
        return text
    # A URL anywhere switches the lower-case and YAML key names off for the whole text, so what stands between the
    # URLs is masked by itself. The URLs (the odd parts) are done.
    parts = _URL_RE.split(text)
    parts[::2] = [redact_for_egress(part, urls=True) for part in parts[::2]]
    return "".join(parts)
