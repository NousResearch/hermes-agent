"""Mask known key formats in the result of a tool that does not mask its own output.

Terminal, file and code tools run the redactor on what they return. An MCP server's tool, a web or
browser tool and a plugin's tool hand back text no redactor has seen, so ``mask_key_shapes`` gives it the
rules of a source-file read: key prefixes, private keys, auth headers, JWTs and the password of a
connection string are masked, while the ``NAME=value`` lines and JSON fields of ordinary data stay.

Two things these results carry as data are kept. Phone numbers: contact, calendar and messaging servers
return them as the answer that was asked for. And a lone base64 JSON object (``eyJ…`` with no second
part): servers hand out page cursors in that form and expect them back unchanged, and it is not a usable
token without the parts after the dot. A JWT with a payload or a signature is still masked whole.
"""

from __future__ import annotations

import re

from agent.redact import redact_sensitive_text

# ``eyJ…`` that is neither a later part of a dotted token or of a vendor key (``glc_eyJ…``) nor followed by a
# second part. One after ``=`` counts: next links and ``NAME=value`` lines carry cursors that way.
_LONE_BASE64_JSON_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])eyJ[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_=-]*\.[A-Za-z0-9_=-]{4})")
# Stands in for a kept value while the redactor runs. Plain letters, so a pass that masks whatever follows a
# name (``Authorization: Bearer …``) masks the stand-in too and that value stays masked.
_MARK = "qHELDq"
_MARKED_RE = re.compile(f"{_MARK}(\\d+){_MARK}")


def mask_key_shapes(text: str) -> str:
    """``text`` with known key formats masked, under ``security.redact_secrets``."""
    kept: list[str] = []

    def hold(match: re.Match[str]) -> str:
        kept.append(match.group())
        return f"{_MARK}{len(kept) - 1}{_MARK}"

    # A text that already holds the stand-in is masked whole: a kept value could not be told apart.
    held = _LONE_BASE64_JSON_RE.sub(hold, text) if "eyJ" in text and _MARK not in text else text
    masked = redact_sensitive_text(held, code_file=True, keep_phone_numbers=True)
    return _MARKED_RE.sub(lambda match: kept[int(match.group(1))], masked) if kept else masked
