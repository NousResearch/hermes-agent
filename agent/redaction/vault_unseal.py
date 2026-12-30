"""HashiCorp Vault unseal and recovery keys, which are bare hex or base64.

Such a key has no prefix, and a run of 64 hex digits is far more often a SHA-256 digest, so only the label in
front decides: ``Unseal Key 1: <key>`` as ``vault operator init`` prints it, ``unseal_key`` fields, the
``unseal_keys_b64`` / ``unseal_keys_hex`` lists of its JSON output, and the key given to ``vault operator unseal``.
"""

import re
from collections.abc import Callable

from agent.redaction.gates import FoldedText

_LITERALS = ("unseal", "recovery")  # every match contains one

# 32 bytes for a single key, 33 for a share: 43 characters of base64 or more.
_KEY = r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{43,}={0,2}(?![A-Za-z0-9+/=_-])"
_QUOTES = r"[\"'`*\\]{0,4}"
_LABEL = (r"(?<![A-Za-z])(?:unseal|recovery)[ _.-]?keys?(?:[ _.-]?(?:shares?|hex|b64|base64)){0,2}(?:[ _#-]{0,2}\d{1,3})?"
          + _QUOTES + r"[ \t]{0,8}(?:\((?![^()\n]{0,40}(?:sha|digest|fingerprint|hash|checksum))[^()\n]{0,40}\))?[ \t]{0,8}(?::|=|\bis\b)" + _QUOTES)
_ONE_KEY_RE = re.compile(
    rf"((?:{_LABEL}[ \t]{{0,16}}(?:\r?\n[ \t]{{0,16}})?|\boperator[ \t]+unseal[ \t]+(?:-[^\s]{{1,200}}[ \t]+){{0,8}}){_QUOTES})({_KEY})",
    re.IGNORECASE)
_KEY_LIST_RE = re.compile(rf"({_LABEL}\s{{0,64}}\[)([^\[\]]{{43,}})", re.IGNORECASE)
_KEY_RE = re.compile(_KEY)


def mask_unseal_keys(text: str, folded: FoldedText, mask: Callable[[str], str]) -> str:
    if not folded.contains(text, _LITERALS):
        return text
    text = _ONE_KEY_RE.sub(lambda m: m[1] + mask(m[2]), text)
    return _KEY_LIST_RE.sub(lambda m: m[1] + _KEY_RE.sub(lambda key: mask(key[0]), m[2]), text)
