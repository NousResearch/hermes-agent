"""Bitwarden Secrets Manager access-token pattern for agent.redact."""

import re

from agent.redaction.gates import BITWARDEN_GATE_RE

# ``0.<uuid>.<client secret>:<base64 key>``. The whole shape is the rule: ``0.`` alone starts most version
# numbers and decimals. That is also why it is its own gated pass and not a key-prefix pattern, whose
# pre-gate would look for ``0`` in every text. A token glued to a word (``echo "${VAR:+set}${VAR:-unset}"``
# prints ``set0.<uuid>...``) is found too, but the ``0`` never ends a version number. Without its key the
# secret has to have its real length: a backup's name can hold a time stamp behind the UUID.
_BITWARDEN_ACCESS_TOKEN_RE = re.compile(
    r"(?<![0-9.])0\.[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\."
    r"(?:[A-Za-z0-9+/=_-]{16,}:[A-Za-z0-9+/=_-]{16,}|[A-Za-z0-9]{30}(?![A-Za-z0-9]))")


def mask_bitwarden_tokens(text: str, mask) -> str:
    """*text* with every Bitwarden Secrets Manager access token replaced by ``mask(token)``."""
    if "-" not in text or BITWARDEN_GATE_RE.search(text) is None:
        return text
    return _BITWARDEN_ACCESS_TOKEN_RE.sub(lambda m: mask(m.group()), text)
