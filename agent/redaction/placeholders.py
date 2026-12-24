"""Detects redaction placeholders on their way back into a file (#30962).

A model that read a masked file can copy the mask into write_file or patch input. As the text to
find it never matches the bytes on disk; as the text to write it replaces the real credential.
``placeholder_refusal`` is the write tools' check. The shapes mirror what ``agent.redact`` emits.

A bare ``***`` beside a secret-named key is deliberately not a match, although the redactor emits
it for ``KEY=value`` lines in command output: ``.env.example`` files and READMEs document keys that
way, and refusing it would block every edit to them.
"""

import re
from typing import Optional

from agent.redact import _PREFIX_SUBSTRINGS
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE
from agent.redact_vault_values import REDACTED_VAULT_VALUE

# ``«redacted:ghp_…»`` and ``«redacted:secret-source»``. The label is matched loosely so that a new
# vendor prefix or marker needs no change here.
_SENTINEL_RE = re.compile(r"«redacted:[^«»\n]{1,32}»")
_LITERAL_MARKERS = ("«redacted-secret»", REDACTED_VAULT_VALUE, "[REDACTED PRIVATE KEY]")

# ``mask_secret`` keeps up to 6 leading and 4 trailing characters around ``...``. No ``.`` or ``/``
# in the class, so ``foo/bar.../baz.py`` is not a match.
_MASK_BODY = r"[A-Za-z0-9_=+-]{0,6}\.\.\.[A-Za-z0-9_=+-]{4,8}"

# JWTs have their own pass in agent.redact, so ``eyJ`` is not among its prefixes.
_MASK_PREFIXES = tuple(sorted({p for p in (*_PREFIX_SUBSTRINGS, "eyJ") if p}, key=len, reverse=True))
_PREFIX_MASK_RE = re.compile("(?:" + "|".join(map(re.escape, _MASK_PREFIXES)) + ")" + _MASK_BODY)

# An opaque value keeps no vendor prefix, so only the key beside it says the mask was a secret.
_KEYED_MASK_RE = re.compile(
    r"(?:\b(?i:api[_-]?key|access[_-]?token|refresh[_-]?token|id[_-]?token|token"
    r"|secret(?:_value|_key|_input)?|raw_secret|password|passwd|credential|client[_-]?secret"
    r"|private[_-]?key|key_material|auth(?:orization)?|bearer)['\"]?\s*[:=]\s*['\"]?"
    r"|(?i:authorization:\s*bearer\s+)"
    r"|\b[A-Z][A-Z0-9_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)[A-Z0-9_]*\s*=\s*['\"]?)"
    + _MASK_BODY
)

# In front of a URL's ``@`` a mask can only be a masked password (``user:***@``) or a masked bare
# token (``https://ghp_ab...wxyz@``).
_MASKED_USERINFO_RE = re.compile(
    r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?|wss?|ftp)://"
    r"(?:[^:/\s@]+:\*\*\*|" + _MASK_BODY + ")@",
    re.IGNORECASE,
)

_READ_AROUND = (
    "Re-read the file with an offset/limit that leaves out the secret lines and edit only the "
    "text around them. "
)
# security.redact_secrets is latched at import, so changing it without a restart changes nothing.
_FLAG_HINT = (
    "To edit the secret value itself, set `security.redact_secrets: false` and restart Hermes."
)
# Vault and secret-source values are masked whatever the flag says, so the flag hint would send the
# model into a restart loop.
_ALWAYS_MASKED = (REDACTED_VAULT_VALUE, REDACTED_SECRET_SOURCE_VALUE)
_ALWAYS_MASKED_HINT = (
    "This value is hidden from the model regardless of `security.redact_secrets` and cannot be "
    "written through file tools, so ask the user to edit it."
)


def find_redaction_placeholder(text: Optional[str]) -> Optional[str]:
    """Return the first redaction placeholder found in ``text``, or None."""
    if not text:
        return None
    for marker in _LITERAL_MARKERS:
        if marker in text:
            return marker
    patterns: list[re.Pattern[str]] = []
    if "«redacted:" in text:
        patterns.append(_SENTINEL_RE)
    if "..." in text:
        patterns += (_PREFIX_MASK_RE, _KEYED_MASK_RE)
    if "://" in text:
        patterns.append(_MASKED_USERINFO_RE)
    return next((m.group(0) for p in patterns if (m := p.search(text))), None)


def placeholder_refusal(argument: str, text: Optional[str]) -> Optional[str]:
    """Return the error for a write whose ``argument`` carries a placeholder, or None."""
    hit = find_redaction_placeholder(text)
    if hit is None:
        return None
    hint = _ALWAYS_MASKED_HINT if hit in _ALWAYS_MASKED else _FLAG_HINT
    return (f"Refusing to write: {argument} contains what looks like a redacted-secret placeholder "
            f"({hit!r}), not the file's real text. {_READ_AROUND}{hint}")
