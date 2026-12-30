"""Which HTTP header names carry an API key: one rule for every place that masks headers by name.

``SECRET_HEADER_NAMES`` is for running text, ``SECRET_HEADER_ARG_NAMES`` for a position the caller has already
anchored, :func:`is_secret_header_name` for a name on its own. The two patterns need ``re.IGNORECASE``.
"""

import re

SECRET_HEADER_NAME_LIST = ("x-api-key", "x-goog-api-key", "api-key", "apikey", "x-api-token", "x-auth-token", "x-access-token")

# ``x-<name>-key`` (``x-functions-key``, the ``x-acme-key`` of a self-hosted server). These kinds of key, as the
# end of the name, identify a record or a schema field (``x-kubernetes-patch-merge-key``) and not a caller.
_RECORD_KEY = (r"(?:[a-z0-9]+-)*(?:cache|dedup|dedupe|deduplication|foreign|hermes-session|idempotency|merge|partition"
               r"|primary|public|routing|shard|sort|surrogate)-key(?![a-z0-9_\-])")
_X_KEY = rf"x-(?!{_RECORD_KEY})(?:[a-z0-9]+-)*key"
# Whole dash segments, so ``inbox-key`` and ``prefix-x-key`` are no match. The letter of an escaped line break
# (``\nx-acme-key: …`` inside a JSON string) is not part of the name.
_X_KEY_START = r"(?:(?<![A-Za-z0-9_\-])|(?<=\\[nrt]))"

_LISTED = "|".join(SECRET_HEADER_NAME_LIST)
SECRET_HEADER_NAMES = rf"(?:{_LISTED}|{_X_KEY_START}{_X_KEY})"
# No check of the character in front: in curl's attached ``-Hx-acme-key:…`` that is the ``H`` of the option.
SECRET_HEADER_ARG_NAMES = rf"(?:{_LISTED}|{_X_KEY})"
_SECRET_HEADER_NAME_RE = re.compile(SECRET_HEADER_ARG_NAMES, re.IGNORECASE)


def is_secret_header_name(name: object) -> bool:
    """True when *name* is, as a whole, a header that carries an API key."""
    return isinstance(name, str) and _SECRET_HEADER_NAME_RE.fullmatch(name) is not None
