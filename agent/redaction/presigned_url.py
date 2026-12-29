"""Keep the access key ID of an AWS pre-signed URL out of the key-prefix pass.

``X-Amz-Credential=<key id>/<date>/<region>/<service>/aws4_request`` is the public half of a pre-signed
link: the key ID alone opens nothing, and masking it breaks the link the agent was asked to make. Only
that query value of an ``http(s)`` URL is exempt. The same ID in an ``Authorization`` header, however it
is serialized, or anywhere else keeps its mask.

The link as a whole is a working credential until it expires, so the exemption is off unless a caller asks for
it (``keep_presigned_links``): an upload scan, a secret registry or a log must go on treating it as secret.
"""

import re
from collections.abc import Callable

_CREDENTIAL_PARAM = "X-Amz-Credential="
_URL_RE = re.compile(r"https?://[^\s\"'<>`]++")
# ``&`` as written, HTML-escaped or JSON-escaped; ``/`` of the scope raw or percent-encoded. ``ASIA`` is the
# temporary (STS) form of the ID.
_KEY_ID_RE = re.compile(
    rf"(?:[?&]|&amp;|\\u0026){_CREDENTIAL_PARAM}(A[KS]IA[A-Z0-9]{{16}})(?=(?:/|%2[Ff])\d{{8}}(?:/|%2[Ff]))")


def outside_presigned_key_ids(text: str, mask: Callable[[str], str]) -> str:
    """Apply ``mask`` to *text*, passing the key IDs of pre-signed URLs through unchanged."""
    if _CREDENTIAL_PARAM not in text:
        return mask(text)
    out, pos = [], 0
    for url in _URL_RE.finditer(text):
        for key_id in _KEY_ID_RE.finditer(text, *url.span()):
            out += [mask(text[pos:key_id.start(1)]), key_id.group(1)]
            pos = key_id.end(1)
    return "".join(out) + mask(text[pos:])
