"""Path-segment tokens in CDP endpoint URLs.

Some CDP gateways carry the access token in the URL path (``https://cdp.example.com/<token>``),
and urllib3 errors repeat it (``with url: /<token>/json/version``), so a resolved-endpoint log
line printed it whole (#158758). A 32+ char path segment is masked; the host after ``//`` never
is, and Chrome's own ``/devtools/<kind>/<id>`` (a UUID or 32 hex chars) is kept.
"""

import re

_CDP_PATH_TOKEN_RE = re.compile(
    r"(/devtools/[a-z_]+/(?:[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}|[0-9A-Fa-f]{32}))"
    r"(?![^/\s?#'\"<>])|(?<=/)(?<!://)[^/\s?#'\"<>]{32,}"
)


def mask_cdp_path_tokens(text: str) -> str:
    """Replace each token-length CDP URL path segment with ``***``."""
    return _CDP_PATH_TOKEN_RE.sub(lambda m: m.group(1) or "***", text)
