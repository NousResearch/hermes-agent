"""MCP server URLs as shown in connect errors and CLI output: a random-looking path segment is hidden.

Some hosted servers carry the credential in the path (``https://host/s/<random value>/mcp``). The path is
also what a user reads to spot a wrong endpoint, so only a segment that looks generated is replaced and
``/mcp``, ``/sse``, version numbers and word slugs stay.

A module of its own: a process that outlives ``hermes update`` keeps ``errors`` and ``models`` in memory
and loads newer modules beside them, so a name added to those would fail there.
"""

import re

_URL_PATH_RE = re.compile(r"(https?://[^\s/?#'\"<>]+)(/[^\s?#'\"<>]*)", re.IGNORECASE)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_LONG_RUN_RE = re.compile(r"[A-Za-z0-9_]{16,}")
# base64url draws "-" too, which can cut a generated value into runs shorter than the one above.
_URLSAFE_RE = re.compile(r"[A-Za-z0-9_-]{24,}")


def _looks_random(segment: str) -> bool:
    if _UUID_RE.search(segment):
        return True
    for run in _LONG_RUN_RE.findall(segment):
        if any(c.isdigit() for c in run) and any(c.isalpha() for c in run):
            return True
    return bool(_URLSAFE_RE.fullmatch(segment)) and all(
        any(kind(c) for c in segment) for kind in (str.isdigit, str.islower, str.isupper))


def _mask_path(match: "re.Match[str]") -> str:
    return match.group(1) + "/".join("***" if _looks_random(part) else part for part in match.group(2).split("/"))


def mask_url_path_values(text: str) -> str:
    """*text* with every random-looking path segment of an http(s) URL in it replaced by ``***``."""
    return _URL_PATH_RE.sub(_mask_path, text)
