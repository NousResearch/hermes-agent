"""MCP server URLs as shown in connect errors and CLI output: a random-looking path segment is hidden.

Some hosted servers carry the credential in the path (``https://host/s/<random value>/mcp``). The path is
also what a user reads to spot a wrong endpoint, so only a segment that looks generated is replaced and
``/mcp``, ``/sse``, version numbers and word slugs stay.

A module of its own: a process that outlives ``hermes update`` keeps ``errors`` and ``models`` in memory
and loads newer modules beside them, so a name added to those would fail there.
"""

import re

_URL_PATH_RE = re.compile(r'(https?://[^\s/?#"<>]+)(/[^\s?#"<>]*)', re.IGNORECASE)
# Matches the whole value by what RFC 3986 allows in a segment, not "up to a closing character": quotes,
# brackets and punctuation may follow a URL in prose. An apostrophe may be part of a path but not of a value.
_VALUE_RE = re.compile(
    r"[A-Za-z0-9_-](?:(?:[A-Za-z0-9._~%!$&()*+;=:@-]|,(?!https?:))*[A-Za-z0-9_=-])?", re.IGNORECASE)
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
_LONG_RUN_RE = re.compile(r"[A-Za-z0-9]{16,}")
# base64url draws "-" and "_" too, which can cut a generated value into runs shorter than the one above.
_URLSAFE_RE = re.compile(r"[A-Za-z0-9_-]{24,}")


def _mixed(atom: str) -> bool:
    """Letters next to digits, or a capital inside a word: what a generated value has and a slug's words lack."""
    return (any(c.isdigit() for c in atom) and any(c.isalpha() for c in atom)) or (
        not atom.isupper() and any(c.isupper() for c in atom[1:]))


def _looks_random(segment: str) -> bool:
    if _UUID_RE.search(segment) or any(not run.isalpha() and not run.isdigit() for run in _LONG_RUN_RE.findall(segment)):
        return True
    if not _URLSAFE_RE.fullmatch(segment):
        return False
    atoms = re.split("[-_]", segment)
    mixed = sum(_mixed(atom) for atom in atoms)
    return mixed >= 2 and mixed * 2 >= len(atoms)


def _mask_path(match: "re.Match[str]") -> str:
    return match.group(1) + _VALUE_RE.sub(lambda m: "***" if _looks_random(m.group()) else m.group(), match.group(2))


def mask_url_path_values(text: str) -> str:
    """*text* with every random-looking path segment of an http(s) URL in it replaced by ``***``."""
    return _URL_PATH_RE.sub(_mask_path, text)
