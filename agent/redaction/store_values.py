"""Secrets in Hermes' own stores that no key name gives away, masked by the store's file name.

``agent.redact`` masks a credential store by key name. A bare token file has no key, and the secret-source caches
name their values after any environment variable (``GITHUB_PAT``).
"""

import re
from collections.abc import Callable

from agent.redact_hermes_home import is_store_path

# Files that are one bare token.
_BARE_TOKEN_FILES = (("proxy_token",), ("webapp", "session-token"), ("vault", "vault.key"))
# Files where every named string counts: the secret-source caches, and the WhatsApp session (``"private": {"data": ...}``).
_CACHE_FILES = tuple((*folder, name) for folder in ((), ("cache",)) for name in ("bws_cache.json", "op_cache.json"))
_WHATSAPP_SESSIONS = (("whatsapp", "session"), ("platforms", "whatsapp", "session"))

# A line that is one word, behind an optional line number. Messages (``cat: ...: No such file``) have several.
_BARE_LINE_RE = re.compile(r"^([ \t]*(?:\d+[ \t│]+)?)[^\s│]\S*+(?=[ \t\r]*$)", re.MULTILINE)
_STRING = r"(?:[^\"\\\n]|\\.)"
# ``": "value``, with or without its end; at the start also the rest of a name or value that a partial read
# (``tail -c``) starts in.
_NAMED_STRING_RE = re.compile(rf'((?:"|\A)\s*+:\s*+")({_STRING}++)|(\A\s*+"?+)({_STRING}++)(?="\s*+[,}}])')
_CODE_VERIFIER_RE = re.compile(rf'("code_verifier"\s*+:\s*+")({_STRING}++)')


def _mask_named(m: "re.Match[str]") -> str:
    return next(g for g in m.groups() if g is not None) + "***"


def mask_store_values(output: str, command: str, is_secret_file: Callable[[str], bool]) -> str:
    """*output* of *command*, which reads a secret file, without the values of the stores it names."""
    bare = named = pending = False
    for word in re.split(r"[\s|;&<>()]+", command):
        path = word.strip("\"'").replace("\\", "/")
        is_bare = any(is_store_path(path, store) for store in _BARE_TOKEN_FILES)
        is_named = any(is_store_path(path, store) for store in _CACHE_FILES) or any(
            is_store_path(path.rpartition("/")[0], folder) for folder in _WHATSAPP_SESSIONS)
        is_pending = is_store_path(path, ("google_oauth_pending.json",))
        if (is_bare or is_named or is_pending) and is_secret_file(word):
            bare, named, pending = bare or is_bare, named or is_named, pending or is_pending
    if named:
        output = _NAMED_STRING_RE.sub(_mask_named, output)
    elif pending:
        output = _CODE_VERIFIER_RE.sub(_mask_named, output)
    return _BARE_LINE_RE.sub(r"\1***", output) if bare else output
