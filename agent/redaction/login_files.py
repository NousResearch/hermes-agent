"""The files in a Hermes home that hold credentials: which they are, and fields in them without an end.

``agent.redact`` masks values in these files by field name, so a token with no known prefix is hidden too.
``store_values`` masks those whose secrets have no telling field name.
"""

import os
import re
from collections.abc import Callable

from agent.file_safety import _CREDENTIAL_FILE_NAMES
from agent.redact_hermes_home import in_store_dir

# The stores the file tools refuse to read (the terminal can print them), and the shared Nous login.
_STORE_PARTS = tuple(tuple(name.replace(os.sep, "/").lower().split("/"))
                     for name in (*_CREDENTIAL_FILE_NAMES, "nous_auth.json"))
_STORE_BASENAMES = frozenset(parts[-1] for parts in _STORE_PARTS)
# ``config.yaml`` plus the ``config.yaml.good.<stamp>`` / ``.corrupt.<stamp>`` copies Hermes writes under
# ``backups/config/``, and copies made by hand or by an editor: same contents, same secrets.
_CONFIG_FILE_RE = re.compile(
    r"config\.yaml(?:~|\.(?:good\.|corrupt\.|(?:bak|backup|orig|old|pre|save)(?![a-z])).*)?", re.DOTALL)

# ``"key": "value`` as the last quoted text there is: nothing after it can be its closing quote or another field's.
_UNFINISHED_FIELD_RE = re.compile(
    r'("([A-Za-z0-9_.\-]{1,128}+)"\s*+:\s*+")((?:[^"\\\r\n]|\\.)++\\?+)(?=(?:\r?\n[^"]*+|\r)?\Z)')


def is_home_secret_file(path: str) -> bool:
    """Whether *path* names one of these files, if it is in a Hermes home at all."""
    parts = [part for part in path.lower().split("/") if part]
    return (_CONFIG_FILE_RE.fullmatch(parts[-1]) is not None or "mcp-tokens" in parts or in_store_dir(path)
            or parts[-1] in _STORE_BASENAMES and any(tuple(parts[-len(store):]) == store for store in _STORE_PARTS))


def mask_unfinished_fields(text: str, mask: Callable[[str], str], is_secret: Callable[[str], bool]) -> str:
    """Mask a secret field at the end of a secret file that has no closing quote, to the end of its line. A file
    whose write was cut off (``auth.json.corrupt``) or a read that stops early (``head -c``) ends in one. Its value
    can be any part of a token, so its length and shape do not count."""
    if (m := _UNFINISHED_FIELD_RE.search(text, max(0, text.rfind("\n", 0, text.rfind('"') + 1) + 1))) and is_secret(
            m.group(2)) and not re.fullmatch(r"«redacted[^»]*»", m.group(3)):
        return text[:m.start(3)] + mask(m.group(3)) + text[m.end(3):]
    return text
