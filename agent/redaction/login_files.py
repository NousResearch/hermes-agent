"""The files in a Hermes home that hold credentials: which they are, and fields in them without an end.

``agent.redact`` masks values in these files by field name, so a token with no known prefix is hidden too.
"""

import re
from collections.abc import Callable

from agent.file_safety import GOOGLE_WORKSPACE_CREDENTIAL_FILES

_LOGIN_FILES = frozenset({
    "auth.json", "auth.json.corrupt", ".anthropic_oauth.json", "nous_auth.json",
    *GOOGLE_WORKSPACE_CREDENTIAL_FILES,
})
# ``config.yaml.good.<stamp>`` / ``.corrupt.<stamp>`` are the copies Hermes writes under ``backups/config/``:
# same contents, same secrets.
_CONFIG_COPIES = ("config.yaml.good.", "config.yaml.corrupt.")

# ``"key": "value`` as the last quoted text there is: nothing after it can be its closing quote or another field's.
_UNFINISHED_FIELD_RE = re.compile(
    r'("([A-Za-z0-9_.\-]{1,128}+)"\s*+:\s*+")((?:[^"\\\r\n]|\\.)++\\?+)(?=(?:\r?\n[^"]*+|\r)?\Z)')


def is_home_secret_file(parts: list[str]) -> bool:
    """Whether a path, as lower-case parts, names one of these files, if it is in a Hermes home at all."""
    name = parts[-1]
    return (name == "config.yaml" or name.startswith(_CONFIG_COPIES) or name in _LOGIN_FILES
            or "mcp-tokens" in parts[-2:])


def mask_unfinished_fields(text: str, mask: Callable[[str], str], is_secret: Callable[[str], bool]) -> str:
    """Mask a secret field at the end of a secret file that has no closing quote, to the end of its line. A file
    whose write was cut off (``auth.json.corrupt``) or a read that stops early (``head -c``) ends in one. Its value
    can be any part of a token, so its length and shape do not count."""
    if (m := _UNFINISHED_FIELD_RE.search(text, max(0, text.rfind("\n", 0, text.rfind('"') + 1) + 1))) and is_secret(
            m.group(2)) and not re.fullmatch(r"«redacted[^»]*»", m.group(3)):
        return text[:m.start(3)] + mask(m.group(3)) + text[m.end(3):]
    return text
