"""Native slash matching and bang-command text parsing for the Slack adapter.

Turns a typed ``!cmd`` into the gateway's ``/command`` text (consulting the command
registry), honouring the optional namespace prefix shared with native slashes, which
adapter_slash_payload decodes.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable


def command_prefix(extra: dict) -> str:
    """Mirror the manifest's Slack name rules without importing the private CLI config reader."""
    raw = extra.get("command_prefix")
    if not raw:
        return ""
    prefix = re.sub(r"[^a-z0-9_-]", "", str(raw).lower()).lstrip("-_")[:32]
    if not prefix:
        logging.getLogger(__name__).warning(
            "Slack command_prefix contains no valid characters; commands are NOT namespaced."
        )
    return prefix


def native_slash_pattern(prefix: str, names: Iterable[str]) -> re.Pattern[str]:
    """Match native slash names from the registry with this app's configured prefix."""
    alternatives = "|".join(re.escape(name) for name in names) or "hermes"
    return re.compile(rf"^/{re.escape(prefix)}(?:{alternatives})$")


def rewrite_bang_command(text: str, prefix: str, is_command_on_input: Callable[[str], bool]) -> str:
    """Rewrite a known leading ``!cmd`` to the gateway ``/cmd`` form.

    Mirrors the native-slash surface: with a namespace prefix configured
    (e.g. ``myorg-``), bang commands carry the same prefix (``!myorg-stop``)
    and it is stripped before dispatch. Unprefixed bangs stay plain text so
    two namespaced apps sharing a channel do not both execute ``!stop``.
    """
    tokens = text[1:].split(maxsplit=1)
    if not tokens:
        return text
    cmd_name = tokens[0].split("@", 1)[0].lower()
    rest = text[1:]
    if prefix:
        if not cmd_name.startswith(prefix):
            return text
        cmd_name = cmd_name[len(prefix) :]
        rest = rest[len(prefix) :]
    if not cmd_name or "/" in cmd_name:
        return text
    return "/" + rest if is_command_on_input(cmd_name) else text
